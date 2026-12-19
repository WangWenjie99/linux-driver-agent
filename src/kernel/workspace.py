"""Transactional kernel workspace rewrite, rollback, locking, and isolation manager (S4A + S4B).

Design invariants:
- Pure Python stdlib only; MUST NOT depend on `src.agent`, `src.tools`, or `src.benchmark`.
- Registers every inverse rollback action on a `contextlib.ExitStack` BEFORE performing
  the corresponding filesystem mutation, so failures at ANY point (writing temp files,
  editing drivers, updating mtime, compiling, running QEMU, or collecting coverage) unwind
  in strict LIFO order.
- Uses same-directory temporary files + `os.replace` for atomic writes, preserves exact
  original bytes and POSIX file permissions (`st_mode`), advances mtime monotonically for
  Kbuild incremental recompilation, and removes affected `.o` files so stale binaries are
  never reused.
- Supports arbitrarily nested rewrites (e.g., Original A -> Mutant B -> Inline Test C):
  exiting the inner scope restores exact B; exiting the outer scope restores exact A.
- Enforces cross-process mutual exclusion on shared `kernel_dir` / `build_dir` resources
  using POSIX `fcntl.flock` locks acquired in canonical sorted real-path order (preventing
  AB/BA deadlocks), with same-thread nesting reuse, configurable wait/fail-fast/timeout
  policies, pre-release cleanliness verification, and abnormal-exit crash detection.
- Detects pre-existing conflicting files, stray inline hooks, and unfinished/contaminated
  recovery journals (e.g., after SIGKILL), preserving the scene untouched instead of
  blindly deleting unknown files.
- Isolates cleanup errors so one failing rollback never skips other independent cleanups,
  preserves BOTH the original error and all cleanup errors in `WorkspaceCleanupError`, and
  marks/quarantines contaminated directories before releasing locks so they cannot be
  silently reused.
- Provides optional Layer 2 isolated per-worker workspace provisioning with stale Kbuild
  absolute-path detection, symlink/hardlink aliasing verification, disk-space serial
  fallback planning, per-worker output isolation, and single-writer summary report locking.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]


WORKSPACE_JOURNAL_FILENAME = ".lda_workspace_journal.json"
WORKSPACE_LOCK_FILENAME = ".lda_workspace.lock"
WORKSPACE_QUARANTINE_FILENAME = ".lda_workspace_quarantine.json"
DEFAULT_INLINE_TEST_FILENAME = "agent_kunit_inline.c"
DEFAULT_INLINE_HOOK_MARKER = "/* LINUX_DRIVER_AGENT_INLINE_KUNIT_HOOK */"
PATCH_RESIDUE_SUFFIXES: Tuple[str, ...] = (".rej", ".orig", "~")
DEFAULT_LOCK_TIMEOUT_SEC = 600.0
DEFAULT_LOCK_POLL_INTERVAL_SEC = 0.02
EVAL_OPERATIONS = frozenset({"evaluate_standalone", "evaluate_in_file_include"})
WORKSPACE_CONTROL_FILES = frozenset(
    {
        WORKSPACE_JOURNAL_FILENAME,
        WORKSPACE_LOCK_FILENAME,
        WORKSPACE_QUARANTINE_FILENAME,
    }
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_KBUILD_PATH_RE = re.compile(
    r"(?:^|[\s=\"':])(/(?:[A-Za-z0-9._+-]+/)+[A-Za-z0-9._+-]*)",
    re.MULTILINE,
)


@dataclasses.dataclass
class _HeldLockEntry:
    """In-process reentrancy record for an exclusively held OS flock on one canonical directory."""

    resource_path: Path
    lock_path: Path
    fd: int
    owner_tid: int
    depth: int
    operation: str
    acquired_at: str


_LOCK = threading.RLock()
_LOCK_COND = threading.Condition(_LOCK)
# Keyed by canonical resolved directory -> currently held lock entry in this process
_HELD_LOCKS: Dict[Path, _HeldLockEntry] = {}
# Keyed by resolved kernel_dir -> stack of active in-process transaction frames
_ACTIVE_TX_STACK: Dict[Path, List[Dict[str, Any]]] = {}
# Keyed by resolved kernel_dir or build_dir -> contamination metadata
_CONTAMINATED_DIRS: Dict[Path, Dict[str, Any]] = {}


class WorkspaceError(RuntimeError):
    """Base error raised for kernel workspace integrity, conflict, or rollback failures."""


class WorkspaceConflictError(WorkspaceError):
    """Raised when a pre-existing file or unknown modification conflicts with a workspace operation."""

    def __init__(self, path: Path, reason: str, *, ownership: str = "unknown") -> None:
        self.path = Path(path)
        self.reason = reason
        self.ownership = ownership
        super().__init__(
            f"Workspace conflict at '{self.path}' (ownership={ownership}): {reason}"
        )


class WorkspaceDirtyError(WorkspaceError):
    """Raised when an unfinished or corrupt recovery journal is found on workspace entry."""

    def __init__(
        self,
        message: str,
        *,
        journal_path: Optional[Path] = None,
        journal_data: Optional[Dict[str, Any]] = None,
        holder_pid: Optional[int] = None,
        holder_alive: Optional[bool] = None,
        quarantined: bool = False,
    ) -> None:
        self.journal_path = journal_path
        self.journal_data = dict(journal_data or {})
        self.holder_pid = holder_pid
        self.holder_alive = holder_alive
        self.quarantined = quarantined
        super().__init__(message)


class WorkspaceContaminatedError(WorkspaceDirtyError):
    """Raised when attempting to reuse a workspace contaminated by a prior cleanup failure."""

    def __init__(
        self,
        message: str,
        *,
        journal_path: Optional[Path] = None,
        journal_data: Optional[Dict[str, Any]] = None,
        contaminated_paths: Optional[Sequence[str]] = None,
    ) -> None:
        self.contaminated_paths = list(contaminated_paths or [])
        super().__init__(
            message,
            journal_path=journal_path,
            journal_data=journal_data,
            quarantined=True,
        )


class WorkspaceLockError(WorkspaceError):
    """Base error raised for cross-process or reentrant workspace locking failures."""


class WorkspaceLockTimeoutError(WorkspaceLockError):
    """Raised when a shared workspace resource lock cannot be acquired within policy/timeout."""

    def __init__(
        self,
        *,
        blocking_path: Path,
        resource_paths: Sequence[Path],
        timeout_sec: Optional[float],
        mode: str,
        holder_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.blocking_path = Path(blocking_path)
        self.resource_paths = tuple(Path(p) for p in resource_paths)
        self.timeout_sec = timeout_sec
        self.mode = mode
        self.holder_info = dict(holder_info or {})
        holder_desc = ""
        if self.holder_info:
            pid = self.holder_info.get("pid")
            op = self.holder_info.get("operation")
            since = self.holder_info.get("acquired_at")
            holder_desc = f" (held by pid={pid}, operation={op!r}, since={since!r})"
        super().__init__(
            f"Workspace resource '{self.blocking_path}' is busy "
            f"(mode={mode}, timeout_sec={timeout_sec}){holder_desc}; "
            "wait for completion or provision an isolated workspace."
        )


class WorkspaceReentrantEvalError(WorkspaceLockError):
    """Raised when an evaluation session attempts to nest inside another evaluation on the same kernel."""


class WorkspaceIsolationError(WorkspaceError):
    """Base error raised when isolated workspace provisioning or verification fails."""


class WorkspaceStaleBuildPathError(WorkspaceIsolationError):
    """Raised when a restored or copied build directory still references foreign absolute paths."""

    def __init__(
        self,
        message: str,
        *,
        findings: Sequence["StalePathFinding"],
    ) -> None:
        self.findings = list(findings)
        super().__init__(message)


class WorkspaceInsufficientResourcesError(WorkspaceIsolationError):
    """Raised when available disk space is insufficient for isolated parallel workspaces."""

    def __init__(
        self,
        message: str,
        *,
        required_bytes: int,
        available_bytes: int,
        work_root: Path,
    ) -> None:
        self.required_bytes = int(required_bytes)
        self.available_bytes = int(available_bytes)
        self.work_root = Path(work_root)
        super().__init__(message)


class WorkspaceCleanupError(WorkspaceError):
    """Raised when one or more rollback actions fail during ExitStack unwind.

    Preserves BOTH the original body error (if any) and every independent cleanup error.
    """

    def __init__(
        self,
        *,
        original_error: Optional[BaseException],
        cleanup_errors: Sequence[Tuple[str, BaseException]],
        contaminated_paths: Sequence[str],
        journal_path: Optional[Path] = None,
    ) -> None:
        self.original_error = original_error
        self.cleanup_errors = list(cleanup_errors)
        self.contaminated_paths = list(contaminated_paths)
        self.journal_path = journal_path

        parts: List[str] = []
        if original_error is not None:
            parts.append(
                f"original_error={type(original_error).__name__}: {original_error}"
            )
        err_desc = "; ".join(
            f"{label}: {type(err).__name__}: {err}" for label, err in self.cleanup_errors
        )
        parts.append(f"cleanup_errors=[{err_desc}]")
        parts.append(
            f"workspace marked CONTAMINATED (paths={self.contaminated_paths}); "
            "do not reuse this directory without manual inspection or a fresh copy."
        )
        super().__init__("Workspace rollback failed: " + " | ".join(parts))


@dataclasses.dataclass(frozen=True)
class FileSnapshot:
    """Pre-mutation byte, existence, permission, and timestamp snapshot of one file."""

    path: Path
    existed: bool
    original_bytes: Optional[bytes]
    mode: Optional[int]
    mtime: Optional[float]
    sha256: Optional[str]

    @classmethod
    def capture(cls, path: Path) -> "FileSnapshot":
        p = Path(path)
        if not p.exists():
            return cls(
                path=p,
                existed=False,
                original_bytes=None,
                mode=None,
                mtime=None,
                sha256=None,
            )
        st = p.stat()
        raw = p.read_bytes()
        return cls(
            path=p,
            existed=True,
            original_bytes=raw,
            mode=stat.S_IMODE(st.st_mode),
            mtime=st.st_mtime,
            sha256=hashlib.sha256(raw).hexdigest(),
        )


@dataclasses.dataclass(frozen=True)
class WorkspaceHealthReport:
    """Structured startup / pre-operation inspection result for a kernel workspace."""

    clean: bool
    status: str  # "clean" | "active_owned" | "dirty_unowned_journal" | "corrupt_journal" | "contaminated" | "conflict"
    issues: Tuple[str, ...] = ()
    journal_path: Optional[Path] = None
    journal_data: Optional[Dict[str, Any]] = None
    contaminated_paths: Tuple[str, ...] = ()
    holder_pid: Optional[int] = None
    holder_alive: Optional[bool] = None


@dataclasses.dataclass(frozen=True)
class StalePathFinding:
    """One stale absolute path or symlink reference detected inside a build directory."""

    file_path: Path
    kind: str  # "symlink" | "makefile" | "manifest" | "build_metadata"
    found_path: str
    detail: str


@dataclasses.dataclass(frozen=True)
class IsolationAuditReport:
    """Result of checking that two workspaces share zero writable paths, symlinks, or hardlinks."""

    isolated: bool
    issues: Tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class ParallelExecutionPlan:
    """Resource-aware execution plan deciding parallel worker count or safe fallback to serial."""

    requested_workers: int
    effective_workers: int
    mode: str  # "serial" | "parallel"
    fallback_to_serial: bool
    fallback_reason: Optional[str]
    estimated_bytes_per_worker: int
    available_bytes: int
    cpu_count: int


@dataclasses.dataclass(frozen=True)
class WorkerOutputLayout:
    """Isolated per-experiment and per-worker output layout with shared summary root."""

    experiment_id: str
    worker_id: str
    experiment_dir: Path
    worker_dir: Path
    summary_dir: Path


def bump_mtime(
    path: Path,
    *,
    min_offset: float = 1.0,
    previous_mtime: Optional[float] = None,
) -> float:
    """Strictly advance file mtime so Kbuild incremental builds always recompile modified sources."""
    p = Path(path)
    if previous_mtime is None and p.exists():
        try:
            previous_mtime = p.stat().st_mtime
        except OSError:
            previous_mtime = None
    now = time.time() + float(min_offset)
    target = max(now, (float(previous_mtime) + 1.0) if previous_mtime is not None else now)
    os.utime(p, (target, target))
    return target


def atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: Optional[int] = None,
    preserve_mode: bool = True,
    bump_mtime_offset: Optional[float] = None,
    min_previous_mtime: Optional[float] = None,
) -> Optional[float]:
    """Write bytes atomically via same-directory temporary file + os.replace, preserving permissions."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    target_mode = mode
    prev_mtime = min_previous_mtime
    if p.exists():
        try:
            st = p.stat()
            if target_mode is None and preserve_mode:
                target_mode = stat.S_IMODE(st.st_mode)
            if prev_mtime is None:
                prev_mtime = st.st_mtime
        except OSError:
            pass

    fd, tmp_name = tempfile.mkstemp(
        dir=str(p.parent),
        prefix=f".{p.name}.",
        suffix=".lda.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        if target_mode is not None:
            os.chmod(tmp_path, target_mode)
        os.replace(tmp_path, p)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    if bump_mtime_offset is not None:
        return bump_mtime(p, min_offset=bump_mtime_offset, previous_mtime=prev_mtime)
    return None


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: Optional[int] = None,
    preserve_mode: bool = True,
    bump_mtime_offset: Optional[float] = None,
    min_previous_mtime: Optional[float] = None,
) -> Optional[float]:
    """UTF-8 wrapper around atomic_write_bytes."""
    return atomic_write_bytes(
        path,
        text.encode(encoding),
        mode=mode,
        preserve_mode=preserve_mode,
        bump_mtime_offset=bump_mtime_offset,
        min_previous_mtime=min_previous_mtime,
    )


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_pid_alive(pid: int) -> bool:
    """Return True if an OS process with `pid` currently exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def canonical_resource_paths(paths: Sequence[Optional[Path]]) -> Tuple[Path, ...]:
    """Resolve, deduplicate, and deterministically sort directory paths for deadlock-free locking."""
    unique: Dict[str, Path] = {}
    for raw in paths:
        if raw is None:
            continue
        resolved = Path(raw).resolve()
        unique[str(resolved)] = resolved
    return tuple(unique[key] for key in sorted(unique.keys()))


def _read_lock_holder_info(lock_path: Path) -> Dict[str, Any]:
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_lock_holder_info(fd: int, payload: Dict[str, Any]) -> None:
    encoded = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, encoded)
        try:
            os.fsync(fd)
        except OSError:
            pass
    except OSError:
        pass


def _clear_lock_holder_info(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
    except OSError:
        pass


def _acquire_single_resource_lock(
    res_path: Path,
    *,
    all_resources: Tuple[Path, ...],
    operation: str,
    lock_mode: str,
    deadline: Optional[float],
    timeout_sec: Optional[float],
    poll_interval: float,
    create_missing: bool,
) -> Tuple[Path, bool]:
    """Acquire exclusive cross-process flock for one canonical path, supporting same-thread reentrancy.

    Returns `(res_path, acquired_new)` where `acquired_new` is True if this call owns the
    outermost acquisition (`depth` transitioned 0 -> 1) and False if reentered by the same thread.
    """
    if fcntl is None:  # pragma: no cover
        raise WorkspaceLockError("POSIX fcntl file locking is unavailable on this platform.")

    if not res_path.exists():
        if create_missing:
            res_path.mkdir(parents=True, exist_ok=True)
        else:
            raise FileNotFoundError(f"Workspace directory not found: {res_path}")

    lock_path = res_path / WORKSPACE_LOCK_FILENAME
    tid = threading.get_ident()
    pid = os.getpid()

    while True:
        with _LOCK_COND:
            existing = _HELD_LOCKS.get(res_path)
            if existing is not None:
                if existing.owner_tid == tid:
                    existing.depth += 1
                    return res_path, False
                # Held by another thread inside this same process
                if lock_mode == "fail_fast" or (timeout_sec is not None and timeout_sec <= 0):
                    raise WorkspaceLockTimeoutError(
                        blocking_path=res_path,
                        resource_paths=all_resources,
                        timeout_sec=timeout_sec,
                        mode=lock_mode,
                        holder_info={
                            "pid": pid,
                            "tid": existing.owner_tid,
                            "operation": existing.operation,
                            "resource": str(res_path),
                            "acquired_at": existing.acquired_at,
                        },
                    )
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkspaceLockTimeoutError(
                            blocking_path=res_path,
                            resource_paths=all_resources,
                            timeout_sec=timeout_sec,
                            mode=lock_mode,
                            holder_info={
                                "pid": pid,
                                "tid": existing.owner_tid,
                                "operation": existing.operation,
                                "resource": str(res_path),
                                "acquired_at": existing.acquired_at,
                            },
                        )
                    _LOCK_COND.wait(timeout=min(poll_interval, remaining))
                else:
                    _LOCK_COND.wait(timeout=poll_interval)
                continue

            # Not held in-process -> attempt non-blocking cross-process OS flock
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                os.close(fd)
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
                    raise WorkspaceLockError(
                        f"Failed to acquire lock on '{lock_path}': {exc}"
                    ) from exc
                holder = _read_lock_holder_info(lock_path)
                if lock_mode == "fail_fast" or (timeout_sec is not None and timeout_sec <= 0):
                    raise WorkspaceLockTimeoutError(
                        blocking_path=res_path,
                        resource_paths=all_resources,
                        timeout_sec=timeout_sec,
                        mode=lock_mode,
                        holder_info=holder,
                    ) from exc
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise WorkspaceLockTimeoutError(
                            blocking_path=res_path,
                            resource_paths=all_resources,
                            timeout_sec=timeout_sec,
                            mode=lock_mode,
                            holder_info=holder,
                        ) from exc
                    wait_for = min(poll_interval, remaining)
                else:
                    wait_for = poll_interval
            else:
                now_str = _utc_now()
                _write_lock_holder_info(
                    fd,
                    {
                        "pid": pid,
                        "tid": tid,
                        "operation": operation,
                        "resource": str(res_path),
                        "acquired_at": now_str,
                    },
                )
                _HELD_LOCKS[res_path] = _HeldLockEntry(
                    resource_path=res_path,
                    lock_path=lock_path,
                    fd=fd,
                    owner_tid=tid,
                    depth=1,
                    operation=operation,
                    acquired_at=now_str,
                )
                return res_path, True

        # Wait outside _LOCK_COND before retrying OS flock
        time.sleep(wait_for)


def _release_single_resource_lock(res_path: Path) -> None:
    """Decrement reentrancy counter and release OS flock when outermost owner exits."""
    with _LOCK_COND:
        entry = _HELD_LOCKS.get(res_path)
        if entry is None:
            return
        entry.depth -= 1
        if entry.depth > 0:
            return
        _HELD_LOCKS.pop(res_path, None)
        try:
            _clear_lock_holder_info(entry.fd)
            if fcntl is not None:
                fcntl.flock(entry.fd, fcntl.LOCK_UN)
        finally:
            try:
                os.close(entry.fd)
            except OSError:
                pass
            _LOCK_COND.notify_all()


@contextlib.contextmanager
def acquire_workspace_locks(
    paths: Sequence[Optional[Path]],
    *,
    operation: str = "workspace_op",
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
    poll_interval_sec: float = DEFAULT_LOCK_POLL_INTERVAL_SEC,
    create_missing_dirs: Optional[Sequence[Optional[Path]]] = None,
) -> Iterator[Tuple[Path, ...]]:
    """Acquire exclusive cross-process locks across multiple directories in canonical sorted order.

    Guarantees:
    - All paths are resolved via `Path.resolve()` (symlink/alias aware) and sorted globally
      so two processes locking overlapping sets in opposite order can never deadlock.
    - Same-thread nested calls reuse already-held locks without waiting on themselves.
    - Partial acquisition failures unwind immediately in reverse (LIFO) order.
    - Lock files are never unlinked on release (preventing POSIX flock inode races).
    """
    if lock_mode not in ("wait", "fail_fast"):
        raise ValueError(f"Unsupported lock_mode: {lock_mode!r} (expected 'wait' or 'fail_fast')")

    ordered = canonical_resource_paths(paths)
    creatable: Set[Path] = set(canonical_resource_paths(create_missing_dirs or ()))
    effective_timeout = (
        0.0
        if lock_mode == "fail_fast"
        else (DEFAULT_LOCK_TIMEOUT_SEC if lock_timeout_sec is None else float(lock_timeout_sec))
    )
    deadline = (time.monotonic() + effective_timeout) if effective_timeout > 0 else time.monotonic()

    with contextlib.ExitStack() as stack:
        for res_path in ordered:
            _acquire_single_resource_lock(
                res_path,
                all_resources=ordered,
                operation=operation,
                lock_mode=lock_mode,
                deadline=deadline,
                timeout_sec=effective_timeout,
                poll_interval=max(0.005, float(poll_interval_sec)),
                create_missing=(res_path in creatable),
            )
            stack.callback(_release_single_resource_lock, res_path)
        yield ordered


def _journal_path_for(kernel_dir: Path) -> Path:
    return Path(kernel_dir).resolve() / WORKSPACE_JOURNAL_FILENAME


def _journal_paths_for(kernel_dir: Path, build_dir: Optional[Path]) -> List[Path]:
    k_journal = _journal_path_for(kernel_dir)
    out = [k_journal]
    if build_dir is not None:
        b_journal = Path(build_dir).resolve() / WORKSPACE_JOURNAL_FILENAME
        if b_journal != k_journal:
            out.append(b_journal)
    return out


def _mark_contaminated(
    kernel_dir: Path,
    build_dir: Optional[Path],
    *,
    journal_path: Path,
    operation: str,
    original_error: Optional[BaseException],
    cleanup_errors: Sequence[Tuple[str, BaseException]],
    failed_paths: Sequence[str],
    quarantined: bool = True,
) -> None:
    """Persist contamination/quarantine state both in-memory and in all workspace journals."""
    k_resolved = Path(kernel_dir).resolve()
    b_resolved = Path(build_dir).resolve() if build_dir is not None else None
    payload: Dict[str, Any] = {
        "journal_version": 1,
        "status": "contaminated",
        "quarantined": bool(quarantined),
        "pid": os.getpid(),
        "tid": threading.get_ident(),
        "updated_at": _utc_now(),
        "operation": operation,
        "kernel_dir": str(k_resolved),
        "build_dir": str(b_resolved) if b_resolved is not None else None,
        "original_error": (
            f"{type(original_error).__name__}: {original_error}"
            if original_error is not None
            else None
        ),
        "cleanup_errors": [
            {"step": label, "error": f"{type(err).__name__}: {err}"}
            for label, err in cleanup_errors
        ],
        "contaminated_paths": list(dict.fromkeys(failed_paths)),
    }
    with _LOCK:
        _CONTAMINATED_DIRS[k_resolved] = payload
        if b_resolved is not None:
            _CONTAMINATED_DIRS[b_resolved] = payload

    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    targets = list(dict.fromkeys([journal_path] + _journal_paths_for(k_resolved, b_resolved)))
    for jp in targets:
        if not jp.parent.exists():
            continue
        try:
            atomic_write_text(jp, serialized, preserve_mode=False)
        except BaseException:
            # Even if writing the disk journal fails (e.g., read-only FS), in-memory
            # contamination still prevents reusing the workspace.
            pass


def inspect_workspace_health(
    kernel_dir: Path,
    build_dir: Optional[Path] = None,
    *,
    target_paths: Optional[Sequence[Path]] = None,
    inline_filename: str = DEFAULT_INLINE_TEST_FILENAME,
    hook_marker: str = DEFAULT_INLINE_HOOK_MARKER,
) -> WorkspaceHealthReport:
    """Inspect kernel/build workspace before entry to detect contamination, crashes, or conflicts."""
    k_resolved = Path(kernel_dir).resolve()
    b_resolved = Path(build_dir).resolve() if build_dir is not None else None
    jpath = _journal_path_for(k_resolved)

    with _LOCK:
        if k_resolved in _CONTAMINATED_DIRS:
            cdata = dict(_CONTAMINATED_DIRS[k_resolved])
            return WorkspaceHealthReport(
                clean=False,
                status="contaminated",
                issues=(
                    f"Kernel workspace '{k_resolved}' is contaminated by a prior cleanup failure.",
                ),
                journal_path=jpath,
                journal_data=cdata,
                contaminated_paths=tuple(cdata.get("contaminated_paths") or []),
            )
        if b_resolved is not None and b_resolved in _CONTAMINATED_DIRS:
            cdata = dict(_CONTAMINATED_DIRS[b_resolved])
            return WorkspaceHealthReport(
                clean=False,
                status="contaminated",
                issues=(
                    f"Build directory '{b_resolved}' is contaminated by a prior cleanup failure.",
                ),
                journal_path=jpath,
                journal_data=cdata,
                contaminated_paths=tuple(cdata.get("contaminated_paths") or []),
            )
        active_stack = list(_ACTIVE_TX_STACK.get(k_resolved, []))

    # Inspect on-disk quarantine markers first (kernel_dir and optionally build_dir)
    dir_candidates: List[Path] = [k_resolved]
    if b_resolved is not None and b_resolved != k_resolved:
        dir_candidates.append(b_resolved)
    for dpath in dir_candidates:
        qmarker = dpath / WORKSPACE_QUARANTINE_FILENAME
        if qmarker.exists():
            try:
                qdata = json.loads(qmarker.read_text(encoding="utf-8"))
                if not isinstance(qdata, dict):
                    qdata = {"raw": qdata}
            except Exception as exc:
                qdata = {"parse_error": str(exc)}
            return WorkspaceHealthReport(
                clean=False,
                status="contaminated",
                issues=(
                    f"Workspace directory '{dpath}' is quarantined ('{qmarker}'): "
                    f"{qdata.get('reason', 'quarantined after residue or failure')}",
                ),
                journal_path=qmarker,
                journal_data=qdata,
                contaminated_paths=tuple(qdata.get("contaminated_paths") or [str(dpath)]),
            )

    # Inspect on-disk journal (kernel_dir and optionally build_dir)
    journal_candidates: List[Path] = _journal_paths_for(k_resolved, b_resolved)
    cur_pid = os.getpid()
    cur_tid = threading.get_ident()

    active_owned = False
    for cand_journal in journal_candidates:
        if not cand_journal.exists():
            continue
        try:
            raw_j = json.loads(cand_journal.read_text(encoding="utf-8"))
            if not isinstance(raw_j, dict):
                raise ValueError("journal payload is not a JSON object")
        except Exception as exc:
            return WorkspaceHealthReport(
                clean=False,
                status="corrupt_journal",
                issues=(
                    f"Unreadable or corrupt workspace recovery journal '{cand_journal}': {exc}",
                ),
                journal_path=cand_journal,
            )

        jstatus = str(raw_j.get("status", ""))
        if jstatus in ("contaminated", "quarantined"):
            return WorkspaceHealthReport(
                clean=False,
                status="contaminated",
                issues=(
                    f"Workspace journal '{cand_journal}' marks this workspace as CONTAMINATED.",
                ),
                journal_path=cand_journal,
                journal_data=raw_j,
                contaminated_paths=tuple(raw_j.get("contaminated_paths") or []),
            )

        if jstatus == "active":
            root_tx = raw_j.get("root_tx_id")
            owner_pid = raw_j.get("pid")
            owner_tid = raw_j.get("tid")
            same_thread = (owner_tid is None) or (owner_tid == cur_tid)
            if (
                active_stack
                and root_tx == active_stack[0].get("tx_id")
                and owner_pid == cur_pid
                and same_thread
            ):
                active_owned = True
                continue
            holder_pid = owner_pid if isinstance(owner_pid, int) else None
            holder_alive = is_pid_alive(holder_pid) if holder_pid is not None else None
            if holder_alive is False:
                reason_tail = (
                    f"previous holder process (pid={holder_pid}) exited abnormally without cleanup. "
                    "Preserve files and inspect, quarantine, or use a fresh isolated workspace."
                )
            else:
                reason_tail = (
                    "a prior run may have been killed before cleanup. Preserve files and inspect "
                    "or use a fresh isolated workspace."
                )
            return WorkspaceHealthReport(
                clean=False,
                status="dirty_unowned_journal",
                issues=(
                    f"Unfinished workspace recovery marker '{cand_journal}' "
                    f"(pid={owner_pid}, alive={holder_alive}, root_tx_id={root_tx!r}, "
                    f"operation={raw_j.get('operation')!r}); {reason_tail}",
                ),
                journal_path=cand_journal,
                journal_data=raw_j,
                holder_pid=holder_pid,
                holder_alive=holder_alive,
            )

        return WorkspaceHealthReport(
            clean=False,
            status="dirty_unowned_journal",
            issues=(
                f"Workspace journal '{cand_journal}' has unexpected status {jstatus!r}.",
            ),
            journal_path=cand_journal,
            journal_data=raw_j,
        )

    # Optional target-file conflict check
    issues: List[str] = []
    if target_paths:
        hook_bytes = hook_marker.encode("utf-8")
        for tp in target_paths:
            p = Path(tp)
            inline_p = p.parent / inline_filename
            if inline_p.exists():
                issues.append(
                    f"Pre-existing inline test file '{inline_p}' has unverified ownership."
                )
            if p.exists():
                try:
                    if hook_bytes in p.read_bytes():
                        issues.append(
                            f"Target driver '{p}' already contains inline hook marker '{hook_marker}'."
                        )
                except OSError as exc:
                    issues.append(f"Unable to read target driver '{p}': {exc}")

    if issues:
        return WorkspaceHealthReport(
            clean=False,
            status="conflict",
            issues=tuple(issues),
            journal_path=jpath if jpath.exists() else None,
        )

    return WorkspaceHealthReport(
        clean=True,
        status="active_owned" if active_owned else "clean",
        journal_path=jpath if jpath.exists() else None,
    )


class WorkspaceTransaction:
    """ExitStack-backed transaction guaranteeing cross-process locking, pre-write registration,
    LIFO rollback, and pre-release cleanliness verification.
    """

    def __init__(
        self,
        *,
        kernel_dir: Path,
        build_dir: Optional[Path],
        operation: str,
        lock_mode: str = "wait",
        lock_timeout_sec: Optional[float] = None,
    ) -> None:
        self.kernel_dir = Path(kernel_dir).resolve()
        self.build_dir = Path(build_dir).resolve() if build_dir is not None else None
        self.operation = operation
        self.lock_mode = lock_mode
        self.lock_timeout_sec = lock_timeout_sec
        self.tx_id = uuid.uuid4().hex
        self.journal_path = _journal_path_for(self.kernel_dir)
        self.journal_paths = _journal_paths_for(self.kernel_dir, self.build_dir)
        self._lock_stack = contextlib.ExitStack()
        self._stack = contextlib.ExitStack()
        self._cleanup_errors: List[Tuple[str, BaseException]] = []
        self._failed_paths: List[str] = []
        self._expected_post_exit: List[Tuple[Path, bool, Optional[str], str]] = []
        self._cleanliness_checks: List[Tuple[str, Callable[[], None], Path]] = []
        self._frame: Dict[str, Any] = {
            "tx_id": self.tx_id,
            "tid": threading.get_ident(),
            "operation": operation,
            "started_at": _utc_now(),
            "touched_paths": [],
            "created_paths": [],
        }
        self._entered = False

    def _write_active_journal(self, stack_frames: List[Dict[str, Any]]) -> None:
        payload = {
            "journal_version": 1,
            "status": "active",
            "pid": os.getpid(),
            "tid": threading.get_ident(),
            "root_tx_id": stack_frames[0]["tx_id"],
            "operation": stack_frames[-1]["operation"],
            "updated_at": _utc_now(),
            "kernel_dir": str(self.kernel_dir),
            "build_dir": str(self.build_dir) if self.build_dir is not None else None,
            "stack": stack_frames,
        }
        serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        for jp in self.journal_paths:
            if jp.parent.exists():
                atomic_write_text(jp, serialized, preserve_mode=False)

    def _sync_journal(self) -> None:
        if not self._entered:
            return
        with _LOCK:
            stack = list(_ACTIVE_TX_STACK.get(self.kernel_dir, []))
        if stack:
            self._write_active_journal(stack)

    def record_journal_path(self, path: Path, *, created: bool = False) -> None:
        """Record a path in the active journal before mutating or creating it."""
        key = "created_paths" if created else "touched_paths"
        s = str(Path(path))
        if s not in self._frame[key]:
            self._frame[key].append(s)
            self._sync_journal()

    def register_rollback(
        self,
        label: str,
        fn: Callable[[], None],
        *,
        path: Optional[Path] = None,
    ) -> None:
        """Register an inverse cleanup action on ExitStack BEFORE applying the mutation.

        Any exception raised by `fn` during rollback is captured without stopping
        remaining independent cleanups.
        """
        def _guarded() -> None:
            try:
                fn()
            except BaseException as exc:
                self._cleanup_errors.append((label, exc))
                if path is not None:
                    self._failed_paths.append(str(path))

        self._stack.callback(_guarded)

    def register_cleanliness_check(
        self,
        label: str,
        fn: Callable[[], None],
        *,
        path: Path,
    ) -> None:
        """Register a post-rollback verification executed BEFORE releasing cross-process locks."""
        self._cleanliness_checks.append((label, fn, Path(path)))

    def restore_file_on_exit(
        self,
        snapshot: FileSnapshot,
        *,
        bump_mtime_offset: float = 2.0,
        label: Optional[str] = None,
    ) -> None:
        """Register restoration of `snapshot` (exact bytes + permissions + mtime) BEFORE editing."""
        self.record_journal_path(snapshot.path, created=(not snapshot.existed))
        step_label = label or f"restore_file:{snapshot.path}"
        self._expected_post_exit.append(
            (snapshot.path, snapshot.existed, snapshot.sha256, step_label)
        )

        def _restore() -> None:
            if snapshot.existed:
                assert snapshot.original_bytes is not None
                atomic_write_bytes(
                    snapshot.path,
                    snapshot.original_bytes,
                    mode=snapshot.mode,
                    preserve_mode=False,
                    bump_mtime_offset=bump_mtime_offset,
                    min_previous_mtime=snapshot.mtime,
                )
            else:
                snapshot.path.unlink(missing_ok=True)

        self.register_rollback(step_label, _restore, path=snapshot.path)

    def restore_bytes_on_exit(
        self,
        path: Path,
        data: bytes,
        *,
        mode: Optional[int] = None,
        bump_mtime_offset: float = 2.0,
        label: Optional[str] = None,
    ) -> None:
        """Register restoration of a permanent slot file to known bytes BEFORE editing."""
        p = Path(path)
        self.record_journal_path(p, created=False)
        step_label = label or f"restore_bytes:{p}"
        expected_sha = hashlib.sha256(data).hexdigest()
        self._expected_post_exit.append((p, True, expected_sha, step_label))

        def _restore() -> None:
            atomic_write_bytes(
                p,
                data,
                mode=mode,
                preserve_mode=(mode is None),
                bump_mtime_offset=bump_mtime_offset,
            )

        self.register_rollback(step_label, _restore, path=p)

    def unlink_on_exit(self, path: Path, *, label: Optional[str] = None) -> None:
        """Register removal of a temporary/build artifact BEFORE creating or tainting it."""
        p = Path(path)
        self.record_journal_path(p, created=True)
        step_label = label or f"unlink:{p}"
        self._expected_post_exit.append((p, False, None, step_label))

        def _unlink() -> None:
            p.unlink(missing_ok=True)

        self.register_rollback(step_label, _unlink, path=p)

    def _verify_clean_before_release(self) -> None:
        """Verify all registered files reached their clean post-exit state before lock release."""
        already_failed = set(self._failed_paths)
        for path, should_exist, expected_sha, label in self._expected_post_exit:
            spath = str(path)
            if spath in already_failed:
                continue
            try:
                if not should_exist:
                    if path.exists():
                        raise WorkspaceError(
                            f"Post-exit residue still present before lock release: '{path}'"
                        )
                else:
                    if not path.exists():
                        raise WorkspaceError(
                            f"Expected restored file missing before lock release: '{path}'"
                        )
                    if expected_sha is not None:
                        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                        if actual_sha != expected_sha:
                            raise WorkspaceError(
                                f"Post-exit content mismatch at '{path}' before lock release "
                                f"(expected sha256={expected_sha[:12]}, got {actual_sha[:12]})"
                            )
            except BaseException as exc:
                self._cleanup_errors.append((f"verify_clean:{label}", exc))
                self._failed_paths.append(spath)
                already_failed.add(spath)

        for label, check_fn, path in self._cleanliness_checks:
            spath = str(path)
            if spath in already_failed:
                continue
            try:
                check_fn()
            except BaseException as exc:
                self._cleanup_errors.append((f"verify_clean:{label}", exc))
                self._failed_paths.append(spath)
                already_failed.add(spath)

    def __enter__(self) -> "WorkspaceTransaction":
        # Acquire cross-process locks across kernel_dir and build_dir in canonical sorted order.
        # Same-thread nested calls reuse already-held locks without deadlocking.
        self._lock_stack.enter_context(
            acquire_workspace_locks(
                [self.kernel_dir, self.build_dir],
                operation=self.operation,
                lock_mode=self.lock_mode,
                lock_timeout_sec=self.lock_timeout_sec,
                create_missing_dirs=(self.build_dir,) if self.build_dir is not None else (),
            )
        )
        try:
            health = inspect_workspace_health(self.kernel_dir, self.build_dir)
            if not health.clean:
                if health.status == "contaminated":
                    raise WorkspaceContaminatedError(
                        "; ".join(health.issues)
                        or f"Workspace '{self.kernel_dir}' is contaminated.",
                        journal_path=health.journal_path,
                        journal_data=health.journal_data,
                        contaminated_paths=health.contaminated_paths,
                    )
                raise WorkspaceDirtyError(
                    "; ".join(health.issues)
                    or f"Workspace '{self.kernel_dir}' is dirty ({health.status}).",
                    journal_path=health.journal_path,
                    journal_data=health.journal_data,
                    holder_pid=health.holder_pid,
                    holder_alive=health.holder_alive,
                )

            with _LOCK:
                stack = _ACTIVE_TX_STACK.setdefault(self.kernel_dir, [])
                if self.operation in EVAL_OPERATIONS and any(
                    frame.get("operation") in EVAL_OPERATIONS for frame in stack
                ):
                    raise WorkspaceReentrantEvalError(
                        f"Cannot nest evaluation '{self.operation}' inside an active evaluation "
                        f"on shared kernel workspace '{self.kernel_dir}'; use an isolated workspace."
                    )
                stack.append(self._frame)
                snapshot_stack = list(stack)

            try:
                self._write_active_journal(snapshot_stack)
            except BaseException:
                with _LOCK:
                    cur = _ACTIVE_TX_STACK.get(self.kernel_dir)
                    if cur and cur[-1] is self._frame:
                        cur.pop()
                        if not cur:
                            _ACTIVE_TX_STACK.pop(self.kernel_dir, None)
                raise

            self._entered = True
            return self
        except BaseException:
            self._lock_stack.close()
            raise

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> bool:
        del exc_type, exc_tb
        try:
            # 1. Execute EVERY registered rollback action in strict LIFO order, even if one fails.
            self._stack.close()

            # 2. Verify directory cleanliness BEFORE removing journals or releasing locks!
            self._verify_clean_before_release()

            with _LOCK:
                cur = _ACTIVE_TX_STACK.get(self.kernel_dir)
                if cur:
                    for i in range(len(cur) - 1, -1, -1):
                        if cur[i] is self._frame:
                            cur.pop(i)
                            break
                    if not cur:
                        _ACTIVE_TX_STACK.pop(self.kernel_dir, None)
                remaining_stack = list(_ACTIVE_TX_STACK.get(self.kernel_dir, []))
                already_contaminated = (
                    self.kernel_dir in _CONTAMINATED_DIRS
                    or (self.build_dir is not None and self.build_dir in _CONTAMINATED_DIRS)
                )

            self._entered = False

            if self._cleanup_errors:
                failed_paths = self._failed_paths or [str(self.kernel_dir)]
                _mark_contaminated(
                    self.kernel_dir,
                    self.build_dir,
                    journal_path=self.journal_path,
                    operation=self.operation,
                    original_error=exc_val,
                    cleanup_errors=self._cleanup_errors,
                    failed_paths=failed_paths,
                    quarantined=True,
                )
                cause = exc_val if exc_val is not None else self._cleanup_errors[0][1]
                raise WorkspaceCleanupError(
                    original_error=exc_val,
                    cleanup_errors=self._cleanup_errors,
                    contaminated_paths=list(dict.fromkeys(failed_paths)),
                    journal_path=self.journal_path,
                ) from cause

            # Never clear a contaminated journal set by a failing nested transaction
            if not already_contaminated:
                if remaining_stack:
                    try:
                        self._write_active_journal(remaining_stack)
                    except BaseException as jerr:
                        _mark_contaminated(
                            self.kernel_dir,
                            self.build_dir,
                            journal_path=self.journal_path,
                            operation=self.operation,
                            original_error=exc_val,
                            cleanup_errors=[("update_parent_journal", jerr)],
                            failed_paths=[str(self.journal_path)],
                            quarantined=True,
                        )
                        cause = exc_val if exc_val is not None else jerr
                        raise WorkspaceCleanupError(
                            original_error=exc_val,
                            cleanup_errors=[("update_parent_journal", jerr)],
                            contaminated_paths=[str(self.journal_path)],
                            journal_path=self.journal_path,
                        ) from cause
                else:
                    for jp in self.journal_paths:
                        try:
                            jp.unlink(missing_ok=True)
                        except BaseException as jerr:
                            _mark_contaminated(
                                self.kernel_dir,
                                self.build_dir,
                                journal_path=self.journal_path,
                                operation=self.operation,
                                original_error=exc_val,
                                cleanup_errors=[(f"unlink_journal:{jp}", jerr)],
                                failed_paths=[str(jp)],
                                quarantined=True,
                            )
                            cause = exc_val if exc_val is not None else jerr
                            raise WorkspaceCleanupError(
                                original_error=exc_val,
                                cleanup_errors=[(f"unlink_journal:{jp}", jerr)],
                                contaminated_paths=[str(jp)],
                                journal_path=self.journal_path,
                            ) from cause

            return False
        finally:
            # 3. Release cross-process locks ONLY AFTER rollback, cleanliness verification,
            #    and journal cleanup/quarantine have completed!
            self._lock_stack.close()


@dataclasses.dataclass
class InlineMountContext:
    """Handle yielded by KernelWorkspace.inline_eval_session."""

    target_path: Path
    inline_path: Path
    original_snapshot: FileSnapshot
    transaction: WorkspaceTransaction


class FileMutationSession:
    """Handle yielded by KernelWorkspace.mutate_file_session for sequential driver variants."""

    def __init__(
        self,
        *,
        target_path: Path,
        target_obj_path: Optional[Path],
        original_snapshot: FileSnapshot,
        transaction: WorkspaceTransaction,
    ) -> None:
        self.target_path = Path(target_path)
        self.target_obj_path = Path(target_obj_path) if target_obj_path is not None else None
        self.original_snapshot = original_snapshot
        self.transaction = transaction
        self._last_mtime: Optional[float] = original_snapshot.mtime

    def write_variant(self, data: bytes) -> None:
        """Atomically write a mutated driver variant, preserving permissions and advancing mtime."""
        if self.target_obj_path is not None:
            self.target_obj_path.unlink(missing_ok=True)
        new_mtime = atomic_write_bytes(
            self.target_path,
            data,
            mode=self.original_snapshot.mode,
            preserve_mode=False,
            bump_mtime_offset=1.0,
            min_previous_mtime=self._last_mtime,
        )
        if new_mtime is not None:
            self._last_mtime = new_mtime


@dataclasses.dataclass
class PatchSessionResult:
    """Handle yielded by KernelWorkspace.apply_patch_session."""

    applied: bool
    returncode: int
    stdout: str
    original_snapshot: FileSnapshot
    transaction: WorkspaceTransaction


class KernelWorkspace:
    """Unified pre-write rollback and cross-process lock manager for kernel/build directories."""

    def __init__(
        self,
        kernel_dir: Path,
        build_dir: Optional[Path] = None,
        *,
        lock_mode: str = "wait",
        lock_timeout_sec: Optional[float] = None,
    ) -> None:
        if lock_mode not in ("wait", "fail_fast"):
            raise ValueError(f"Unsupported lock_mode: {lock_mode!r} (expected 'wait' or 'fail_fast')")
        self.kernel_dir = Path(kernel_dir).resolve()
        self.build_dir = Path(build_dir).resolve() if build_dir is not None else None
        self.lock_mode = lock_mode
        self.lock_timeout_sec = lock_timeout_sec

    def inspect_health(
        self,
        *,
        target_paths: Optional[Sequence[Path]] = None,
    ) -> WorkspaceHealthReport:
        return inspect_workspace_health(
            self.kernel_dir,
            self.build_dir,
            target_paths=target_paths,
        )

    @contextlib.contextmanager
    def acquire_lock(
        self,
        operation: str = "workspace_session",
        *,
        verify_health: bool = True,
        extra_paths: Optional[Sequence[Optional[Path]]] = None,
        lock_mode: Optional[str] = None,
        lock_timeout_sec: Optional[float] = None,
        create_missing_build_dir: bool = True,
    ) -> Iterator[Tuple[Path, ...]]:
        """Acquire exclusive cross-process locks covering reading, mutation, build, run, and restore."""
        paths: List[Optional[Path]] = [self.kernel_dir, self.build_dir]
        if extra_paths:
            paths.extend(extra_paths)
        creatable: List[Optional[Path]] = (
            [self.build_dir] if (create_missing_build_dir and self.build_dir is not None) else []
        )
        eff_mode = self.lock_mode if lock_mode is None else lock_mode
        eff_timeout = self.lock_timeout_sec if lock_timeout_sec is None else lock_timeout_sec

        with acquire_workspace_locks(
            paths,
            operation=operation,
            lock_mode=eff_mode,
            lock_timeout_sec=eff_timeout,
            create_missing_dirs=creatable,
        ) as locked_paths:
            if verify_health:
                health = inspect_workspace_health(self.kernel_dir, self.build_dir)
                if not health.clean:
                    if health.status == "contaminated":
                        raise WorkspaceContaminatedError(
                            "; ".join(health.issues)
                            or f"Workspace '{self.kernel_dir}' is contaminated.",
                            journal_path=health.journal_path,
                            journal_data=health.journal_data,
                            contaminated_paths=health.contaminated_paths,
                        )
                    raise WorkspaceDirtyError(
                        "; ".join(health.issues)
                        or f"Workspace '{self.kernel_dir}' is dirty ({health.status}).",
                        journal_path=health.journal_path,
                        journal_data=health.journal_data,
                        holder_pid=health.holder_pid,
                        holder_alive=health.holder_alive,
                    )
            yield locked_paths

    def transaction(self, operation: str) -> WorkspaceTransaction:
        return WorkspaceTransaction(
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            operation=operation,
            lock_mode=self.lock_mode,
            lock_timeout_sec=self.lock_timeout_sec,
        )

    @contextlib.contextmanager
    def standalone_eval_session(
        self,
        *,
        slot_path: Path,
        stub_code: str,
        test_code: str,
        slot_obj_path: Optional[Path] = None,
    ) -> Iterator[WorkspaceTransaction]:
        """Manage a standalone KUnit evaluation inside `drivers/kunit_agent_slot/agent_test.c`."""
        with self.transaction("evaluate_standalone") as tx:
            slot_p = Path(slot_path)
            slot_snap = FileSnapshot.capture(slot_p)

            # Register ALL cleanups BEFORE modifying the evaluation slot
            tx.restore_bytes_on_exit(
                slot_p,
                stub_code.encode("utf-8"),
                mode=slot_snap.mode,
                bump_mtime_offset=2.0,
                label=f"restore_slot:{slot_p}",
            )
            if slot_obj_path is not None:
                tx.unlink_on_exit(slot_obj_path, label=f"unlink_slot_obj:{slot_obj_path}")

            atomic_write_text(
                slot_p,
                test_code,
                mode=slot_snap.mode,
                preserve_mode=(slot_snap.mode is None),
                bump_mtime_offset=1.0,
                min_previous_mtime=slot_snap.mtime,
            )
            yield tx

    @contextlib.contextmanager
    def inline_eval_session(
        self,
        *,
        slot_path: Path,
        stub_code: str,
        idle_slot_code: str,
        target_path: Path,
        sanitized_test_code: str,
        inline_filename: str = DEFAULT_INLINE_TEST_FILENAME,
        hook_marker: str = DEFAULT_INLINE_HOOK_MARKER,
        target_obj_path: Optional[Path] = None,
        slot_obj_path: Optional[Path] = None,
    ) -> Iterator[InlineMountContext]:
        """Manage an `in_file_include` KUnit evaluation with pre-write rollback for every step."""
        with self.transaction("evaluate_in_file_include") as tx:
            target_p = Path(target_path)
            slot_p = Path(slot_path)
            if not target_p.exists():
                raise FileNotFoundError(f"Target driver source not found: {target_p}")

            inline_p = target_p.parent / inline_filename
            if inline_p.exists():
                raise WorkspaceConflictError(
                    inline_p,
                    "Pre-existing inline test file detected before mount; refusing to overwrite or delete.",
                    ownership="unowned_preexisting",
                )

            target_snap = FileSnapshot.capture(target_p)
            assert target_snap.original_bytes is not None
            if hook_marker.encode("utf-8") in target_snap.original_bytes:
                raise WorkspaceConflictError(
                    target_p,
                    f"Target driver already contains inline hook marker '{hook_marker}'; "
                    "refusing to double-mount or overwrite unknown modification.",
                    ownership="unexpected_hook",
                )

            slot_snap = FileSnapshot.capture(slot_p)

            # 1. Register slot restoration BEFORE writing idle placeholder
            tx.restore_bytes_on_exit(
                slot_p,
                stub_code.encode("utf-8"),
                mode=slot_snap.mode,
                bump_mtime_offset=2.0,
                label=f"restore_slot:{slot_p}",
            )
            if slot_obj_path is not None:
                tx.unlink_on_exit(slot_obj_path, label=f"unlink_slot_obj:{slot_obj_path}")

            atomic_write_text(
                slot_p,
                idle_slot_code,
                mode=slot_snap.mode,
                preserve_mode=(slot_snap.mode is None),
                bump_mtime_offset=1.0,
                min_previous_mtime=slot_snap.mtime,
            )

            # 2. Register target .o cleanup BEFORE touching target/inline files
            if target_obj_path is not None:
                tx.unlink_on_exit(target_obj_path, label=f"unlink_target_obj:{target_obj_path}")

            # 3. Register inline temp file removal BEFORE writing inline_p
            tx.unlink_on_exit(inline_p, label=f"unlink_inline:{inline_p}")
            atomic_write_text(inline_p, sanitized_test_code, preserve_mode=False)

            # 4. Register driver byte+mode restoration BEFORE modifying target_p
            tx.restore_file_on_exit(
                target_snap,
                bump_mtime_offset=2.0,
                label=f"restore_driver:{target_p}",
            )

            sep = b"" if target_snap.original_bytes.endswith(b"\n") else b"\n"
            trailer = f'\n{hook_marker}\n#include "{inline_filename}"\n'.encode("utf-8")
            mounted_bytes = target_snap.original_bytes + sep + trailer
            atomic_write_bytes(
                target_p,
                mounted_bytes,
                mode=target_snap.mode,
                preserve_mode=False,
                bump_mtime_offset=1.0,
                min_previous_mtime=target_snap.mtime,
            )

            yield InlineMountContext(
                target_path=target_p,
                inline_path=inline_p,
                original_snapshot=target_snap,
                transaction=tx,
            )

    @contextlib.contextmanager
    def mutate_file_session(
        self,
        *,
        target_path: Path,
        target_obj_path: Optional[Path] = None,
        operation: str = "mutate_driver",
        hook_marker: str = DEFAULT_INLINE_HOOK_MARKER,
    ) -> Iterator[FileMutationSession]:
        """Manage temporary single-driver mutations with guaranteed byte+mode rollback."""
        with self.transaction(operation) as tx:
            target_p = Path(target_path)
            if not target_p.exists():
                raise FileNotFoundError(f"Target driver source not found: {target_p}")

            target_snap = FileSnapshot.capture(target_p)
            assert target_snap.original_bytes is not None
            if hook_marker.encode("utf-8") in target_snap.original_bytes:
                raise WorkspaceConflictError(
                    target_p,
                    f"Target driver already contains inline hook marker '{hook_marker}' before mutation.",
                    ownership="unexpected_hook",
                )

            if target_obj_path is not None:
                tx.unlink_on_exit(target_obj_path, label=f"unlink_target_obj:{target_obj_path}")
            tx.restore_file_on_exit(
                target_snap,
                bump_mtime_offset=2.0,
                label=f"restore_driver:{target_p}",
            )

            yield FileMutationSession(
                target_path=target_p,
                target_obj_path=target_obj_path,
                original_snapshot=target_snap,
                transaction=tx,
            )

    @contextlib.contextmanager
    def apply_patch_session(
        self,
        *,
        target_path: Path,
        patch_path: Path,
        target_obj_path: Optional[Path] = None,
        operation: str = "apply_regression_patch",
        hook_marker: str = DEFAULT_INLINE_HOOK_MARKER,
    ) -> Iterator[PatchSessionResult]:
        """Temporarily apply a unified patch onto `target_path`, cleaning ONLY newly created residues."""
        with self.transaction(operation) as tx:
            target_p = Path(target_path)
            patch_p = Path(patch_path)
            if not target_p.exists():
                raise FileNotFoundError(f"Target driver source not found: {target_p}")
            if not patch_p.exists():
                raise FileNotFoundError(f"Regression patch not found: {patch_p}")

            target_snap = FileSnapshot.capture(target_p)
            assert target_snap.original_bytes is not None
            if hook_marker.encode("utf-8") in target_snap.original_bytes:
                raise WorkspaceConflictError(
                    target_p,
                    f"Target driver already contains inline hook marker '{hook_marker}' before patching.",
                    ownership="unexpected_hook",
                )

            parent_dir = target_p.parent
            preexisting_names: Set[str] = {entry.name for entry in parent_dir.iterdir()}

            def _clean_new_patch_residues() -> None:
                if not parent_dir.exists():
                    return
                for entry in list(parent_dir.iterdir()):
                    if entry.name in preexisting_names:
                        continue
                    if entry.is_file() and entry.name.endswith(PATCH_RESIDUE_SUFFIXES):
                        entry.unlink(missing_ok=True)

            # Register ALL rollbacks BEFORE invoking `patch`:
            # ExitStack unwinds in LIFO order:
            #   1) clean newly created .rej/.orig/~ residues (never pre-existing files)
            #   2) restore exact original driver bytes + permissions + mtime
            #   3) remove potentially tainted target_obj
            if target_obj_path is not None:
                tx.unlink_on_exit(target_obj_path, label=f"unlink_target_obj:{target_obj_path}")
            tx.restore_file_on_exit(
                target_snap,
                bump_mtime_offset=2.0,
                label=f"restore_driver:{target_p}",
            )
            tx.register_rollback(
                f"cleanup_patch_residue:{parent_dir}",
                _clean_new_patch_residues,
                path=parent_dir,
            )

            def _verify_no_new_patch_residues() -> None:
                if not parent_dir.exists():
                    return
                leftover = [
                    str(entry)
                    for entry in parent_dir.iterdir()
                    if entry.name not in preexisting_names
                    and entry.is_file()
                    and entry.name.endswith(PATCH_RESIDUE_SUFFIXES)
                ]
                if leftover:
                    raise WorkspaceError(
                        f"New patch residue files remained before lock release: {leftover}"
                    )

            tx.register_cleanliness_check(
                f"patch_residue:{parent_dir}",
                _verify_no_new_patch_residues,
                path=parent_dir,
            )

            proc = subprocess.run(
                ["patch", "-p1", "--batch", "--fuzz=0", "-i", str(patch_p)],
                cwd=str(self.kernel_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            applied = proc.returncode == 0
            if applied:
                if target_snap.mode is not None and target_p.exists():
                    os.chmod(target_p, target_snap.mode)
                bump_mtime(target_p, min_offset=1.0, previous_mtime=target_snap.mtime)
                if target_obj_path is not None:
                    Path(target_obj_path).unlink(missing_ok=True)

            yield PatchSessionResult(
                applied=applied,
                returncode=proc.returncode,
                stdout=proc.stdout,
                original_snapshot=target_snap,
                transaction=tx,
            )


@contextlib.contextmanager
def staged_temp_file(
    dest_path: Path,
    *,
    src_path: Optional[Path] = None,
    data: Optional[bytes] = None,
) -> Iterator[Path]:
    """Atomically stage a temporary file at `dest_path`, refusing to overwrite pre-existing files."""
    dest = Path(dest_path)
    if dest.exists():
        raise WorkspaceConflictError(
            dest,
            "Pre-existing temporary file found at staging destination; refusing to overwrite or delete.",
            ownership="unowned_preexisting",
        )
    if (src_path is None) == (data is None):
        raise ValueError("Provide exactly one of `src_path` or `data`.")

    payload = Path(src_path).read_bytes() if src_path is not None else data
    assert payload is not None
    with contextlib.ExitStack() as stack:
        stack.callback(lambda: dest.unlink(missing_ok=True))
        atomic_write_bytes(dest, payload, preserve_mode=False)
        yield dest


def mount_inline_files(
    target_path: Path,
    sanitized_test_code: str,
    *,
    inline_filename: str = DEFAULT_INLINE_TEST_FILENAME,
    hook_marker: str = DEFAULT_INLINE_HOOK_MARKER,
) -> Tuple[bytes, Path]:
    """Atomic, pre-write-guarded standalone helper backing `mount_inline_kunit_test`."""
    target_p = Path(target_path)
    inline_p = target_p.parent / inline_filename
    if inline_p.exists():
        raise WorkspaceConflictError(
            inline_p,
            "Pre-existing inline test file detected before mount; refusing to overwrite or delete.",
            ownership="unowned_preexisting",
        )

    target_snap = FileSnapshot.capture(target_p)
    if not target_snap.existed or target_snap.original_bytes is None:
        raise FileNotFoundError(f"Target driver source not found: {target_p}")
    if hook_marker.encode("utf-8") in target_snap.original_bytes:
        raise WorkspaceConflictError(
            target_p,
            f"Target driver already contains inline hook marker '{hook_marker}'.",
            ownership="unexpected_hook",
        )

    with contextlib.ExitStack() as stack:
        stack.callback(lambda: inline_p.unlink(missing_ok=True))
        atomic_write_text(inline_p, sanitized_test_code, preserve_mode=False)

        stack.callback(
            lambda: atomic_write_bytes(
                target_p,
                target_snap.original_bytes,  # type: ignore[arg-type]
                mode=target_snap.mode,
                preserve_mode=False,
                bump_mtime_offset=2.0,
                min_previous_mtime=target_snap.mtime,
            )
        )
        sep = b"" if target_snap.original_bytes.endswith(b"\n") else b"\n"
        trailer = f'\n{hook_marker}\n#include "{inline_filename}"\n'.encode("utf-8")
        atomic_write_bytes(
            target_p,
            target_snap.original_bytes + sep + trailer,
            mode=target_snap.mode,
            preserve_mode=False,
            bump_mtime_offset=1.0,
            min_previous_mtime=target_snap.mtime,
        )
        # All steps succeeded -> disarm rollback callbacks
        stack.pop_all()

    return target_snap.original_bytes, inline_p


def unmount_inline_files(
    target_path: Path,
    original_bytes: bytes,
    inline_path: Path,
    target_obj_path: Optional[Path] = None,
) -> None:
    """Atomically restore `target_path` and clean up `inline_path` and optional `target_obj_path`."""
    target_p = Path(target_path)
    inline_p = Path(inline_path)
    cleanup_errors: List[Tuple[str, BaseException]] = []
    failed_paths: List[str] = []

    try:
        atomic_write_bytes(
            target_p,
            original_bytes,
            preserve_mode=True,
            bump_mtime_offset=2.0,
        )
    except BaseException as exc:
        cleanup_errors.append((f"restore_driver:{target_p}", exc))
        failed_paths.append(str(target_p))

    try:
        inline_p.unlink(missing_ok=True)
    except BaseException as exc:
        cleanup_errors.append((f"unlink_inline:{inline_p}", exc))
        failed_paths.append(str(inline_p))

    if target_obj_path is not None:
        obj_p = Path(target_obj_path)
        try:
            obj_p.unlink(missing_ok=True)
        except BaseException as exc:
            cleanup_errors.append((f"unlink_target_obj:{obj_p}", exc))
            failed_paths.append(str(obj_p))

    if cleanup_errors:
        raise WorkspaceCleanupError(
            original_error=None,
            cleanup_errors=cleanup_errors,
            contaminated_paths=failed_paths,
        ) from cleanup_errors[0][1]


# ---------------------------------------------------------------------------
# Layer 2: Quarantine, Stale Build Path Audit, Isolation, Resource Fallback,
#          and Per-Worker Output / Single-Writer Report Coordination (S4B)
# ---------------------------------------------------------------------------


def _validate_safe_identifier(value: str, label: str) -> str:
    text = str(value).strip()
    if not text or text in (".", "..") or not _SAFE_ID_RE.match(text):
        raise WorkspaceIsolationError(
            f"Invalid {label} {value!r}: must match [A-Za-z0-9][A-Za-z0-9._-]{{0,127}} "
            "without path separators or traversal."
        )
    return text


def assert_not_on_google_drive_mount(path: Path) -> None:
    """Enforce Colab I/O rule: never unpack or build kernel workspaces inside `/content/drive/`."""
    candidates = [os.path.normpath(str(path)), os.path.normpath(str(Path(path).resolve()))]
    for norm in candidates:
        if norm == "/content/drive" or norm.startswith("/content/drive/"):
            raise WorkspaceIsolationError(
                f"Refusing to provision kernel workspace on Google Drive mount '{path}'; "
                "use local ephemeral disk such as '/content/work/' instead."
            )


def _ignore_workspace_control_files(directory: str, names: List[str]) -> Set[str]:
    del directory
    return {name for name in names if name in WORKSPACE_CONTROL_FILES}


def _copy_directory_independent(src: Path, dst: Path, *, preserve_symlinks: bool) -> None:
    """Copy a directory tree using independent file copies (never hardlinks)."""
    shutil.copytree(
        src,
        dst,
        symlinks=preserve_symlinks,
        copy_function=shutil.copy2,
        ignore=_ignore_workspace_control_files,
        ignore_dangling_symlinks=preserve_symlinks,
    )


def _directory_size_bytes(root: Optional[Path]) -> int:
    if root is None or not Path(root).exists():
        return 0
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            if fname in WORKSPACE_CONTROL_FILES:
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
                if stat.S_ISREG(st.st_mode):
                    total += st.st_size
            except OSError:
                continue
    return total


def _nearest_existing_parent(path: Path) -> Path:
    cur = Path(path).resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def quarantine_workspace(
    workspace_dir: Path,
    *,
    reason: str,
    quarantine_root: Optional[Path] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Path:
    """Quarantine a dirty/contaminated workspace before release or reuse.

    - When `quarantine_root` is None (shared workspace): marks the directory in-place
      with `.lda_workspace_quarantine.json` and contaminated journal so files are
      preserved for inspection and no subsequent process can enter it.
    - When `quarantine_root` is provided (disposable isolated worker workspace): writes
      quarantine metadata and moves the workspace under `quarantine_root` so the worker
      slot is completely isolated from future runs without destroying forensic evidence.
    """
    ws_resolved = Path(workspace_dir).resolve()
    payload: Dict[str, Any] = {
        "quarantine_version": 1,
        "status": "quarantined",
        "pid": os.getpid(),
        "quarantined_at": _utc_now(),
        "original_path": str(ws_resolved),
        "reason": reason,
        "contaminated_paths": [str(ws_resolved)],
        "details": dict(details or {}),
    }
    with _LOCK:
        _CONTAMINATED_DIRS[ws_resolved] = payload

    if ws_resolved.exists():
        try:
            atomic_write_text(
                ws_resolved / WORKSPACE_QUARANTINE_FILENAME,
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                preserve_mode=False,
            )
        except BaseException:
            pass
        journal_payload = {
            "journal_version": 1,
            "status": "contaminated",
            "quarantined": True,
            "pid": os.getpid(),
            "updated_at": _utc_now(),
            "operation": "quarantine_workspace",
            "kernel_dir": str(ws_resolved),
            "original_error": reason,
            "cleanup_errors": [],
            "contaminated_paths": [str(ws_resolved)],
        }
        try:
            atomic_write_text(
                ws_resolved / WORKSPACE_JOURNAL_FILENAME,
                json.dumps(journal_payload, indent=2, ensure_ascii=False) + "\n",
                preserve_mode=False,
            )
        except BaseException:
            pass

    if quarantine_root is not None and ws_resolved.exists():
        qroot = Path(quarantine_root).resolve()
        qroot.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        dest = qroot / f"{ws_resolved.name}_{stamp}_{uuid.uuid4().hex[:8]}"
        shutil.move(str(ws_resolved), str(dest))
        with _LOCK:
            _CONTAMINATED_DIRS[dest.resolve()] = payload
        return dest.resolve()

    return ws_resolved


def _path_is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def detect_stale_build_paths(
    build_dir: Path,
    *,
    expected_kernel_dir: Path,
    expected_build_dir: Optional[Path] = None,
    forbidden_roots: Optional[Sequence[Path]] = None,
    max_cmd_files: int = 5000,
) -> List[StalePathFinding]:
    """Audit a copied or cache-restored Kbuild directory for stale absolute paths or symlinks.

    Detects:
    - Symlinks (e.g., `build/source`, `build/build`) pointing into `forbidden_roots` or
      outside `expected_kernel_dir` / `expected_build_dir`.
    - Stale `-C <dir>` / `include <dir>` paths in `build/Makefile`.
    - Mismatched `kernel_dir` / `build_dir` in `prepare_manifest.json`.
    - Embedded foreign/old absolute paths in `effective.kunitconfig`, `compile_commands.json`,
      `include/config/auto.conf.cmd`, and Kbuild `.*.cmd` / `*.cmd` files.
    """
    b_resolved = Path(build_dir).resolve()
    k_resolved = Path(expected_kernel_dir).resolve()
    eb_resolved = Path(expected_build_dir).resolve() if expected_build_dir is not None else b_resolved

    forbidden_strs: List[str] = []
    forbidden_resolved: List[Path] = []
    for root in forbidden_roots or ():
        raw_s = os.path.normpath(str(root))
        res_p = Path(root).resolve()
        res_s = str(res_p)
        for cand in (raw_s, res_s):
            if cand and cand != "/" and cand not in forbidden_strs:
                if cand != str(k_resolved) and cand != str(eb_resolved):
                    forbidden_strs.append(cand)
        if res_p not in forbidden_resolved and res_p != k_resolved and res_p != eb_resolved:
            forbidden_resolved.append(res_p)

    forbidden_patterns = [
        (fstr, re.compile(re.escape(fstr) + r"(?:/|(?=$|[\s\"':,;)\]}]))"))
        for fstr in forbidden_strs
    ]

    findings: List[StalePathFinding] = []
    seen_keys: Set[Tuple[str, str, str]] = set()

    def _add(file_path: Path, kind: str, found_path: str, detail: str) -> None:
        key = (str(file_path), kind, found_path)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(
                StalePathFinding(
                    file_path=file_path,
                    kind=kind,
                    found_path=found_path,
                    detail=detail,
                )
            )

    if not b_resolved.exists():
        return findings

    # 1. Inspect symlinks inside build_dir without following them
    cmd_files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(b_resolved, followlinks=False):
        dpath = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            entry = dpath / name
            if entry.is_symlink():
                raw_target = os.readlink(entry)
                resolved_target = (
                    Path(raw_target).resolve()
                    if os.path.isabs(raw_target)
                    else (entry.parent / raw_target).resolve()
                )
                hit_forbidden = any(
                    _path_is_within(resolved_target, froot) for froot in forbidden_resolved
                )
                outside_expected = (
                    name in ("source", "build")
                    and not _path_is_within(resolved_target, k_resolved)
                    and not _path_is_within(resolved_target, eb_resolved)
                )
                if hit_forbidden or outside_expected:
                    _add(
                        entry,
                        "symlink",
                        raw_target,
                        f"Symlink '{entry.name}' points to '{resolved_target}' outside expected workspace.",
                    )
            elif name.endswith(".cmd") and len(cmd_files) < max_cmd_files:
                cmd_files.append(entry)

    # 2. Inspect prepare_manifest.json
    manifest_p = b_resolved / "prepare_manifest.json"
    if manifest_p.exists() and manifest_p.is_file():
        try:
            mdata = json.loads(manifest_p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            mdata = None
        if isinstance(mdata, dict):
            for field, expected_p in (("kernel_dir", k_resolved), ("build_dir", eb_resolved)):
                val = mdata.get(field)
                if isinstance(val, str) and val.strip():
                    val_resolved = Path(val).resolve()
                    if val_resolved != expected_p:
                        _add(
                            manifest_p,
                            "manifest",
                            val,
                            f"prepare_manifest.json '{field}' points to '{val}', expected '{expected_p}'.",
                        )

    # 3. Inspect build_dir/Makefile for Kbuild absolute source references
    makefile_p = b_resolved / "Makefile"
    if makefile_p.exists() and makefile_p.is_file():
        mk_text = makefile_p.read_text(encoding="utf-8", errors="replace")
        for fstr, pat in forbidden_patterns:
            if pat.search(mk_text):
                _add(
                    makefile_p,
                    "makefile",
                    fstr,
                    f"Build Makefile still references forbidden path '{fstr}'.",
                )
        for match in _KBUILD_PATH_RE.finditer(mk_text):
            abs_ref = os.path.normpath(match.group(1))
            if abs_ref.startswith(("/usr/", "/bin/", "/sbin/", "/lib/", "/etc/", "/dev/")):
                continue
            ref_p = Path(abs_ref).resolve()
            if not _path_is_within(ref_p, k_resolved) and not _path_is_within(ref_p, eb_resolved):
                if (
                    "linux" in abs_ref.lower()
                    or "kernel" in abs_ref.lower()
                    or "kunit" in abs_ref.lower()
                    or "Makefile" in abs_ref
                ):
                    _add(
                        makefile_p,
                        "makefile",
                        abs_ref,
                        f"Build Makefile references absolute path '{abs_ref}' outside expected workspace.",
                    )

    # 4. Inspect build metadata and Kbuild .cmd files for forbidden roots
    metadata_files: List[Path] = [
        b_resolved / "effective.kunitconfig",
        b_resolved / "compile_commands.json",
        b_resolved / "include" / "config" / "auto.conf.cmd",
    ]
    metadata_files.extend(cmd_files)
    seen_meta: Set[Path] = set()
    for mfile in metadata_files:
        if mfile in seen_meta or not mfile.exists() or not mfile.is_file():
            continue
        seen_meta.add(mfile)
        try:
            text = mfile.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for fstr, pat in forbidden_patterns:
            if pat.search(text):
                _add(
                    mfile,
                    "build_metadata",
                    fstr,
                    f"Build metadata '{mfile.name}' still references old absolute path '{fstr}'.",
                )

    findings.sort(key=lambda item: (str(item.file_path), item.kind, item.found_path))
    return findings


def _extract_workspace_dirs(
    ws: Any,
) -> Tuple[Path, Optional[Path]]:
    if isinstance(ws, (KernelWorkspace, IsolatedWorkspace)):
        return Path(ws.kernel_dir).resolve(), (
            Path(ws.build_dir).resolve() if ws.build_dir is not None else None
        )
    if isinstance(ws, tuple) and len(ws) == 2:
        k, b = ws
        return Path(k).resolve(), (Path(b).resolve() if b is not None else None)
    raise TypeError(
        "Expected KernelWorkspace, IsolatedWorkspace, or (kernel_dir, build_dir) tuple."
    )


def verify_workspace_isolation(
    ws_a: Any,
    ws_b: Any,
    *,
    sample_relative_paths: Optional[Sequence[str]] = None,
    max_scanned_files: int = 500,
) -> IsolationAuditReport:
    """Verify two workspaces share zero directories, shared symlinks, or hardlinked files."""
    k_a, b_a = _extract_workspace_dirs(ws_a)
    k_b, b_b = _extract_workspace_dirs(ws_b)
    issues: List[str] = []

    dirs_a = [("kernel_a", k_a)] + ([("build_a", b_a)] if b_a is not None else [])
    dirs_b = [("kernel_b", k_b)] + ([("build_b", b_b)] if b_b is not None else [])

    for name_a, path_a in dirs_a:
        for name_b, path_b in dirs_b:
            if path_a == path_b:
                issues.append(f"Shared directory path between {name_a} and {name_b}: '{path_a}'.")
            elif _path_is_within(path_a, path_b) or _path_is_within(path_b, path_a):
                issues.append(
                    f"Overlapping nested directories between {name_a} ('{path_a}') "
                    f"and {name_b} ('{path_b}')."
                )

    def _audit_tree_pair(root_a: Path, root_b: Path, label: str) -> None:
        if not root_a.exists() or not root_b.exists():
            return
        rel_candidates: List[str] = []
        if sample_relative_paths is not None:
            rel_candidates.extend(sample_relative_paths)
        else:
            scanned = 0
            for dirpath, _dirnames, filenames in os.walk(root_a, followlinks=False):
                for fname in filenames:
                    if fname in WORKSPACE_CONTROL_FILES:
                        continue
                    rel = os.path.relpath(os.path.join(dirpath, fname), root_a)
                    if (root_b / rel).exists() or (root_b / rel).is_symlink():
                        rel_candidates.append(rel)
                        scanned += 1
                        if scanned >= max_scanned_files:
                            break
                if scanned >= max_scanned_files:
                    break

        for rel in dict.fromkeys(rel_candidates):
            fa = root_a / rel
            fb = root_b / rel
            if not (fa.exists() or fa.is_symlink()) or not (fb.exists() or fb.is_symlink()):
                continue
            if fa.is_symlink() or fb.is_symlink():
                ta = fa.resolve()
                tb = fb.resolve()
                if ta == tb:
                    issues.append(
                        f"Shared symlink target in {label} for '{rel}': both resolve to '{ta}'."
                    )
                elif _path_is_within(ta, root_b) or _path_is_within(tb, root_a):
                    issues.append(
                        f"Cross-workspace symlink in {label} for '{rel}': '{fa}' -> '{ta}', '{fb}' -> '{tb}'."
                    )
                continue
            try:
                st_a = os.lstat(fa)
                st_b = os.lstat(fb)
            except OSError:
                continue
            if stat.S_ISREG(st_a.st_mode) and stat.S_ISREG(st_b.st_mode):
                if st_a.st_dev == st_b.st_dev and st_a.st_ino == st_b.st_ino:
                    issues.append(
                        f"Hardlink aliasing detected in {label} for '{rel}' "
                        f"(shared dev={st_a.st_dev}, ino={st_a.st_ino}); independent copies required."
                    )

    _audit_tree_pair(k_a, k_b, "kernel_dir")
    if b_a is not None and b_b is not None:
        _audit_tree_pair(b_a, b_b, "build_dir")

    return IsolationAuditReport(isolated=(len(issues) == 0), issues=tuple(issues))


def plan_parallel_execution(
    requested_workers: int,
    *,
    kernel_dir: Path,
    build_dir: Optional[Path] = None,
    work_root: Path,
    min_free_bytes: Optional[int] = None,
    overhead_factor: float = 1.25,
    estimated_worker_bytes: Optional[int] = None,
) -> ParallelExecutionPlan:
    """Decide safe isolated parallel worker count, falling back to serial when resources are low."""
    req = max(1, int(requested_workers))
    cpus = os.cpu_count() or 1
    anchor = _nearest_existing_parent(work_root)
    avail = shutil.disk_usage(anchor).free

    if estimated_worker_bytes is not None:
        per_worker = max(1, int(estimated_worker_bytes))
    else:
        raw_bytes = _directory_size_bytes(kernel_dir) + _directory_size_bytes(build_dir)
        per_worker = max(1024 * 1024, int(raw_bytes * float(overhead_factor)))

    if req <= 1:
        return ParallelExecutionPlan(
            requested_workers=1,
            effective_workers=1,
            mode="serial",
            fallback_to_serial=False,
            fallback_reason=None,
            estimated_bytes_per_worker=per_worker,
            available_bytes=avail,
            cpu_count=cpus,
        )

    reserve = int(min_free_bytes) if min_free_bytes is not None else max(per_worker // 2, 64 * 1024 * 1024)
    usable = max(0, avail - reserve)
    max_by_disk = usable // per_worker if per_worker > 0 else req

    if max_by_disk < 2:
        return ParallelExecutionPlan(
            requested_workers=req,
            effective_workers=1,
            mode="serial",
            fallback_to_serial=True,
            fallback_reason=(
                f"insufficient_disk_space: need >= {2 * per_worker + reserve} bytes for 2 isolated "
                f"workers (per_worker={per_worker}, reserve={reserve}), available={avail} at '{anchor}'"
            ),
            estimated_bytes_per_worker=per_worker,
            available_bytes=avail,
            cpu_count=cpus,
        )

    effective = min(req, int(max_by_disk))
    reason = None
    if effective < req:
        reason = (
            f"clamped_workers_for_disk_space: requested={req}, effective={effective}, "
            f"available={avail}, per_worker={per_worker}"
        )
    return ParallelExecutionPlan(
        requested_workers=req,
        effective_workers=effective,
        mode="parallel",
        fallback_to_serial=False,
        fallback_reason=reason,
        estimated_bytes_per_worker=per_worker,
        available_bytes=avail,
        cpu_count=cpus,
    )


def prepare_worker_output_dir(
    output_root: Path,
    experiment_id: str,
    worker_id: str,
) -> WorkerOutputLayout:
    """Create isolated per-experiment and per-worker output directories separate from summary root."""
    exp_id = _validate_safe_identifier(experiment_id, "experiment_id")
    wrk_id = _validate_safe_identifier(worker_id, "worker_id")
    root = Path(output_root).resolve()
    exp_dir = root / exp_id
    worker_dir = exp_dir / "workers" / wrk_id
    worker_dir.mkdir(parents=True, exist_ok=True)
    return WorkerOutputLayout(
        experiment_id=exp_id,
        worker_id=wrk_id,
        experiment_dir=exp_dir,
        worker_dir=worker_dir,
        summary_dir=exp_dir,
    )


@contextlib.contextmanager
def SingleWriterReportLock(
    summary_dir: Path,
    *,
    operation: str = "write_summary_report",
    lock_mode: str = "wait",
    lock_timeout_sec: Optional[float] = None,
) -> Iterator[Path]:
    """Cross-process exclusive lock guaranteeing a single writer for experiment summary reports."""
    resolved = Path(summary_dir).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with acquire_workspace_locks(
        [resolved],
        operation=operation,
        lock_mode=lock_mode,
        lock_timeout_sec=lock_timeout_sec,
        create_missing_dirs=[resolved],
    ):
        yield resolved


@dataclasses.dataclass
class IsolatedWorkspace:
    """Dedicated per-worker kernel source, build directory, temp dir, and optional output layout."""

    experiment_id: str
    worker_id: str
    root_dir: Path
    kernel_dir: Path
    build_dir: Path
    tmp_dir: Path
    source_kernel_dir: Path
    source_build_dir: Optional[Path] = None
    output_layout: Optional[WorkerOutputLayout] = None
    quarantine_root: Optional[Path] = None
    quarantined_path: Optional[Path] = None

    def as_kernel_workspace(
        self,
        *,
        lock_mode: str = "wait",
        lock_timeout_sec: Optional[float] = None,
    ) -> KernelWorkspace:
        return KernelWorkspace(
            kernel_dir=self.kernel_dir,
            build_dir=self.build_dir,
            lock_mode=lock_mode,
            lock_timeout_sec=lock_timeout_sec,
        )

    def verify_clean(self) -> WorkspaceHealthReport:
        return inspect_workspace_health(self.kernel_dir, self.build_dir)

    def verify_independent_from(
        self,
        other: Any,
        *,
        sample_relative_paths: Optional[Sequence[str]] = None,
    ) -> IsolationAuditReport:
        return verify_workspace_isolation(
            self,
            other,
            sample_relative_paths=sample_relative_paths,
        )

    def quarantine(
        self,
        reason: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> Path:
        qpath = quarantine_workspace(
            self.root_dir,
            reason=reason,
            quarantine_root=self.quarantine_root,
            details=details,
        )
        self.quarantined_path = qpath
        return qpath

    def cleanup(self, *, force: bool = False) -> None:
        if not self.root_dir.exists():
            return
        if not force:
            health = self.verify_clean()
            if not health.clean:
                self.quarantine(
                    f"Workspace not clean on cleanup ({health.status}): {'; '.join(health.issues)}",
                    details={"health_status": health.status, "issues": list(health.issues)},
                )
                return
        shutil.rmtree(self.root_dir, ignore_errors=False)

    def __enter__(self) -> "IsolatedWorkspace":
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> bool:
        del exc_type, exc_val, exc_tb
        if self.root_dir.exists():
            health = self.verify_clean()
            if not health.clean:
                self.quarantine(
                    f"Workspace dirty/contaminated on context exit ({health.status}): "
                    f"{'; '.join(health.issues)}",
                    details={"health_status": health.status, "issues": list(health.issues)},
                )
        return False


def provision_isolated_workspace(
    *,
    source_kernel_dir: Path,
    work_root: Path,
    experiment_id: str,
    worker_id: str,
    source_build_dir: Optional[Path] = None,
    output_root: Optional[Path] = None,
    copy_build_dir: bool = True,
    min_free_bytes: Optional[int] = None,
    reject_drive_mount: bool = True,
    check_stale_build_paths: bool = True,
    quarantine_root: Optional[Path] = None,
) -> IsolatedWorkspace:
    """Create a dedicated, non-aliased per-worker workspace copy under `work_root`.

    Enforces:
    - Colab `/content/work/` guardrail (rejects `/content/drive/` when `reject_drive_mount=True`).
    - Source template health check (refuses to clone dirty/contaminated templates).
    - Disk space verification (`WorkspaceInsufficientResourcesError` so callers can fall back to serial).
    - True independent file copies (`shutil.copy2`, never hardlinks or shared writable symlinks).
    - Stale Kbuild absolute-path audit when copying a cached build directory.
    - Isolated per-worker temp directory and optional per-experiment/per-worker output directory.
    """
    exp_id = _validate_safe_identifier(experiment_id, "experiment_id")
    wrk_id = _validate_safe_identifier(worker_id, "worker_id")
    if reject_drive_mount:
        assert_not_on_google_drive_mount(work_root)

    src_k = Path(source_kernel_dir).resolve()
    src_b = Path(source_build_dir).resolve() if source_build_dir is not None else None
    if not src_k.exists():
        raise FileNotFoundError(f"Source kernel directory not found: {src_k}")
    if src_b is not None and copy_build_dir and not src_b.exists():
        raise FileNotFoundError(f"Source build directory not found: {src_b}")

    # Refuse to clone a dirty or contaminated source template
    src_health = inspect_workspace_health(src_k, src_b)
    if not src_health.clean:
        if src_health.status == "contaminated":
            raise WorkspaceContaminatedError(
                "; ".join(src_health.issues) or f"Source template '{src_k}' is contaminated.",
                journal_path=src_health.journal_path,
                journal_data=src_health.journal_data,
                contaminated_paths=src_health.contaminated_paths,
            )
        raise WorkspaceDirtyError(
            "; ".join(src_health.issues) or f"Source template '{src_k}' is dirty.",
            journal_path=src_health.journal_path,
            journal_data=src_health.journal_data,
            holder_pid=src_health.holder_pid,
            holder_alive=src_health.holder_alive,
        )

    # Verify disk capacity before copying
    wroot = Path(work_root).resolve()
    anchor = _nearest_existing_parent(wroot)
    avail_bytes = shutil.disk_usage(anchor).free
    needed_bytes = _directory_size_bytes(src_k) + (
        _directory_size_bytes(src_b) if (src_b is not None and copy_build_dir) else 0
    )
    required_total = needed_bytes + (int(min_free_bytes) if min_free_bytes is not None else 0)
    if avail_bytes < required_total:
        raise WorkspaceInsufficientResourcesError(
            f"Insufficient free disk space at '{anchor}' to provision isolated worker "
            f"'{wrk_id}': required={required_total} bytes, available={avail_bytes} bytes.",
            required_bytes=required_total,
            available_bytes=avail_bytes,
            work_root=wroot,
        )

    worker_root = wroot / exp_id / f"worker_{wrk_id}"
    if worker_root.exists():
        raise WorkspaceConflictError(
            worker_root,
            "Isolated worker workspace directory already exists; refusing to overwrite.",
            ownership="existing_worker_dir",
        )

    worker_kernel = worker_root / "kernel"
    worker_build = worker_root / "build"
    worker_tmp = worker_root / "tmp"
    worker_root.mkdir(parents=True, exist_ok=False)
    try:
        worker_tmp.mkdir(parents=True, exist_ok=True)
        # Copy kernel source tree with symlinks=False so no writable source file aliases the template
        _copy_directory_independent(src_k, worker_kernel, preserve_symlinks=False)

        if src_b is not None and copy_build_dir:
            # Preserve symlinks during build copy so stale `build/source -> old_kernel` is caught
            # rather than recursively duplicating the entire kernel tree inside build/source!
            _copy_directory_independent(src_b, worker_build, preserve_symlinks=True)
            if check_stale_build_paths:
                findings = detect_stale_build_paths(
                    worker_build,
                    expected_kernel_dir=worker_kernel,
                    expected_build_dir=worker_build,
                    forbidden_roots=[src_k, src_b],
                )
                if findings:
                    preview = "; ".join(
                        f"{f.file_path.name} ({f.kind}): {f.found_path}" for f in findings[:5]
                    )
                    raise WorkspaceStaleBuildPathError(
                        f"Copied build directory '{worker_build}' contains {len(findings)} stale "
                        f"absolute path reference(s) to source workspace: {preview}. "
                        "Use copy_build_dir=False and prepare cleanly in the isolated directory.",
                        findings=findings,
                    )
        else:
            worker_build.mkdir(parents=True, exist_ok=True)

        # Verify zero hardlink/symlink aliasing against the source template
        audit = verify_workspace_isolation(
            (src_k, src_b if (src_b is not None and copy_build_dir) else None),
            (worker_kernel, worker_build if (src_b is not None and copy_build_dir) else None),
        )
        if not audit.isolated:
            raise WorkspaceIsolationError(
                "Provisioned worker workspace failed isolation audit: " + "; ".join(audit.issues)
            )
    except BaseException:
        shutil.rmtree(worker_root, ignore_errors=True)
        raise

    out_layout = (
        prepare_worker_output_dir(output_root, exp_id, wrk_id)
        if output_root is not None
        else None
    )
    qroot = Path(quarantine_root).resolve() if quarantine_root is not None else (wroot / exp_id / "quarantine")
    return IsolatedWorkspace(
        experiment_id=exp_id,
        worker_id=wrk_id,
        root_dir=worker_root.resolve(),
        kernel_dir=worker_kernel.resolve(),
        build_dir=worker_build.resolve(),
        tmp_dir=worker_tmp.resolve(),
        source_kernel_dir=src_k,
        source_build_dir=src_b,
        output_layout=out_layout,
        quarantine_root=qroot,
    )
