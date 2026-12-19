"""QEMU x86_64 KUnit execution with virtio-9p gcov export and structured telemetry."""

from __future__ import annotations

import dataclasses
import re
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple

from src.kernel.builder import CommandRunner, run_cmd_subprocess


GCOV_EXPORT_DONE_RE = re.compile(
    r"===\s*GCOV_EXPORT_DONE(?:\s+count=(?P<count>\d+))?\s*==="
)


def parse_gcov_export_marker(output: str) -> Tuple[bool, Optional[int]]:
    """Return `(marker_seen, reported_count)` parsed from QEMU serial output.

    The reported count is strictly diagnostic telemetry; callers must always verify
    actual exported `.gcda` files and parsed coverage lines rather than trusting it.
    """
    if "=== GCOV_EXPORT_DONE" not in output:
        return False, None
    match = GCOV_EXPORT_DONE_RE.search(output)
    if match and match.group("count") is not None:
        return True, int(match.group("count"))
    return True, None


@dataclasses.dataclass
class QemuExecutionResult:
    """Structured result from booting a compiled KUnit kernel in QEMU."""

    output: str
    returncode: Optional[int]
    timed_out: bool
    elapsed_seconds: float
    gcov_export_marker_seen: bool
    exit_status: str = "completed"  # "completed" | "timed_out" | "nonzero_exit"
    error_detail: str = ""
    gcov_export_reported_count: Optional[int] = None


def run_qemu_execution(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> QemuExecutionResult:
    """Boot compiled x86_64 KUnit bzImage in QEMU and return structured execution telemetry."""
    cmd_runner = run_cmd or run_cmd_subprocess
    append_parts = ["console=ttyS0", "kunit.enable=1", "rdinit=/init"]
    if filter_glob:
        append_parts.append(f"kunit.filter_glob={filter_glob}")

    cmd = [
        "qemu-system-x86_64",
        "-nodefaults",
        "-m",
        str(mem_mb),
        "-kernel",
        str(bzimage),
        "-initrd",
        str(initramfs),
        "-fsdev",
        f"local,id=gcovfs,path={gcov_export_dir},security_model=none",
        "-device",
        "virtio-9p-pci,fsdev=gcovfs,mount_tag=hostgcov",
        "-append",
        " ".join(append_parts),
        "-no-reboot",
        "-nographic",
        "-serial",
        "stdio",
    ]
    t0 = time.monotonic()
    try:
        proc = cmd_runner(cmd, timeout=timeout_sec)
        elapsed = round(time.monotonic() - t0, 2)
        output = proc.stdout or ""
        gcov_seen, gcov_reported_count = parse_gcov_export_marker(output)
        if proc.returncode != 0:
            return QemuExecutionResult(
                output=output,
                returncode=proc.returncode,
                timed_out=False,
                elapsed_seconds=elapsed,
                gcov_export_marker_seen=gcov_seen,
                exit_status="nonzero_exit",
                error_detail=f"QEMU exited with non-zero code {proc.returncode}.",
                gcov_export_reported_count=gcov_reported_count,
            )
        return QemuExecutionResult(
            output=output,
            returncode=0,
            timed_out=False,
            elapsed_seconds=elapsed,
            gcov_export_marker_seen=gcov_seen,
            exit_status="completed",
            gcov_export_reported_count=gcov_reported_count,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.monotonic() - t0, 2)
        raw_out = exc.output if exc.output is not None else exc.stdout
        if raw_out is None:
            output = ""
        elif isinstance(raw_out, bytes):
            output = raw_out.decode("utf-8", errors="replace")
        else:
            output = str(raw_out)
        detail = f"QEMU timed out after {timeout_sec}s"
        output += f"\n[EVALUATOR ERROR] {detail}\n"
        return QemuExecutionResult(
            output=output,
            returncode=None,
            timed_out=True,
            elapsed_seconds=elapsed,
            gcov_export_marker_seen=False,
            exit_status="timed_out",
            error_detail=detail,
        )


def run_qemu_with_gcov(
    bzimage: Path,
    initramfs: Path,
    gcov_export_dir: Path,
    filter_glob: Optional[str] = None,
    timeout_sec: int = 90,
    mem_mb: int = 1024,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> Tuple[str, float, bool]:
    """Legacy 3-tuple wrapper around run_qemu_execution for backwards compatibility."""
    res = run_qemu_execution(
        bzimage=bzimage,
        initramfs=initramfs,
        gcov_export_dir=gcov_export_dir,
        filter_glob=filter_glob,
        timeout_sec=timeout_sec,
        mem_mb=mem_mb,
        run_cmd=run_cmd,
    )
    return res.output, res.elapsed_seconds, res.gcov_export_marker_seen
