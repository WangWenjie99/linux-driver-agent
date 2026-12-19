"""Versioned generation checkpoints, config fingerprinting, and atomic persistence.

This module enforces strict experiment identity for checkpoint resume:
- Each (task, mode) checkpoint embeds a canonical SHA-256 config digest and full
  structured identity (excluding timestamps, verbosity, absolute paths, batch
  order, display labels, and all credentials/secrets).
- Requested model identity is tracked separately from server-returned model names;
  unspecified/auto models and incomplete production environments are explicitly
  marked non-reusable rather than conflating two unknown configurations.
- Candidate C test files are bound to checkpoints via SHA-256 and published
  atomically (temp file in same directory + os.replace) before writing the
  checkpoint JSON last.
- Legacy unversioned checkpoints remain readable via a read-only loader but are
  never silently reused or overwritten.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import tempfile
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.agent.trajectory import TaskRunResult
from src.core import KUnitTask
from src.evaluation.scoring import SCORING_RULES_VERSION
from src.llm import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    BaseLLMClient,
    ColabAIClient,
    GenerationConfig,
    MockLLMClient,
    OpenAICompatClient,
    get_requested_model,
)
from src.prompts.kunit_prompts import (
    BASELINE_SYSTEM_PROMPT,
    build_agent_initial_prompt,
    build_baseline_prompt,
    get_agent_system_prompt,
    load_driver_guide,
)


CHECKPOINT_SCHEMA_VERSION = 1
GENERATION_PROTOCOL_VERSION = "1"
SCORING_PROTOCOL_VERSION = SCORING_RULES_VERSION
MUTATION_GENERATOR_VERSION = "v1.2-13ops"
PREPARE_MANIFEST_FILENAME = "prepare_manifest.json"
VALID_MUTATION_PARTITIONS = ("all", "dev", "heldout")

_MAKEFILE_KV_RE = re.compile(r"^(VERSION|PATCHLEVEL|SUBLEVEL|EXTRAVERSION)\s*=\s*(.*)$")


class CheckpointConflictError(RuntimeError):
    """Raised when an existing checkpoint or artifact conflicts with the current run."""

    def __init__(
        self,
        *,
        task_id: str,
        mode: str,
        reason: str,
        message: str,
        checkpoint_path: Optional[Path] = None,
        conflicting_fields: Optional[Dict[str, Tuple[Any, Any]]] = None,
        remediation: str = (
            "Use a new --output-dir to preserve existing results, "
            "or pass --no-resume to overwrite."
        ),
    ) -> None:
        self.task_id = task_id
        self.mode = mode
        self.reason = reason
        self.checkpoint_path = checkpoint_path
        self.conflicting_fields: Dict[str, Tuple[Any, Any]] = dict(conflicting_fields or {})
        self.remediation = remediation

        parts = [f"Checkpoint conflict for task='{task_id}' mode='{mode}' ({reason}): {message}"]
        if self.conflicting_fields:
            diff_preview = ", ".join(
                f"{k}: cached={v[0]!r} vs current={v[1]!r}"
                for k, v in sorted(self.conflicting_fields.items())[:8]
            )
            parts.append(f"Conflicting fields: {diff_preview}")
        if checkpoint_path is not None:
            parts.append(f"Path: {checkpoint_path}")
        if remediation:
            parts.append(f"Remediation: {remediation}")
        super().__init__(" | ".join(parts))


class MixedExperimentError(ValueError):
    """Raised when attempting to merge incompatible backends or requested models into one report."""

    def __init__(
        self,
        message: str,
        *,
        observed_backends: List[str],
        observed_requested_models: List[str],
        observed_models: List[str],
    ) -> None:
        self.observed_backends = list(observed_backends)
        self.observed_requested_models = list(observed_requested_models)
        self.observed_models = list(observed_models)
        super().__init__(message)


# ---------------------------------------------------------------------------
# Generic hashing, canonical JSON, URL sanitization, and atomic file I/O
# ---------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def canonical_json(payload: Any) -> str:
    """Serialize payload to deterministic JSON (sorted object keys, preserved list order)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(payload: Any) -> str:
    return sha256_text(canonical_json(payload))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via a same-directory temp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: Path, payload: Any, indent: int = 2) -> None:
    rendered = json.dumps(payload, indent=indent, ensure_ascii=False)
    atomic_write_text(path, rendered, encoding="utf-8")


def sanitize_endpoint_url(url: Optional[str]) -> Optional[str]:
    """Normalize an endpoint URL while stripping credentials, query strings, and fragments."""
    if not url:
        return None
    raw = str(url).strip()
    if not raw:
        return None
    parsed = urllib.parse.urlsplit(raw)
    if not parsed.scheme or not parsed.hostname:
        # Fallback: strip any query/fragment and userinfo-like prefixes defensively
        no_q = raw.split("?", 1)[0].split("#", 1)[0]
        if "@" in no_q:
            no_q = no_q.rsplit("@", 1)[-1]
        return no_q.rstrip("/") or None

    scheme = parsed.scheme.lower()
    host = parsed.hostname.lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is not None:
        is_default = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        if not is_default:
            netloc = f"{host}:{port}"
    norm_path = parsed.path.rstrip("/")
    return f"{scheme}://{netloc}{norm_path}"


def diff_identity_dicts(
    cached: Dict[str, Any],
    current: Dict[str, Any],
    prefix: str = "",
) -> Dict[str, Tuple[Any, Any]]:
    """Compute flat dotted-key differences between two nested identity dicts."""
    diffs: Dict[str, Tuple[Any, Any]] = {}
    all_keys = sorted(set(cached.keys()) | set(current.keys()))
    for key in all_keys:
        full_key = f"{prefix}.{key}" if prefix else key
        in_cached = key in cached
        in_current = key in current
        if not in_cached:
            diffs[full_key] = (None, current[key])
            continue
        if not in_current:
            diffs[full_key] = (cached[key], None)
            continue
        v_old = cached[key]
        v_new = current[key]
        if isinstance(v_old, dict) and isinstance(v_new, dict):
            diffs.update(diff_identity_dicts(v_old, v_new, prefix=full_key))
        elif v_old != v_new:
            diffs[full_key] = (v_old, v_new)
    return diffs


# ---------------------------------------------------------------------------
# Workspace / kernel & LLM config extraction
# ---------------------------------------------------------------------------


def read_kernel_version_header(kernel_dir: Path) -> Optional[str]:
    """Read Linux VERSION/PATCHLEVEL/SUBLEVEL/EXTRAVERSION from top of Makefile without scanning tree."""
    makefile = Path(kernel_dir) / "Makefile"
    if not makefile.exists() or not makefile.is_file():
        return None
    fields: Dict[str, str] = {}
    try:
        with makefile.open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, line in enumerate(fh):
                if idx >= 30:
                    break
                m = _MAKEFILE_KV_RE.match(line.strip())
                if m:
                    fields[m.group(1)] = m.group(2).strip()
    except OSError:
        return None
    if "VERSION" not in fields or "PATCHLEVEL" not in fields:
        return None
    sub = fields.get("SUBLEVEL", "0")
    extra = fields.get("EXTRAVERSION", "")
    return f"{fields['VERSION']}.{fields['PATCHLEVEL']}.{sub}{extra}"


def _describe_callable(fn: Any) -> str:
    mod = getattr(fn, "__module__", "")
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", type(fn).__name__)
    return f"{mod}.{qual}" if mod else str(qual)


def _normalize_task_identity(task: KUnitTask) -> Dict[str, Any]:
    """Build deterministic task identity preserving meaningful list ordering."""
    return {
        "task_id": task.task_id,
        "tier": task.tier,
        "subsystem": task.subsystem,
        "target_file": task.target_file,
        "target_obj": task.target_obj,
        "source_lines": int(task.source_lines),
        "headers": list(task.headers),
        "target_functions": list(task.target_functions),
        "integration_mode": task.integration_mode,
        "kconfig_deps": list(task.kconfig_deps),
        "module_import_ns": list(task.module_import_ns),
        "has_upstream_kunit": bool(task.has_upstream_kunit),
        "upstream_test_file": task.upstream_test_file,
        "description": task.description,
        "mock_hint": task.mock_hint,
        "split": task.split,
        "regression_fix_commit": task.regression_fix_commit,
        "requires_static_access": bool(task.requires_static_access),
    }


def extract_llm_identity(
    llm: BaseLLMClient,
    *,
    requested_temperature: float = DEFAULT_TEMPERATURE,
    requested_max_tokens: int = DEFAULT_MAX_TOKENS,
    generation_config: Optional[GenerationConfig] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Extract effective, secret-free LLM configuration for checkpoint comparison."""
    cfg = (
        generation_config
        if generation_config is not None
        else GenerationConfig(
            temperature=float(requested_temperature),
            max_tokens=int(requested_max_tokens),
        )
    )
    backend = str(getattr(llm, "backend_name", type(llm).__name__)).strip()
    requested_model = get_requested_model(llm)
    non_reusable: List[str] = []

    if requested_model is None:
        non_reusable.append(
            f"requested_model is unspecified/auto for backend '{backend}'; "
            "cannot stably verify deployed model across runs"
        )

    raw_base_url = getattr(llm, "base_url", None)
    if raw_base_url:
        deployment_id = sanitize_endpoint_url(str(raw_base_url))
    elif backend == "gemini_api":
        deployment_id = "google-genai"
    elif backend == "colab_ai":
        deployment_id = "google.colab.ai"
    elif backend == "mock":
        deployment_id = "mock"
    else:
        deployment_id = None

    # Reflect BOTH requested values and effective parameters actually forwarded to the backend
    resolver = getattr(llm, "resolve_generation_params", None)
    if callable(resolver):
        gen_params = resolver(cfg)
        effective_temperature: Optional[float] = gen_params.forwarded_temperature
        effective_max_tokens: Optional[int] = gen_params.forwarded_max_tokens
    elif isinstance(llm, (ColabAIClient, MockLLMClient)):
        effective_temperature = None
        effective_max_tokens = None
    elif isinstance(llm, OpenAICompatClient):
        is_reasoner = bool(requested_model and "reasoner" in requested_model.lower())
        effective_temperature = None if is_reasoner else float(cfg.temperature)
        effective_max_tokens = int(cfg.max_tokens)
    else:
        effective_temperature = float(cfg.temperature)
        effective_max_tokens = int(cfg.max_tokens)

    raw_timeout = getattr(llm, "timeout_sec", None)
    llm_timeout_sec = int(raw_timeout) if raw_timeout is not None else None

    identity: Dict[str, Any] = {
        "backend": backend,
        "requested_model": requested_model,
        "deployment_id": deployment_id,
        "requested_temperature": float(cfg.temperature),
        "requested_max_tokens": int(cfg.max_tokens),
        "effective_temperature": effective_temperature,
        "effective_max_tokens": effective_max_tokens,
        "timeout_sec": llm_timeout_sec,
    }
    return identity, non_reusable


def extract_workspace_identity(
    task: KUnitTask,
    kernel_dir: Path,
    build_dir: Path,
    *,
    evaluator_fn: Optional[Any],
    timeout_sec: int,
    include_boot_baseline: bool = True,
) -> Tuple[Dict[str, Any], List[str]]:
    """Extract lightweight per-task source, kernel config, and boot-baseline identity."""
    kdir = Path(kernel_dir)
    bdir = Path(build_dir)
    is_injected_sim = evaluator_fn is not None and not getattr(
        evaluator_fn, "is_real_kunit_executor", False
    )
    env_mode = "simulated" if is_injected_sim else "production"
    non_reusable: List[str] = []

    target_source_sha = sha256_file(kdir / task.target_file)
    headers_identity = [
        {"header": h, "sha256": sha256_file(kdir / "include" / h)}
        for h in task.headers
    ]

    manifest_path = bdir / PREPARE_MANIFEST_FILENAME
    manifest_data: Optional[Dict[str, Any]] = None
    manifest_sha = sha256_file(manifest_path)
    if manifest_path.exists() and manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                manifest_data = loaded
        except (OSError, json.JSONDecodeError):
            manifest_data = None

    kernel_release: Optional[str] = None
    release_file = bdir / "include" / "config" / "kernel.release"
    if release_file.exists() and release_file.is_file():
        try:
            rel_txt = release_file.read_text(encoding="utf-8", errors="ignore").strip()
            if rel_txt:
                kernel_release = rel_txt
        except OSError:
            pass
    if kernel_release is None and manifest_data is not None:
        m_rel = manifest_data.get("kernel_release")
        if isinstance(m_rel, str) and m_rel.strip():
            kernel_release = m_rel.strip()
    if kernel_release is None:
        kernel_release = read_kernel_version_header(kdir)

    dot_config_sha = sha256_file(bdir / ".config")
    effective_cfg_sha = sha256_file(bdir / "effective.kunitconfig")
    initramfs_sha = sha256_file(bdir / "gcov_initramfs.cpio.gz")

    baseline_path = bdir / "boot_baseline_coverage.json"
    boot_baseline_corrupted = False
    boot_baseline_invalid_reason: Optional[str] = None
    if not include_boot_baseline:
        boot_baseline: Dict[str, Any] = {"included": False}
    else:
        manifest_baseline_status = (
            manifest_data.get("boot_baseline_status") if manifest_data is not None else None
        )
        manifest_baseline_valid = (
            manifest_data.get("boot_baseline_valid") if manifest_data is not None else None
        )
        manifest_baseline_sha = (
            manifest_data.get("boot_baseline_sha256") if manifest_data is not None else None
        )
        manifest_baseline_missing = (
            manifest_data.get("boot_baseline_missing_targets")
            if manifest_data is not None
            else None
        )
        actual_baseline_sha = sha256_file(baseline_path)

        if manifest_data is not None and (
            manifest_baseline_status == "capture_failed"
            or (manifest_baseline_valid is False and manifest_baseline_status != "not_requested")
        ):
            boot_baseline_invalid_reason = (
                "boot baseline capture failed in prepare_manifest.json"
            )
            boot_baseline = {
                "present": baseline_path.exists(),
                "valid": False,
                "status": "capture_failed",
                "lines": None,
            }
        elif manifest_data is not None and manifest_baseline_status == "not_requested":
            boot_baseline = {
                "present": False,
                "status": "not_requested",
                "lines": None,
            }
        elif (
            manifest_data is not None
            and isinstance(manifest_baseline_sha, str)
            and actual_baseline_sha != manifest_baseline_sha
        ):
            boot_baseline_invalid_reason = (
                "boot baseline SHA-256 does not match prepare_manifest.json"
            )
            boot_baseline = {
                "present": baseline_path.exists(),
                "valid": False,
                "status": "mismatched",
                "lines": None,
            }
        elif (
            manifest_data is not None
            and "boot_baseline_sha256" in manifest_data
            and manifest_baseline_sha is None
            and baseline_path.exists()
        ):
            boot_baseline_invalid_reason = (
                "boot baseline file exists on disk without a matching prepare_manifest.json record"
            )
            boot_baseline = {
                "present": True,
                "valid": False,
                "status": "mismatched",
                "lines": None,
            }
        elif (
            manifest_data is not None
            and isinstance(manifest_baseline_missing, list)
            and task.task_id in manifest_baseline_missing
        ):
            boot_baseline_invalid_reason = (
                f"boot baseline coverage was unavailable for {task.task_id} in prepare_manifest.json"
            )
            boot_baseline = {
                "present": False,
                "valid": False,
                "status": "target_missing",
                "lines": None,
            }
        elif baseline_path.exists() and baseline_path.is_file():
            try:
                raw_base = json.loads(baseline_path.read_text(encoding="utf-8"))
                if isinstance(raw_base, dict):
                    task_lines = raw_base.get(task.task_id, [])
                    if isinstance(task_lines, list):
                        boot_baseline = {
                            "present": True,
                            "lines": sorted(int(x) for x in task_lines),
                        }
                    else:
                        boot_baseline_corrupted = True
                        boot_baseline = {"present": True, "lines": None, "corrupted": True}
                else:
                    boot_baseline_corrupted = True
                    boot_baseline = {"present": True, "lines": None, "corrupted": True}
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                boot_baseline_corrupted = True
                boot_baseline = {"present": True, "lines": None, "corrupted": True}
        else:
            boot_baseline = {"present": False, "lines": None}

    if env_mode == "production":
        if target_source_sha is None:
            non_reusable.append(f"target driver source not found: {task.target_file}")
        if dot_config_sha is None and effective_cfg_sha is None:
            non_reusable.append(
                "kernel build configuration (.config / effective.kunitconfig) not found in build_dir"
            )
        if kernel_release is None:
            non_reusable.append("kernel version could not be determined from kernel_dir/build_dir")
        if initramfs_sha is None:
            non_reusable.append("gcov_initramfs.cpio.gz not found in build_dir")
        if boot_baseline_corrupted:
            non_reusable.append("boot_baseline_coverage.json is corrupted or unreadable")
        if boot_baseline_invalid_reason is not None:
            non_reusable.append(boot_baseline_invalid_reason)

    evaluator_identity: Dict[str, Any] = {
        "kind": "injected" if is_injected_sim else "real_kunit",
        "timeout_sec": int(timeout_sec),
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
    }
    if is_injected_sim:
        evaluator_identity["callable"] = _describe_callable(evaluator_fn)

    identity: Dict[str, Any] = {
        "environment_mode": env_mode,
        "kernel_release": kernel_release,
        "target_source_sha256": target_source_sha,
        "headers_sha256": headers_identity,
        "dot_config_sha256": dot_config_sha,
        "effective_kunitconfig_sha256": effective_cfg_sha,
        "prepare_manifest_sha256": manifest_sha,
        "initramfs_sha256": initramfs_sha,
        "boot_baseline": boot_baseline,
        "evaluator": evaluator_identity,
    }
    return identity, non_reusable


@dataclass(frozen=True)
class GenerationCheckpointConfig:
    """Canonical configuration fingerprint for a single (task, mode) generation run."""

    schema_version: int
    task_id: str
    mode: str
    config_digest: str
    identity: Dict[str, Any]
    reusable: bool
    non_reusable_reasons: Tuple[str, ...] = ()


def build_generation_checkpoint_config(
    *,
    mode: str,
    task: KUnitTask,
    llm: BaseLLMClient,
    kernel_dir: Path,
    build_dir: Path,
    timeout_sec: int = 90,
    evaluator_fn: Optional[Any] = None,
    max_turns: int = 12,
    include_driver_guide: bool = True,
    coverage_target_pct: float = 75.0,
    compact_context: bool = True,
    mutation_guided: bool = False,
    max_mutation_probes: int = 2,
    mutation_probe_mutants: int = 3,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    generation_config: Optional[GenerationConfig] = None,
) -> GenerationCheckpointConfig:
    """Construct the canonical per-(task, mode) checkpoint configuration and SHA-256 digest."""
    if mode not in ("baseline", "agent"):
        raise ValueError(f"Unsupported generation mode: {mode!r}")

    llm_id, llm_non_reusable = extract_llm_identity(
        llm,
        requested_temperature=temperature,
        requested_max_tokens=max_tokens,
        generation_config=generation_config,
    )
    ws_id, ws_non_reusable = extract_workspace_identity(
        task=task,
        kernel_dir=Path(kernel_dir),
        build_dir=Path(build_dir),
        evaluator_fn=evaluator_fn,
        timeout_sec=timeout_sec,
    )

    if mode == "baseline":
        prompt_id: Dict[str, Any] = {
            "system_prompt_sha256": sha256_text(BASELINE_SYSTEM_PROMPT),
            "initial_prompt_sha256": sha256_text(build_baseline_prompt(task, Path(kernel_dir))),
        }
        identity: Dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "scoring_rules_version": SCORING_RULES_VERSION,
            "mode": mode,
            "task": _normalize_task_identity(task),
            "llm": llm_id,
            "workspace": ws_id,
            "prompt": prompt_id,
        }
    else:
        guide_text = load_driver_guide() if include_driver_guide else ""
        sys_prompt = get_agent_system_prompt(
            include_driver_guide=include_driver_guide,
            mutation_guided=mutation_guided,
        )
        init_prompt = build_agent_initial_prompt(task, Path(kernel_dir), max_turns=max_turns)
        prompt_id = {
            "system_prompt_sha256": sha256_text(sys_prompt),
            "driver_guide_sha256": sha256_text(guide_text) if include_driver_guide else None,
            "initial_prompt_sha256": sha256_text(init_prompt),
        }
        identity = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "generation_protocol_version": GENERATION_PROTOCOL_VERSION,
            "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
            "scoring_rules_version": SCORING_RULES_VERSION,
            "mode": mode,
            "task": _normalize_task_identity(task),
            "llm": llm_id,
            "workspace": ws_id,
            "prompt": prompt_id,
            "agent": {
                "max_turns": int(max_turns),
                "include_driver_guide": bool(include_driver_guide),
                "coverage_target_pct": float(coverage_target_pct),
                "compact_context": bool(compact_context),
                "mutation_guided": bool(mutation_guided),
                "max_mutation_probes": int(max_mutation_probes) if mutation_guided else 0,
                "mutation_probe_mutants": int(mutation_probe_mutants) if mutation_guided else 0,
            },
        }

    reasons = tuple(llm_non_reusable + ws_non_reusable)
    digest = canonical_sha256(identity)
    return GenerationCheckpointConfig(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        task_id=task.task_id,
        mode=mode,
        config_digest=digest,
        identity=identity,
        reusable=len(reasons) == 0,
        non_reusable_reasons=reasons,
    )


# ---------------------------------------------------------------------------
# Structure validation, atomic publish, resume load, and read-only loader
# ---------------------------------------------------------------------------


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_result_structure(data: Dict[str, Any]) -> Optional[str]:
    """Validate required fields and types of a serialized TaskRunResult; return error or None."""
    required_strs = ("mode", "task_id", "tier", "target_file", "backend", "model", "finish_reason")
    for k in required_strs:
        if not isinstance(data.get(k), str):
            return f"missing or non-string field '{k}'"
    if data["mode"] not in ("baseline", "agent"):
        return f"invalid mode {data['mode']!r}"
    for k in ("turns_used", "eval_calls", "total_tokens"):
        if not _is_strict_int(data.get(k)) or data[k] < 0:
            return f"missing or invalid non-negative int field '{k}'"
    wall = data.get("wall_seconds")
    if not isinstance(wall, (int, float)) or isinstance(wall, bool):
        return "missing or non-numeric field 'wall_seconds'"
    if not isinstance(data.get("final_code"), str):
        return "missing or non-string field 'final_code'"
    ev = data.get("eval_result")
    if not isinstance(ev, dict):
        return "missing or non-dict field 'eval_result'"
    if not isinstance(ev.get("task_id"), str) or not isinstance(ev.get("target_file"), str):
        return "eval_result missing string 'task_id' or 'target_file'"
    if not isinstance(ev.get("compiled"), bool) or not isinstance(ev.get("kunit_passed"), bool):
        return "eval_result missing boolean 'compiled' or 'kunit_passed'"
    traj = data.get("trajectory")
    if not isinstance(traj, list) or not all(isinstance(item, dict) for item in traj):
        return "missing or invalid 'trajectory' list"
    return None


@dataclass
class CheckpointLoadOutcome:
    """Structured result from attempting to load and validate a checkpoint."""

    status: str
    result: Optional[TaskRunResult] = None
    payload: Optional[Dict[str, Any]] = None
    reason: str = ""
    conflicting_fields: Dict[str, Tuple[Any, Any]] = field(default_factory=dict)
    restored_test_file: bool = False
    checkpoint_path: Optional[Path] = None

    def to_conflict_error(self, task_id: str, mode: str) -> CheckpointConflictError:
        if self.status == "legacy_unversioned":
            remediation = (
                "Existing directory contains a legacy unversioned checkpoint. "
                "Inspect it read-only, use a new --output-dir "
                "to preserve historical results, or pass --no-resume to overwrite."
            )
        elif self.status in ("code_mismatch", "stale_exported_test"):
            remediation = (
                "Disk C test file is inconsistent with the checkpoint record. "
                "Do not pass inconsistent artifacts downstream; inspect the C file, use a new "
                "--output-dir, or pass --no-resume to regenerate."
            )
        elif self.status == "partition_violation":
            remediation = (
                "Cached mutants violate the requested line partition (anti-leakage guard). "
                "Use a fresh --output-dir for this partition or pass --no-resume."
            )
        elif self.status == "non_reusable_config":
            remediation = (
                "Specify an explicit --model and verified build environment for resumable caching, "
                "use a new --output-dir, or pass --no-resume to re-run."
            )
        else:
            remediation = (
                "Use a new --output-dir to preserve existing results, "
                "or pass --no-resume to overwrite."
            )
        return CheckpointConflictError(
            task_id=task_id,
            mode=mode,
            reason=self.status,
            message=self.reason or self.status,
            checkpoint_path=self.checkpoint_path,
            conflicting_fields=self.conflicting_fields,
            remediation=remediation,
        )


def publish_generation_artifacts(
    *,
    result: TaskRunResult,
    config: GenerationCheckpointConfig,
    traj_path: Path,
    test_path: Path,
) -> Dict[str, Any]:
    """Atomically publish the final C test (when not runtime_error) and versioned checkpoint JSON."""
    final_code_sha = sha256_text(result.final_code)

    # Publish final C file BEFORE checkpoint JSON so an interruption never leaves a checkpoint
    # pointing to missing/unwritten code (and an orphan C file without checkpoint is detected).
    if result.finish_reason != "runtime_error":
        atomic_write_text(test_path, result.final_code, encoding="utf-8")

    payload = result.to_dict()
    payload["checkpoint"] = {
        "schema_version": config.schema_version,
        "config_digest": config.config_digest,
        "identity": config.identity,
        "reusable": config.reusable,
        "non_reusable_reasons": list(config.non_reusable_reasons),
        "final_code_sha256": final_code_sha,
        "test_file_name": test_path.name,
        "observed_backend": result.backend,
        "observed_model": result.model,
        "requested_model": config.identity["llm"]["requested_model"],
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    atomic_write_json(traj_path, payload, indent=2)
    return payload


def load_generation_checkpoint(
    *,
    traj_path: Path,
    test_path: Path,
    expected_config: GenerationCheckpointConfig,
    restore_missing_test: bool = True,
) -> CheckpointLoadOutcome:
    """Validate and load a per-(task, mode) generation checkpoint against expected_config."""
    if not traj_path.exists():
        if test_path.exists():
            return CheckpointLoadOutcome(
                status="incomplete_artifact",
                reason=(
                    f"Orphan test file '{test_path.name}' exists without a matching "
                    f"checkpoint '{traj_path.name}' (interrupted publish or foreign artifact)."
                ),
                checkpoint_path=test_path,
            )
        return CheckpointLoadOutcome(status="missing", checkpoint_path=traj_path)

    try:
        raw_text = traj_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason=f"Unreadable or truncated checkpoint JSON: {exc}",
            checkpoint_path=traj_path,
        )

    if not isinstance(data, dict):
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Checkpoint JSON root must be an object.",
            checkpoint_path=traj_path,
        )

    cp = data.get("checkpoint")
    if cp is None:
        return CheckpointLoadOutcome(
            status="legacy_unversioned",
            reason="Checkpoint lacks versioned 'checkpoint' identity metadata (legacy format).",
            checkpoint_path=traj_path,
        )
    if not isinstance(cp, dict) or "schema_version" not in cp:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Checkpoint metadata block is malformed or missing 'schema_version'.",
            checkpoint_path=traj_path,
        )

    schema_ver = cp.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver != CHECKPOINT_SCHEMA_VERSION:
        return CheckpointLoadOutcome(
            status="unsupported_version",
            reason=(
                f"Unsupported checkpoint schema_version={schema_ver!r} "
                f"(expected {CHECKPOINT_SCHEMA_VERSION})."
            ),
            conflicting_fields={"schema_version": (schema_ver, CHECKPOINT_SCHEMA_VERSION)},
            checkpoint_path=traj_path,
        )

    struct_err = _validate_result_structure(data)
    if struct_err is not None:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Checkpoint TaskRunResult structure invalid: {struct_err}",
            checkpoint_path=traj_path,
        )

    id_conflicts: Dict[str, Tuple[Any, Any]] = {}
    if data["task_id"] != expected_config.task_id:
        id_conflicts["task_id"] = (data["task_id"], expected_config.task_id)
    if data["mode"] != expected_config.mode:
        id_conflicts["mode"] = (data["mode"], expected_config.mode)
    if data["eval_result"]["task_id"] != expected_config.task_id:
        id_conflicts["eval_result.task_id"] = (
            data["eval_result"]["task_id"],
            expected_config.task_id,
        )
    if id_conflicts:
        return CheckpointLoadOutcome(
            status="identity_mismatch",
            reason="Checkpoint task_id or mode does not match requested task/mode.",
            conflicting_fields=id_conflicts,
            checkpoint_path=traj_path,
        )

    try:
        res = TaskRunResult.from_dict(data)
    except Exception as exc:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Failed to deserialize TaskRunResult: {exc}",
            checkpoint_path=traj_path,
        )

    stored_digest = cp.get("config_digest")
    stored_identity = cp.get("identity")
    if not isinstance(stored_digest, str) or not isinstance(stored_identity, dict):
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Checkpoint metadata missing valid 'config_digest' or 'identity'.",
            checkpoint_path=traj_path,
        )

    if canonical_sha256(stored_identity) != stored_digest:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Checkpoint 'config_digest' does not match its embedded 'identity' payload.",
            checkpoint_path=traj_path,
        )

    if stored_digest != expected_config.config_digest:
        diffs = diff_identity_dicts(stored_identity, expected_config.identity)
        return CheckpointLoadOutcome(
            status="config_mismatch",
            reason="Cached checkpoint configuration differs from the current request.",
            conflicting_fields=diffs or {"config_digest": (stored_digest, expected_config.config_digest)},
            checkpoint_path=traj_path,
        )

    # Matching config + transient runtime_error is always retryable
    if res.finish_reason == "runtime_error":
        return CheckpointLoadOutcome(
            status="retryable_error",
            reason="Previous run recorded a transient runtime_error; eligible for retry.",
            checkpoint_path=traj_path,
        )

    if not expected_config.reusable or not bool(cp.get("reusable", False)):
        reasons = list(expected_config.non_reusable_reasons) or list(
            cp.get("non_reusable_reasons") or []
        )
        return CheckpointLoadOutcome(
            status="non_reusable_config",
            reason="; ".join(reasons) or "Configuration cannot be verified as deterministic/reusable.",
            checkpoint_path=traj_path,
        )

    expected_code_sha = cp.get("final_code_sha256")
    if not isinstance(expected_code_sha, str) or sha256_text(res.final_code) != expected_code_sha:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Checkpoint 'final_code' does not match its recorded 'final_code_sha256'.",
            checkpoint_path=traj_path,
        )

    restored = False
    if test_path.exists():
        disk_sha = sha256_file(test_path)
        if disk_sha != expected_code_sha:
            return CheckpointLoadOutcome(
                status="code_mismatch",
                reason=(
                    f"Existing test file '{test_path.name}' on disk does not match "
                    "checkpoint final_code_sha256."
                ),
                conflicting_fields={"final_code_sha256": (expected_code_sha, disk_sha)},
                checkpoint_path=test_path,
            )
    elif restore_missing_test:
        atomic_write_text(test_path, res.final_code, encoding="utf-8")
        restored = True

    return CheckpointLoadOutcome(
        status="hit",
        result=res,
        restored_test_file=restored,
        checkpoint_path=traj_path,
    )


@dataclass
class ReadOnlyCheckpoint:
    """Read-only view of either a legacy or versioned per-task trajectory checkpoint."""

    path: Path
    result: TaskRunResult
    is_legacy: bool
    schema_version: Optional[int]
    config_digest: Optional[str]
    identity: Optional[Dict[str, Any]]
    final_code_sha256: Optional[str]
    raw_checkpoint: Optional[Dict[str, Any]]


def read_checkpoint_readonly(traj_path: Path) -> ReadOnlyCheckpoint:
    """Inspect a legacy or versioned trajectory JSON strictly read-only (never mutates disk)."""
    path = Path(traj_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    result = TaskRunResult.from_dict(data)
    raw_cp = data.get("checkpoint")
    if not isinstance(raw_cp, dict):
        return ReadOnlyCheckpoint(
            path=path,
            result=result,
            is_legacy=True,
            schema_version=None,
            config_digest=None,
            identity=None,
            final_code_sha256=None,
            raw_checkpoint=None,
        )
    return ReadOnlyCheckpoint(
        path=path,
        result=result,
        is_legacy=False,
        schema_version=raw_cp.get("schema_version"),
        config_digest=raw_cp.get("config_digest"),
        identity=raw_cp.get("identity") if isinstance(raw_cp.get("identity"), dict) else None,
        final_code_sha256=raw_cp.get("final_code_sha256"),
        raw_checkpoint=raw_cp,
    )


def check_existing_report_compatibility(
    output_dir: Path,
    expected_config: GenerationCheckpointConfig,
) -> Optional[CheckpointConflictError]:
    """Check whether an existing report.json in output_dir conflicts with expected_config."""
    report_path = Path(output_dir) / "report.json"
    if not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode=expected_config.mode,
            reason="corrupted",
            message=f"Existing report.json is unreadable or corrupted: {exc}",
            checkpoint_path=report_path,
        )
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode=expected_config.mode,
            reason="invalid_structure",
            message="Existing report.json is missing a valid 'meta' object.",
            checkpoint_path=report_path,
        )

    meta = data["meta"]
    schema_ver = meta.get("checkpoint_schema_version")
    if schema_ver is None:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode=expected_config.mode,
            reason="legacy_unversioned",
            message="Existing report.json belongs to a legacy unversioned experiment.",
            checkpoint_path=report_path,
        )
    if schema_ver != CHECKPOINT_SCHEMA_VERSION:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode=expected_config.mode,
            reason="unsupported_version",
            message=(
                f"Existing report.json has checkpoint_schema_version={schema_ver!r} "
                f"(expected {CHECKPOINT_SCHEMA_VERSION})."
            ),
            checkpoint_path=report_path,
            conflicting_fields={"checkpoint_schema_version": (schema_ver, CHECKPOINT_SCHEMA_VERSION)},
        )

    conflicts: Dict[str, Tuple[Any, Any]] = {}
    cur_backend = expected_config.identity["llm"]["backend"]
    cur_req_model = expected_config.identity["llm"]["requested_model"]
    cached_backend = meta.get("backend")
    if cached_backend is not None and cached_backend != cur_backend:
        conflicts["llm.backend"] = (cached_backend, cur_backend)
    if "requested_model" in meta:
        cached_req_model = meta.get("requested_model")
        if cached_req_model != cur_req_model:
            conflicts["llm.requested_model"] = (cached_req_model, cur_req_model)
    cached_scoring_ver = meta.get("scoring_protocol_version")
    if cached_scoring_ver is not None and str(cached_scoring_ver) != str(SCORING_PROTOCOL_VERSION):
        conflicts["scoring_protocol_version"] = (cached_scoring_ver, SCORING_PROTOCOL_VERSION)
    cached_rules_ver = meta.get("scoring_rules_version")
    if cached_rules_ver is not None and str(cached_rules_ver) != str(SCORING_RULES_VERSION):
        conflicts["scoring_rules_version"] = (cached_rules_ver, SCORING_RULES_VERSION)

    if conflicts:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode=expected_config.mode,
            reason="report_conflict",
            message="Existing report.json in output_dir belongs to a different backend or model.",
            checkpoint_path=report_path,
            conflicting_fields=conflicts,
        )
    return None


# ---------------------------------------------------------------------------
# S1B: Exported suite verification, mutation checkpoints, and upstream checkpoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuiteFileRecord:
    """Verified input state for one named test suite's C file on a given task."""

    suite_name: str
    path: Path
    status: str  # "present" | "empty" | "missing" | "source_not_passed"
    code: str
    size_bytes: Optional[int]
    content_sha256: Optional[str]
    source_metadata_present: bool = False
    source_compiled: Optional[bool] = None
    source_passed: Optional[bool] = None
    source_detail: str = ""

    def to_identity_dict(self) -> Dict[str, Any]:
        return {
            "name": self.suite_name,
            "status": self.status,
            "size_bytes": self.size_bytes,
            "content_sha256": self.content_sha256,
        }


def _locate_sibling_source_record(suite_dir: Path, task_id: str) -> Tuple[Optional[str], Optional[Path]]:
    """Locate sibling upstream or generation metadata for recognized harness suite directories."""
    sdir = Path(suite_dir)
    if sdir.name == "human_tests":
        p = sdir.parent / "per_task" / f"{task_id}.json"
        return ("human_tests", p if p.exists() else None)
    if sdir.name == "agent_tests":
        p = sdir.parent / "trajectories" / f"{task_id}_agent.json"
        return ("agent_tests", p if p.exists() else None)
    if sdir.name == "baseline_tests":
        p = sdir.parent / "trajectories" / f"{task_id}_baseline.json"
        return ("baseline_tests", p if p.exists() else None)
    return (None, None)


def read_and_verify_suite_file(
    suite_name: str,
    suite_dir: Path,
    task_id: str,
) -> SuiteFileRecord:
    """Read a suite's `<task_id>_test.c` and verify consistency against sibling harness metadata.

    Distinguishes missing, empty, source-not-passed, and present files. Raises
    CheckpointConflictError if a sibling upstream/generation record claims a passing
    exported test while the C file is missing or tampered, or if a failed upstream
    record still has a stale C file on disk.
    """
    sdir = Path(suite_dir)
    cand = sdir / f"{task_id}_test.c"
    kind, meta_path = _locate_sibling_source_record(sdir, task_id)

    source_meta_present = False
    source_compiled: Optional[bool] = None
    source_passed: Optional[bool] = None
    source_finish_reason: str = ""
    expected_code_sha: Optional[str] = None
    source_detail = ""

    if meta_path is not None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointConflictError(
                task_id=task_id,
                mode=suite_name,
                reason="corrupted",
                message=f"Companion source record '{meta_path.name}' for suite '{suite_name}' is unreadable: {exc}",
                checkpoint_path=meta_path,
                remediation="Re-run the upstream/generation step cleanly before running downstream evaluation.",
            ) from exc
        if isinstance(meta, dict):
            source_meta_present = True
            cp = meta.get("checkpoint") if isinstance(meta.get("checkpoint"), dict) else None
            if kind == "human_tests":
                source_compiled = bool(meta.get("compiled", False))
                source_passed = bool(meta.get("kunit_passed", False))
                if cp is not None:
                    raw_sha = cp.get("exported_code_sha256")
                    expected_code_sha = raw_sha if isinstance(raw_sha, str) else None
                source_detail = (
                    f"upstream compiled={source_compiled}, kunit_passed={source_passed}"
                )
            else:
                ev = meta.get("eval_result") if isinstance(meta.get("eval_result"), dict) else {}
                source_compiled = bool(ev.get("compiled", False))
                source_passed = bool(ev.get("kunit_passed", False))
                source_finish_reason = str(meta.get("finish_reason", ""))
                if cp is not None:
                    raw_sha = cp.get("final_code_sha256")
                    expected_code_sha = raw_sha if isinstance(raw_sha, str) else None
                source_detail = (
                    f"{kind} finish_reason={source_finish_reason}, "
                    f"compiled={source_compiled}, kunit_passed={source_passed}"
                )

    if source_meta_present:
        if source_compiled and source_passed and not cand.exists():
            raise CheckpointConflictError(
                task_id=task_id,
                mode=suite_name,
                reason="missing_exported_test",
                message=(
                    f"Cached record for suite '{suite_name}' ({meta_path.name}) reports a passing test, "
                    f"but exported C file '{cand.name}' is missing on disk."
                ),
                checkpoint_path=cand,
                remediation=(
                    "Re-run upstream-eval or generation with resume=True to restore the verified C file "
                    "before running downstream mutation or regression evaluation."
                ),
            )
        if cand.exists():
            if kind == "human_tests" and not (source_compiled and source_passed):
                raise CheckpointConflictError(
                    task_id=task_id,
                    mode=suite_name,
                    reason="stale_exported_test",
                    message=(
                        f"Upstream record '{meta_path.name}' did not pass ({source_detail}), "
                        f"yet stale '{cand.name}' still exists in human_tests/."
                    ),
                    checkpoint_path=cand,
                    remediation="Re-run upstream-eval or remove the stale C file so failed tests are not evaluated downstream.",
                )
            if kind in ("agent_tests", "baseline_tests") and source_finish_reason == "runtime_error":
                raise CheckpointConflictError(
                    task_id=task_id,
                    mode=suite_name,
                    reason="stale_exported_test",
                    message=(
                        f"Generation record '{meta_path.name}' ended with runtime_error, "
                        f"yet '{cand.name}' exists on disk."
                    ),
                    checkpoint_path=cand,
                    remediation="Retry the failed generation task before running downstream evaluation.",
                )
            if expected_code_sha is not None:
                disk_sha = sha256_file(cand)
                if disk_sha != expected_code_sha:
                    raise CheckpointConflictError(
                        task_id=task_id,
                        mode=suite_name,
                        reason="exported_code_mismatch",
                        message=(
                            f"Exported test file '{cand.name}' in suite '{suite_name}' does not match "
                            f"the SHA-256 recorded in '{meta_path.name}'."
                        ),
                        checkpoint_path=cand,
                        conflicting_fields={"exported_code_sha256": (expected_code_sha, disk_sha)},
                        remediation="Restore or regenerate the exported test file so downstream results match the recorded run.",
                    )

    if not cand.exists():
        if source_meta_present and not (source_compiled and source_passed):
            return SuiteFileRecord(
                suite_name=suite_name,
                path=cand,
                status="source_not_passed",
                code="",
                size_bytes=None,
                content_sha256=None,
                source_metadata_present=True,
                source_compiled=source_compiled,
                source_passed=source_passed,
                source_detail=source_detail,
            )
        return SuiteFileRecord(
            suite_name=suite_name,
            path=cand,
            status="missing",
            code="",
            size_bytes=None,
            content_sha256=None,
            source_metadata_present=source_meta_present,
            source_compiled=source_compiled,
            source_passed=source_passed,
            source_detail=source_detail,
        )

    raw_bytes = cand.read_bytes()
    text = raw_bytes.decode("utf-8", errors="replace")
    digest = sha256_bytes(raw_bytes)
    status = "empty" if not text.strip() else "present"
    return SuiteFileRecord(
        suite_name=suite_name,
        path=cand,
        status=status,
        code=text,
        size_bytes=len(raw_bytes),
        content_sha256=digest,
        source_metadata_present=source_meta_present,
        source_compiled=source_compiled,
        source_passed=source_passed,
        source_detail=source_detail,
    )


@dataclass(frozen=True)
class MutationCheckpointConfig:
    """Canonical configuration fingerprint for a per-task mutation benchmark checkpoint."""

    schema_version: int
    task_id: str
    partition: str
    max_mutants: int
    suite_names: Tuple[str, ...]  # Sorted canonical suite names
    config_digest: str
    identity: Dict[str, Any]
    reusable: bool
    non_reusable_reasons: Tuple[str, ...] = ()


def build_mutation_checkpoint_config(
    *,
    task: KUnitTask,
    suite_records: Dict[str, SuiteFileRecord],
    kernel_dir: Path,
    build_dir: Path,
    partition: str = "all",
    max_mutants: int = 5,
    timeout_sec: int = 40,
    evaluator_fn: Optional[Any] = None,
) -> MutationCheckpointConfig:
    """Build canonical mutation-eval checkpoint identity independent of suite dict order."""
    if partition not in VALID_MUTATION_PARTITIONS:
        raise ValueError(
            f"Unsupported mutation partition {partition!r}; choose from {VALID_MUTATION_PARTITIONS}."
        )

    ws_id, ws_non_reusable = extract_workspace_identity(
        task=task,
        kernel_dir=Path(kernel_dir),
        build_dir=Path(build_dir),
        evaluator_fn=evaluator_fn,
        timeout_sec=timeout_sec,
        include_boot_baseline=False,
    )
    sorted_names = tuple(sorted(suite_records.keys()))
    suites_identity = [suite_records[name].to_identity_dict() for name in sorted_names]

    identity: Dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_kind": "mutation",
        "mutation_generator_version": MUTATION_GENERATOR_VERSION,
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        "task": _normalize_task_identity(task),
        "partition": partition,
        "max_mutants": int(max_mutants),
        "suites": suites_identity,
        "workspace": ws_id,
    }
    reasons = tuple(ws_non_reusable)
    return MutationCheckpointConfig(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        task_id=task.task_id,
        partition=partition,
        max_mutants=int(max_mutants),
        suite_names=sorted_names,
        config_digest=canonical_sha256(identity),
        identity=identity,
        reusable=len(reasons) == 0,
        non_reusable_reasons=reasons,
    )


def publish_mutation_checkpoint(
    *,
    result_dict: Dict[str, Any],
    config: MutationCheckpointConfig,
    cache_path: Path,
) -> Dict[str, Any]:
    """Atomically write a versioned per-task mutation benchmark checkpoint."""
    payload = dict(result_dict)
    payload["checkpoint"] = {
        "schema_version": config.schema_version,
        "checkpoint_kind": "mutation",
        "config_digest": config.config_digest,
        "identity": config.identity,
        "reusable": config.reusable,
        "non_reusable_reasons": list(config.non_reusable_reasons),
        "partition": config.partition,
        "max_mutants": config.max_mutants,
        "suites": list(config.suite_names),
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    atomic_write_json(cache_path, payload, indent=2)
    return payload


def _validate_mutation_result_structure(
    data: Dict[str, Any],
    expected_suite_names: Tuple[str, ...],
) -> Optional[str]:
    for key in ("task_id", "tier", "target_file"):
        if not isinstance(data.get(key), str):
            return f"missing or non-string field '{key}'"
    mutants = data.get("mutants_generated")
    if not isinstance(mutants, list):
        return "missing or non-list field 'mutants_generated'"
    for idx, m in enumerate(mutants):
        if not isinstance(m, dict) or not _is_strict_int(m.get("line_no")):
            return f"mutants_generated[{idx}] missing integer 'line_no'"
    suite_results = data.get("suite_results")
    if not isinstance(suite_results, dict):
        return "missing or non-dict field 'suite_results'"
    if sorted(suite_results.keys()) != list(expected_suite_names):
        return (
            f"suite_results keys {sorted(suite_results.keys())} != "
            f"expected {list(expected_suite_names)}"
        )
    for sname, sr in suite_results.items():
        if not isinstance(sr, dict) or not isinstance(sr.get("unmutated_passed"), bool):
            return f"suite_results[{sname!r}] missing boolean 'unmutated_passed'"
        outcomes = sr.get("outcomes")
        if not isinstance(outcomes, list):
            return f"suite_results[{sname!r}] missing list 'outcomes'"
    return None


def load_mutation_checkpoint(
    *,
    cache_path: Path,
    expected_config: MutationCheckpointConfig,
    classify_partition_fn: Optional[Callable[[str, int], str]] = None,
) -> CheckpointLoadOutcome:
    """Validate and load a per-task mutation benchmark checkpoint."""
    if not cache_path.exists():
        return CheckpointLoadOutcome(status="missing", checkpoint_path=cache_path)

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason=f"Unreadable or truncated mutation checkpoint JSON: {exc}",
            checkpoint_path=cache_path,
        )

    if not isinstance(data, dict):
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Mutation checkpoint JSON root must be an object.",
            checkpoint_path=cache_path,
        )

    cp = data.get("checkpoint")
    if cp is None:
        return CheckpointLoadOutcome(
            status="legacy_unversioned",
            reason="Mutation checkpoint lacks versioned 'checkpoint' identity metadata (legacy format).",
            checkpoint_path=cache_path,
        )
    if not isinstance(cp, dict) or "schema_version" not in cp:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Mutation checkpoint metadata block is malformed or missing 'schema_version'.",
            checkpoint_path=cache_path,
        )

    schema_ver = cp.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver != CHECKPOINT_SCHEMA_VERSION:
        return CheckpointLoadOutcome(
            status="unsupported_version",
            reason=f"Unsupported mutation checkpoint schema_version={schema_ver!r}.",
            conflicting_fields={"schema_version": (schema_ver, CHECKPOINT_SCHEMA_VERSION)},
            checkpoint_path=cache_path,
        )
    if cp.get("checkpoint_kind") != "mutation":
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Unexpected checkpoint_kind={cp.get('checkpoint_kind')!r} (expected 'mutation').",
            checkpoint_path=cache_path,
        )

    stored_digest = cp.get("config_digest")
    stored_identity = cp.get("identity")
    if not isinstance(stored_digest, str) or not isinstance(stored_identity, dict):
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Mutation checkpoint missing valid 'config_digest' or 'identity'.",
            checkpoint_path=cache_path,
        )
    if canonical_sha256(stored_identity) != stored_digest:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Mutation checkpoint 'config_digest' does not match its embedded 'identity'.",
            checkpoint_path=cache_path,
        )

    if data.get("task_id") != expected_config.task_id:
        return CheckpointLoadOutcome(
            status="identity_mismatch",
            reason="Mutation checkpoint task_id does not match requested task.",
            conflicting_fields={"task_id": (data.get("task_id"), expected_config.task_id)},
            checkpoint_path=cache_path,
        )

    if stored_digest != expected_config.config_digest:
        diffs = diff_identity_dicts(stored_identity, expected_config.identity)
        return CheckpointLoadOutcome(
            status="config_mismatch",
            reason="Cached mutation checkpoint configuration differs from current request.",
            conflicting_fields=diffs or {"config_digest": (stored_digest, expected_config.config_digest)},
            checkpoint_path=cache_path,
        )

    if not expected_config.reusable or not bool(cp.get("reusable", False)):
        reasons = list(expected_config.non_reusable_reasons) or list(
            cp.get("non_reusable_reasons") or []
        )
        return CheckpointLoadOutcome(
            status="non_reusable_config",
            reason="; ".join(reasons) or "Mutation checkpoint environment is not reusable.",
            checkpoint_path=cache_path,
        )

    struct_err = _validate_mutation_result_structure(data, expected_config.suite_names)
    if struct_err is not None:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Mutation checkpoint structure invalid: {struct_err}",
            checkpoint_path=cache_path,
        )

    # Verify every cached mutant line belongs to the requested partition (strict anti-leakage check)
    if expected_config.partition in ("dev", "heldout") and classify_partition_fn is not None:
        for m in data["mutants_generated"]:
            ln = m["line_no"]
            actual_part = classify_partition_fn(expected_config.task_id, ln)
            if actual_part != expected_config.partition:
                return CheckpointLoadOutcome(
                    status="partition_violation",
                    reason=(
                        f"Cached mutant line {ln} belongs to partition '{actual_part}', "
                        f"expected '{expected_config.partition}'."
                    ),
                    conflicting_fields={"mutants_generated.partition": (actual_part, expected_config.partition)},
                    checkpoint_path=cache_path,
                )
        for sname, sr in data["suite_results"].items():
            for out_item in sr.get("outcomes", []):
                if isinstance(out_item, dict) and _is_strict_int(out_item.get("line_no")):
                    ln = out_item["line_no"]
                    actual_part = classify_partition_fn(expected_config.task_id, ln)
                    if actual_part != expected_config.partition:
                        return CheckpointLoadOutcome(
                            status="partition_violation",
                            reason=(
                                f"Cached outcome for suite '{sname}' line {ln} belongs to "
                                f"'{actual_part}', expected '{expected_config.partition}'."
                            ),
                            conflicting_fields={
                                f"suite_results.{sname}.partition": (actual_part, expected_config.partition)
                            },
                            checkpoint_path=cache_path,
                        )

    return CheckpointLoadOutcome(
        status="hit",
        payload=data,
        checkpoint_path=cache_path,
    )


def read_mutation_checkpoint_readonly(cache_path: Path) -> Dict[str, Any]:
    """Read a legacy or versioned per-task mutation JSON strictly read-only."""
    path = Path(cache_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def read_mutation_report_readonly(report_path: Path) -> Dict[str, Any]:
    """Read a legacy or versioned mutation_report.json strictly read-only without recalculating."""
    path = Path(report_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def check_existing_mutation_report_compatibility(
    output_dir: Path,
    expected_config: MutationCheckpointConfig,
) -> Optional[CheckpointConflictError]:
    """Check whether an existing mutation_report.json conflicts with expected_config."""
    report_path = Path(output_dir) / "mutation_report.json"
    if not report_path.exists():
        return None
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode="mutation",
            reason="corrupted",
            message=f"Existing mutation_report.json is unreadable: {exc}",
            checkpoint_path=report_path,
        )
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode="mutation",
            reason="invalid_structure",
            message="Existing mutation_report.json is missing a valid 'meta' object.",
            checkpoint_path=report_path,
        )
    meta = data["meta"]
    schema_ver = meta.get("checkpoint_schema_version")
    if schema_ver is None:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode="mutation",
            reason="legacy_unversioned",
            message="Existing mutation_report.json belongs to a legacy unversioned mutation run.",
            checkpoint_path=report_path,
        )
    if schema_ver != CHECKPOINT_SCHEMA_VERSION:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode="mutation",
            reason="unsupported_version",
            message=f"Existing mutation_report.json has schema_version={schema_ver!r}.",
            checkpoint_path=report_path,
            conflicting_fields={"checkpoint_schema_version": (schema_ver, CHECKPOINT_SCHEMA_VERSION)},
        )

    conflicts: Dict[str, Tuple[Any, Any]] = {}
    if meta.get("partition") != expected_config.partition:
        conflicts["partition"] = (meta.get("partition"), expected_config.partition)
    if meta.get("max_mutants") != expected_config.max_mutants:
        conflicts["max_mutants"] = (meta.get("max_mutants"), expected_config.max_mutants)
    cached_suites = meta.get("suites")
    if isinstance(cached_suites, list) and tuple(sorted(cached_suites)) != expected_config.suite_names:
        conflicts["suites"] = (sorted(cached_suites), list(expected_config.suite_names))
    cached_scoring_ver = meta.get("scoring_protocol_version")
    if cached_scoring_ver is not None and str(cached_scoring_ver) != str(SCORING_PROTOCOL_VERSION):
        conflicts["scoring_protocol_version"] = (cached_scoring_ver, SCORING_PROTOCOL_VERSION)
    cached_rules_ver = meta.get("scoring_rules_version")
    if cached_rules_ver is not None and str(cached_rules_ver) != str(SCORING_RULES_VERSION):
        conflicts["scoring_rules_version"] = (cached_rules_ver, SCORING_RULES_VERSION)

    if conflicts:
        return CheckpointConflictError(
            task_id=expected_config.task_id,
            mode="mutation",
            reason="report_conflict",
            message="Existing mutation_report.json conflicts with current mutation benchmark parameters.",
            checkpoint_path=report_path,
            conflicting_fields=conflicts,
        )
    return None


@dataclass(frozen=True)
class UpstreamCheckpointConfig:
    """Canonical configuration fingerprint for an upstream human KUnit reference checkpoint."""

    schema_version: int
    task_id: str
    upstream_test_file: str
    prepared_code_sha256: str
    config_digest: str
    identity: Dict[str, Any]
    reusable: bool
    non_reusable_reasons: Tuple[str, ...] = ()


def build_upstream_checkpoint_config(
    *,
    task: KUnitTask,
    kernel_dir: Path,
    build_dir: Path,
    upstream_source_sha256: str,
    prepared_code_sha256: str,
    rewritten_local_includes: List[Dict[str, Any]],
    timeout_sec: int = 90,
    evaluator_fn: Optional[Any] = None,
) -> UpstreamCheckpointConfig:
    """Build canonical checkpoint identity for an upstream human KUnit reference evaluation."""
    if not task.upstream_test_file:
        raise ValueError(f"Task {task.task_id} does not define upstream_test_file")

    ws_id, ws_non_reusable = extract_workspace_identity(
        task=task,
        kernel_dir=Path(kernel_dir),
        build_dir=Path(build_dir),
        evaluator_fn=evaluator_fn,
        timeout_sec=timeout_sec,
        include_boot_baseline=True,
    )
    identity: Dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "checkpoint_kind": "upstream_human",
        "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
        "scoring_rules_version": SCORING_RULES_VERSION,
        "task": _normalize_task_identity(task),
        "upstream": {
            "upstream_test_file": task.upstream_test_file,
            "upstream_source_sha256": upstream_source_sha256,
            "prepared_code_sha256": prepared_code_sha256,
            "rewritten_local_includes": rewritten_local_includes,
        },
        "workspace": ws_id,
    }
    reasons = tuple(ws_non_reusable)
    return UpstreamCheckpointConfig(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        task_id=task.task_id,
        upstream_test_file=task.upstream_test_file,
        prepared_code_sha256=prepared_code_sha256,
        config_digest=canonical_sha256(identity),
        identity=identity,
        reusable=len(reasons) == 0,
        non_reusable_reasons=reasons,
    )


def publish_upstream_artifacts(
    *,
    rec: Dict[str, Any],
    prepared_code: str,
    config: UpstreamCheckpointConfig,
    cache_path: Path,
    test_out_path: Path,
) -> Dict[str, Any]:
    """Atomically publish or clean up exported human_tests/*.c and write versioned checkpoint."""
    passed = bool(rec.get("compiled") and rec.get("kunit_passed"))
    if passed:
        atomic_write_text(test_out_path, prepared_code, encoding="utf-8")
        exported_sha: Optional[str] = sha256_text(prepared_code)
    else:
        # Never leave a stale previously-passing C file behind when a new run fails!
        test_out_path.unlink(missing_ok=True)
        exported_sha = None

    payload = dict(rec)
    payload["checkpoint"] = {
        "schema_version": config.schema_version,
        "checkpoint_kind": "upstream_human",
        "config_digest": config.config_digest,
        "identity": config.identity,
        "reusable": config.reusable,
        "non_reusable_reasons": list(config.non_reusable_reasons),
        "exported_test_present": passed,
        "exported_code_sha256": exported_sha,
        "test_file_name": test_out_path.name,
        "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    atomic_write_json(cache_path, payload, indent=2)
    return payload


def _validate_upstream_record_structure(data: Dict[str, Any]) -> Optional[str]:
    for k in ("task_id", "tier", "subsystem", "target_file", "upstream_test_file", "used_integration_mode"):
        if not isinstance(data.get(k), str):
            return f"missing or non-string field '{k}'"
    if not isinstance(data.get("compiled"), bool) or not isinstance(data.get("kunit_passed"), bool):
        return "missing boolean 'compiled' or 'kunit_passed'"
    for k in ("tests_run", "tests_passed", "tests_failed", "target_lines_total"):
        if not _is_strict_int(data.get(k)):
            return f"missing or non-int field '{k}'"
    for k in (
        "line_coverage_pct",
        "branch_coverage_pct",
        "target_line_coverage_pct",
        "target_branch_coverage_pct",
    ):
        v = data.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            return f"missing or non-numeric field '{k}'"
    return None


def load_upstream_checkpoint(
    *,
    cache_path: Path,
    test_out_path: Path,
    prepared_code: str,
    expected_config: UpstreamCheckpointConfig,
    restore_missing_test: bool = True,
) -> CheckpointLoadOutcome:
    """Validate and load a per-task upstream human KUnit reference checkpoint."""
    if not cache_path.exists():
        if test_out_path.exists():
            return CheckpointLoadOutcome(
                status="incomplete_artifact",
                reason=(
                    f"Orphan exported test '{test_out_path.name}' exists without a matching "
                    f"upstream checkpoint '{cache_path.name}'."
                ),
                checkpoint_path=test_out_path,
            )
        return CheckpointLoadOutcome(status="missing", checkpoint_path=cache_path)

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason=f"Unreadable or truncated upstream checkpoint JSON: {exc}",
            checkpoint_path=cache_path,
        )

    if not isinstance(data, dict):
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Upstream checkpoint JSON root must be an object.",
            checkpoint_path=cache_path,
        )

    cp = data.get("checkpoint")
    if cp is None:
        return CheckpointLoadOutcome(
            status="legacy_unversioned",
            reason="Upstream checkpoint lacks versioned 'checkpoint' identity metadata (legacy format).",
            checkpoint_path=cache_path,
        )
    if not isinstance(cp, dict) or "schema_version" not in cp:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Upstream checkpoint metadata block is malformed or missing 'schema_version'.",
            checkpoint_path=cache_path,
        )

    schema_ver = cp.get("schema_version")
    if not _is_strict_int(schema_ver) or schema_ver != CHECKPOINT_SCHEMA_VERSION:
        return CheckpointLoadOutcome(
            status="unsupported_version",
            reason=f"Unsupported upstream checkpoint schema_version={schema_ver!r}.",
            conflicting_fields={"schema_version": (schema_ver, CHECKPOINT_SCHEMA_VERSION)},
            checkpoint_path=cache_path,
        )
    if cp.get("checkpoint_kind") != "upstream_human":
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Unexpected checkpoint_kind={cp.get('checkpoint_kind')!r} (expected 'upstream_human').",
            checkpoint_path=cache_path,
        )

    struct_err = _validate_upstream_record_structure(data)
    if struct_err is not None:
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason=f"Upstream checkpoint structure invalid: {struct_err}",
            checkpoint_path=cache_path,
        )

    if data["task_id"] != expected_config.task_id:
        return CheckpointLoadOutcome(
            status="identity_mismatch",
            reason="Upstream checkpoint task_id does not match requested task.",
            conflicting_fields={"task_id": (data["task_id"], expected_config.task_id)},
            checkpoint_path=cache_path,
        )

    stored_digest = cp.get("config_digest")
    stored_identity = cp.get("identity")
    if not isinstance(stored_digest, str) or not isinstance(stored_identity, dict):
        return CheckpointLoadOutcome(
            status="invalid_structure",
            reason="Upstream checkpoint missing valid 'config_digest' or 'identity'.",
            checkpoint_path=cache_path,
        )
    if canonical_sha256(stored_identity) != stored_digest:
        return CheckpointLoadOutcome(
            status="corrupted",
            reason="Upstream checkpoint 'config_digest' does not match its embedded 'identity'.",
            checkpoint_path=cache_path,
        )

    if stored_digest != expected_config.config_digest:
        diffs = diff_identity_dicts(stored_identity, expected_config.identity)
        return CheckpointLoadOutcome(
            status="config_mismatch",
            reason="Cached upstream checkpoint configuration differs from current upstream source/config.",
            conflicting_fields=diffs or {"config_digest": (stored_digest, expected_config.config_digest)},
            checkpoint_path=cache_path,
        )

    if not expected_config.reusable or not bool(cp.get("reusable", False)):
        reasons = list(expected_config.non_reusable_reasons) or list(
            cp.get("non_reusable_reasons") or []
        )
        return CheckpointLoadOutcome(
            status="non_reusable_config",
            reason="; ".join(reasons) or "Upstream checkpoint environment is not reusable.",
            checkpoint_path=cache_path,
        )

    passed = bool(data["compiled"] and data["kunit_passed"])
    restored = False
    if passed:
        expected_code_sha = cp.get("exported_code_sha256")
        prepared_sha = sha256_text(prepared_code)
        if not isinstance(expected_code_sha, str) or expected_code_sha != prepared_sha:
            return CheckpointLoadOutcome(
                status="corrupted",
                reason="Upstream checkpoint 'exported_code_sha256' does not match prepared upstream source.",
                checkpoint_path=cache_path,
            )
        if test_out_path.exists():
            disk_sha = sha256_file(test_out_path)
            if disk_sha != expected_code_sha:
                return CheckpointLoadOutcome(
                    status="code_mismatch",
                    reason=(
                        f"Exported upstream file '{test_out_path.name}' on disk does not match "
                        "checkpoint exported_code_sha256."
                    ),
                    conflicting_fields={"exported_code_sha256": (expected_code_sha, disk_sha)},
                    checkpoint_path=test_out_path,
                )
        else:
            if restore_missing_test:
                atomic_write_text(test_out_path, prepared_code, encoding="utf-8")
                restored = True
            else:
                return CheckpointLoadOutcome(
                    status="missing_exported_test",
                    reason=f"Cached passing upstream test '{test_out_path.name}' is missing on disk.",
                    checkpoint_path=test_out_path,
                )
    else:
        if test_out_path.exists():
            return CheckpointLoadOutcome(
                status="stale_exported_test",
                reason=(
                    f"Cached upstream record for '{expected_config.task_id}' did not pass, "
                    f"yet '{test_out_path.name}' still exists on disk."
                ),
                checkpoint_path=test_out_path,
            )

    clean_row = {k: v for k, v in data.items() if k != "checkpoint"}
    return CheckpointLoadOutcome(
        status="hit",
        payload=clean_row,
        restored_test_file=restored,
        checkpoint_path=cache_path,
    )


def read_upstream_checkpoint_readonly(cache_path: Path) -> Dict[str, Any]:
    """Read a legacy or versioned upstream per-task JSON strictly read-only."""
    path = Path(cache_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data
