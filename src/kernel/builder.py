"""Kernel build configuration, BusyBox gcov initramfs creation, and incremental bzImage compilation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


CommandRunner = Callable[..., subprocess.CompletedProcess[str]]

KASAN_KCONFIG_LINES = [
    "CONFIG_KASAN=y",
    "CONFIG_KASAN_GENERIC=y",
    "CONFIG_KASAN_INLINE=y",
]

UBSAN_KCONFIG_LINES = [
    "CONFIG_UBSAN=y",
    "CONFIG_UBSAN_BOUNDS=y",
    "CONFIG_UBSAN_SHIFT=y",
]


def run_cmd_subprocess(
    cmd: List[str],
    cwd: Optional[Path] = None,
    timeout: Optional[int] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a kernel build/tooling command capturing merged UTF-8 output."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
        check=False,
    )


def build_gcov_initramfs(
    output_path: Path,
    busybox_bin: Optional[Path] = None,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> Path:
    """Create a tiny BusyBox initramfs that exports /sys/kernel/debug/gcov via virtio-9p."""
    cmd_runner = run_cmd or run_cmd_subprocess
    if busybox_bin is None:
        found = shutil.which("busybox")
        if not found:
            raise RuntimeError(
                "busybox not found! On Ubuntu/Colab run: apt-get install -y busybox-static cpio"
            )
        busybox_bin = Path(found)

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    applets = [
        "sh",
        "mount",
        "mkdir",
        "find",
        "dirname",
        "cat",
        "sync",
        "reboot",
        "poweroff",
        "echo",
        "ls",
    ]

    init_script = """#!/bin/sh
export PATH=/bin
mount -t proc none /proc
mount -t sysfs none /sys
mount -t debugfs none /sys/kernel/debug
mkdir -p /mnt/gcov
if mount -t 9p -o trans=virtio,version=9p2000.L hostgcov /mnt/gcov; then
    if [ -d /sys/kernel/debug/gcov ]; then
        CNT=0
        cd /sys/kernel/debug/gcov
        for f in $(find . -name '*.gcda'); do
            d=$(dirname "$f")
            mkdir -p "/mnt/gcov/$d"
            cat "$f" > "/mnt/gcov/$f"
            CNT=$((CNT + 1))
        done
        sync
        echo "=== GCOV_EXPORT_DONE count=${CNT} ==="
    else
        echo "=== GCOV_DIR_MISSING ==="
    fi
else
    echo "=== GCOV_9P_MOUNT_FAILED ==="
fi
reboot -f
"""

    with tempfile.TemporaryDirectory(prefix="kunit_initramfs_") as tmp:
        root = Path(tmp)
        for d in ("bin", "proc", "sys", "dev", "mnt/gcov", "tmp"):
            (root / d).mkdir(parents=True, exist_ok=True)

        dest_bb = root / "bin" / "busybox"
        shutil.copy2(busybox_bin, dest_bb)
        dest_bb.chmod(0o755)
        for app in applets:
            os.symlink("busybox", root / "bin" / app)

        init_file = root / "init"
        init_file.write_text(init_script, encoding="utf-8")
        init_file.chmod(
            stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH
        )

        # Pack with cpio newc + gzip
        shell_cmd = (
            f"find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -9 > '{output_path}'"
        )
        proc = cmd_runner(["bash", "-c", shell_cmd], cwd=root)
        if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Failed to build initramfs:\n{proc.stdout}")

    return output_path


def build_effective_kunitconfig(
    base_config: Path,
    extra_kconfig: Optional[List[str]] = None,
    enable_kasan: bool = False,
    enable_ubsan: bool = False,
) -> str:
    """Merge base kunitconfig with extra CONFIG_* entries and optional KASAN/UBSAN flags."""
    base_text = base_config.read_text(encoding="utf-8")
    existing_keys = set()
    for raw in base_text.splitlines():
        s = raw.strip()
        if s.startswith("CONFIG_") and "=" in s:
            existing_keys.add(s.split("=", 1)[0].strip())

    additions: List[str] = []
    extra_pool: List[str] = list(extra_kconfig or [])
    if enable_kasan:
        extra_pool.extend(KASAN_KCONFIG_LINES)
    if enable_ubsan:
        extra_pool.extend(UBSAN_KCONFIG_LINES)

    for entry in extra_pool:
        clean = entry.strip()
        if not clean or clean.startswith("#"):
            continue
        key = clean.split("=", 1)[0].strip() if "=" in clean else clean
        if key not in existing_keys:
            additions.append(clean)
            existing_keys.add(key)

    if not additions:
        return base_text
    return (
        base_text.rstrip()
        + "\n\n# Dynamically added options (v1.1+)\n"
        + "\n".join(additions)
        + "\n"
    )


def detect_kasan_in_build_dir(build_dir: Path) -> bool:
    """Return True if CONFIG_KASAN=y is active in build_dir/.config."""
    cfg = build_dir / ".config"
    if not cfg.exists():
        return False
    try:
        return "CONFIG_KASAN=y" in cfg.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def run_kunit_config(
    kernel_dir: Path,
    build_dir: Path,
    effective_cfg_path: Path,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> subprocess.CompletedProcess[str]:
    """Run upstream Linux `tools/testing/kunit/kunit.py config` for x86_64."""
    cmd_runner = run_cmd or run_cmd_subprocess
    cfg_cmd = [
        "./tools/testing/kunit/kunit.py",
        "config",
        "--arch=x86_64",
        f"--build_dir={build_dir}",
        f"--kunitconfig={effective_cfg_path}",
    ]
    return cmd_runner(cfg_cmd, cwd=kernel_dir)


def build_bzimage(
    kernel_dir: Path,
    build_dir: Path,
    jobs: int,
    *,
    run_cmd: Optional[CommandRunner] = None,
) -> Tuple[subprocess.CompletedProcess[str], float]:
    """Compile or incrementally rebuild x86_64 bzImage and return (CompletedProcess, seconds)."""
    cmd_runner = run_cmd or run_cmd_subprocess
    t0 = time.monotonic()
    bld_cmd = ["make", "ARCH=x86_64", f"O={build_dir}", f"-j{jobs}", "bzImage"]
    proc = cmd_runner(bld_cmd, cwd=kernel_dir)
    return proc, round(time.monotonic() - t0, 2)


def detect_kernel_release(kernel_dir: Path, build_dir: Path) -> Optional[str]:
    """Read kernel release string from build_dir/include/config/kernel.release or Makefile."""
    rel_file = build_dir / "include" / "config" / "kernel.release"
    if rel_file.exists():
        text = rel_file.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            return text
    mk_file = kernel_dir / "Makefile"
    if mk_file.exists():
        mk_kv: Dict[str, str] = {}
        with mk_file.open("r", encoding="utf-8", errors="ignore") as fh:
            for idx, line in enumerate(fh):
                if idx >= 30:
                    break
                m = re.match(
                    r"^(VERSION|PATCHLEVEL|SUBLEVEL|EXTRAVERSION)\s*=\s*(.*)$",
                    line.strip(),
                )
                if m:
                    mk_kv[m.group(1)] = m.group(2).strip()
        if "VERSION" in mk_kv and "PATCHLEVEL" in mk_kv:
            return (
                f"{mk_kv['VERSION']}.{mk_kv['PATCHLEVEL']}."
                f"{mk_kv.get('SUBLEVEL', '0')}{mk_kv.get('EXTRAVERSION', '')}"
            )
    return None


def _hash_optional_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_prepare_manifest(
    *,
    kernel_dir: Path,
    build_dir: Path,
    base_config: Path,
    effective_cfg_path: Path,
    initramfs_path: Path,
    baseline_path: Path,
    capture_baseline: bool,
    enable_kasan: bool,
    enable_ubsan: bool,
    targets_instrumented: int,
    boot_baseline_valid: Optional[bool] = None,
    boot_baseline_status: Optional[str] = None,
    boot_baseline_exit_status: Optional[str] = None,
    boot_baseline_returncode: Optional[int] = None,
    boot_baseline_timed_out: Optional[bool] = None,
    boot_baseline_gcov_ok: Optional[bool] = None,
    boot_baseline_error: Optional[str] = None,
    boot_baseline_preserved_existing: Optional[bool] = None,
    boot_baseline_verified_targets: Optional[List[str]] = None,
    boot_baseline_missing_targets: Optional[List[str]] = None,
    boot_baseline_exported_gcda_count: Optional[int] = None,
    boot_baseline_reported_export_count: Optional[int] = None,
) -> Tuple[Path, Optional[str]]:
    """Atomically write build_dir/prepare_manifest.json and return (manifest_path, kernel_release)."""
    kernel_release = detect_kernel_release(kernel_dir, build_dir)
    if boot_baseline_valid is None:
        effective_valid = bool(capture_baseline and baseline_path.exists())
    else:
        effective_valid = bool(boot_baseline_valid)
    effective_status = boot_baseline_status or (
        "captured" if effective_valid else ("capture_failed" if capture_baseline else "not_requested")
    )
    prepare_manifest: Dict[str, Any] = {
        "manifest_version": 1,
        "kernel_dir": str(kernel_dir),
        "build_dir": str(build_dir),
        "kernel_release": kernel_release,
        "base_config_name": base_config.name,
        "base_config_sha256": _hash_optional_file(base_config.resolve()),
        "effective_kunitconfig_sha256": _hash_optional_file(effective_cfg_path),
        "dot_config_sha256": _hash_optional_file(build_dir / ".config"),
        "initramfs_sha256": _hash_optional_file(initramfs_path),
        "boot_baseline_sha256": _hash_optional_file(baseline_path) if effective_valid else None,
        "boot_baseline_valid": effective_valid,
        "boot_baseline_status": effective_status,
        "boot_baseline_exit_status": boot_baseline_exit_status,
        "boot_baseline_returncode": boot_baseline_returncode,
        "boot_baseline_timed_out": boot_baseline_timed_out,
        "boot_baseline_gcov_ok": boot_baseline_gcov_ok,
        "boot_baseline_error": boot_baseline_error,
        "boot_baseline_preserved_existing": boot_baseline_preserved_existing,
        "boot_baseline_verified_targets": (
            list(boot_baseline_verified_targets)
            if boot_baseline_verified_targets is not None
            else []
        ),
        "boot_baseline_missing_targets": (
            list(boot_baseline_missing_targets)
            if boot_baseline_missing_targets is not None
            else []
        ),
        "boot_baseline_exported_gcda_count": boot_baseline_exported_gcda_count,
        "boot_baseline_reported_export_count": boot_baseline_reported_export_count,
        "kasan_enabled": enable_kasan,
        "ubsan_enabled": enable_ubsan,
        "targets_instrumented": targets_instrumented,
    }
    manifest_path = build_dir / "prepare_manifest.json"
    fd, tmp_manifest = tempfile.mkstemp(
        dir=str(build_dir), prefix=".prepare_manifest.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(prepare_manifest, indent=2, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_manifest, manifest_path)
    except BaseException:
        Path(tmp_manifest).unlink(missing_ok=True)
        raise
    return manifest_path, kernel_release
