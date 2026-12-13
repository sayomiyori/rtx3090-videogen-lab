#!/usr/bin/env python3
"""Fail-closed ExecStartPre guard preventing accidental launch on an occupied GPU."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ALLOWED_CMD_MARKERS = (
    "/engines/tela-v0.5.20/bin/tela",
    "/engines/edge-dit.cpp/build-cuda/bin/ed-server",
    "/runtime/upscaler_server.py",
    "--port 8199",
)


def _read_cmdline(pid: str) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    except OSError:
        return "<unknown>"


def _resolve_target_uuid(target: str) -> str:
    if target.startswith("GPU-"):
        return target
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True,
        timeout=5,
    )
    for line in out.strip().splitlines():
        idx, uuid = [p.strip() for p in line.split(",", 1)]
        if idx == target:
            return uuid
    raise RuntimeError(f"Could not resolve GPU index '{target}' to UUID")


def main() -> int:
    target = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not target or "," in target:
        print(f"check_gpu_guard: CUDA_VISIBLE_DEVICES must name one GPU UUID/index (got '{target}')", file=sys.stderr)
        return 2

    target_uuid = _resolve_target_uuid(target)
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    for line in apps.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpu_uuid, pid, _proc_name, used_mib_s = parts[0], parts[1], parts[2], parts[3]
        if gpu_uuid != target_uuid:
            continue
        try:
            used_mib = float(used_mib_s)
        except ValueError:
            used_mib = 0.0
        cmdline = _read_cmdline(pid)
        is_media = any(marker in cmdline for marker in ALLOWED_CMD_MARKERS)
        if not is_media and used_mib > 100.0:
            print(
                f"check_gpu_guard: REFUSING START — target {target_uuid} is occupied by non-media "
                f"PID {pid} ({used_mib:.0f} MiB): {cmdline}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
