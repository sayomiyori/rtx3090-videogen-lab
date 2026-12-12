#!/usr/bin/env python3
"""Telemetry and benchmark runner pinned to a single NVIDIA GPU (default GPU 1).

Measures wall time, peak GPU VRAM, average GPU power, GPU utilization,
host RAM delta, and verifies generated image/video artifacts via ffprobe/headers.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


def read_mem_available_kib() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def poll_gpu(gpu_index: int) -> dict[str, float] | None:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        return {
            "vram_mib": float(parts[0]),
            "util_pct": float(parts[1]),
            "power_w": float(parts[2]),
            "temp_c": float(parts[3]),
        }
    except Exception:
        return None


def probe_media(path: Path) -> dict[str, object]:
    if not path.exists():
        return {"exists": False}
    info: dict[str, object] = {
        "exists": True,
        "bytes": path.stat().st_size,
    }
    ext = path.suffix.lower()
    if ext == ".png" and path.stat().st_size >= 24:
        with open(path, "rb") as f:
            sig = f.read(24)
        if sig[:8] == b"\x89PNG\r\n\x1a\n" and sig[12:16] == b"IHDR":
            w, h = struct.unpack(">II", sig[16:24])
            info.update({"format": "png", "width": w, "height": h, "valid": w > 0 and h > 0})
            return info
    if ext in {".mp4", ".mov", ".webm", ".mkv", ".gif"}:
        try:
            res = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_streams",
                    "-show_format",
                    str(path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            v_streams = [s for s in streams if s.get("codec_type") == "video"]
            a_streams = [s for s in streams if s.get("codec_type") == "audio"]
            fmt = data.get("format", {})
            v0 = v_streams[0] if v_streams else {}
            nb_frames = v0.get("nb_frames")
            info.update(
                {
                    "format": fmt.get("format_name"),
                    "duration_s": float(fmt["duration"]) if fmt.get("duration") else None,
                    "width": v0.get("width"),
                    "height": v0.get("height"),
                    "nb_frames": int(nb_frames) if nb_frames and str(nb_frames).isdigit() else None,
                    "fps": v0.get("r_frame_rate"),
                    "has_audio": len(a_streams) > 0,
                    "valid": bool(v_streams and int(path.stat().st_size) > 1024),
                }
            )
            return info
        except Exception as exc:
            info["ffprobe_error"] = str(exc)
    info["valid"] = path.stat().st_size > 0
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark runner with GPU/RAM telemetry.")
    parser.add_argument("--id", required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--max-idle-vram-mib", type=float, default=1500.0)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--runs-jsonl", type=Path, required=True)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--note", default="")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("ERROR: missing command after --", file=sys.stderr)
        return 2

    baseline = poll_gpu(args.gpu)
    if baseline and baseline["vram_mib"] > args.max_idle_vram_mib:
        print(
            f"ERROR: GPU {args.gpu} already uses {baseline['vram_mib']:.0f} MiB (> {args.max_idle_vram_mib:.0f} MiB). Aborting to avoid contention.",
            file=sys.stderr,
        )
        return 3

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    for item in args.env:
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v

    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.runs_jsonl.parent.mkdir(parents=True, exist_ok=True)

    mem_before = read_mem_available_kib()
    samples: list[dict[str, float]] = []
    min_mem_avail = mem_before
    stop_event = threading.Event()

    def sampler() -> None:
        nonlocal min_mem_avail
        while not stop_event.is_set():
            s = poll_gpu(args.gpu)
            if s:
                samples.append(s)
            m = read_mem_available_kib()
            if m is not None and (min_mem_avail is None or m < min_mem_avail):
                min_mem_avail = m
            stop_event.wait(0.5)

    t0 = time.monotonic()
    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()

    with open(args.log, "w", encoding="utf-8") as logf:
        logf.write(f"# id={args.id} engine={args.engine} model={args.model} gpu={args.gpu}\n")
        logf.write(f"# cmd={shlex.join(cmd)}\n")
        logf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(args.workdir) if args.workdir else None,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        )

    wall_s = time.monotonic() - t0
    stop_event.set()
    thread.join(timeout=2.0)

    peak_vram = max((s["vram_mib"] for s in samples), default=baseline["vram_mib"] if baseline else 0.0)
    avg_power = sum(s["power_w"] for s in samples) / len(samples) if samples else None
    max_temp = max((s["temp_c"] for s in samples), default=None)
    avg_util = sum(s["util_pct"] for s in samples) / len(samples) if samples else None
    ram_delta_gib = (
        round((mem_before - min_mem_avail) / (1024 * 1024), 3)
        if mem_before is not None and min_mem_avail is not None
        else None
    )

    media = probe_media(args.out_file) if args.out_file else None
    record = {
        "id": args.id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "engine": args.engine,
        "model": args.model,
        "workload": args.workload,
        "gpu": args.gpu,
        "exit_code": proc.returncode,
        "wall_s": round(wall_s, 3),
        "peak_vram_mib": round(peak_vram, 1),
        "peak_vram_gib": round(peak_vram / 1024.0, 2),
        "host_ram_delta_gib": ram_delta_gib,
        "avg_power_w": round(avg_power, 1) if avg_power is not None else None,
        "avg_gpu_util_pct": round(avg_util, 1) if avg_util is not None else None,
        "max_temp_c": max_temp,
        "sample_count": len(samples),
        "out_file": str(args.out_file) if args.out_file else None,
        "media": media,
        "log": str(args.log),
        "cmd": shlex.join(cmd),
        "note": args.note,
    }
    with open(args.runs_jsonl, "a", encoding="utf-8") as jf:
        jf.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(record, ensure_ascii=False, indent=2))
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
