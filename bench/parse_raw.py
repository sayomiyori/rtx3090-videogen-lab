#!/usr/bin/env python3
"""Generate flattened benchmarks/raw/runs.csv from benchmarks/raw/runs.jsonl."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "benchmarks" / "raw"
JSONL_PATHS = (RAW / "runs.jsonl", RAW / "upscale_runs.jsonl")
CSV_PATH = RAW / "runs.csv"

FIELDS = [
    "id",
    "engine",
    "model",
    "workload",
    "gpu",
    "status_or_rc",
    "wall_s",
    "peak_vram_mib",
    "peak_vram_gib",
    "host_ram_delta_gib",
    "avg_power_w",
    "avg_gpu_util_pct",
    "max_temp_c",
    "out_bytes",
    "media_valid",
    "width",
    "height",
    "nb_frames",
    "has_audio",
]


def main() -> int:
    rows = []
    for jsonl_path in JSONL_PATHS:
        if not jsonl_path.exists():
            continue
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            media = r.get("media") or {}
            out_bytes = r.get("out_bytes")
            if out_bytes is None:
                out_bytes = media.get("bytes", "")
            rows.append(
                {
                    "id": r.get("id", ""),
                    "engine": r.get("engine", ""),
                    "model": r.get("model", ""),
                    "workload": r.get("workload", ""),
                    "gpu": r.get("gpu", 1),
                    "status_or_rc": r.get("status", r.get("exit_code", "")),
                    "wall_s": r.get("wall_s", ""),
                    "peak_vram_mib": r.get("peak_vram_mib", ""),
                    "peak_vram_gib": r.get("peak_vram_gib", ""),
                    "host_ram_delta_gib": r.get("host_ram_delta_gib", ""),
                    "avg_power_w": r.get("avg_power_w", ""),
                    "avg_gpu_util_pct": r.get("avg_gpu_util_pct", ""),
                    "max_temp_c": r.get("max_temp_c", ""),
                    "out_bytes": out_bytes,
                    "media_valid": media.get("valid", ""),
                    "width": media.get("width", ""),
                    "height": media.get("height", ""),
                    "nb_frames": media.get("nb_frames", ""),
                    "has_audio": media.get("has_audio", ""),
                }
            )

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
