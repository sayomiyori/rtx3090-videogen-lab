#!/usr/bin/env python3
"""Run Wan2.2 T2V A14B FP8 + LightX2V 4-step rank64 LoRA on isolated GPU 1 (--port 8199)."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8199"
OUT_DIR = Path("/srv/models/videogen-3090-lab/outputs/comfy_sage")
TMP_DIR = Path("/srv/models/videogen-3090-lab/outputs/comfy_tmp")
LOG_DIR = Path("/srv/models/videogen-3090-lab/logs")
RUNS_JSONL = LOG_DIR / "runs.jsonl"
PROMPT = (
    "A cinematic slow-motion tracking shot of a red sports car drifting through "
    "rain-soaked neon Tokyo streets at night, wet asphalt reflections, volumetric fog, 35mm film grain"
)


def read_mem_avail_kib():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1])
    except Exception:
        return None
    return None


def poll_gpu(gpu: int = 1):
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])
    except Exception:
        return None


def wait_ready(timeout_s: int = 120) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE}/system_stats", timeout=2) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("ComfyUI failed to become ready")


def run_workflow(run_id: str, model: str, workload: str, graph: dict, timeout_s: int = 600) -> dict:
    samples = []
    stop = threading.Event()
    mem0 = read_mem_avail_kib()

    def sampler():
        while not stop.is_set():
            s = poll_gpu(1)
            if s:
                samples.append(s)
            stop.wait(0.5)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.monotonic()
    status = "ok"
    err = None
    out_files = []
    try:
        req = urllib.request.Request(
            f"{BASE}/prompt",
            data=json.dumps({"prompt": graph, "client_id": "bench_lightx2v"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.loads(r.read())["prompt_id"]
        while time.monotonic() - t0 < timeout_s:
            with urllib.request.urlopen(f"{BASE}/history/{pid}", timeout=10) as hr:
                hist = json.loads(hr.read())
            if pid in hist:
                item = hist[pid]
                st = item.get("status", {})
                if st.get("status_str") == "error":
                    status = "error"
                    err = json.dumps(st.get("messages", []))[:800]
                for node_out in item.get("outputs", {}).values():
                    for key in ("images", "videos", "gifs"):
                        for f in node_out.get(key, []):
                            sub = f.get("subfolder", "")
                            fp = OUT_DIR / sub / f["filename"] if sub else OUT_DIR / f["filename"]
                            out_files.append(str(fp))
                break
            time.sleep(0.5)
        else:
            status = "timeout"
            err = f"Timed out after {timeout_s}s"
    except urllib.error.HTTPError as e:
        status = "http_error"
        err = e.read().decode(errors="replace")[:800]
    except Exception as e:
        status = "exception"
        err = str(e)

    wall_s = time.monotonic() - t0
    stop.set()
    th.join(timeout=2.0)
    mem1 = read_mem_avail_kib()
    ram_delta = round((mem0 - mem1) / (1024 * 1024), 3) if mem0 and mem1 else None

    peak_vram = max((s[0] for s in samples), default=0.0)
    avg_power = sum(s[2] for s in samples) / len(samples) if samples else None
    max_temp = max((s[3] for s in samples), default=None)
    avg_util = sum(s[1] for s in samples) / len(samples) if samples else None
    bytes_out = sum(Path(p).stat().st_size for p in out_files if Path(p).exists())

    rec = {
        "id": run_id,
        "engine": "comfyui-sageattention-lightx2v-lora",
        "model": model,
        "workload": workload,
        "gpu": 1,
        "status": status,
        "wall_s": round(wall_s, 3),
        "peak_vram_mib": round(peak_vram, 1),
        "peak_vram_gib": round(peak_vram / 1024.0, 2),
        "host_ram_delta_gib": ram_delta,
        "avg_power_w": round(avg_power, 1) if avg_power is not None else None,
        "avg_gpu_util_pct": round(avg_util, 1) if avg_util is not None else None,
        "max_temp_c": max_temp,
        "out_files": out_files,
        "out_bytes": bytes_out,
        "error": err,
    }
    with open(RUNS_JSONL, "a", encoding="utf-8") as jf:
        jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False, indent=2), flush=True)
    return rec


def wf_wan22_a14b_lightx2v(prefix: str, seed: int = 42):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "15": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors", "strength_model": 1.0}},
        "16": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["15", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["16", 0], "shift": 5.0}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["3", 0]}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, distorted, low quality", "clip": ["3", 0]}},
        "9": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": 832, "height": 480, "length": 49, "batch_size": 1}},
        "10": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "add_noise": "enable", "noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0], "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable"}},
        "11": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "add_noise": "disable", "noise_seed": seed, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["10", 0], "start_at_step": 2, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24.0}},
        "14": {"class_type": "SaveVideo", "inputs": {"video": ["13", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"}},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    comfy_log = open(LOG_DIR / "comfyui_lightx2v_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            "/srv/models/videogen-3090-lab/venvs/accel/bin/python",
            "/srv/models/hard-pro-content/comfyui/app/main.py",
            "--listen", "127.0.0.1",
            "--port", "8199",
            "--output-directory", str(OUT_DIR),
            "--temp-directory", str(TMP_DIR),
            "--extra-model-paths-config", "/srv/models/videogen-3090-lab/bench/extra_paths.yaml",
            "--use-sage-attention",
            "--disable-auto-launch",
        ],
        cwd="/srv/models/hard-pro-content/comfyui/app",
        env=env,
        stdout=comfy_log,
        stderr=subprocess.STDOUT,
    )
    try:
        boot_s = wait_ready(120)
        print(f"COMFYUI_LIGHTX2V_READY_S={boot_s:.2f}", flush=True)
        run_workflow("comfy-sage-wan22-a14b-fp8-lightx2v-4step-cold", "wan2.2_t2v_a14b_fp8+lightx2v_4step", "video_480p_49f_4step_a14b", wf_wan22_a14b_lightx2v("sage_wana14b_4step_cold", 42))
        run_workflow("comfy-sage-wan22-a14b-fp8-lightx2v-4step-warm", "wan2.2_t2v_a14b_fp8+lightx2v_4step", "video_480p_49f_4step_a14b", wf_wan22_a14b_lightx2v("sage_wana14b_4step_warm", 43))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        comfy_log.close()


if __name__ == "__main__":
    main()
