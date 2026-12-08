"""Efficiency benchmark: parameters, FLOPs, inference latency / FPS and peak
inference memory, measured the same way for every checkpoint.

Usage:
    python src/benchmark.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt --data data/neudet
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CocoDetection  # noqa: E402
from models import count_params, load_checkpoint  # noqa: E402


@torch.no_grad()
def benchmark(ckpt_path, data, n_images=100, warmup=10, device="cpu"):
    wrapper, ckpt = load_checkpoint(ckpt_path, device)
    ds = CocoDetection(data, "test")
    imgs = [ds[i][0] for i in range(min(n_images, len(ds)))]

    # FLOPs for one image (forward pass incl. pre/post-processing inside the model)
    with FlopCounterMode(display=False) as fc:
        wrapper.predict([imgs[0]])
    gflops = fc.get_total_flops() / 1e9

    for im in imgs[:warmup]:
        wrapper.predict([im])
    if device == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = []
    for im in imgs:
        t = time.perf_counter()
        wrapper.predict([im])
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    lat = float(np.mean(times)) * 1000
    return {
        "run": Path(ckpt_path).parent.name, "model": ckpt["model_name"],
        "params_M": count_params(wrapper.model) / 1e6,
        "GFLOPs_per_image": gflops,
        "latency_ms": lat, "latency_std_ms": float(np.std(times)) * 1000, "FPS": 1000 / lat,
        "peak_infer_mem_GB": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "img_size": ckpt["img_size"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default="data/neudet")
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    rows = []
    for c in args.ckpts:
        r = benchmark(c, args.data, args.n_images, device=args.device)
        print(json.dumps(r, indent=2))
        rows.append(r)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
