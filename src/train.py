"""Unified training script for both models (same data, augmentation, image
size, epochs and LR schedule shape, so the comparison is fair).

Examples:
    python src/train.py --model faster_rcnn --epochs 50
    python src/train.py --model detr        --epochs 50
    python src/train.py --model detr --epochs 50 --train-fraction 0.25 --run-name detr_frac25
    python src/train.py --model faster_rcnn --pretrained none --run-name frcnn_scratch
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CocoDetection, collate_list  # noqa: E402
from evaluate import evaluate  # noqa: E402
from models import build_model, count_params, save_checkpoint  # noqa: E402

# Standard optimizer settings from each model's paper / reference implementation.
DEFAULTS = {
    "faster_rcnn":     {"optimizer": "sgd",   "lr": 0.01, "weight_decay": 1e-4, "clip": 0.0},
    "detr":            {"optimizer": "adamw", "lr": 1e-4, "weight_decay": 1e-4, "clip": 0.1},
    "deformable_detr": {"optimizer": "adamw", "lr": 2e-4, "weight_decay": 1e-4, "clip": 0.1},
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def lr_lambda_factory(total_steps, warmup_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress)) * 0.99 + 0.01
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["faster_rcnn", "detr", "deformable_detr"])
    ap.add_argument("--data", default="data/neudet")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--pretrained", default="coco", choices=["coco", "imagenet", "none"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--img-size", type=int, default=640)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--clip", type=float, default=None, help="gradient clipping max-norm (0 = off)")
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--train-fraction", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="mixed precision (faster on GPU)")
    ap.add_argument("--mlflow", action="store_true",
                    help="log to MLflow (local ./mlruns, or Azure ML if MLFLOW_TRACKING_URI is set)")
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    args = ap.parse_args()

    d = DEFAULTS[args.model]
    args.lr = args.lr if args.lr is not None else d["lr"]
    args.weight_decay = args.weight_decay if args.weight_decay is not None else d["weight_decay"]
    args.clip = args.clip if args.clip is not None else d["clip"]
    args.run_name = args.run_name or args.model
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.runs_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    train_ds = CocoDetection(args.data, "train", train=True, fraction=args.train_fraction, seed=args.seed)
    num_classes = len(train_ds.categories)
    args.num_classes = num_classes
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        collate_fn=collate_list, drop_last=True, persistent_workers=args.workers > 0)

    wrapper = build_model(args.model, num_classes, args.pretrained, args.img_size, device)
    n_params = count_params(wrapper.model)
    print(f"[{args.run_name}] {args.model}  params={n_params / 1e6:.2f}M  train images={len(train_ds)}  "
          f"device={device}")

    groups = wrapper.param_groups(args.lr)
    if d["optimizer"] == "sgd":
        opt = torch.optim.SGD(groups, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    else:
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(loader) if not args.max_steps else min(len(loader), args.max_steps)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda_factory(total, max(1, int(args.warmup_epochs * steps_per_epoch))))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device == "cuda")

    ml = None
    if args.mlflow:
        import mlflow
        ml = mlflow
        ml.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "defectlens-project3"))
        ml.start_run(run_name=args.run_name)
        ml.log_params({k: v for k, v in vars(args).items()})
        ml.log_param("num_params", n_params)

    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    history, best_map, step = [], -1.0, 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        wrapper.model.train()
        t0, sums, n = time.time(), {}, 0
        for i, (imgs, targets) in enumerate(loader):
            if args.max_steps and i >= args.max_steps:
                break
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                loss, parts = wrapper.loss(imgs, targets)
            if not torch.isfinite(loss):
                print(f"non-finite loss at step {step}, skipping batch"); opt.zero_grad(); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(wrapper.model.parameters(), args.clip)
            scaler.step(opt); scaler.update(); sched.step(); step += 1
            sums["loss"] = sums.get("loss", 0) + loss.item()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0) + v
            n += 1
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0}
        row.update({f"train_{k}": v / max(1, n) for k, v in sums.items()})

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m, _, _ = evaluate(wrapper, args.data, "val", args.batch_size, args.workers)
            row.update({"val_mAP": m["mAP"], "val_mAP50": m["mAP50"]})
            if m["mAP"] > best_map:
                best_map = m["mAP"]
                save_checkpoint(out / "best.pt", wrapper, vars(args), {"epoch": epoch, "val_mAP": best_map})
        history.append(row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        if ml:
            ml.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

    train_time = time.time() - t_start
    save_checkpoint(out / "last.pt", wrapper, vars(args), {"epoch": args.epochs})
    with open(out / "history.csv", "w", newline="") as f:
        keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(history)

    # final test evaluation with the best (val) checkpoint
    from models import load_checkpoint
    best, _ = load_checkpoint(out / "best.pt", device)
    m, misses, _ = evaluate(best, args.data, "test", args.batch_size, args.workers)
    print(m.pop("coco_summary"))
    m.update({"train_time_s": train_time, "num_params": n_params, "best_val_mAP": best_map,
              "peak_train_mem_GB": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None})
    (out / "test_metrics.json").write_text(json.dumps(m, indent=2))
    (out / "test_misses.json").write_text(json.dumps(misses, indent=2))
    print(f"TEST  mAP={m['mAP']:.4f}  mAP50={m['mAP50']:.4f}  meanIoU={m['mean_matched_IoU']:.3f}  "
          f"train_time={train_time / 60:.1f} min")
    if ml:
        ml.log_metrics({f"test_{k}": v for k, v in m.items() if isinstance(v, (int, float)) and v is not None})
        for f in out.iterdir():  # small files only; checkpoints stay local
            if f.suffix in (".json", ".csv"):
                ml.log_artifact(str(f), artifact_path="run")
        ml.end_run()


if __name__ == "__main__":
    main()
