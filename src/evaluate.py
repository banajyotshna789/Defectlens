"""Evaluation: COCO mAP (built on IoU thresholds), per-class AP, and mean IoU
of matched boxes.

Usage:
    python src/evaluate.py --ckpt runs/faster_rcnn/best.pt --data data/neudet --split test
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from dataset import CocoDetection, collate_list


@torch.no_grad()
def run_inference(wrapper, dataset, batch_size=8, num_workers=2):
    wrapper.model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=collate_list)
    dets, raw = [], {}
    for imgs, targets in loader:
        for t, p in zip(targets, wrapper.predict(imgs)):
            raw[t["image_id"]] = p
            for (x1, y1, x2, y2), s, l in zip(p["boxes"].tolist(), p["scores"].tolist(), p["labels"].tolist()):
                dets.append({"image_id": t["image_id"], "category_id": int(l),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return dets, raw


def coco_metrics(ann_file, dets, image_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(ann_file))
    if not dets:
        return {"mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0, "per_class": {}}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    if image_ids is not None:
        ev.params.imgIds = sorted(image_ids)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    m = {"mAP": s[0], "mAP50": s[1], "mAP75": s[2], "mAP_small": s[3], "mAP_medium": s[4],
         "mAP_large": s[5], "AR100": s[8], "coco_summary": buf.getvalue()}
    # per-class AP. precision: [T(iou thr), R(recall), K(class), A(area), M(maxdets)]
    prec = ev.eval["precision"]
    per = {}
    for k, cid in enumerate(ev.params.catIds):
        name = gt.loadCats(cid)[0]["name"]
        p_all = prec[:, :, k, 0, -1]
        p_50 = prec[0, :, k, 0, -1]
        per[name] = {"AP": float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else float("nan"),
                     "AP50": float(np.mean(p_50[p_50 > -1])) if (p_50 > -1).any() else float("nan")}
    m["per_class"] = per
    return m


def matched_iou_stats(dataset, raw_preds, score_thr=0.5, iou_thr=0.5):
    """For every ground-truth box: best IoU with a same-class prediction (score >= thr).
    Returns mean IoU of matched GT boxes, recall at IoU>=iou_thr, and the list of misses."""
    ious, misses, n_gt = [], [], 0
    for info in dataset.images:
        iid = info["id"]
        gts = dataset.anns.get(iid, [])
        p = raw_preds[iid]
        keep = p["scores"] >= score_thr
        pb, pl = p["boxes"][keep], p["labels"][keep]
        for a in gts:
            n_gt += 1
            x, y, w, h = a["bbox"]
            g = torch.tensor([[x, y, x + w, y + h]])
            same = pb[pl == a["category_id"]]
            best = box_iou(g, same).max().item() if len(same) else 0.0
            if best >= iou_thr:
                ious.append(best)
            else:
                misses.append({"image_id": iid, "file_name": info["file_name"],
                               "category_id": a["category_id"], "best_iou": best})
    return {"mean_matched_IoU": float(np.mean(ious)) if ious else 0.0,
            "recall@IoU0.5_score0.5": len(ious) / max(1, n_gt), "num_gt": n_gt}, misses


def evaluate(wrapper, data_root, split="test", batch_size=8, num_workers=2):
    ds = CocoDetection(data_root, split, train=False)
    dets, raw = run_inference(wrapper, ds, batch_size, num_workers)
    m = coco_metrics(ds.ann_file, dets, [im["id"] for im in ds.images])
    iou_stats, misses = matched_iou_stats(ds, raw)
    m.update(iou_stats)
    return m, misses, dets


def main():
    from models import load_checkpoint
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/neudet")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wrapper, _ = load_checkpoint(args.ckpt, device)
    m, misses, dets = evaluate(wrapper, args.data, args.split, args.batch_size, args.workers)
    out_dir = Path(args.ckpt).parent
    summary = m.pop("coco_summary")
    print(summary)
    print(json.dumps({k: v for k, v in m.items() if k != "per_class"}, indent=2))
    for c, v in m["per_class"].items():
        print(f"  {c:16s} AP={v['AP']:.3f}  AP50={v['AP50']:.3f}")
    (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(m, indent=2))
    (out_dir / f"{args.split}_misses.json").write_text(json.dumps(misses, indent=2))
    (out_dir / f"{args.split}_detections.json").write_text(json.dumps(dets))
    print(f"Saved metrics to {out_dir}/{args.split}_metrics.json")


if __name__ == "__main__":
    main()
