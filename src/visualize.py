"""Qualitative figures for the report.

  predictions : ground truth vs. each model's detections on the same test images
  gradcam     : Grad-CAM on the ResNet-50 layer4 features (same method for both models)
  attention   : DETR decoder cross-attention of the top-scoring object query
  failures    : missed ground-truth boxes for each model

Usage:
    python src/visualize.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt --data data/neudet \
        --what predictions gradcam attention failures
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CocoDetection  # noqa: E402
from models import load_checkpoint  # noqa: E402

PRETTY = {"faster_rcnn": "Faster R-CNN (CNN)", "detr": "DETR (Transformer)",
          "deformable_detr": "Deformable DETR (Transformer)"}


def pick_images(ds, per_class=1, seed=0):
    """One (or more) test image per defect class, so every class is shown."""
    rng = np.random.default_rng(seed)
    by_cls = {}
    for idx, info in enumerate(ds.images):
        anns = ds.anns.get(info["id"], [])
        if anns:
            by_cls.setdefault(anns[0]["category_id"], []).append(idx)
    out = []
    for c in sorted(by_cls):
        out += list(rng.choice(by_cls[c], size=min(per_class, len(by_cls[c])), replace=False))
    return out


def draw_boxes(ax, img, boxes, labels, names, color, scores=None):
    ax.imshow(img, cmap="gray"); ax.axis("off")
    for i, (b, l) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = b
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.5))
        txt = names[int(l)] + (f" {scores[i]:.2f}" if scores is not None else "")
        ax.text(x1, max(0, y1 - 2), txt, color="white", fontsize=6,
                bbox=dict(facecolor=color, alpha=0.7, pad=0.5, lw=0))


def gt_boxes(ds, info):
    anns = ds.anns.get(info["id"], [])
    return ([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
             for a in anns], [a["category_id"] for a in anns])


@torch.no_grad()
def fig_predictions(models, ds, names, out, thr=0.5):
    idxs = pick_images(ds)
    cols = 1 + len(models)
    fig, axes = plt.subplots(len(idxs), cols, figsize=(2.4 * cols, 2.4 * len(idxs)))
    axes = np.atleast_2d(axes)
    for r, idx in enumerate(idxs):
        img, _ = ds[idx]
        info = ds.images[idx]
        b, l = gt_boxes(ds, info)
        draw_boxes(axes[r, 0], img, b, l, names, "tab:green")
        if r == 0:
            axes[r, 0].set_title("Ground truth", fontsize=9)
        for c, (w, run) in enumerate(models, start=1):
            p = w.predict([img])[0]
            k = p["scores"] >= thr
            draw_boxes(axes[r, c], img, p["boxes"][k].tolist(), p["labels"][k].tolist(), names,
                       "tab:red" if w.name == "faster_rcnn" else "tab:blue", p["scores"][k].tolist())
            if r == 0:
                axes[r, c].set_title(PRETTY.get(w.name, run), fontsize=9)
    plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
    print("saved", out)


def find_layer4(model):
    for n, m in model.named_modules():
        if n.endswith("layer4"):
            return m
    raise RuntimeError("no layer4 module found")


def top_score(w, img):
    """Differentiable confidence of the most confident detection."""
    if w.name == "faster_rcnn":
        import torchvision.transforms.functional as TF
        out = w.model([TF.to_tensor(img).to(w.device)])[0]
        return out["scores"][0] if len(out["scores"]) else None
    out = w.forward_raw([img])
    logits = out.logits[0]
    probs = logits.softmax(-1)[:, :-1] if w.name == "detr" else logits.sigmoid()
    return probs.max()


def gradcam(w, img):
    layer = find_layer4(w.model)
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    w.model.zero_grad()
    with torch.enable_grad():
        s = top_score(w, img)
        if s is None:
            h1.remove(); h2.remove(); return None
        s.backward()
    h1.remove(); h2.remove()
    a, g = acts["a"][0], grads["g"][0]
    cam = F.relu((g.mean(dim=(1, 2), keepdim=True) * a).sum(0))
    cam = F.interpolate(cam[None, None], size=(img.height, img.width), mode="bilinear")[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy()


@torch.no_grad()
def detr_attention(w, img):
    out = w.forward_raw([img], output_attentions=True)
    if not getattr(out, "cross_attentions", None):
        raise RuntimeError("this transformers version returned no attentions; try "
                           "pip install 'transformers<4.50' or load the model with attn_implementation='eager'")
    probs = out.logits[0].softmax(-1)[:, :-1]
    q = probs.max(-1).values.argmax().item()
    att = out.cross_attentions[-1][0].mean(0)[q]  # last decoder layer, mean over heads
    H, W = w._encode([img])["pixel_values"].shape[-2:]
    h, wd = math.ceil(H / 32), math.ceil(W / 32)
    if h * wd != att.numel():  # fall back to a square-ish factorisation
        h = int(round(math.sqrt(att.numel()))); wd = att.numel() // h
    att = att.reshape(1, 1, h, wd)
    att = F.interpolate(att, size=(img.height, img.width), mode="bilinear")[0, 0]
    return (att / att.max()).cpu().numpy()


def fig_heatmaps(models, ds, out, kind):
    idxs = pick_images(ds)
    use = [(w, r) for w, r in models if kind == "gradcam" or w.name == "detr"]
    if not use:
        print("no DETR model given, skipping attention figure"); return
    fig, axes = plt.subplots(len(idxs), 1 + len(use), figsize=(2.4 * (1 + len(use)), 2.4 * len(idxs)))
    axes = np.atleast_2d(axes)
    for r, idx in enumerate(idxs):
        img, _ = ds[idx]
        axes[r, 0].imshow(img); axes[r, 0].axis("off")
        if r == 0:
            axes[r, 0].set_title("Input", fontsize=9)
        for c, (w, run) in enumerate(use, start=1):
            hm = gradcam(w, img) if kind == "gradcam" else detr_attention(w, img)
            axes[r, c].imshow(img)
            if hm is not None:
                axes[r, c].imshow(hm, cmap="jet", alpha=0.45)
            axes[r, c].axis("off")
            if r == 0:
                label = PRETTY.get(w.name, run) + ("\nGrad-CAM" if kind == "gradcam" else "\ndecoder attention")
                axes[r, c].set_title(label, fontsize=8)
    plt.tight_layout(); plt.savefig(out, dpi=200); plt.close()
    print("saved", out)


@torch.no_grad()
def fig_failures(models, ds, names, out_dir, n=6, thr=0.5):
    id2idx = {info["id"]: i for i, info in enumerate(ds.images)}
    for w, run in models:
        f = Path("runs") / run / "test_misses.json"
        if not f.exists():
            print(f"{f} missing (run evaluate.py first)"); continue
        misses = json.loads(f.read_text())
        seen, picks = set(), []
        for m in sorted(misses, key=lambda m: m["best_iou"]):
            if m["image_id"] not in seen:
                seen.add(m["image_id"]); picks.append(m)
            if len(picks) == n:
                break
        if not picks:
            continue
        fig, axes = plt.subplots(1, len(picks), figsize=(2.4 * len(picks), 2.6))
        for ax, m in zip(np.atleast_1d(axes), picks):
            idx = id2idx[m["image_id"]]
            img, _ = ds[idx]
            b, l = gt_boxes(ds, ds.images[idx])
            draw_boxes(ax, img, b, l, names, "tab:green")
            p = w.predict([img])[0]
            k = p["scores"] >= thr
            draw_boxes(ax, img, p["boxes"][k].tolist(), p["labels"][k].tolist(), names, "tab:red",
                       p["scores"][k].tolist())
            ax.set_title(f"missed: {names[m['category_id']]}", fontsize=7)
        fig.suptitle(f"{PRETTY.get(w.name, run)} failure cases (green = GT, red = prediction)", fontsize=9)
        plt.tight_layout(); plt.savefig(out_dir / f"failures_{run}.png", dpi=200); plt.close()
        print("saved", out_dir / f"failures_{run}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--data", default="data/neudet")
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--what", nargs="+", default=["predictions", "gradcam", "attention", "failures"])
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ds = CocoDetection(args.data, "test")
    names = {c["id"]: c["name"] for c in ds.categories}
    models = [(load_checkpoint(c, device)[0], Path(c).parent.name) for c in args.ckpts]

    if "predictions" in args.what:
        fig_predictions(models, ds, names, out / "predictions.png")
    if "gradcam" in args.what:
        fig_heatmaps(models, ds, out / "gradcam.png", "gradcam")
    if "attention" in args.what:
        fig_heatmaps(models, ds, out / "detr_attention.png", "attention")
    if "failures" in args.what:
        fig_failures(models, ds, names, out)


if __name__ == "__main__":
    main()
