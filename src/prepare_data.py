"""Convert the NEU-DET dataset (Pascal VOC XML) into COCO JSON files with a
fixed train / val / test split.

NEU-DET is distributed in several layouts (official zip, Kaggle mirrors, ...).
This script does not depend on the layout: it searches the raw folder
recursively for *.xml annotation files and matches each one with the image
that has the same file name stem.

Usage:
    python src/prepare_data.py --raw /path/to/NEU-DET --out data/neudet
"""
import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

# Canonical NEU-DET classes. Different mirrors spell some of them differently.
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
ALIASES = {
    "crazing": "crazing", "cr": "crazing",
    "inclusion": "inclusion", "in": "inclusion",
    "patches": "patches", "pa": "patches",
    "pitted_surface": "pitted_surface", "pitted-surface": "pitted_surface", "ps": "pitted_surface",
    "rolled-in_scale": "rolled-in_scale", "rolled_in_scale": "rolled-in_scale",
    "rolled-in-scale": "rolled-in_scale", "rs": "rolled-in_scale",
    "scratches": "scratches", "sc": "scratches",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_xml(path):
    root = ET.parse(path).getroot()
    objects = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower()
        if name not in ALIASES:
            raise ValueError(f"Unknown class '{name}' in {path}")
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        objects.append((ALIASES[name], x1, y1, x2, y2))
    return objects


def to_coco(items, out_img_dir):
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
    images, anns = [], []
    ann_id = 1
    for img_id, (img_path, objects) in enumerate(items, start=1):
        dst = out_img_dir / img_path.name
        shutil.copy2(img_path, dst)
        w, h = Image.open(img_path).size
        images.append({"id": img_id, "file_name": img_path.name, "width": w, "height": h})
        for name, x1, y1, x2, y2 in objects:
            # clip to image and convert to COCO xywh
            x1, y1 = max(0.0, x1 - 1), max(0.0, y1 - 1)  # VOC is 1-based
            x2, y2 = min(float(w), x2), min(float(h), y2)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                continue
            anns.append({"id": ann_id, "image_id": img_id, "category_id": CLASSES.index(name) + 1,
                         "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0})
            ann_id += 1
    return {"images": images, "annotations": anns, "categories": cats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder containing the downloaded NEU-DET data")
    ap.add_argument("--out", default="data/neudet")
    ap.add_argument("--split", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw)
    images = {p.stem: p for p in raw.rglob("*") if p.suffix.lower() in IMG_EXTS}
    items = []
    for xml in sorted(raw.rglob("*.xml")):
        if xml.stem not in images:
            print(f"[warn] no image for {xml.name}, skipped")
            continue
        objects = parse_xml(xml)
        if objects:
            items.append((images[xml.stem], objects))
    if not items:
        raise SystemExit(f"No annotated images found under {raw}")

    # Stratified split by the image's main defect class (NEU-DET has one class per image).
    by_class = {}
    for it in items:
        by_class.setdefault(it[1][0][0], []).append(it)
    rng = random.Random(args.seed)
    splits = {"train": [], "val": [], "test": []}
    for cls_items in by_class.values():
        rng.shuffle(cls_items)
        n = len(cls_items)
        n_tr, n_va = int(n * args.split[0]), int(n * args.split[1])
        splits["train"] += cls_items[:n_tr]
        splits["val"] += cls_items[n_tr:n_tr + n_va]
        splits["test"] += cls_items[n_tr + n_va:]

    out = Path(args.out)
    for name, its in splits.items():
        img_dir = out / name
        img_dir.mkdir(parents=True, exist_ok=True)
        coco = to_coco(sorted(its, key=lambda t: t[0].name), img_dir)
        (out / f"{name}.json").write_text(json.dumps(coco))
        counts = Counter(CLASSES[a["category_id"] - 1] for a in coco["annotations"])
        print(f"{name:5s}: {len(coco['images']):5d} images, {len(coco['annotations']):5d} boxes  {dict(counts)}")
    print(f"Done. COCO files written to {out}")


if __name__ == "__main__":
    main()
