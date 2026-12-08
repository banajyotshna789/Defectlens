"""COCO-format detection dataset shared by both models.

Both models see exactly the same images, boxes and augmentation; only the
final batch formatting (collate) differs, because torchvision Faster R-CNN and
Hugging Face DETR expect different input formats.
"""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class CocoDetection(Dataset):
    def __init__(self, root, split, train=False, fraction=1.0, seed=0):
        root = Path(root)
        self.img_dir = root / split
        self.ann_file = root / f"{split}.json"
        coco = json.loads(self.ann_file.read_text())
        self.categories = coco["categories"]
        self.images = coco["images"]
        if fraction < 1.0:  # data-size experiment
            rng = random.Random(seed)
            self.images = rng.sample(self.images, max(1, int(len(self.images) * fraction)))
        self.anns = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        info = self.images[idx]
        img = Image.open(self.img_dir / info["file_name"]).convert("RGB")
        anns = [dict(a) for a in self.anns.get(info["id"], [])]
        w, h = img.size
        if self.train:
            # identical, simple augmentation for both models: random flips
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                for a in anns:
                    x, y, bw, bh = a["bbox"]
                    a["bbox"] = [w - x - bw, y, bw, bh]
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                for a in anns:
                    x, y, bw, bh = a["bbox"]
                    a["bbox"] = [x, h - y - bh, bw, bh]
        return img, {"image_id": info["id"], "annotations": anns}


def collate_list(batch):
    """Keep PIL images + targets as lists; each model wrapper formats them."""
    imgs, targets = zip(*batch)
    return list(imgs), list(targets)
