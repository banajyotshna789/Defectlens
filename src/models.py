"""Model wrappers with one common interface:

    wrapper.loss(images, targets)  -> (total_loss, {name: value})
    wrapper.predict(images)        -> [{"boxes" xyxy, "scores", "labels" (1..C)}] in original pixels
    wrapper.param_groups(lr)       -> optimizer parameter groups
    wrapper.model                  -> the underlying nn.Module

CNN model:         Faster R-CNN, ResNet-50 + FPN backbone (torchvision)
Transformer model: DETR, ResNet-50 backbone + transformer encoder-decoder (Hugging Face)
                   (Deformable DETR is available as an optional variant)
"""
import torch
import torchvision.transforms.functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# --------------------------------------------------------------------------- CNN
class FasterRCNN:
    name = "faster_rcnn"

    def __init__(self, num_classes, pretrained="coco", img_size=640, device="cpu"):
        self.pretrained = pretrained
        if pretrained == "coco":
            model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
        elif pretrained == "imagenet":
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone="DEFAULT")
        elif pretrained == "none":
            model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, trainable_backbone_layers=5)
        elif pretrained == "skeleton_frozen_bn":
            # empty architecture matching a pretrained run (frozen BatchNorm); weights loaded afterwards
            from torchvision.models import resnet50
            from torchvision.models.detection import FasterRCNN as TVFasterRCNN
            from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
            from torchvision.ops import FrozenBatchNorm2d
            backbone = _resnet_fpn_extractor(resnet50(norm_layer=FrozenBatchNorm2d), 3)
            model = TVFasterRCNN(backbone, num_classes=91)
        else:
            raise ValueError(pretrained)
        # replace the classification head: C defect classes + 1 background
        in_feats = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_feats, num_classes + 1)
        # same input resolution as DETR
        model.transform.min_size = (img_size,)
        model.transform.max_size = img_size
        # keep low-confidence boxes so mAP is computed over the full PR curve
        model.roi_heads.score_thresh = 0.001
        model.roi_heads.detections_per_img = 100
        self.model = model.to(device)
        self.device = device

    def _to_tensors(self, imgs):
        return [TF.to_tensor(im).to(self.device) for im in imgs]

    def loss(self, imgs, targets):
        tgts = []
        for t in targets:
            boxes = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in t["annotations"])]
            labels = [a["category_id"] for a in t["annotations"]]
            tgts.append({
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4).to(self.device),
                "labels": torch.tensor(labels, dtype=torch.int64).to(self.device),
            })
        loss_dict = self.model(self._to_tensors(imgs), tgts)
        return sum(loss_dict.values()), {k: v.item() for k, v in loss_dict.items()}

    def predict(self, imgs):
        out = self.model(self._to_tensors(imgs))
        return [{k: o[k].detach().cpu() for k in ("boxes", "scores", "labels")} for o in out]

    def param_groups(self, lr):
        return [{"params": [p for p in self.model.parameters() if p.requires_grad], "lr": lr}]


# ------------------------------------------------------------------- Transformer
class DETRFamily:
    """DETR (default) or Deformable DETR, both from Hugging Face transformers."""

    CKPTS = {"detr": "facebook/detr-resnet-50", "deformable_detr": "SenseTime/deformable-detr"}

    def __init__(self, num_classes, pretrained="coco", img_size=640, device="cpu", variant="detr",
                 hf_config=None):
        from transformers import (DeformableDetrConfig, DeformableDetrForObjectDetection,
                                  DeformableDetrImageProcessor, DetrConfig,
                                  DetrForObjectDetection, DetrImageProcessor)
        self.name = variant
        size = {"shortest_edge": img_size, "longest_edge": img_size}
        if variant == "detr":
            Model, Config, Proc = DetrForObjectDetection, DetrConfig, DetrImageProcessor
        elif variant == "deformable_detr":
            Model, Config, Proc = (DeformableDetrForObjectDetection, DeformableDetrConfig,
                                   DeformableDetrImageProcessor)
        else:
            raise ValueError(variant)
        self.processor = Proc(size=size, do_pad=True)
        id2label = {i: str(i) for i in range(num_classes)}
        if hf_config is not None:  # rebuilding from a saved checkpoint (weights loaded afterwards)
            cfg = Config.from_dict(hf_config)
            cfg.use_pretrained_backbone = False
            model = Model(cfg)
        elif pretrained == "coco":
            model = Model.from_pretrained(self.CKPTS[variant], num_labels=num_classes, id2label=id2label,
                                          label2id={v: k for k, v in id2label.items()},
                                          ignore_mismatched_sizes=True)
        else:
            cfg = Config(num_labels=num_classes, id2label=id2label,
                         label2id={v: k for k, v in id2label.items()},
                         use_timm_backbone=True, backbone="resnet50",
                         use_pretrained_backbone=(pretrained == "imagenet"))
            model = Model(cfg)
        self.model = model.to(device)
        self.device = device

    def _encode(self, imgs, targets=None):
        if targets is None:
            enc = self.processor(images=imgs, return_tensors="pt")
        else:
            anns = [{"image_id": t["image_id"],
                     "annotations": [{**a, "category_id": a["category_id"] - 1}  # HF labels are 0-based
                                     for a in t["annotations"]]} for t in targets]
            enc = self.processor(images=imgs, annotations=anns, return_tensors="pt")
        batch = {"pixel_values": enc["pixel_values"].to(self.device)}
        if "pixel_mask" in enc:
            batch["pixel_mask"] = enc["pixel_mask"].to(self.device)
        if targets is not None:
            batch["labels"] = [{k: v.to(self.device) for k, v in lab.items()} for lab in enc["labels"]]
        return batch

    def loss(self, imgs, targets):
        out = self.model(**self._encode(imgs, targets))
        return out.loss, {k: float(v) for k, v in out.loss_dict.items()}

    def forward_raw(self, imgs, **kw):
        return self.model(**self._encode(imgs), **kw)

    def postprocess(self, out, imgs):
        sizes = torch.tensor([[im.height, im.width] for im in imgs])
        kw = {"top_k": 100} if self.name == "deformable_detr" else {}
        res = self.processor.post_process_object_detection(out, threshold=0.0, target_sizes=sizes, **kw)
        return [{"boxes": r["boxes"].detach().cpu(), "scores": r["scores"].detach().cpu(),
                 "labels": r["labels"].detach().cpu() + 1} for r in res]

    def predict(self, imgs):
        return self.postprocess(self.forward_raw(imgs), imgs)

    def param_groups(self, lr, backbone_lr_ratio=0.1):
        bb, rest = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (bb if "backbone" in n else rest).append(p)
        return [{"params": rest, "lr": lr}, {"params": bb, "lr": lr * backbone_lr_ratio}]


def build_model(name, num_classes, pretrained="coco", img_size=640, device="cpu", hf_config=None):
    if name == "faster_rcnn":
        return FasterRCNN(num_classes, pretrained, img_size, device)
    if name in ("detr", "deformable_detr"):
        return DETRFamily(num_classes, pretrained, img_size, device, variant=name, hf_config=hf_config)
    raise ValueError(f"unknown model {name}")


def save_checkpoint(path, wrapper, args_dict, extra=None):
    ckpt = {"model_name": wrapper.name, "num_classes": args_dict["num_classes"],
            "img_size": args_dict["img_size"], "args": args_dict,
            "state_dict": wrapper.model.state_dict()}
    if hasattr(wrapper.model, "config"):
        ckpt["hf_config"] = wrapper.model.config.to_dict()
    if extra:
        ckpt.update(extra)
    torch.save(ckpt, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    pre = "none"
    if ckpt["model_name"] == "faster_rcnn" and ckpt["args"].get("pretrained", "coco") != "none":
        pre = "skeleton_frozen_bn"
    wrapper = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=pre,
                          img_size=ckpt["img_size"], device=device, hf_config=ckpt.get("hf_config"))
    wrapper.model.load_state_dict(ckpt["state_dict"])
    wrapper.model.eval()
    return wrapper, ckpt


def count_params(module):
    total = sum(p.numel() for p in module.parameters())
    return total
