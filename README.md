# Project 3 — CNN vs. Transformer for Steel Surface Defect Detection

CSCI-B 657 Computer Vision, Fall 2026 · Banajyotshna Devi

**Task:** object detection on the NEU-DET steel surface defect dataset (6 classes).
**CNN model:** Faster R-CNN, ResNet-50 + FPN backbone (two-stage, anchor-based, NMS).
**Transformer model:** DETR, ResNet-50 backbone + 6-layer transformer encoder/decoder (set prediction, Hungarian matching, no anchors, no NMS).

Both models use the **same ResNet-50 backbone, input size, data split, augmentation, epochs and evaluation code**, so differences in the results come from the detection architecture (region proposals + RoI heads vs. attention + object queries).

---

## 1. Setup

Python 3.10+ and a CUDA GPU are recommended (CPU works for evaluation, but is too slow for training).

```bash
python -m venv .venv && source .venv/bin/activate      # or a conda env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install -r requirements.txt
```

The first run downloads the COCO-pretrained weights (torchvision Faster R-CNN, `facebook/detr-resnet-50` from Hugging Face). If your GPU nodes have no internet, run one short command on the login node first so the weights are cached:

```bash
python -c "import sys; sys.path.insert(0,'src'); from models import build_model; build_model('faster_rcnn',6); build_model('detr',6)"
```

## 2. Data

1. Download **NEU-DET** (NEU surface defect database, detection version; 1,800 grayscale 200×200 images, 300 per class, Pascal VOC XML boxes). It is available from the NEU authors' page and several Kaggle mirrors (e.g. search "NEU surface defect detection").
2. Unzip it anywhere, then convert to COCO format with a fixed, class-stratified 70 / 15 / 15 split:

```bash
python src/prepare_data.py --raw /path/to/NEU-DET --out data/neudet
```

The script finds every `*.xml` file and its matching image recursively, so the folder layout of the download does not matter. Output:

```
data/neudet/{train,val,test}/   images
data/neudet/{train,val,test}.json   COCO annotations
```

## 3. Train

```bash
python src/train.py --model faster_rcnn --epochs 50 --amp
python src/train.py --model detr        --epochs 50 --amp
```

Each run writes to `runs/<run-name>/`: `best.pt` (best validation mAP), `last.pt`, `history.csv`, `args.json`, and after training `test_metrics.json` (evaluated with the best checkpoint) and `test_misses.json`.

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 50 | same budget for both models |
| `--img-size` | 640 | images resized to 640×640 for both models |
| `--batch-size` | 8 | |
| `--pretrained` | `coco` | `coco` (full detector), `imagenet` (backbone only), `none` (scratch) |
| `--train-fraction` | 1.0 | data-size experiment, e.g. `0.25` |
| `--amp` | off | mixed precision (recommended on GPU) |
| `--mlflow` | off | log params/metrics to MLflow (`./mlruns`) |
| `--lr`, `--weight-decay`, `--clip` | per model | Faster R-CNN: SGD 0.01, wd 1e-4. DETR: AdamW 1e-4 (backbone 1e-5), wd 1e-4, grad-clip 0.1 |

Both models use the same LR schedule shape (1 epoch linear warm-up, then cosine decay).

**On a Slurm cluster:** edit the `#SBATCH` lines in `scripts/train_slurm.sh` (partition, account, time), then

```bash
sbatch scripts/train_slurm.sh faster_rcnn
sbatch scripts/train_slurm.sh detr
```

**Everything in one go (single GPU machine):** `bash scripts/run_all.sh` (add `--extras` for the data-size and ImageNet-only experiments).

Quick sanity check before a long run (a few steps, 1 epoch):

```bash
python src/train.py --model detr --epochs 1 --max-steps 5 --eval-every 1 --run-name debug
```

## 4. Evaluate, benchmark, visualize, tabulate

```bash
# re-evaluate a checkpoint on the test split (also done automatically after training)
python src/evaluate.py --ckpt runs/detr/best.pt --split test

# efficiency: params, GFLOPs, latency/FPS, peak inference memory (batch size 1)
python src/benchmark.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt

# qualitative figures -> report/figures/
python src/visualize.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt

# LaTeX tables, training curves, data-fraction plot, results/summary.md
python src/compare.py
```

### Metrics
* **IoU** = area of intersection / area of union between a predicted and a ground-truth box.
* **mAP@[.5:.95]** (COCO primary metric), **mAP@0.5**, **mAP@0.75**, AP for small objects, per-class AP — via `pycocotools`.
* **Mean matched IoU** and **recall** at IoU ≥ 0.5 / score ≥ 0.5 — how tightly the boxes fit.
* **Efficiency** — parameters, GFLOPs per image (`torch.utils.flop_counter`), latency and FPS, peak GPU memory, training time.

### Figures (`report/figures/`)
| File | Content |
|---|---|
| `predictions.png` | ground truth vs. Faster R-CNN vs. DETR, one test image per class |
| `gradcam.png` | Grad-CAM on ResNet-50 `layer4` for both models (same method → fair comparison) |
| `detr_attention.png` | DETR last-decoder-layer cross-attention of the most confident object query |
| `failures_<run>.png` | missed defects for each model |
| `curves.png` | training loss and validation mAP vs. epoch |
| `data_fraction.png` | test mAP vs. % training data (if the extra runs were done) |

## 5. Report

`report/report.tex` already contains the architecture descriptions, and pulls in the tables from `report/tables/` and the figures from `report/figures/` automatically. After running `compare.py` and `visualize.py`, fill in the discussion paragraphs marked `TODO` and compile:

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

(or upload the `report/` folder to Overleaf).

## 6. Code structure

```
src/prepare_data.py   NEU-DET (VOC XML) -> COCO JSON, stratified split
src/dataset.py        shared dataset + augmentation (random horizontal/vertical flips)
src/models.py         Faster R-CNN and DETR wrappers with one interface; checkpoint save/load
src/train.py          unified training loop (AMP, grad clipping, cosine LR, best-checkpoint on val mAP)
src/evaluate.py       COCO mAP, per-class AP, matched IoU, misses
src/benchmark.py      params / FLOPs / latency / memory
src/visualize.py      predictions, Grad-CAM, DETR attention, failure cases
src/compare.py        LaTeX tables + plots from all runs
scripts/              Slurm job script, run-everything script
report/report.tex     LaTeX report
```

## 7. Optional: Deformable DETR

The lecture lists Deformable DETR as a DETR variant that converges faster and handles small objects better. It is supported with the same interface:

```bash
python src/train.py --model deformable_detr --epochs 50 --amp
```

## 8. Known limitations
* DETR is known to converge slowly; with an equal 50-epoch budget it may not be fully converged. Report both models at the same budget (fair comparison), and optionally one longer DETR run.
* Grad-CAM for detectors explains only the single most confident detection per image.
* Latency numbers depend on the GPU; compare models only on the same machine.
* If DETR shows `non-finite loss` messages with `--amp`, re-run DETR without `--amp` (and say so in the report).

## 9. Run the debug check first
Before any long job, run the 5-step debug command in section 3 for **both** models
(`--run-name debug_frcnn` / `--run-name debug_detr`), then
`python src/visualize.py --ckpts runs/debug_frcnn/best.pt runs/debug_detr/best.pt --what predictions gradcam attention`
— it catches environment problems
(missing packages, weights download, CUDA) in about a minute.
