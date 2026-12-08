#!/bin/bash
# Run the whole pipeline on one GPU machine (no scheduler).
# Main comparison first; optional experiments after it.
#     bash scripts/run_all.sh            # main comparison only
#     bash scripts/run_all.sh --extras   # + data-size and from-scratch experiments
set -euo pipefail
EPOCHS=${EPOCHS:-50}

python src/train.py --model faster_rcnn --epochs "$EPOCHS" --amp
python src/train.py --model detr        --epochs "$EPOCHS" --amp

if [[ "${1:-}" == "--extras" ]]; then
  for f in 0.25 0.5; do
    python src/train.py --model faster_rcnn --epochs "$EPOCHS" --amp --train-fraction $f --run-name frcnn_frac${f/./}
    python src/train.py --model detr        --epochs "$EPOCHS" --amp --train-fraction $f --run-name detr_frac${f/./}
  done
  python src/train.py --model faster_rcnn --epochs "$EPOCHS" --amp --pretrained imagenet --run-name frcnn_imagenet
  python src/train.py --model detr        --epochs "$EPOCHS" --amp --pretrained imagenet --run-name detr_imagenet
fi

python src/benchmark.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt
python src/visualize.py --ckpts runs/faster_rcnn/best.pt runs/detr/best.pt
python src/compare.py
echo "All done. Tables in report/tables, figures in report/figures."
