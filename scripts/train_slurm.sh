#!/bin/bash
# Slurm job script for a university GPU cluster.
# Edit the #SBATCH lines (partition, account, time) to match your cluster, then:
#     sbatch scripts/train_slurm.sh faster_rcnn
#     sbatch scripts/train_slurm.sh detr
# Extra arguments are passed to train.py, e.g.
#     sbatch scripts/train_slurm.sh detr --train-fraction 0.25 --run-name detr_frac25
#
#SBATCH --job-name=defectlens
#SBATCH --partition=gpu            # <-- your GPU partition name
#SBATCH --account=YOUR_ACCOUNT     # <-- your allocation / project account (delete if not needed)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
MODEL=${1:?usage: sbatch scripts/train_slurm.sh <faster_rcnn|detr|deformable_detr> [train.py args]}
shift

mkdir -p logs
# Load Python/CUDA the way your cluster expects, e.g.:
# module load python/3.11 cudatoolkit
# source ~/envs/defectlens/bin/activate     (or: conda activate defectlens)

nvidia-smi
python src/train.py --model "$MODEL" --amp --workers 8 "$@"
