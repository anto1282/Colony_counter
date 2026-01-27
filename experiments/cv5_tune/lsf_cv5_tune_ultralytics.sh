#!/bin/bash
### LSF options
#BSUB -q gpul40s
#BSUB -J cv5_tune_ultralytics
#BSUB -n 12
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 12:00
#BSUB -R "rusage[mem=64GB]"
#BSUB -o experiments/cv5_tune/logs/cv5_tune_ultralytics_%J.out
#BSUB -e experiments/cv5_tune/logs/cv5_tune_ultralytics_%J.err

set -euo pipefail

cd "${LS_SUBCWD:-$PWD}"

nvidia-smi
module load cuda/13.0.0
source .colonyenv/bin/activate

DATA_ROOT="data/own_data/"
FOLDS=5
FOLD_PREFIX="fold_"
FOLD_YAMLS_DIR="configs/data_cfg/cv5_folds"
TRAIN_CFG="configs/train_cfg/train_custom.yaml"
WEIGHTS="runs/detect/experiments/yolo26_heads/runs/yolov26l_baseline_p2p3p42/weights/yolo26l.pt"
PROJECT="results/cv5_tune"

TUNE_ITERATIONS=20
TUNE_EPOCHS=""
TRAIN_EPOCHS=""
IMGSZ=1024
BATCH=""
DEVICE="cuda"
SEED=0
NAMES="colony"
NC=""

export WANDB_PROJECT="${WANDB_PROJECT:-cv5_tune_ultralytics}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"

ARGS=(
  --data-root "$DATA_ROOT"
  --folds "$FOLDS"
  --fold-prefix "$FOLD_PREFIX"
  --fold-yamls-dir "$FOLD_YAMLS_DIR"
  --train-cfg "$TRAIN_CFG"
  --weights "$WEIGHTS"
  --project "$PROJECT"
  --tune-iterations "$TUNE_ITERATIONS"
  --imgsz "$IMGSZ"
  --device "$DEVICE"
  --seed "$SEED"
  --names "$NAMES"
)

if [[ -n "$TUNE_EPOCHS" ]]; then
  ARGS+=(--tune-epochs "$TUNE_EPOCHS")
fi
if [[ -n "$TRAIN_EPOCHS" ]]; then
  ARGS+=(--train-epochs "$TRAIN_EPOCHS")
fi
if [[ -n "$BATCH" ]]; then
  ARGS+=(--batch "$BATCH")
fi
if [[ -n "$NC" ]]; then
  ARGS+=(--nc "$NC")
fi
if [[ -n "$WANDB_ENTITY" ]]; then
  export WANDB_ENTITY
fi

python scripts/cv5_tune_ultralytics.py "${ARGS[@]}"
