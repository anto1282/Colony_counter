#!/bin/bash
### LSF options
#BSUB -q gpul40s
#BSUB -J cv5_tune_ultralytics
#BSUB -n 6
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 12:00
#BSUB -R "rusage[mem=24GB]"
#BSUB -o experiments/cv5_tune/logs/cv5_tune_ultralytics_%J.out
#BSUB -e experiments/cv5_tune/logs/cv5_tune_ultralytics_%J.err

set -euo pipefail

cd "${LS_SUBCWD:-$PWD}"

nvidia-smi
module load cuda/13.0.0
source .colonyenv/bin/activate

DATA_ROOT="data/own_data/"
FOLDS=1
FOLD_PREFIX="fold_"
FOLD_YAMLS_DIR="configs/data_cfg/cv5_folds"
TRAIN_CFG="configs/train_cfg/train_custom.yaml"
WEIGHTS="runs/detect/experiments/yolo26_heads/runs/yolov26l_p2p3/weights/yolo_p2p3_26l.pt"
PROJECT="results/cv5_tune/yolov26l_ultralytics"

TUNE_ITERATIONS=20
TUNE_EPOCHS=40
TRAIN_EPOCHS=100
IMGSZ=1024
BATCH=6
DEVICE="cuda"
SEED=0
NAMES="colony"
NC=1

export WANDB_PROJECT="${WANDB_PROJECT:-cv5_tune_ultralytics}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_GROUP="${WANDB_GROUP:-}"
export WANDB_NAME="${WANDB_NAME:-}"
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
  --wandb_project "$WANDB_PROJECT"
  --wandb_mode "$WANDB_MODE"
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
if [[ -n "$WANDB_GROUP" ]]; then
  ARGS+=(--wandb_group "$WANDB_GROUP")
fi
if [[ -n "$WANDB_NAME" ]]; then
  ARGS+=(--wandb_name "$WANDB_NAME")
fi
if [[ -n "$WANDB_ENTITY" ]]; then
  ARGS+=(--wandb_entity "$WANDB_ENTITY")
fi

python scripts/cv5_tune_ultralytics.py "${ARGS[@]}"
