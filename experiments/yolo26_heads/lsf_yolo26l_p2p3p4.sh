#!/bin/bash
### LSF options
#BSUB -q gpul40s
#BSUB -J yolo26l_p2p3p4
#BSUB -n 12
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 8:00
#BSUB -R "rusage[mem=32GB]"
#BSUB -o experiments/yolo26_heads/logs/yolo26l_p2p3p4_%J.out
#BSUB -e experiments/yolo26_heads/logs/yolo26l_p2p3p4_%J.err

set -euo pipefail

cd "${LS_SUBCWD:-$PWD}"

nvidia-smi
module load cuda/13.0.0
source .colonyenv/bin/activate

DATA_YAML="configs/data_cfg/data.yaml"
TRAIN_CFG="configs/train_cfg/train_custom_oom.yaml"
PROJECT="experiments/yolo26_heads/runs"

WANDB_ARGS=()
if [[ "${ENABLE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS+=(--wandb)
  WANDB_ARGS+=(--wandb_project "${WANDB_PROJECT:-colonycounter}")
  WANDB_ARGS+=(--wandb_mode "${WANDB_MODE:-online}")
  WANDB_ARGS+=(--wandb_group "${WANDB_GROUP:-yolo26_heads}")
fi

python -m src.yolov26_newArch.train "$DATA_YAML" "$TRAIN_CFG" \
  --model_cfg configs/model_cfg/yolov26l_p2p3p4l.yaml \
  --weights models/pretrained/yolo26l.pt \
  --proj_name "$PROJECT" --name "yolov26l_baseline_p2p3p4" \
  "${WANDB_ARGS[@]}" --resume "runs/detect/experiments/yolo26_heads/runs/yolov26l_baseline_p2p3p42/weights/last.pt"
