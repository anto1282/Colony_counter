#!/bin/bash
### LSF options
#BSUB -q gpul40s
#BSUB -J yolo26l_p2p3p4
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 4:00
#BSUB -R "rusage[mem=15GB]"
#BSUB -o experiments/yolo26_heads/logs/yolo26l_p2p3p4_%J.out
#BSUB -e experiments/yolo26_heads/logs/yolo26l_p2p3p4_%J.err

set -euo pipefail

cd "${LS_SUBCWD:-$PWD}"

nvidia-smi
module load cuda/13.0.0
source .colonyenv/bin/activate

DATA_YAML="configs/data_cfg/cv5_folds/fold_1.yaml"
TRAIN_CFG="configs/train_cfg/train_bestHyper_p2p3p4.yaml"
PROJECT="experiments/yolo26_heads_bestHypers/runs"

# W&B defaults (override by exporting WANDB_PROJECT/WANDB_MODE/WANDB_GROUP)
WANDB_PROJECT_DEFAULT="yolo26_heads_bestHypers"
WANDB_MODE_DEFAULT="online"
WANDB_GROUP_DEFAULT="yolo_p2p3p4l_bestHyperParams_fold1"  
ENABLE_WANDB="1"

WANDB_ARGS=()
if [[ "${ENABLE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS+=(--wandb)
  WANDB_ARGS+=(--wandb_project "${WANDB_PROJECT:-$WANDB_PROJECT_DEFAULT}")
  WANDB_ARGS+=(--wandb_mode "${WANDB_MODE:-$WANDB_MODE_DEFAULT}")
  WANDB_ARGS+=(--wandb_group "${WANDB_GROUP:-$WANDB_GROUP_DEFAULT}")
fi

python -m src.yolov26_newArch.train "$DATA_YAML" "$TRAIN_CFG" \
  --model_cfg configs/model_cfg/yolov26l_p2p3p4l.yaml \
  --weights runs/detect/experiments/yolo26_heads/runs/yolov26l_baseline_p2p3p42/weights/yolo26l.pt \
  --proj_name "$PROJECT" --name "yolo26_p2p3p4l_bestHyperParams" \
  "${WANDB_ARGS[@]}"
