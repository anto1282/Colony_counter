#!/usr/bin/env bash
set -euo pipefail

DATA_YAML="configs/data_cfg/data.yaml"
TRAIN_CFG="configs/train_cfg/train_custom.yaml"
PROJECT="experiments/yolo26_heads/runs"

WANDB_ARGS=()
if [[ "${ENABLE_WANDB:-0}" == "1" ]]; then
  WANDB_ARGS+=(--wandb)
  WANDB_ARGS+=(--wandb_project "${WANDB_PROJECT:-colonycounter}")
  WANDB_ARGS+=(--wandb_mode "${WANDB_MODE:-offline}")
  WANDB_ARGS+=(--wandb_group "${WANDB_GROUP:-yolo26_heads}")
fi

python -m src.yolov26_newArch.train "$DATA_YAML" "$TRAIN_CFG" \
  --model_cfg configs/model_cfg/yolov26n.yaml \
  --weights models/pretrained/yolo26l.pt \
  --proj_name "$PROJECT" --name "yolov26n_baseline_p2p3p4" \
  "${WANDB_ARGS[@]}"

python -m src.yolov26_newArch.train "$DATA_YAML" "$TRAIN_CFG" \
  --model_cfg configs/model_cfg/yolov26n_p2p3.yaml \
  --weights models/pretrained/yolo26l.pt \
  --proj_name "$PROJECT" --name "yolov26n_p2p3" \
  "${WANDB_ARGS[@]}"

python -m src.yolov26_newArch.train "$DATA_YAML" "$TRAIN_CFG" \
  --model_cfg configs/model_cfg/yolov26n_p3p4p5.yaml \
  --weights models/pretrained/yolo26l.pt \
  --proj_name "$PROJECT" --name "yolov26n_p3p4p5" \
  "${WANDB_ARGS[@]}"
