# YOLOv26 head ablation (3 architectures)

This experiment trains 3 YOLOv26n variants that differ only in the **head / detection scales** used.

## Models
- **Baseline**: `configs/model_cfg/yolov26n.yaml` (P2/P3/P4 Detect)
- **Small-object focused**: `configs/model_cfg/yolov26n_p2p3.yaml` (P2/P3 Detect)
- **Standard scales**: `configs/model_cfg/yolov26n_p3p4p5.yaml` (P3/P4/P5 Detect)

## Outputs
Runs are written under:
- `experiments/yolo26_heads/runs/<run_name>/`

## Initialization
All runs initialize from `models/pretrained/yolo26l.pt`.

## OOM notes
If you see `CUDA OutOfMemoryError in TaskAlignedAssigner`, use `configs/train_cfg/train_custom_oom.yaml` (batch reduced) instead of `configs/train_cfg/train_custom.yaml`.

## Run locally (sequential)
From repo root:

```bash
bash experiments/yolo26_heads/run_all_local.sh
```

## Run on LSF (3 separate jobs)
Submit all three:

```bash
bash experiments/yolo26_heads/submit_all_lsf.sh
```

Or submit individually:

```bash
bsub < experiments/yolo26_heads/lsf_yolo26l_p2p3p4.sh
bsub < experiments/yolo26_heads/lsf_yolo26l_p2p3.sh
bsub < experiments/yolo26_heads/lsf_yolo26l_p3p4p5.sh

## W&B logging (optional)
W&B is off by default. To enable it:

- Local: `ENABLE_WANDB=1 WANDB_MODE=offline bash experiments/yolo26_heads/run_all_local.sh`
- LSF: `ENABLE_WANDB=1 WANDB_PROJECT=colonycounter WANDB_MODE=online bash experiments/yolo26_heads/submit_all_lsf.sh`

If you use `WANDB_MODE=online`, make sure authentication is available (e.g. `WANDB_API_KEY` in the job environment or `wandb login` in the venv).

If jobs fail with a message about missing `wandb`, install it into the training environment (e.g. `source .colonyenv/bin/activate && pip install wandb`).
```
