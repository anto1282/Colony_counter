import argparse
import os
from typing import Optional
import torch
from ultralytics import YOLO


def _configure_ultralytics_wandb(
    enabled: bool,
    wandb_project: Optional[str],
    wandb_entity: Optional[str],
    wandb_name: Optional[str],
    wandb_group: Optional[str],
    wandb_tags: Optional[str],
    wandb_mode: Optional[str],
):
    """Enable Ultralytics built-in W&B logging.

    Ultralytics integrates with W&B via callbacks. When enabled, it will attempt to
    import `wandb` and start a run. We configure via Ultralytics `settings` and
    standard WANDB_* environment variables.
    """

    if not enabled:
        return

    # Fail fast if explicitly enabled but dependency is missing.
    # (Ultralytics will otherwise error later during training callbacks.)
    try:
        import wandb  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "W&B logging was enabled (--wandb) but the 'wandb' package is not installed. "
            "Install it (e.g. 'pip install wandb') or rerun without --wandb."
        ) from exc

    try:
        from ultralytics import settings
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Failed to import ultralytics settings; cannot enable W&B logging") from exc

    # Turn integration on.
    settings.update({"wandb": True})

    # These are standard W&B env vars that wandb.init() honors.
    if wandb_mode:
        os.environ.setdefault("WANDB_MODE", wandb_mode)  # online|offline|disabled
    if wandb_project:
        os.environ.setdefault("WANDB_PROJECT", wandb_project)
    if wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", wandb_entity)
    if wandb_name:
        os.environ.setdefault("WANDB_NAME", wandb_name)
    if wandb_group:
        os.environ.setdefault("WANDB_RUN_GROUP", wandb_group)
    if wandb_tags:
        os.environ.setdefault("WANDB_TAGS", wandb_tags)

def train(data_yaml, cfgFile, model_cfg=None, weights=None, resume=None, proj_name=None, name=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if resume:
        print(f"Loading checkpoint: {resume}")
        model = YOLO(resume)
        run_mode = "resume"
    else:
        if not model_cfg:
            raise ValueError("model_cfg must be provided when not resuming and no weights are provided")
        print(f"Building model from config: {model_cfg}")
        model = YOLO(model_cfg)
        if weights:
            print(f"Loading pretrained weights: {weights}")
            model = model.load(weights)
            run_mode = "config+weights"
        else:
            run_mode = "config"


    print("\nStarting training...")
    train_kwargs = {
        "data": data_yaml,
        "cfg": cfgFile,
        "project": proj_name,
        "name": name,
    }
    if run_mode == "config":
        train_kwargs["pretrained"] = False
    elif run_mode == "resume":
        train_kwargs["resume"] = True

    model.train(**train_kwargs)
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_yaml", type=str, help="Path to dataset yaml")
    parser.add_argument("cfgFile", type=str, help="Path to train config")
    parser.add_argument("--model_cfg", type=str, default=None, help="Path to model architecture yaml (e.g. configs/model_cfg/yolov26n.yaml)")
    parser.add_argument("--weights", type=str, default=None, help="Path to pretrained weights (.pt). Ignored if --resume is set")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--proj_name", type=str, default=None, help="Name of the project")
    parser.add_argument("--name", type=str, default=None, help="Name of the run, i.e. what folder results will be in")

    # Weights & Biases (Ultralytics built-in integration)
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging via Ultralytics")
    parser.add_argument("--wandb_project", type=str, default=None, help="W&B project (defaults to env WANDB_PROJECT if set)")
    parser.add_argument("--wandb_entity", type=str, default=None, help="W&B entity/team (optional)")
    parser.add_argument("--wandb_name", type=str, default=None, help="W&B run name (defaults to --name if not set)")
    parser.add_argument("--wandb_group", type=str, default=None, help="W&B run group (optional)")
    parser.add_argument("--wandb_tags", type=str, default=None, help="Comma-separated W&B tags (optional)")
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="W&B mode (online/offline/disabled)",
    )


    args = parser.parse_args()

    _configure_ultralytics_wandb(
        enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_name=args.wandb_name or args.name,
        wandb_group=args.wandb_group,
        wandb_tags=args.wandb_tags,
        wandb_mode=args.wandb_mode,
    )

    train(args.data_yaml, args.cfgFile, args.model_cfg, args.weights, args.resume, args.proj_name, args.name)
