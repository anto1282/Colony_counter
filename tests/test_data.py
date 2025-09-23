import torch
import os
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.cfg import get_cfg

def save_augmented_images():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load config as dict
    cfg = get_cfg("configs/train_custom.yaml")
    cfg_dict = vars(cfg) if not isinstance(cfg, dict) else cfg
    cfg_dict["data"] = "configs/data.yaml"
    cfg_dict["device"] = device
    cfg_dict["model"] = "models/pretrained/yolov9c.pt"  # must be set

    # Build trainer
    trainer = DetectionTrainer(overrides=cfg_dict)
    trainer.set_model_attributes()
    loader = trainer.get_dataloader("configs/data.yaml")

    out_dir = "augmented_samples"
    os.makedirs(out_dir, exist_ok=True)

    print("Saving augmented training samples with boxes...")

    N = 5  # number of batches to save
    for i, batch in enumerate(loader):
        if i >= N:
            break
        # This will save images with boxes drawn
        trainer.plot_training_samples(batch, ni=i)

    print("✅ Done! Samples saved in:", out_dir)


if __name__ == "__main__":
    save_augmented_images()
