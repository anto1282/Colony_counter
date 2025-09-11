import torch
from ultralytics import YOLO

def train():

    model_version = "c"
    # -------------------------------
    # 1️⃣ Setup device and model
    # -------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load YOLOv9c pretrained model
    model = YOLO(f"models/pretrained/yolov9{model_version}.pt")
    

    # Path to your dataset
    data_yaml = "configs/data.yaml"
    cfgFile = "configs/train_custom.yaml"
    
    # -------------------------------
    # 3️⃣ Train the model
    # -------------------------------
    print("\nStarting training...")
    results = model.train(
        data=data_yaml,
        cfg= cfgFile
    )

    print("Training complete!")


if __name__ == "__main__":
    train()
