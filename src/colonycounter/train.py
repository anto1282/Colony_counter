
def train():
    import torch
    from ultralytics import YOLO
    model_version = "c"
    # -------------------------------
    # 1️⃣ Setup device and model
    # -------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load YOLOv9c pretrained model
    model = YOLO(f"models/pretrained/yolov9{model_version}.pt")
    model.to(device)

    # Path to your dataset
    data_yaml = "/work3/s203557/AGAR_DATASET_NewLayout/data.yaml"

    # -------------------------------
    # 3️⃣ Train the model
    # -------------------------------
    print("\nStarting training...")
    results_train = model.train(
        data=data_yaml,
        epochs=20,
        imgsz=768,
        device=device,
        workers=12,         # number of CPU workers for data loading
        batch=24           # optional: adjust batch size depending on GPU memory
    )
    print("Training complete!")


if __name__ == "__main__":
    train()
