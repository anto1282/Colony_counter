import argparse
import torch
from ultralytics import YOLO


def evaluate(model_path, data_yaml, split="val", proj_name=None, name=None, imgsz=640, batch=16, device=None):
    # Select device
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load trained model
    print(f"Loading model from {model_path}")
    model = YOLO(model_path)

    # Run evaluation
    print("\nStarting evaluation...")
    results = model.val(
        data=data_yaml,
        split=split,        # "val", "test", or "train"
        imgsz=imgsz,
        batch=batch,
        project=proj_name,
        name=name,
        device=device,
    )

    print("Evaluation complete!")
    print(results)  # results object with metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO model.")
    parser.add_argument("model_path", type=str, help="Path to trained YOLO weights (e.g. runs/train/exp/weights/best.pt)")
    parser.add_argument("data_yaml", type=str, help="Path to dataset yaml")
    parser.add_argument("--split", type=str, default="val", help="Dataset split to evaluate on (val/test/train)")
    parser.add_argument("--proj_name", type=str, default="eval_runs", help="Project name for saving results")
    parser.add_argument("--name", type=str, default=None, help="Name of evaluation run folder")
    parser.add_argument("--imgsz", type=int, default=768, help="Image size for inference")
    parser.add_argument("--batch", type=int, default=32, help="Batch size for evaluation")
    parser.add_argument("--device", type=str, default=None, help="Device to run on (cpu, cuda, or cuda:0)")

    args = parser.parse_args()

    evaluate(
        args.model_path,
        args.data_yaml,
        split=args.split,
        proj_name=args.proj_name,
        name=args.name,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
