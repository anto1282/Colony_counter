import argparse
import torch
from ultralytics import YOLO

def train(data_yaml, cfgFile, resume=None, proj_name = None,name =None ):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if resume:
        print(f"Loading checkpoint: {resume}")
        model = YOLO(resume)
    else:
        print("Loading pretrained model")
        model = YOLO("models/pretrained/yolov9c.pt")

    print("\nStarting training...")
    results = model.train(
        data=data_yaml,
        cfg=cfgFile,
        name = name,
        project= proj_name,
        resume = True
    )
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_yaml", type=str, help="Path to dataset yaml")
    parser.add_argument("cfgFile", type=str, help="Path to train config")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--proj_name", type=str, default=None, help="Name of the project")
    parser.add_argument("--name", type=str, default=None, help="Name of the run, i.e. what folder results will be in")


    args = parser.parse_args()

    train(args.data_yaml, args.cfgFile, args.resume, args.proj_name,args.name)
