#!/usr/bin/env python3
"""
Crop YOLO predictions into a new dataset of small images.
"""

import os
import cv2
import argparse
from ultralytics import YOLO


def save_crops(img_path, boxes, out_dir, base_name):
    """
    Save cropped patches from image using predicted bounding boxes.

    Args:
        img_path (str): Path to the original image.
        boxes (ndarray): Array of shape (N,4) with xyxy boxes.
        out_dir (str): Directory to save cropped patches.
        base_name (str): Base name of the image (without extension).
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Could not read {img_path}")
        return

    os.makedirs(out_dir, exist_ok=True)

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        # clip to image boundaries
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img.shape[1], x2)
        y2 = min(img.shape[0], y2)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        out_path = os.path.join(out_dir, f"{base_name}_crop{i}.png")
        cv2.imwrite(out_path, crop)


def create_crop_dataset(model_path, img_dir, out_dir, conf=0.25, iou=0.5):
    """
    Run YOLO model on images and save cropped predictions as dataset.
    """
    model = YOLO(model_path)

    file_list = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
    from tqdm import tqdm
    
    pbar = tqdm(file_list, unit="img")
    for fname in pbar:
        img_path = os.path.join(img_dir, fname)
        preds = model.predict(img_path, conf=conf, iou=iou, verbose=False)
        pred_boxes = preds[0].boxes.xyxy.cpu().numpy()

        base_name = os.path.splitext(fname)[0]
        save_crops(img_path, pred_boxes, out_dir, base_name)

        pbar.set_description(f"{fname} | {len(pred_boxes)} crops")

    print(f"\n✅ Cropped dataset created in: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop YOLO predictions into a dataset")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained YOLO model (.pt)")
    parser.add_argument("--img_dir", type=str, required=True, help="Directory with input images")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save cropped results")
    parser.add_argument("--conf", type=float, default=0.1, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for NMS")
    args = parser.parse_args()

    create_crop_dataset(args.model_path, args.img_dir, args.out_dir, args.conf, args.iou)
