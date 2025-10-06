#!/usr/bin/env python3
"""
Evaluate YOLO model with different NMS IoU thresholds.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import csv
from ultralytics import YOLO
import cv2
from tqdm import tqdm
import random



def merge_boxes_keep_highest(boxes, scores, iou_thresh=0.85):
    """
    Merge overlapping boxes after NMS, keeping the highest confidence score.
    boxes: numpy array of shape (N,4)
    scores: numpy array of shape (N,)
    Returns merged boxes and scores.
    """
    boxes = boxes.copy()
    scores = scores.copy()
    merged_boxes = []
    merged_scores = []

    while len(boxes) > 0:
        # Take the box with the highest score
        idx = np.argmax(scores)
        base_box = boxes[idx]
        base_score = scores[idx]
        to_merge_idx = [idx]

        # Check IoU with all other boxes
        for i in range(len(boxes)):
            if i != idx:
                x1 = max(base_box[0], boxes[i][0])
                y1 = max(base_box[1], boxes[i][1])
                x2 = min(base_box[2], boxes[i][2])
                y2 = min(base_box[3], boxes[i][3])
                inter_area = max(0, x2 - x1) * max(0, y2 - y1)
                box_area = (base_box[2]-base_box[0])*(base_box[3]-base_box[1]) + \
                           (boxes[i][2]-boxes[i][0])*(boxes[i][3]-boxes[i][1]) - inter_area
                iou = inter_area / box_area if box_area > 0 else 0
                if iou > iou_thresh:
                    to_merge_idx.append(i)

        # Average coordinates of all boxes to merge
        merged_x1 = np.mean([boxes[i][0] for i in to_merge_idx])
        merged_y1 = np.mean([boxes[i][1] for i in to_merge_idx])
        merged_x2 = np.mean([boxes[i][2] for i in to_merge_idx])
        merged_y2 = np.mean([boxes[i][3] for i in to_merge_idx])

        merged_boxes.append([merged_x1, merged_y1, merged_x2, merged_y2])
        merged_scores.append(base_score)  # keep highest score

        # Remove merged boxes
        mask = np.ones(len(boxes), dtype=bool)
        mask[to_merge_idx] = False
        boxes = boxes[mask]
        scores = scores[mask]

    return np.array(merged_boxes), np.array(merged_scores)


def load_yolo_count(label_path):
    with open(label_path, "r") as f:
        return len(f.readlines())

def evaluate_yolo_with_iou(model, img_dir, label_dir, iou_val, conf=0.05, sample_fraction=1, seed=42):
    # List all images
    file_list = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]

    # Randomly sample 20% of images
    random.seed(seed)
    sample_size = max(1, int(len(file_list) * sample_fraction))
    file_list = random.sample(file_list, sample_size)

    results = []
    tqdm_bar = tqdm(file_list, unit="img", desc=f"IoU={iou_val}")

    for fname in tqdm_bar:
        img_path = os.path.join(img_dir, fname)
        label_path = os.path.join(label_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(label_path):
            continue

        preds = model.predict(img_path, imgsz=1024, conf=conf, iou=0.4, verbose=False)
        pred_boxes = preds[0].boxes.xyxy.cpu().numpy()
        pred_scores = preds[0].boxes.conf.cpu().numpy()

        # Merge overlapping boxes after NMS
        if len(pred_boxes) > 0:
            pred_boxes, pred_scores = merge_boxes_keep_highest(pred_boxes, pred_scores, iou_thresh=0.3)
        pred_count = len(pred_boxes)
        gt_count = load_yolo_count(label_path)

        results.append((gt_count, pred_count))

    # Metrics
    y_true = [r[0] for r in results]
    y_pred = [r[1] for r in results]

    mae = mean_absolute_error(y_true, y_pred)
    bias = np.mean(np.array(y_pred) - np.array(y_true))

    # Safe relative error
    rel_errors = []
    for t, p in zip(y_true, y_pred):
        if t > 0:
            rel_errors.append(abs(p - t) / t * 100)
        else:
            if p == 0:
                rel_errors.append(0.0)
            else:
                rel_errors.append(100.0)
    rel_err = np.mean(rel_errors)

    return mae, bias, rel_err

def sweep_iou_thresholds(model_path, img_dir, label_dir, conf,iou_list=[0.3, 0.5, 0.7]):
    model = YOLO(model_path)

    results = {}
    for iou in iou_list:
        mae, bias, rel_err = evaluate_yolo_with_iou(model, img_dir, label_dir, iou,conf=conf)
        results[iou] = (mae, bias, rel_err)
        print(f"IoU={iou:.2f} | MAE={mae:.2f}, Bias={bias:.2f}, RelErr={rel_err:.2f}%")

    # Plot
    ious = list(results.keys())
    maes = [results[i][0] for i in ious]
    rel_errs = [results[i][2] for i in ious]

    plt.figure(figsize=(12,8))
    plt.plot(ious, maes, "o-", label="MAE")
    plt.plot(ious, rel_errs, "s-", label="Mean Relative Error (%)")
    plt.xlabel("IoU Threshold for NMS")
    plt.ylabel("Error")
    plt.title("Effect of IoU Threshold on Count Accuracy")
    plt.legend()
    plt.savefig("iou_sweep.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--img_dir", type=str, required=True)
    parser.add_argument("--label_dir", type=str, required=True)
   
    parser.add_argument("--conf", type=float, default = 0.1)
    parser.add_argument("--iou_list", type=float, nargs="+", default=[0.3, 0.5, 0.7],
                        help="List of IoU thresholds to test")

    args = parser.parse_args()

    sweep_iou_thresholds(args.model_path, args.img_dir, args.label_dir, args.conf,args.iou_list)
