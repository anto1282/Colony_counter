#!/usr/bin/env python3
"""
Evaluate YOLO model against YOLO-format ground truth labels and save results.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
import csv
from ultralytics import YOLO


import cv2


# Add this function near the top of your script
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


def save_misprediction_image(img_path, pred_boxes, gt_boxes, out_dir, fname):
    """
    Save two images for a misprediction:
      - Predicted boxes only
      - Ground truth boxes only
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Could not read {img_path}")
        return

    os.makedirs(out_dir, exist_ok=True)

    # Predicted boxes only
    img_pred = img.copy()
    for box in pred_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_pred, (x1, y1), (x2, y2), (0, 255, 0), 2)
    pred_path = os.path.join(out_dir, fname.replace(".", "_pred."))
    cv2.imwrite(pred_path, img_pred)

    # Ground truth boxes only
    img_gt = img.copy()
    for box in gt_boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_gt, (x1, y1), (x2, y2), (0, 0, 255), 2)
    gt_path = os.path.join(out_dir, fname.replace(".", "_gt."))
    cv2.imwrite(gt_path, img_gt)




def yolo_txt_to_boxes(label_path, img_shape):
    """Convert YOLO txt to pixel xyxy boxes"""
    h, w = img_shape[:2]
    boxes = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            _, x_c, y_c, bw, bh = map(float, parts)
            x1 = int((x_c - bw/2) * w)
            y1 = int((y_c - bh/2) * h)
            x2 = int((x_c + bw/2) * w)
            y2 = int((y_c + bh/2) * h)
            boxes.append([x1, y1, x2, y2])
    return boxes


def load_yolo_count(label_path):
    """Count lines in YOLO txt label file (ground truth)."""
    with open(label_path, "r") as f:
        return len(f.readlines())

def evaluate_yolo(model_path, img_dir, label_dir, results_csv="yolo_results.csv"):
    # Load your trained YOLO model
    model = YOLO(model_path)

    from tqdm import tqdm

    results = []

    file_list = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
    tqdm_bar = tqdm(file_list, unit="img")
    misses = 0
    for n,fname in enumerate(tqdm_bar):
        img_path = os.path.join(img_dir, fname)
        label_path = os.path.join(label_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(label_path):
            continue

        preds = model.predict(img_path, imgsz = 1024, conf=0.01, iou=0.4, verbose=False)
        pred_boxes = preds[0].boxes.xyxy.cpu().numpy()
        pred_scores = preds[0].boxes.conf.cpu().numpy()

        # Merge overlapping boxes after NMS
        if len(pred_boxes) > 0:
            pred_boxes, pred_scores = merge_boxes_keep_highest(pred_boxes, pred_scores, iou_thresh=0.34)

        pred_count = len(pred_boxes)
        gt_count = load_yolo_count(label_path)
        results.append((fname, gt_count, pred_count))

        # Update tqdm description with dynamic info
        tqdm_bar.set_description(f"{fname} | GT={gt_count}, Pred={pred_count}, Miss ={misses}/{n}")
        
        diff_ratio = abs(pred_count - gt_count) / max(gt_count, 1)
        if diff_ratio > 0.15 and gt_count > 5:
            misses += 1
            img = cv2.imread(img_path)
            gt_boxes = yolo_txt_to_boxes(label_path, img.shape)
            save_misprediction_image(img_path, pred_boxes, gt_boxes, "mispredictions", fname)


    # Save results to CSV
    with open(results_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "ground_truth", "yolo_pred"])
        writer.writerows(results)

    # Metrics
    y_true = [r[1] for r in results]
    y_pred = [r[2] for r in results]

    mae = mean_absolute_error(y_true, y_pred)
    bias = np.mean(np.array(y_pred) - np.array(y_true))
    rel_err = np.mean(np.abs(np.array(y_pred) - np.array(y_true)) / np.array(y_true)) * 100

    print("\n=== YOLO Evaluation ===")
    print(f"Results saved to: {results_csv}")
    print(f"MAE: {mae:.2f}")
    print(f"Bias: {bias:.2f}")
    print(f"Mean Relative Error: {rel_err:.2f}%")

    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.7)
    lims = [0, max(y_true + y_pred) * 1.1]
    plt.plot(lims, lims, "r--")
    plt.xlabel("Ground Truth Count")
    plt.ylabel("Predicted Count")
    plt.title("YOLO Model vs Ground Truth")
    plt.savefig("Yolo_colony2_nonCurr.png")




if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained YOLO model (.pt)")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to images")
    parser.add_argument("--label_dir", type=str, required=True, help="Path to YOLO txt labels")
    parser.add_argument("--results_csv", type=str, default="yolo_results.csv", help="CSV to save results")
    args = parser.parse_args()

    evaluate_yolo(args.model_path, args.img_dir, args.label_dir, args.results_csv)
