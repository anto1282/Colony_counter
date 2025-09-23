#!/usr/bin/env python3
"""
Ablation: find best confidence threshold for counting colonies.

- Uses one-shot inference per image at a low min_conf (fast)
  and then filters predictions by confidence thresholds (no repeated model runs).
- Computes per-image accuracy:
    if gt > 0: acc_i = max(0, 1 - abs(pred-gt)/gt)
    if gt == 0: acc_i = 1 if pred == 0 else 0
- Reports average accuracy (mean over images) for each confidence threshold,
  plus MAE and exact-match accuracy.
- Plots average accuracy vs confidence and saves the plot.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from tqdm import tqdm
import torch
from PIL import Image

def load_ground_truth_count(label_path: Path) -> int:
    """Count number of lines in YOLO label file (one object per line)."""
    if not label_path.exists():
        return 0
    with open(label_path, "r") as f:
        # filter out empty lines just in case
        lines = [l for l in f.read().splitlines() if l.strip()]
        return len(lines)

def per_image_accuracy(pred_count: int, gt_count: int) -> float:
    """Normalized per-image accuracy bounded in [0,1]."""
    if gt_count == 0:
        return 1.0 if pred_count == 0 else 0.0
    acc = 1.0 - abs(pred_count - gt_count) / float(gt_count)
    return max(0.0, acc)


def detect_on_tiles(image, tile_size=1024, overlap=100, max_det=10000, model1=None):
    """Detect colonies on a large image using overlapping tiles with a single model."""
    W, H = image.size
    all_boxes = []

    xs = list(range(0, W, tile_size - overlap))
    ys = list(range(0, H, tile_size - overlap))

    print(f"🔍 Tiling image into {len(xs)}x{len(ys)} patches...")

    for x0 in xs:
        for y0 in ys:
            x1 = min(x0 + tile_size, W)
            y1 = min(y0 + tile_size, H)
            tile = image.crop((x0, y0, x1, y1))

            results = model1(tile, imgsz=512, conf=0.01, iou=0.5, max_det=max_det)

            # Adjust coordinates to original image
            for result in results:
                for box in result.boxes:
                    xyxy = box.xyxy[0].tolist()
                    abs_xyxy = [xyxy[0] + x0, xyxy[1] + y0, xyxy[2] + x0, xyxy[3] + y0]
                    all_boxes.append({
                        "xyxy": abs_xyxy,
                        "cls": int(box.cls[0].tolist()),
                        "score": float(box.conf[0].tolist())
                    })

    print(f"➡️ Total boxes detected: {len(all_boxes)}")

    # Convert to standard format
    bounding_boxes = []
    for b in all_boxes:
        x1, y1, x2, y2 = b["xyxy"]
        bounding_boxes.append({
            "box": [x1, y1, x2 - x1, y2 - y1],
            "label": f"colony {b['cls']}",
            "score": b["score"]
        })

    print(f"✅ Final bounding boxes: {len(bounding_boxes)}")
    return bounding_boxes


def run_model_on_images(img_dir, model, min_conf=0.01, batch=4, use_tiling=False, tile_size=1024, overlap=100, max_det=10000, iou=0.5):
    """
    Run model on all images (batched) or with tiling if use_tiling=True.
    Returns dict: img_name -> list of confidences.
    """
    preds = {}
    img_dir = Path(img_dir)

    if use_tiling:
        print(f"🔍 Running detection with tiling (tile_size={tile_size}, overlap={overlap}) ...")
        for img_path in img_dir.glob("*.*"):
            image = Image.open(img_path).convert("RGB")
            bounding_boxes = detect_on_tiles(image, tile_size=tile_size, overlap=overlap, max_det=max_det, model1=model)
            confs = [b["score"] for b in bounding_boxes]
            preds[img_path.name] = sorted(confs, reverse=True)
        print("✅ Tiled detection finished")
    else:
        print(f"Running batched model with min_conf={min_conf}, batch={batch} ...")
        results = model.predict(
            source=img_dir,
            imgsz=768,
            conf=min_conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
            stream=False,
            batch=batch,
            device="cuda"
        )
        print("Model done")

        for r in results:
            img_name = Path(r.path).name
            confs = [float(c.item()) for c in r.boxes.conf]
            preds[img_name] = sorted(confs, reverse=True)

        print("✅ Batched model run finished")

    return preds



def counts_for_threshold(confs_list, threshold):
    """Return how many confidences in confs_list >= threshold."""
    return sum(1 for c in confs_list if c >= threshold)

def evaluate_confidence_range(model_path, data_dir, conf_range, min_conf=1e-3, iou=0.5, max_det=10000,
                              tolerance_percent=None, tolerance_abs=None, batch=16, use_tiling = True):
    """
    For each confidence in conf_range compute:
      - average_accuracy (mean of per-image normalized accuracies)
      - strict_accuracy (fraction of images where pred == gt)
      - MAE (mean absolute error in counts)
      - tolerance_accuracy (fraction of images within tolerance if provided)
    """
    model = YOLO(model_path)
    img_dir = Path(data_dir) / "images" / "val"
    label_dir = Path(data_dir) / "labels" / "val"

    # Precompute candidate confidences per image (single model run per image)
    print(f"Running model once on all images with min_conf={min_conf} to collect candidate detections...")
    preds_confs = run_model_on_images(img_dir,model=model, min_conf=min_conf, iou=iou, max_det=max_det, batch=batch, use_tiling= use_tiling)

    conf_scores = []
    avg_accs = []
    strict_accs = []
    maes = []
    tol_accs = []

    # Iterate over confidence thresholds
    for conf in conf_range:
        per_image_accs = []
        strict_matches = []
        abs_errors = []
        within_tol = []

        for img_name, confs in preds_confs.items():
            gt_count = load_ground_truth_count(label_dir / (Path(img_name).stem + ".txt"))
            pred_count = counts_for_threshold(confs, conf)

            # metrics
            per_image_accs.append(per_image_accuracy(pred_count, gt_count))
            strict_matches.append(1 if pred_count == gt_count else 0)
            abs_errors.append(abs(pred_count - gt_count))

            if tolerance_percent is not None:
                tol = (tolerance_percent / 100.0) * gt_count
                if tolerance_abs is not None:
                    tol = max(tol, tolerance_abs)
                within_tol.append(1 if abs(pred_count - gt_count) <= tol else 0)

        avg_acc = float(np.mean(per_image_accs))
        strict_acc = float(np.mean(strict_matches))
        mae = float(np.mean(abs_errors))

        conf_scores.append(conf)
        avg_accs.append(avg_acc)
        strict_accs.append(strict_acc)
        maes.append(mae)
        tol_accs.append(float(np.mean(within_tol)) if tolerance_percent is not None else None)

        print(f"conf={conf:.3f}  avg_acc={avg_acc:.4f}  strict_acc={strict_acc:.4f}  MAE={mae:.3f}"
              + (f"  tol_acc={tol_accs[-1]:.4f}" if tolerance_percent is not None else ""))

    return {
        "conf": np.array(conf_scores),
        "avg_acc": np.array(avg_accs),
        "strict_acc": np.array(strict_accs),
        "mae": np.array(maes),
        "tol_acc": np.array(tol_accs) if tolerance_percent is not None else None,
    }




def plot_ablation(conf, avg_acc, strict_acc=None, mae=None, tol_acc=None, save_path="ablation_accuracy.png"):
    plt.figure(figsize=(9,6))
    plt.plot(conf, avg_acc, marker="o", label="Average accuracy (mean per-image normalized acc)")
    if strict_acc is not None:
        plt.plot(conf, strict_acc, marker="s", label="Exact-match accuracy (fraction)")
    if tol_acc is not None:
        plt.plot(conf, tol_acc, marker="^", label="Tolerance accuracy")

    plt.xlabel("Confidence threshold")
    plt.ylabel("Score")
    plt.title("Ablation: Confidence threshold → Accuracy (averaged over images)")
    plt.grid(True)
    plt.legend(loc="best")

    # Optionally plot MAE on second y-axis
    if mae is not None:
        ax2 = plt.twinx()
        ax2.plot(conf, mae, marker="x", linestyle="--", color="gray", label="MAE")
        ax2.set_ylabel("Mean Absolute Error")
        # include MAE label in legend
        lines, labels = plt.gca().get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        plt.gca().legend(lines + lines2, labels + labels2, loc="best")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nPlot saved to: {save_path}")

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Ablation: Confidence vs counting accuracy (average over images).")    
    parser.add_argument("model", type=str, help="Path to trained YOLO model (e.g. best.pt)")
    parser.add_argument("data_dir", type=str, help="Dataset dir containing images/ and labels/")
    parser.add_argument("--min_conf", type=float, default=0.001, help="Minimum confidence to run the model with (used for one-shot inference)")
    parser.add_argument("--conf_start", type=float, default=0.01)
    parser.add_argument("--conf_end", type=float, default=0.95)
    parser.add_argument("--n_points", type=int, default=30)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max_det", type=int, default=10000)
    parser.add_argument("--tolerance_percent", type=float, default=None,
                        help="If set, also compute fraction of images within this % tolerance (e.g. 5 for 5%%).")
    parser.add_argument("--tolerance_abs", type=int, default=None,
                        help="Optional absolute tolerance (in counts). If provided, tolerance is max(percent_tolerance, abs_tol).")
    parser.add_argument("--save_plot", type=str, default="ablation_accuracy.png")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--use_tiling", type=bool, default=False)

    
    args = parser.parse_args()

    conf_range = np.linspace(args.conf_start, args.conf_end, args.n_points)
    res = evaluate_confidence_range(args.model, args.data_dir, conf_range,
                                    min_conf=args.min_conf, iou=args.iou, max_det=args.max_det,
                                    tolerance_percent=args.tolerance_percent, tolerance_abs=args.tolerance_abs, batch=args.batch,)

    plot_ablation(res["conf"], res["avg_acc"], strict_acc=res["strict_acc"], mae=res["mae"], tol_acc=res["tol_acc"], save_path=args.save_plot)

    # Print best confidence according to average accuracy
    best_idx = int(np.argmax(res["avg_acc"]))
    print(f"\nBest confidence (by average accuracy): {res['conf'][best_idx]:.3f}  avg_acc={res['avg_acc'][best_idx]:.4f}")
