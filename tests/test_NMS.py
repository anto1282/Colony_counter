#!/usr/bin/env python3
"""
Ablation: find best NMS threshold for counting colonies.

- Uses one-shot inference per image at a low min_conf.
- Evaluates multiple NMS thresholds for 1 or more selected confidence levels.
- Computes per-image accuracy (normalized, exact-match, MAE, optional tolerance).
- Saves plot of average accuracy vs NMS thresholds.
"""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
import torch
import torchvision


def load_ground_truth_count(label_path: Path) -> int:
    """Count number of lines in YOLO label file (one object per line)."""
    if not label_path.exists():
        return 0
    with open(label_path, "r") as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
        return len(lines)

def per_image_accuracy(pred_count: int, gt_count: int) -> float:
    """Normalized per-image accuracy bounded in [0,1]."""
    if gt_count == 0:
        return 1.0 if pred_count == 0 else 0.0
    acc = 1.0 - abs(pred_count - gt_count) / float(gt_count)
    return max(0.0, acc)

def precompute_predictions(model, img_dir, min_conf=1e-3, max_det=10000, batch=24):
    """
    Run model once with low min_conf to collect all candidate boxes per image.
    Returns dict: img_name -> dict(boxes, confs)
    """
    preds = {}
    results = model.predict(
        source=img_dir,
        imgsz=768,
        conf=min_conf,
        max_det=max_det,
        verbose=False,
        stream=False,
        batch=batch,
        device="cuda"
    )

    for r in results:
        img_name = Path(r.path).name
        boxes = r.boxes.xyxy.cpu().numpy()  # shape [N,4]
        confs = r.boxes.conf.cpu().numpy()  # shape [N,]
        preds[img_name] = {"boxes": boxes, "confs": confs}
    return preds

def nms_filter(boxes, confs, conf_threshold, nms_threshold):
    """Apply confidence threshold and NMS, return number of surviving boxes."""
    mask = confs >= conf_threshold
    boxes = boxes[mask]
    confs = confs[mask]
    if len(boxes) == 0:
        return 0

    # PyTorch NMS expects tensors
    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(confs, dtype=torch.float32)
    keep = torchvision.ops.nms(boxes_t, scores_t, nms_threshold)
    return len(keep)

def evaluate_nms_range(model_path, data_dir, nms_range, conf_levels, min_conf=1e-3, max_det=10000,
                       tolerance_percent=None, tolerance_abs=None, batch=16):
    """
    Evaluate all combinations of confidence levels and NMS thresholds.
    Returns dict of results for plotting.
    """
    model = YOLO(model_path)
    img_dir = Path(data_dir) / "images" / "val"
    label_dir = Path(data_dir) / "labels" / "val"

    print("Running model once on all images with low min_conf to collect candidate boxes...")
    preds_data = precompute_predictions(model, img_dir, min_conf=min_conf, max_det=max_det, batch=batch)

    results = {}
    for conf in conf_levels:
        avg_accs, strict_accs, maes, tol_accs = [], [], [], []

        for nms_thr in nms_range:
            per_image_accs, strict_matches, abs_errors, within_tol = [], [], [], []

            for img_name, data in preds_data.items():
                gt_count = load_ground_truth_count(label_dir / (Path(img_name).stem + ".txt"))
                pred_count = nms_filter(data["boxes"], data["confs"], conf, nms_thr)

                per_image_accs.append(per_image_accuracy(pred_count, gt_count))
                strict_matches.append(1 if pred_count == gt_count else 0)
                abs_errors.append(abs(pred_count - gt_count))

                if tolerance_percent is not None:
                    tol = (tolerance_percent / 100.0) * gt_count
                    if tolerance_abs is not None:
                        tol = max(tol, tolerance_abs)
                    within_tol.append(1 if abs(pred_count - gt_count) <= tol else 0)

            avg_accs.append(float(np.mean(per_image_accs)))
            strict_accs.append(float(np.mean(strict_matches)))
            maes.append(float(np.mean(abs_errors)))
            tol_accs.append(float(np.mean(within_tol)) if tolerance_percent is not None else None)

            print(f"conf={conf:.2f}  nms={nms_thr:.2f}  avg_acc={avg_accs[-1]:.4f}  strict_acc={strict_accs[-1]:.4f}  MAE={maes[-1]:.3f}"
                  + (f"  tol_acc={tol_accs[-1]:.4f}" if tolerance_percent is not None else ""))

        results[conf] = {
            "nms": np.array(nms_range),
            "avg_acc": np.array(avg_accs),
            "strict_acc": np.array(strict_accs),
            "mae": np.array(maes),
            "tol_acc": np.array(tol_accs) if tolerance_percent is not None else None
        }

    return results

def plot_nms_ablation(results, save_path="ablation_nms.png"):
    plt.figure(figsize=(9,6))
    for conf, res in results.items():
        plt.plot(res["nms"], res["avg_acc"], marker="o", label=f"conf={conf}")
    plt.xlabel("NMS threshold")
    plt.ylabel("Average accuracy")
    plt.title("Ablation: NMS threshold → Accuracy")
    plt.grid(True)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\nPlot saved to: {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation: NMS vs counting accuracy (average over images).")
    parser.add_argument("model", type=str, help="Path to trained YOLO model (e.g. best.pt)")
    parser.add_argument("data_dir", type=str, help="Dataset dir containing images/ and labels/")
    parser.add_argument("--min_conf", type=float, default=0.005, help="Minimum confidence for one-shot inference")
    parser.add_argument("--conf_levels", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.85, 0.95],
                        help="List of confidence levels to evaluate NMS at")
    parser.add_argument("--nms_start", type=float, default=0.1)
    parser.add_argument("--nms_end", type=float, default=0.95)
    parser.add_argument("--n_points", type=int, default=20)
    parser.add_argument("--max_det", type=int, default=10000)
    parser.add_argument("--tolerance_percent", type=float, default=None)
    parser.add_argument("--tolerance_abs", type=int, default=None)
    parser.add_argument("--save_plot", type=str, default="ablation_nms.png")
    parser.add_argument("--batch", type=int, default=16)

    args = parser.parse_args()

    nms_range = np.linspace(args.nms_start, args.nms_end, args.n_points)
    results = evaluate_nms_range(args.model, args.data_dir, nms_range, args.conf_levels,
                                 min_conf=args.min_conf, max_det=args.max_det,
                                 tolerance_percent=args.tolerance_percent,
                                 tolerance_abs=args.tolerance_abs, batch=args.batch)

    plot_nms_ablation(results, save_path=args.save_plot)

    # Print best NMS per confidence level
    for conf, res in results.items():
        best_idx = int(np.argmax(res["avg_acc"]))
        print(f"Best NMS for conf={conf:.2f}: {res['nms'][best_idx]:.3f}  avg_acc={res['avg_acc'][best_idx]:.4f}")
