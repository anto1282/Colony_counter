#!/usr/bin/env python3
"""
Parse YOLO results CSV, compute evaluation metrics, and plot error distribution.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
def evaluate_results(csv_path, plot=True):
    # Load CSV
    df = pd.read_csv(csv_path)

    # Extract values
    y_true = df["ground_truth"].values
    y_pred = df["yolo_pred"].values

    # Errors
    abs_errors = np.abs(y_true - y_pred)

    # Basic metrics
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # Per-image accuracy (1 - |diff|/GT) averaged
    per_image_acc = np.mean([min(p, g) / max(p, g, 1) for g, p in zip(y_true, y_pred)])

    # Global accuracy (total GT vs total predictions)
    total_gt = np.sum(y_true)
    total_pred = np.sum(y_pred)
    global_acc = 1 - abs(total_pred - total_gt) / max(total_gt, 1)

    # Exact matches
    exact_match_acc = np.mean(y_true == y_pred)
    weighted_acc = (1 - np.sum(abs_errors) / np.sum(y_true)) * 100


    print("=== YOLO Evaluation Metrics ===")
    print(f"Total images: {len(y_true)}")
    print(f"Total ground-truth count: {total_gt}")
    print(f"Total predicted count:   {total_pred}")
    print()
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R² Score: {r2:.3f}")
    print(f"Exact Match Accuracy: {exact_match_acc*100:.2f}%")
    print(f"Per-Image Accuracy (avg): {per_image_acc*100:.2f}%")
    print(f"Global Accuracy: {global_acc*100:.2f}%")
    print(f"Weighted Accuracy: {weighted_acc:.2f}%")
    
    high_error_images = df["filename"].values[abs_errors > 50]

    if len(high_error_images) > 0:
        print("Images with absolute error > 50:")
        for img in high_error_images:
            print(img)
    else:
        print("No images have absolute error > 50.")

    if plot:
        # Count how many images fall into each error bucket
        error_counts = pd.Series(abs_errors).value_counts().sort_index()
        
        plt.figure(figsize=(16,5))
        plt.xlabel("Absolute Difference (|GT - Pred|)")
        plt.ylabel("Number of Images")
        plt.title("Distribution of Prediction Errors")
        plt.xticks(error_counts.index)  # show all error values on x-axis
        plt.grid(axis="y", linestyle="--", alpha=0.6)

        bars = plt.bar(error_counts.index, error_counts.values, width=0.6)
        # Add labels above bars
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width()/2, 
                height + 0.05, 
                f"{int(height)}", 
                ha="center", va="bottom", fontsize=10
            )

        plt.tight_layout()
        plt.savefig("Barchart_AGAR_noCurr.png")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to results CSV")
    parser.add_argument("--no-plot", action="store_true", help="Disable plotting")
    args = parser.parse_args()

    evaluate_results(args.csv, plot=not args.no_plot)
