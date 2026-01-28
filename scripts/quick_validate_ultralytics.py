#!/usr/bin/env python3
"""Quick Ultralytics validation on a dataset folder or YAML.

Examples:
    python scripts/quick_validate_ultralytics.py --models models/pretrained/yolov9c.pt models/pretrained/yolov8n.pt --data-root data/own_data
    python scripts/quick_validate_ultralytics.py --model runs/train/exp/weights/best.pt --data-yaml configs/data_cfg/data.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch
from ultralytics import YOLO

try:
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - runtime dependency
    raise RuntimeError("matplotlib is required to generate comparison charts.") from exc


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _detect_layout(data_root: Path) -> Optional[str]:
    if (data_root / "images" / "val").exists():
        return "images-first"
    if (data_root / "val" / "images").exists():
        return "split-first"
    return None


def _parse_names(raw: str) -> List[str]:
    names = [n.strip() for n in raw.split(",") if n.strip()]
    return names if names else ["colony"]


def _write_dataset_yaml(
    data_root: Path,
    yaml_path: Path,
    names: List[str],
    nc: Optional[int],
    layout: str,
) -> None:
    _ensure_dir(yaml_path.parent)
    resolved_nc = nc if nc is not None else len(names)

    if layout == "images-first":
        train_rel = "images/train"
        val_rel = "images/val"
        test_rel = "images/test"
    else:
        train_rel = "train/images"
        val_rel = "val/images"
        test_rel = "test/images"

    content = [
        f"path: {data_root}",
        f"train: {train_rel}",
        f"val: {val_rel}",
    ]
    if (data_root / test_rel).exists():
        content.append(f"test: {test_rel}")

    content.append(f"nc: {resolved_nc}")
    content.append("names:")
    content.extend([f"  - {name}" for name in names])
    yaml_path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _extract_metric(results, key: str) -> Optional[float]:
    results_dict = getattr(results, "results_dict", None)
    if isinstance(results_dict, dict):
        value = results_dict.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _plot_metric_barchart(output_dir: Path, metric_name: str, values: Dict[str, float]) -> None:
    if not values:
        return

    labels = list(values.keys())
    vals = [values[label] for label in labels]

    plt.figure(figsize=(max(6, len(labels) * 1.2), 4))
    bars = plt.bar(labels, vals, color="#4C78A8")
    plt.ylabel(metric_name)
    plt.title(f"Model comparison: {metric_name}")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, max(vals) * 1.1 if vals else 1)

    for bar, val in zip(bars, vals):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    _ensure_dir(output_dir)
    out_path = output_dir / f"compare_{metric_name.replace('/', '_').replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Quick Ultralytics validation on a dataset folder or YAML.")
    parser.add_argument("--model", type=Path, default=None, help="Path to model weights (.pt) (single model)")
    parser.add_argument("--models", type=Path, nargs="+", default=None, help="Paths to model weights (.pt)")

    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument(
        "--data-root",
        type=Path,
        help="Dataset root folder (expects images/val or val/images layout)",
    )
    data_group.add_argument("--data-yaml", type=Path, help="Path to an existing dataset YAML")

    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"], help="Split to validate")
    parser.add_argument("--names", type=str, default="colony", help="Comma-separated class names")
    parser.add_argument("--nc", type=int, default=None, help="Number of classes (defaults to len(names))")
    parser.add_argument("--imgsz", type=int, default=1024, help="Image size for validation")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for validation")
    parser.add_argument("--device", type=str, default=None, help="Device override (e.g. 'cuda', 'cuda:0', 'cpu')")
    parser.add_argument("--project", type=Path, default=Path("results/quick_val"), help="Project folder for outputs")
    parser.add_argument("--name", type=str, default=None, help="Run name (output subfolder)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold override")
    parser.add_argument("--iou", type=float, default=None, help="IoU threshold override")
    parser.add_argument("--max-det", type=int, default=None, help="Max detections per image")

    args = parser.parse_args()

    model_paths: List[Path] = []
    if args.models:
        model_paths.extend(args.models)
    if args.model:
        model_paths.append(args.model)
    if not model_paths:
        raise ValueError("Provide --model or --models to run validation.")

    missing = [p for p in model_paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Model weights not found: " + ", ".join(str(p) for p in missing))

    data_yaml: Path
    if args.data_yaml is not None:
        data_yaml = args.data_yaml.resolve()
        if not data_yaml.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    else:
        data_root = args.data_root.resolve()
        if not data_root.exists():
            raise FileNotFoundError(f"Dataset root not found: {data_root}")

        layout = _detect_layout(data_root)
        if layout is None:
            raise FileNotFoundError(
                "Could not detect dataset layout. Expected one of:\n"
                "  - <data_root>/images/val\n"
                "  - <data_root>/val/images"
            )

        names = _parse_names(args.names)
        dataset_dir = args.project / "datasets"
        data_yaml = dataset_dir / f"{data_root.name}_auto.yaml"
        _write_dataset_yaml(data_root, data_yaml, names, args.nc, layout)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using dataset YAML: {data_yaml}")

    metrics_to_track = [
        "metrics/mAP50-95(B)",
        "metrics/mAP50(B)",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "fitness",
    ]
    metric_table: Dict[str, Dict[str, float]] = {key: {} for key in metrics_to_track}

    print("Starting validation...")
    for model_path in model_paths:
        run_name = args.name or model_path.stem
        model = YOLO(str(model_path))

        val_kwargs = {
            "data": str(data_yaml),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "project": str(args.project),
            "name": run_name,
            "device": device,
        }
        if args.conf is not None:
            val_kwargs["conf"] = args.conf
        if args.iou is not None:
            val_kwargs["iou"] = args.iou
        if args.max_det is not None:
            val_kwargs["max_det"] = args.max_det

        results = model.val(**val_kwargs)
        print(f"Validation complete for {model_path}!")
        print(results)

        for metric_key in metrics_to_track:
            value = _extract_metric(results, metric_key)
            if value is not None:
                metric_table[metric_key][run_name] = value

    charts_dir = args.project / "comparison_charts"
    for metric_key, values in metric_table.items():
        _plot_metric_barchart(charts_dir, metric_key, values)

    print(f"Comparison charts saved to: {charts_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
