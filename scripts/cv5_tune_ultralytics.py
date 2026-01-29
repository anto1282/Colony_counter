#!/usr/bin/env python3
"""Run per-fold Ultralytics tuning + training.

This script:
1) Creates fold-specific dataset YAMLs pointing to ./data/nature_data/fold_i
2) Runs model.tune() per fold
3) Parses the tune CSV to extract best hyperparameters
4) Trains per fold using those best hyperparameters

Outputs are organized under a single project directory (default: ./results/cv5_tune).
"""

from __future__ import annotations

import argparse
import csv
import json
import torch
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import os

from ultralytics import YOLO


DEFAULT_METRIC_KEYS = [
    "fitness",
    "metrics/mAP50-95(B)",
    "metrics/mAP50(B)",
    "metrics/precision(B)",
    "metrics/recall(B)",
]


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_fold_yaml(
    fold_root: Path,
    yaml_path: Path,
    names: List[str],
    nc: Optional[int],
) -> None:
    _ensure_dir(yaml_path.parent)
    resolved_nc = nc if nc is not None else len(names)
    content = [
        f"path: {fold_root}",
        "train: train/images",
        "val: val/images",
        f"nc: {resolved_nc}",
        "names:",
    ]
    content.extend([f"  - {name}" for name in names])
    yaml_path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _find_tune_csv(tune_dir: Path) -> Path:
    if not tune_dir.exists():
        raise FileNotFoundError(f"Tune directory does not exist: {tune_dir}")

    csv_candidates = list(tune_dir.rglob("*.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"No CSV files found in tune directory: {tune_dir}")

    def score(p: Path) -> Tuple[int, float]:
        name = p.name.lower()
        has_tune = int("tune" in name or "tuner" in name)
        return (has_tune, p.stat().st_mtime)

    csv_candidates.sort(key=score, reverse=True)
    return csv_candidates[0]


def _read_csv_rows(csv_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return reader.fieldnames or [], rows


def _select_best_row(header: List[str], rows: List[Dict[str, str]]) -> Dict[str, str]:
    metric_key = None
    for key in DEFAULT_METRIC_KEYS:
        if key in header:
            metric_key = key
            break

    if metric_key is None:
        raise RuntimeError(
            "No known metric column found in tune CSV. "
            f"Expected one of: {', '.join(DEFAULT_METRIC_KEYS)}"
        )

    best_row = None
    best_value = None
    for row in rows:
        value = _parse_float(row.get(metric_key))
        if value is None:
            continue
        if best_value is None or value > best_value:
            best_value = value
            best_row = row

    if best_row is None:
        raise RuntimeError("Could not determine best row from tune CSV")

    return best_row


def _extract_hypers(row: Dict[str, str], metric_keys: Iterable[str]) -> Dict[str, float]:
    skip = set(metric_keys)
    skip.update({"epoch", "time", "model", "data", "cfg", "seed"})
    hypers: Dict[str, float] = {}
    for key, value in row.items():
        if not key or key in skip or key.startswith("metrics/"):
            continue
        parsed = _parse_float(value)
        if parsed is None:
            continue
        hypers[key] = parsed
    return hypers


def _common_kwargs(args: argparse.Namespace) -> Dict[str, object]:
    common: Dict[str, object] = {}
    if args.imgsz is not None:
        common["imgsz"] = args.imgsz
    if args.batch is not None:
        common["batch"] = args.batch
    if args.device is not None:
        common["device"] = args.device
    if args.seed is not None:
        common["seed"] = args.seed
    return common


def _load_cfg_overrides(cfg_path: Path) -> Dict[str, object]:
    if not cfg_path.exists():
        raise FileNotFoundError(f"Train cfg not found: {cfg_path}")

    try:
        from ultralytics.utils import yaml_load  # type: ignore

        data = yaml_load(str(cfg_path))
        return data if isinstance(data, dict) else {}
    except Exception:
        pass

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        raise RuntimeError(
            "Failed to load train cfg YAML. Install PyYAML or ensure ultralytics.utils.yaml_load is available."
        ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-fold Ultralytics tuning + training.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("./data/nature_data"),
        help="Root folder containing fold_0 ... fold_4",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of folds (default: 5)",
    )
    parser.add_argument(
        "--fold-prefix",
        type=str,
        default="fold_",
        help="Fold directory prefix (default: fold_)",
    )
    parser.add_argument(
        "--fold-yamls-dir",
        type=Path,
        default=Path("./configs/data_cfg/cv5_folds"),
        help="Directory to write fold dataset YAMLs",
    )
    parser.add_argument(
        "--train-cfg",
        type=Path,
        required=True,
        help="Ultralytics train config YAML (cfg)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to pretrained weights (.pt)",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("./results/cv5_tune"),
        help="Project output directory",
    )
    parser.add_argument(
        "--tune-iterations",
        type=int,
        default=20,
        help="Number of tuning iterations per fold",
    )
    parser.add_argument(
        "--tune-iteration",
        dest="tune_iterations",
        type=int,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tune-epochs",
        type=int,
        default=None,
        help="Epochs per tuning trial (optional)",
    )
    parser.add_argument(
        "--tune-space",
        type=str,
        default=None,
        help="JSON string or path to JSON file defining search space",
    )
    parser.add_argument(
        "--tune-plots",
        action="store_true",
        help="Enable plotting during tuning",
    )
    parser.add_argument(
        "--tune-save",
        action="store_true",
        help="Enable saving during tuning",
    )
    parser.add_argument(
        "--tune-val",
        action="store_true",
        help="Enable validation during tuning",
    )
    parser.add_argument(
        "--train-epochs",
        type=int,
        default=None,
        help="Epochs for final training (optional)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="Image size override (optional)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Batch size override (optional)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device override (e.g., 'cuda:0' or 'cpu')",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)",
    )
    parser.add_argument(
        "--names",
        type=str,
        default="colony",
        help="Comma-separated class names (default: colony)",
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=None,
        help="Number of classes (optional; defaults to len(names))",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project name (defaults to project folder name)",
    )
    parser.add_argument(
        "--wandb_name",
        type=str,
        default=None,
        help="Base W&B run name (suffixes will be added per fold)",
    )
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        help="W&B mode (online/offline/disabled)",
    )
    parser.add_argument(
        "--wandb_group",
        type=str,
        default=None,
        help="W&B run group (optional)",
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        default=None,
        help="W&B entity/team (optional)",
    )


    args = parser.parse_args()

    data_root = args.data_root.resolve()
    project = args.project.resolve()
    weights = args.weights.resolve()
    train_cfg = args.train_cfg.resolve()
    fold_yamls_dir = args.fold_yamls_dir.resolve()
    names = [n.strip() for n in args.names.split(",") if n.strip()]
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    else:
        os.environ["WANDB_PROJECT"] = project.stem
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    if args.wandb_group:
        os.environ["WANDB_RUN_GROUP"] = args.wandb_group
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity

    _ensure_dir(project)
    _ensure_dir(fold_yamls_dir)

    common = _common_kwargs(args)

    for i in range(args.folds):
        fold_dir = data_root / f"{args.fold_prefix}{i+1}"
        if not fold_dir.exists():
            raise FileNotFoundError(f"Fold directory not found: {fold_dir}")

        data_yaml = fold_yamls_dir / f"{args.fold_prefix}{i+1}.yaml"
        _write_fold_yaml(fold_dir, data_yaml, names, args.nc)

        base_name = args.wandb_name
        if base_name:
            tune_name = f"{base_name}_{args.fold_prefix}{i+1}_tune"
            train_name = f"{base_name}_{args.fold_prefix}{i+1}_train_best"
        else:
            tune_name = f"{args.fold_prefix}{i+1}_tune"
            train_name = f"{args.fold_prefix}{i+1}_train_best"

        print(f"\n=== Fold {i}: tuning ===")
        model = YOLO(str(weights))
        device = torch.device(args.device if args.device else "cpu")

        tune_kwargs = {
            "data": str(data_yaml),
            "device": device,
            "project": str(project),
            "name": tune_name,
            "iterations": args.tune_iterations,
            "plots": args.tune_plots,
            "save": args.tune_save,
            "val": args.tune_val,
            "exist_ok": True,
        }
        if args.tune_epochs is not None:
            tune_kwargs["epochs"] = args.tune_epochs
        if args.tune_space is not None:
            space_path = Path(args.tune_space)
            if space_path.exists() and space_path.is_file():
                tune_kwargs["space"] = json.loads(space_path.read_text(encoding="utf-8"))
            else:
                tune_kwargs["space"] = json.loads(args.tune_space)
        tune_kwargs.update(common)

        cfg_overrides = _load_cfg_overrides(train_cfg)
        for key, value in cfg_overrides.items():
            tune_kwargs.setdefault(key, value)

        model.tune(**tune_kwargs)

        tune_dir = project / tune_name
        tune_csv = _find_tune_csv(tune_dir)
        header, rows = _read_csv_rows(tune_csv)
        best_row = _select_best_row(header, rows)
        best_hyp = _extract_hypers(best_row, DEFAULT_METRIC_KEYS)

        hyp_path = tune_dir / "best_hyp.yaml"
        hyp_path.write_text(
            "\n".join([f"{k}: {v}" for k, v in sorted(best_hyp.items())]) + "\n",
            encoding="utf-8",
        )

        print(f"Best hyperparameters saved to: {hyp_path}")
        print(f"\n=== Fold {i}: training with best hyperparameters ===")

        model = YOLO(str(weights))

        train_kwargs = {
            "data": str(data_yaml),
            "cfg": str(train_cfg),
            "project": str(project),
            "name": train_name,
            "exist_ok": True,
        }
        if args.train_epochs is not None:
            train_kwargs["epochs"] = args.train_epochs
        train_kwargs.update(common)
        train_kwargs.update(best_hyp)

        model.train(**train_kwargs)

    print("\nAll folds complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())