#!/usr/bin/env python3
"""
Convert custom metadata.json annotations to YOLO label files.

Assumes each annotation has top-left (x, y) with width/height in pixels.
Outputs one .txt per image with YOLO format:
<class_id> <x_center> <y_center> <width> <height>
All values normalized to [0,1].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


IMG_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def _load_image_size(path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            return img.size  # (w, h)
    except Exception:
        try:
            import cv2  # type: ignore

            img = cv2.imread(str(path))
            if img is None:
                raise RuntimeError(f"Could not read image: {path}")
            h, w = img.shape[:2]
            return w, h
        except Exception as exc:  # pragma: no cover - fallback
            raise RuntimeError(
                "Could not load image to get size. Install Pillow or OpenCV."
            ) from exc


def _build_image_index(img_dir: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for ext in IMG_EXTS:
        for p in img_dir.glob(f"*{ext}"):
            index[p.stem] = p
    return index


def _iter_annotations(
    image_entry: dict, source_filter: str
) -> Iterable[dict]:
    anns = image_entry.get("annotations", []) or []
    if source_filter == "all":
        return anns
    return [a for a in anns if a.get("source") == source_filter]


def _to_yolo_line(
    ann: dict, img_w: int, img_h: int, class_id: int
) -> Optional[str]:
    try:
        x = float(ann["x"])
        y = float(ann["y"])
        w = float(ann["width"])
        h = float(ann["height"])
    except Exception:
        return None

    if w <= 0 or h <= 0:
        return None

    x_center = (x + w / 2.0) / img_w
    y_center = (y + h / 2.0) / img_h
    w_norm = w / img_w
    h_norm = h / img_h

    # clamp just in case
    x_center = min(max(x_center, 0.0), 1.0)
    y_center = min(max(y_center, 0.0), 1.0)
    w_norm = min(max(w_norm, 0.0), 1.0)
    h_norm = min(max(h_norm, 0.0), 1.0)

    return f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}"


def convert(
    metadata_path: Path,
    images_dir: Path,
    labels_dir: Path,
    class_id: int = 0,
    source_filter: str = "all",
    dry_run: bool = False,
) -> None:
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)
    if not images_dir.exists():
        raise FileNotFoundError(images_dir)

    labels_dir.mkdir(parents=True, exist_ok=True)

    with metadata_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    images = data.get("images", []) or []
    index = _build_image_index(images_dir)

    missing = []
    total_labels = 0

    for img_entry in images:
        name = img_entry.get("imageName") or img_entry.get("image_id")
        if not name:
            continue

        stem = Path(str(name)).stem
        img_path = index.get(stem)
        if not img_path:
            missing.append(name)
            continue

        img_w, img_h = _load_image_size(img_path)
        lines: List[str] = []

        for ann in _iter_annotations(img_entry, source_filter):
            line = _to_yolo_line(ann, img_w, img_h, class_id)
            if line:
                lines.append(line)

        total_labels += len(lines)

        if not dry_run:
            label_path = labels_dir / f"{img_path.stem}.txt"
            with label_path.open("w", encoding="utf-8") as out:
                out.write("\n".join(lines))

    if missing:
        print(f"⚠️  Missing images for {len(missing)} entries (showing up to 10):")
        for m in missing[:10]:
            print(f"  - {m}")

    print(
        f"✅ Done. Wrote labels for {len(images) - len(missing)} images. "
        f"Total boxes: {total_labels}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert metadata.json annotations to YOLO labels"
    )
    parser.add_argument(
        "metadata",
        type=Path,
        help="Path to metadata.json",
    )
    parser.add_argument(
        "images_dir",
        type=Path,
        help="Directory with images",
    )
    parser.add_argument(
        "labels_dir",
        type=Path,
        help="Output directory for YOLO label .txt files",
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="Class id to use in labels (default: 0)",
    )
    parser.add_argument(
        "--source",
        choices=["all", "ai", "user"],
        default="all",
        help="Filter annotations by source",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and report without writing labels",
    )

    args = parser.parse_args()

    convert(
        metadata_path=args.metadata,
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        class_id=args.class_id,
        source_filter=args.source,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"❌ {exc}")
        sys.exit(1)
