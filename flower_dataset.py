"""Подготовка датасета Сборщика цветов (annotations_flowers.json -> dataset_flowers/data.yaml)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from dataset import (
    SPLITS,
    _make_hard_negative_crop,
    _make_turtle_crop as _make_object_crop,
    _photometric_variants,
)
from vision import ROOT, read_image, write_image


def load_flower_annotations(path=None) -> dict:
    ann_path = Path(path or ROOT / "annotations_flowers.json")
    data = json.loads(ann_path.read_text("utf-8"))
    class_names = data.get("class_names")
    if (not isinstance(class_names, list) or not class_names
            or data.get("box_format") != "normalized_xyxy"):
        raise ValueError("annotations_flowers.json must define class_names and normalized_xyxy box_format")
    images = data.get("images") or []
    if not images:
        raise ValueError(
            f"{ann_path.name} пока пуст (0 размеченных кадров).\n"
            "Сначала соберите скриншоты цветов (record_flowers.cmd) и добавьте разметку в annotations_flowers.json."
        )
    seen = set()
    for row in images:
        name = row["file"]
        if name in seen or Path(name).name != name:
            raise ValueError(f"Duplicate or unsafe image name: {name}")
        seen.add(name)
        if row["split"] not in SPLITS:
            raise ValueError(f"Unknown split: {row['split']}")
        for box in row["boxes"]:
            if len(box) not in (4, 5):
                raise ValueError(f"Invalid box in {name}: {box}")
            x1, y1, x2, y2 = box[:4]
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid normalized coordinates in {name}: {box}")
            if len(box) == 5:
                cid = int(box[4])
                if not (0 <= cid < len(class_names)):
                    raise ValueError(f"Invalid class id {cid} in {name}")
    splits_present = {row["split"] for row in images}
    if "train" not in splits_present or "val" not in splits_present:
        raise ValueError("Для обучения нужны как минимум сплиты train и val в annotations_flowers.json")
    return data


def flower_yolo_label(box) -> str:
    x1, y1, x2, y2 = box[:4]
    cid = int(box[4]) if len(box) == 5 else 0
    return f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def resolve_flower_image(row: dict, source=None, out=None) -> Path:
    base_out = Path(out or ROOT / "dataset_flowers")
    candidates = []
    if source is not None:
        candidates.append(Path(source) / row["file"])
    candidates.extend([
        ROOT / "flower_shots" / row["file"],
        base_out / "images" / row["split"] / f"{Path(row['file']).stem}.jpg",
        base_out / "images" / row["split"] / row["file"],
    ])
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _write_sample(image, boxes, out_root: Path, split: str, stem: str):
    write_image(out_root / "images" / split / f"{stem}.jpg", image)
    text = "\n".join(flower_yolo_label(b) for b in boxes)
    (out_root / "labels" / split / f"{stem}.txt").write_text(text, encoding="utf-8")


def build_flower_dataset(annotations=None, source=None, out=None,
                         augment: bool = True, seed: int = 42) -> Path:
    data = load_flower_annotations(annotations)
    out_root = Path(out or ROOT / "dataset_flowers")
    staging = out_root.with_name(out_root.name + "_staging")
    if staging.exists():
        shutil.rmtree(staging)
    for split in SPLITS:
        (staging / "images" / split).mkdir(parents=True, exist_ok=True)
        (staging / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    counts = {s: 0 for s in SPLITS}
    for row in data["images"]:
        split = row["split"]
        src_path = resolve_flower_image(row, source=source, out=out_root)
        if not src_path.is_file():
            raise FileNotFoundError(
                f"Не найден исходный скриншот цветка: {src_path} "
                f"(положите {row['file']} в папку flower_shots/)"
            )
        image = read_image(src_path)
        stem = Path(row["file"]).stem
        boxes = row["boxes"]
        _write_sample(image, boxes, staging, split, stem)
        counts[split] += 1

        if augment and split == "train":
            is_menu = not boxes and ("menu" in stem.lower() or "equip" in stem.lower())
            for tag, variant in _photometric_variants(image, is_menu=is_menu):
                _write_sample(variant, boxes, staging, split, f"{stem}__aug_{tag}")
                counts[split] += 1
            # Одноклассовые кропы + хард-негативы фона
            if boxes and all(len(b) == 4 for b in boxes):
                crop_res = _make_object_crop(image, boxes, rng)
                if crop_res is not None:
                    crop_img, crop_boxes = crop_res
                    _write_sample(crop_img, crop_boxes, staging, split, f"{stem}__aug_crop")
                    counts[split] += 1
                neg_img = _make_hard_negative_crop(image, boxes, rng)
                if neg_img is not None:
                    _write_sample(neg_img, [], staging, split, f"{stem}__aug_neg")
                    counts[split] += 1

    if out_root.exists():
        shutil.rmtree(out_root)
    staging.rename(out_root)

    class_names = data["class_names"]
    names_block = "\n".join(f"  {idx}: {name}" for idx, name in enumerate(class_names))
    has_test = counts["test"] > 0
    yaml_lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        yaml_lines.append("test: images/test")
    yaml_lines.extend(["names:", names_block, ""])
    yaml_path = out_root / "data.yaml"
    yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")
    print(
        f"Flower dataset built at {out_root}: train={counts['train']}, "
        f"val={counts['val']}, test={counts['test']}",
        flush=True,
    )
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="Build YOLO dataset for Flower Gatherer")
    parser.add_argument("--annotations", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()
    build_flower_dataset(
        annotations=args.annotations,
        source=args.source,
        out=args.out,
        augment=not args.no_augment,
    )


if __name__ == "__main__":
    main()
