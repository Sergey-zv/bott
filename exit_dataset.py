"""Build the standalone exit-boundary YOLO dataset without touching turtle annotations or weights."""
import argparse
import json
import shutil
from pathlib import Path

import cv2
from dataset import _scale_bgr
from vision import ROOT, read_image, write_image
from yolo_detector import normalize_daylight

EXIT_CLASSES = ["exit_camp", "exit_log"]
EXIT_SPLITS = ("train", "val")


def load_exit_annotations(path=None):
    data = json.loads(Path(path or ROOT / "exit_annotations.json").read_text("utf-8"))
    if data.get("class_names") != EXIT_CLASSES or data.get("box_format") != "normalized_xyxy":
        raise ValueError("Expected exit_camp/exit_log classes and normalized_xyxy format")
    seen = set()
    for row in data["images"]:
        rel = row["file"]
        if rel in seen or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Duplicate or unsafe image path: {rel}")
        seen.add(rel)
        if row["split"] not in EXIT_SPLITS:
            raise ValueError(f"Unknown split: {row['split']}")
        for item in row["boxes"]:
            cls_name = item.get("class")
            box = item.get("box")
            if cls_name not in EXIT_CLASSES or not isinstance(box, list) or len(box) != 4:
                raise ValueError(f"Invalid exit box in {rel}: {item}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid normalized coordinates in {rel}: {box}")
    if {row["split"] for row in data["images"]} != set(EXIT_SPLITS):
        raise ValueError("Both train and val splits are required")
    return data


def exit_yolo_label(class_id, box):
    x1, y1, x2, y2 = box
    return f"{class_id} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"


def _positive_variants(image, boxes):
    hflipped = cv2.flip(image, 1)
    flipped_boxes = [
        {"class": b["class"], "box": [1.0 - b["box"][2], b["box"][1], 1.0 - b["box"][0], b["box"][3]]}
        for b in boxes
    ]
    return [
        ("bright", _scale_bgr(image, 1.12, 1.10, 1.08, gamma=0.94), boxes),
        ("overcast", _scale_bgr(image, 0.94, 0.95, 0.94, gamma=1.04), boxes),
        ("dusk", _scale_bgr(image, 0.84, 0.78, 0.72, gamma=1.06), boxes),
        ("night", _scale_bgr(image, 0.68, 0.60, 0.55, gamma=1.12), boxes),
        ("sunset", _scale_bgr(image, 0.84, 1.08, 1.32, gamma=0.96), boxes),
        ("fog", _scale_bgr(image, 1.02, 1.04, 1.05, fog_alpha=0.22, fog_bgr=(178, 170, 166)), boxes),
        ("flip", hflipped, flipped_boxes),
        ("flip_dusk", normalize_daylight(_scale_bgr(hflipped, 0.84, 0.78, 0.72, gamma=1.06)), flipped_boxes),
    ]


def build_exit_dataset(destination=None, augment=True, annotations_path=None):
    data = load_exit_annotations(annotations_path)
    out = Path(destination or ROOT / "exit_data" / "yolo")
    for split in EXIT_SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    aug_img_dir = out / "images" / "train_aug"
    aug_lbl_dir = out / "labels" / "train_aug"
    if aug_img_dir.exists():
        shutil.rmtree(aug_img_dir)
    if aug_lbl_dir.exists():
        shutil.rmtree(aug_lbl_dir)
    if augment:
        aug_img_dir.mkdir(parents=True, exist_ok=True)
        aug_lbl_dir.mkdir(parents=True, exist_ok=True)

    lists = {split: [] for split in EXIT_SPLITS}
    counts = {split: {"images": 0, "objects": 0} for split in EXIT_SPLITS}
    for row in data["images"]:
        src = ROOT / row["file"]
        if not src.is_file():
            raise FileNotFoundError(f"Missing exit dataset source image: {src}")
        split = row["split"]
        stem = Path(row["file"]).stem
        dst_img = out / "images" / split / f"{stem}.jpg"
        dst_lbl = out / "labels" / split / f"{stem}.txt"
        img = read_image(src)
        if img.shape[1] != 1280 or img.shape[0] != 720:
            img = cv2.resize(img, (1280, 720))
        write_image(dst_img, img)
        label_lines = [
            exit_yolo_label(EXIT_CLASSES.index(item["class"]), item["box"])
            for item in row["boxes"]
        ]
        dst_lbl.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), "utf-8")
        lists[split].append(dst_img.resolve().as_posix())
        counts[split]["images"] += 1
        counts[split]["objects"] += len(label_lines)

        if augment and split == "train":
            if row["boxes"]:
                variants = _positive_variants(img, row["boxes"])
            else:
                variants = [
                    ("dusk", _scale_bgr(img, 0.84, 0.78, 0.72, gamma=1.06), []),
                ]
            for suffix, var_img, var_boxes in variants:
                v_stem = f"{stem}__{suffix}"
                v_img_path = aug_img_dir / f"{v_stem}.jpg"
                v_lbl_path = aug_lbl_dir / f"{v_stem}.txt"
                write_image(v_img_path, var_img)
                v_lines = [
                    exit_yolo_label(EXIT_CLASSES.index(item["class"]), item["box"])
                    for item in var_boxes
                ]
                v_lbl_path.write_text("\n".join(v_lines) + ("\n" if v_lines else ""), "utf-8")
                lists["train"].append(v_img_path.resolve().as_posix())
                counts["train"]["images"] += 1
                counts["train"]["objects"] += len(v_lines)

    for split, paths in lists.items():
        (out / f"{split}.txt").write_text("\n".join(paths) + "\n", "utf-8")
    yaml = "\n".join([
        f"path: {out.resolve().as_posix()}",
        "train: train.txt",
        "val: val.txt",
        "names:",
        "  0: exit_camp",
        "  1: exit_log",
        "",
    ])
    yaml_path = out / "exit_data.yaml"
    yaml_path.write_text(yaml, "utf-8")
    return yaml_path, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()
    yaml_path, counts = build_exit_dataset(augment=not args.no_augment)
    print(json.dumps({"yaml": str(yaml_path), "counts": counts}, indent=2))
