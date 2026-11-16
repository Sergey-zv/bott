"""Export reviewed labels, preserving explicit capture-session train/val/test splits."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from vision import ROOT, read_image, write_image
from yolo_detector import normalize_daylight

SPLITS = ("train", "val", "test")


def load_annotations(path=None):
    data = json.loads(Path(path or ROOT / "annotations.json").read_text("utf-8"))
    if data.get("class_names") != ["turtle"] or data.get("box_format") != "normalized_xyxy":
        raise ValueError("Expected turtle class and normalized_xyxy annotation format")
    seen = set()
    for row in data["images"]:
        name = row["file"]
        if name in seen or Path(name).name != name:
            raise ValueError(f"Duplicate or unsafe image name: {name}")
        seen.add(name)
        if row["split"] not in SPLITS:
            raise ValueError(f"Unknown split: {row['split']}")
        if "_14-21-" in name and row["split"] != "test":
            raise ValueError("14:21 session must remain test-only")
        for box in row["boxes"]:
            if len(box) != 4:
                raise ValueError(f"Invalid box in {name}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError(f"Invalid normalized coordinates in {name}: {box}")
    if {row["split"] for row in data["images"]} != set(SPLITS):
        raise ValueError("Training, validation, and test splits are all required")
    return data


def yolo_label(box):
    x1, y1, x2, y2 = box
    return f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}"


def resolve_source_image(row, source=None):
    """Prefer original screenshot in source_dir; fall back to bundled dataset image when unavailable."""
    if source is None:
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        source = (ROOT / config["source_dir"]).resolve()
    primary = Path(source) / row["file"]
    if primary.is_file():
        return primary
    fallback = ROOT / "dataset" / "images" / row["split"] / f"{Path(row['file']).stem}.jpg"
    if fallback.is_file():
        return fallback
    return primary


def _scale_bgr(image, b_gain, g_gain, r_gain, gamma=1.0, fog_alpha=0.0, fog_bgr=(175, 165, 160)):
    """Fast, physically plausible photometric/weather transform preserving box geometry."""
    x = np.arange(256, dtype=np.float32)
    out = np.empty_like(image)
    for c, gain in enumerate((b_gain, g_gain, r_gain)):
        vals = np.clip((x / 255.0) ** gamma * 255.0 * gain, 0, 255)
        if fog_alpha > 0:
            vals = vals * (1.0 - fog_alpha) + fog_bgr[c] * fog_alpha
        lut = np.clip(np.round(vals), 0, 255).astype(np.uint8)
        out[:, :, c] = cv2.LUT(image[:, :, c], lut)
    return out


def _photometric_variants(image, is_menu=False):
    """Generate realistic ArcheAge weather/time-of-day variants for training images only."""
    if is_menu:
        return [
            ("menu_bright", _scale_bgr(image, 1.15, 1.15, 1.15)),
            ("menu_dim", _scale_bgr(image, 0.85, 0.85, 0.85)),
        ]
    h = image.shape[0]
    sample = image[round(h * 0.25):round(h * 0.85), :].mean(axis=(0, 1))
    is_cool_dusk = (sample[2] < 165.0) or ((sample[0] - sample[2]) > 4.0)
    if is_cool_dusk:
        return [
            ("daynorm", normalize_daylight(image)),
            ("dusk_dim", _scale_bgr(image, 0.82, 0.78, 0.74, gamma=1.06)),
            ("night", _scale_bgr(image, 0.66, 0.58, 0.54, gamma=1.12)),
            ("sunset", _scale_bgr(image, 0.84, 1.10, 1.38, gamma=0.96)),
            ("fog", _scale_bgr(image, 1.02, 1.04, 1.05, fog_alpha=0.22, fog_bgr=(178, 170, 166))),
        ]
    return [
        ("bright", _scale_bgr(image, 1.06, 1.07, 1.08, gamma=0.95)),
        ("dusk", _scale_bgr(image, 0.78, 0.62, 0.52, fog_alpha=0.10, fog_bgr=(165, 145, 138))),
        ("night", _scale_bgr(image, 0.56, 0.44, 0.37, gamma=1.12)),
        ("sunset", _scale_bgr(image, 0.74, 0.90, 1.12, gamma=1.04)),
        ("fog", _scale_bgr(image, 0.94, 0.92, 0.90, fog_alpha=0.24, fog_bgr=(184, 178, 174))),
    ]


def _make_turtle_crop(image, boxes, rng):
    """Create a 16:9 zoomed crop around a GT turtle without leaving half-cut unlabeled turtles."""
    if not boxes:
        return None
    h, w = image.shape[:2]
    for _ in range(30):
        scale = float(rng.uniform(0.60, 0.78))
        tx1, ty1, tx2, ty2 = boxes[int(rng.integers(0, len(boxes)))]
        tcx = (tx1 + tx2) / 2.0 + float(rng.uniform(-0.12, 0.12))
        tcy = (ty1 + ty2) / 2.0 + float(rng.uniform(-0.12, 0.12))
        cx1 = float(np.clip(tcx - scale / 2.0, 0.0, 1.0 - scale))
        cy1 = float(np.clip(tcy - scale / 2.0, 0.0, 1.0 - scale))
        cx2, cy2 = cx1 + scale, cy1 + scale
        remapped = []
        ambiguous = False
        for bx1, by1, bx2, by2 in boxes:
            orig_area = max((bx2 - bx1) * (by2 - by1), 1e-6)
            ix1, iy1 = max(bx1, cx1), max(by1, cy1)
            ix2, iy2 = min(bx2, cx2), min(by2, cy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            vis = inter / orig_area
            if 0.08 < vis < 0.45:
                ambiguous = True
                break
            if vis >= 0.45:
                nx1 = float(np.clip((ix1 - cx1) / scale, 0.0, 1.0))
                ny1 = float(np.clip((iy1 - cy1) / scale, 0.0, 1.0))
                nx2 = float(np.clip((ix2 - cx1) / scale, 0.0, 1.0))
                ny2 = float(np.clip((iy2 - cy1) / scale, 0.0, 1.0))
                if nx2 - nx1 >= 0.02 and ny2 - ny1 >= 0.02:
                    remapped.append([nx1, ny1, nx2, ny2])
        if ambiguous or not remapped:
            continue
        px1, py1 = round(cx1 * w), round(cy1 * h)
        px2, py2 = round(cx2 * w), round(cy2 * h)
        crop = cv2.resize(image[py1:py2, px1:px2], (w, h), interpolation=cv2.INTER_LINEAR)
        return crop, remapped
    return None


def _make_hard_negative_crop(image, boxes, rng):
    """Extract a 16:9 background-only crop (rocks/wood/cliffs/bushes) with zero GT turtle overlap."""
    if not boxes:
        return None
    h, w = image.shape[:2]
    for _ in range(40):
        scale = float(rng.uniform(0.42, 0.56))
        cx1 = float(rng.uniform(0.0, 1.0 - scale))
        cy1 = float(rng.uniform(0.08, max(0.09, 0.86 - scale)))
        cx2, cy2 = cx1 + scale, cy1 + scale
        pad = 0.04
        overlaps = any(
            not (bx2 + pad <= cx1 or bx1 - pad >= cx2 or by2 + pad <= cy1 or by1 - pad >= cy2)
            for bx1, by1, bx2, by2 in boxes
        )
        if overlaps:
            continue
        px1, py1 = round(cx1 * w), round(cy1 * h)
        px2, py2 = round(cx2 * w), round(cy2 * h)
        crop = cv2.resize(image[py1:py2, px1:px2], (w, h), interpolation=cv2.INTER_LINEAR)
        return crop
    return None


def build_dataset(source=None, destination=None, augment=False):
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    source = Path(source or (ROOT / config["source_dir"]).resolve())
    destination = Path(destination or ROOT / "dataset")
    data = load_annotations()
    hashes = {}
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    # Verify every source before writing derived files.
    for row in data["images"]:
        src_path = resolve_source_image(row, source)
        digest = hashlib.sha256(src_path.read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != row["split"]:
            raise ValueError(f"Identical image occurs across splits: {row['file']}")
        hashes[digest] = row["split"]
    aug_files = []
    aug_images_dir = destination / "images" / "train_aug"
    aug_labels_dir = destination / "labels" / "train_aug"
    if augment:
        if aug_images_dir.exists():
            shutil.rmtree(aug_images_dir)
        if aug_labels_dir.exists():
            shutil.rmtree(aug_labels_dir)
        aug_images_dir.mkdir(parents=True, exist_ok=True)
        aug_labels_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    aug_count = 0
    aug_objects = 0
    for row in data["images"]:
        src_path = resolve_source_image(row, source)
        image = read_image(src_path)
        h, w = image.shape[:2]
        split, stem = row["split"], Path(row["file"]).stem
        image_path = destination / "images" / split / f"{stem}.jpg"
        if not image_path.exists() or src_path.resolve() != image_path.resolve():
            write_image(image_path, image)
        label = destination / "labels" / split / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(yolo_label(box) for box in row["boxes"]), "utf-8")
        preview = image.copy()
        for box in row["boxes"]:
            x1, y1, x2, y2 = box
            cv2.rectangle(preview, (round(x1*w), round(y1*h)),
                          (round(x2*w), round(y2*h)), (0, 255, 255), 2)
        cv2.putText(preview, split, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        write_image(destination / "previews" / f"{stem}.jpg",
                    cv2.resize(preview, (1280, 720)))
        counts[split]["images"] += 1
        counts[split]["objects"] += len(row["boxes"])
        if augment and split == "train":
            is_menu = len(row["boxes"]) == 0
            label_text = "\n".join(yolo_label(box) for box in row["boxes"])
            for tag, variant in _photometric_variants(image, is_menu=is_menu):
                aug_stem = f"{stem}__{tag}"
                write_image(aug_images_dir / f"{aug_stem}.jpg", variant)
                (aug_labels_dir / f"{aug_stem}.txt").write_text(label_text, "utf-8")
                aug_files.append(f"./images/train_aug/{aug_stem}.jpg")
                aug_count += 1
                aug_objects += len(row["boxes"])
            if not is_menu:
                # 2 zoomed multi-scale crops (one original lighting, one opposite lighting)
                for idx in range(2):
                    cropped = _make_turtle_crop(image, row["boxes"], rng)
                    if cropped is None:
                        continue
                    crop_img, crop_boxes = cropped
                    if idx == 1:
                        variants = _photometric_variants(crop_img, is_menu=False)
                        crop_img = variants[0][1] if variants[0][0] == "daynorm" else variants[1][1]
                    aug_stem = f"{stem}__crop{idx + 1}"
                    write_image(aug_images_dir / f"{aug_stem}.jpg", crop_img)
                    (aug_labels_dir / f"{aug_stem}.txt").write_text(
                        "\n".join(yolo_label(box) for box in crop_boxes), "utf-8")
                    aug_files.append(f"./images/train_aug/{aug_stem}.jpg")
                    aug_count += 1
                    aug_objects += len(crop_boxes)
                # 1 background-only hard-negative crop (rocks/cliffs/wood/bushes, 0 turtles)
                neg_img = _make_hard_negative_crop(image, row["boxes"], rng)
                if neg_img is not None:
                    aug_stem = f"{stem}__hardneg"
                    write_image(aug_images_dir / f"{aug_stem}.jpg", neg_img)
                    (aug_labels_dir / f"{aug_stem}.txt").write_text("", "utf-8")
                    aug_files.append(f"./images/train_aug/{aug_stem}.jpg")
                    aug_count += 1
    # Explicit lists prevent stale files in export directories entering a split.
    for split in SPLITS:
        files = [f"./images/{split}/{Path(row['file']).stem}.jpg"
                 for row in data["images"] if row["split"] == split]
        if augment and split == "train":
            files.extend(aug_files)
        (destination / f"{split}.txt").write_text("\n".join(files) + "\n", "utf-8")
    if augment:
        counts["train_augmented"] = {
            "images": counts["train"]["images"] + aug_count,
            "objects": counts["train"]["objects"] + aug_objects,
        }
    root = json.dumps(str(destination.resolve()).replace("\\", "/"))
    yaml = (f"path: {root}\ntrain: train.txt\nval: val.txt\ntest: test.txt\n"
            "names:\n  0: turtle\n")
    (destination / "turtles.yaml").write_text(yaml, "utf-8")
    (destination / "split_summary.json").write_text(json.dumps(counts, indent=2), "utf-8")
    print(json.dumps(counts, indent=2))
    return destination / "turtles.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--augment", action="store_true",
                        help="Generate lighting/weather/crop/hard-negative augmentations for train split only")
    args = parser.parse_args()
    build_dataset(args.source, augment=args.augment)
