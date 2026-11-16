"""Export reviewed labels, preserving explicit capture-session train/val/test splits."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
from vision import ROOT, read_image, write_image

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


def build_dataset(source=None, destination=None):
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    source = Path(source or (ROOT / config["source_dir"]).resolve())
    destination = Path(destination or ROOT / "dataset")
    data = load_annotations()
    hashes = {}
    counts = {split: {"images": 0, "objects": 0} for split in SPLITS}
    # Verify every source before writing derived files.
    for row in data["images"]:
        digest = hashlib.sha256((source / row["file"]).read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != row["split"]:
            raise ValueError(f"Identical image occurs across splits: {row['file']}")
        hashes[digest] = row["split"]
    for row in data["images"]:
        image = read_image(source / row["file"])
        h, w = image.shape[:2]
        split, stem = row["split"], Path(row["file"]).stem
        image_path = destination / "images" / split / f"{stem}.jpg"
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
    # Explicit lists prevent stale files in export directories entering a split.
    for split in SPLITS:
        files = [f"./images/{split}/{Path(row['file']).stem}.jpg"
                 for row in data["images"] if row["split"] == split]
        (destination / f"{split}.txt").write_text("\n".join(files) + "\n", "utf-8")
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
    args = parser.parse_args()
    build_dataset(args.source)
