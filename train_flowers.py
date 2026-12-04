"""Обучение отдельной YOLO11n-модели для Сборщика цветов (models/flowers.pt)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime

from flower_dataset import build_flower_dataset, load_flower_annotations
from vision import ROOT


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11n weights for Flower Gatherer")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="flowers-yolo11n")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable offline lighting/weather/crop train-split augmentation")
    args = parser.parse_args()
    if not (1 <= args.epochs <= 200 and 1 <= args.batch <= 8):
        raise ValueError("Use 1..200 epochs and batch 1..8")

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
    import torch
    from ultralytics import YOLO

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    imgsz = args.imgsz
    if device != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: choose --device cpu explicitly")
        free, total = torch.cuda.mem_get_info(0)
        print(f"CUDA VRAM free={free/2**30:.2f} GiB / {total/2**30:.2f} GiB", flush=True)
        if free < 1.5 * 2**30:
            raise RuntimeError("Less than 1.5 GiB VRAM free. Close GPU workloads manually or use CPU.")
        if imgsz > 640 and free < 2.6 * 2**30:
            print(f"Free VRAM < 2.6 GiB; stepping training imgsz from {imgsz} down to 640 for safety.", flush=True)
            imgsz = 640
    if device == "cpu" and args.epochs > 5:
        raise RuntimeError("CPU mode is limited to a <=5 epoch smoke test; full training needs CUDA")

    ann_data = load_flower_annotations()
    data_yaml = build_flower_dataset(augment=not args.no_augment)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    pretrained = models / "yolo11n.pt"
    if not pretrained.is_file():
        raise FileNotFoundError(f"Базовые веса {pretrained} не найдены.")

    run_name = args.name
    if (ROOT / "training" / run_name).exists():
        run_name = f"{run_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    model = YOLO(str(pretrained))
    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=imgsz, batch=args.batch,
        device=device, workers=0, seed=42, deterministic=True, patience=24,
        project=str(ROOT / "training"), name=run_name, exist_ok=False,
        pretrained=True, optimizer="AdamW", lr0=0.0008, lrf=0.05, cos_lr=True,
        nbs=16, warmup_bias_lr=0.0,
        freeze=0, mosaic=0.5, close_mosaic=15, degrees=8, translate=0.1,
        scale=0.35, fliplr=0.5, flipud=0, hsv_h=0.04, hsv_s=0.55, hsv_v=0.45,
        plots=True, cache=False, amp=True, verbose=False,
    )
    best = model.trainer.best
    if not best.is_file():
        raise RuntimeError("Training finished without a best.pt checkpoint")

    deployed = models / "flowers.pt"
    if deployed.exists():
        backup = models / ("flowers-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".pt")
        shutil.copy2(deployed, backup)
    shutil.copy2(best, deployed)

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(),
        "architecture": "YOLO11n",
        "pretrained_source": "Ultralytics official yolo11n.pt",
        "classes": ann_data["class_names"],
        "epochs_requested": args.epochs,
        "imgsz": imgsz,
        "batch": args.batch,
        "device": device,
        "augmented_train": not args.no_augment,
        "checkpoint": str(best),
        "test_used_for_training": False,
        "annotations_sha256": hashlib.sha256((ROOT / "annotations_flowers.json").read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(deployed.read_bytes()).hexdigest(),
        "torch": torch.__version__,
    }
    (models / "flowers.metadata.json").write_text(json.dumps(metadata, indent=2), "utf-8")
    print(f"Deployed trained flower weights: {deployed}", flush=True)


if __name__ == "__main__":
    main()
