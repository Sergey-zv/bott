"""Train standalone YOLO11n exit-boundary detector (models/exit_guard.pt) without touching turtles.pt."""
import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime

from exit_dataset import EXIT_CLASSES, build_exit_dataset
from vision import ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="exit-guard-yolo11n")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.epochs <= 200 and 1 <= args.batch <= 8):
        raise ValueError("Use 1..200 epochs and batch 1..8 on this laptop")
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
    if device == "cpu" and args.epochs > 5:
        raise RuntimeError("CPU mode is limited to a <=5 epoch smoke test; full training needs CUDA")

    data_yaml, counts = build_exit_dataset(augment=not args.no_augment)
    print(f"Exit guard dataset ready: {counts}", flush=True)
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    pretrained = models / "yolo11n.pt"
    if not pretrained.is_file():
        raise FileNotFoundError(f"Base weights missing: {pretrained}")
    run_name = args.name
    if (ROOT / "training" / run_name).exists():
        run_name = f"{run_name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    model = YOLO(str(pretrained))
    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=imgsz, batch=args.batch,
        device=device, workers=0, seed=42, deterministic=True, patience=24,
        project=str(ROOT / "training"), name=run_name, exist_ok=False,
        pretrained=True, optimizer="AdamW", lr0=.0008, lrf=.05, cos_lr=True,
        nbs=16, warmup_bias_lr=0.0,
        freeze=0, mosaic=.35, close_mosaic=15, degrees=6, translate=.08,
        scale=.25, fliplr=.5, flipud=0, hsv_h=.03, hsv_s=.45, hsv_v=.40,
        plots=True, cache=False, amp=True, verbose=False,
    )
    best = model.trainer.best
    if not best.is_file():
        raise RuntimeError("Exit guard training finished without a best.pt checkpoint")
    deployed = models / "exit_guard.pt"
    if deployed.exists():
        backup = models / ("exit_guard-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".pt")
        shutil.copy2(deployed, backup)
    shutil.copy2(best, deployed)
    metadata = {
        "trained_at": datetime.now(UTC).isoformat(),
        "architecture": "YOLO11n",
        "pretrained_source": "Ultralytics official yolo11n.pt",
        "classes": EXIT_CLASSES,
        "epochs_requested": args.epochs,
        "imgsz": imgsz,
        "batch": args.batch,
        "device": device,
        "augmented_train": not args.no_augment,
        "counts": counts,
        "checkpoint": str(best),
        "exit_annotations_sha256": hashlib.sha256((ROOT / "exit_annotations.json").read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(deployed.read_bytes()).hexdigest(),
        "torch": torch.__version__,
    }
    (models / "exit_guard.metadata.json").write_text(json.dumps(metadata, indent=2), "utf-8")
    print(f"Deployed standalone exit-guard weights (turtles.pt untouched): {deployed}", flush=True)


if __name__ == "__main__":
    main()
