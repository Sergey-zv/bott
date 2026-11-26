"""Standalone beach-exit boundary detector & out-of-bounds target filter.

Runs a separate YOLO11n checkpoint (models/exit_guard.pt) so models/turtles.pt
is never modified or degraded.
"""
import warnings

# Тишина в консоли: ultralytics пишет «half is deprecated» через logging, а не через
# warnings, поэтому фильтры живут в quiet_warnings.py и закрывают оба канала.
import quiet_warnings

quiet_warnings.apply()

import logging
import math
import os
from pathlib import Path

import numpy as np
from vision import ROOT, Detection
from yolo_detector import normalize_daylight

logger = logging.getLogger(__name__)
_WARNED_MISSING = set()


class ExitGuardDetector:
    def __init__(self, config, model_factory=None):
        settings = config.get("exit_guard") or {}
        self.enabled = bool(settings.get("enabled", False))
        self.available = False
        self.model = None
        self.class_names = {}
        self.confidence = float(settings.get("confidence", 0.35))
        self.iou = float(settings.get("iou", 0.45))
        self.imgsz = int(settings.get("imgsz", 640))
        self.max_det = int(settings.get("max_det", 8))
        self.normalize_lighting = bool(settings.get("normalize_lighting", True))
        if not self.enabled:
            return
        if not (0 < self.confidence <= 1 and 0 < self.iou <= 1):
            raise ValueError("exit_guard confidence and IoU must be in (0, 1]")
        if self.imgsz < 320 or self.imgsz > 1280 or self.imgsz % 32:
            raise ValueError("exit_guard imgsz must be a multiple of 32 in 320..1280")
        if not 1 <= self.max_det <= 32:
            raise ValueError("exit_guard max_det must be in 1..32")
        weights = settings.get("weights", "models/exit_guard.pt")
        if not isinstance(weights, str) or not weights.strip():
            raise ValueError("Set exit_guard.weights to a valid .pt path")
        self.weights = Path(weights)
        if not self.weights.is_absolute():
            self.weights = ROOT / self.weights
        if self.weights.suffix != ".pt" or not self.weights.is_file():
            if settings.get("optional_weights", True) and model_factory is None:
                key = str(self.weights)
                if key not in _WARNED_MISSING:
                    _WARNED_MISSING.add(key)
                    logger.warning(
                        "Exit guard weights not found (%s); running without exit boundary until retrain_exit.cmd is run.",
                        self.weights,
                    )
                return
            raise FileNotFoundError(f"Exit guard weights not found: {self.weights}. Run train_exit_guard.py first.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
        self.device = settings.get("device") or (config.get("yolo") or {}).get("device", "auto")
        if model_factory is None:
            import torch
            from ultralytics import YOLO

            if self.device == "auto":
                gpu_ready = torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0] >= .25 * 2**30
                self.device = "0" if gpu_ready else "cpu"
            model_factory = YOLO
        elif self.device == "auto":
            self.device = "cpu"
        # FP16 на видеокарте: меньше видеопамяти и быстрее (на CPU не поддерживается).
        want_half = bool(settings.get("half", True))
        self.half = want_half and str(self.device) != "cpu"
        self.model = model_factory(str(self.weights), task="detect")
        if getattr(self.model, "task", None) != "detect":
            raise ValueError("exit_guard checkpoint must be an object detection model")
        names = self.model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        if not isinstance(names, dict):
            raise TypeError("Invalid exit_guard model class names")
        for idx, name in names.items():
            norm = str(name).strip().lower()
            if norm in ("exit_camp", "exit_log"):
                self.class_names[int(idx)] = norm
        if set(self.class_names.values()) != {"exit_camp", "exit_log"}:
            raise ValueError("exit_guard checkpoint must contain 'exit_camp' and 'exit_log' classes")
        self.class_ids = sorted(self.class_names)
        self.available = True

    def detect(self, image):
        if not self.available or self.model is None:
            return []
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("exit_guard input must be a BGR uint8 HWC image")
        h, w = image.shape[:2]
        source = normalize_daylight(image) if self.normalize_lighting else image
        results = self.model.predict(
            source=np.ascontiguousarray(source),
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.class_ids,
            max_det=self.max_det,
            half=self.half,
            verbose=False,
            save=False,
        )
        if len(results) != 1:
            raise RuntimeError("Expected exactly one YOLO result for one frame")
        boxes = results[0].boxes
        if boxes is None:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        detections = []
        for coords, confidence, class_id in zip(xyxy, confidences, classes, strict=True):
            if not (np.isfinite(coords).all() and math.isfinite(float(confidence))
                    and math.isfinite(float(class_id))):
                continue
            cid = int(class_id)
            if class_id != cid or cid not in self.class_names or not (self.confidence <= confidence <= 1):
                continue
            x1, y1, x2, y2 = coords
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            x1, y1, x2, y2 = map(int, (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            detections.append(Detection((x1, y1, x2 - x1, y2 - y1), float(confidence), self.class_names[cid]))
        return sorted(detections, key=lambda item: item.score, reverse=True)[:self.max_det]


def _norm_box(det, width, height):
    x, y, w, h = det.box
    return (x / width, y / height, (x + w) / width, (y + h) / height)


def is_beyond_exit(turtle, camp_box, log_box, width, height):
    """Return True when a small distant turtle sits beyond the beach exit horizon."""
    if camp_box is None:
        return False
    tx, ty, tw, th = turtle.box
    tw_n = tw / width
    ty2 = (ty + th) / height
    t_cx = (tx + tw * 0.5) / width
    # Never filter close or mid-beach foreground turtles.
    if tw_n >= 0.11 or ty2 >= 0.44:
        return False
    cx1, _, cx2, cy2 = camp_box
    if log_box is not None:
        lx1, ly1, lx2, _ = log_box
        corr_x1 = min(cx1, lx1) - 0.12
        corr_x2 = max(cx2, lx2) + 0.06
        if (cx1 - 0.08 <= t_cx <= lx1 + 0.06) and lx1 >= 0.45 and ty2 <= max(cy2 + 0.12, ly1 + 0.08):
            return True
    else:
        corr_x1 = cx1 - 0.15
        corr_x2 = cx2 + 0.18
    return (corr_x1 <= t_cx <= corr_x2) and (ty2 <= cy2 + 0.10)


def evaluate_exit_guard(exit_detections, turtles, width, height):
    """Assess whether the player is at the exit bottleneck and flag beyond-exit turtles."""
    if not exit_detections:
        return False, set()
    camp_det = max((d for d in exit_detections if d.name == "exit_camp"), key=lambda d: d.score, default=None)
    log_det = max((d for d in exit_detections if d.name == "exit_log"), key=lambda d: d.score, default=None)
    camp_box = _norm_box(camp_det, width, height) if camp_det is not None else None
    log_box = _norm_box(log_det, width, height) if log_det is not None else None

    oob = {
        idx for idx, turtle in enumerate(turtles)
        if is_beyond_exit(turtle, camp_box, log_box, width, height)
    }

    exit_close = False
    if camp_box is not None:
        cx1, cy1, cx2, cy2 = camp_box
        camp_cx = (cx1 + cx2) * 0.5
        camp_w = cx2 - cx1
        camp_h = cy2 - cy1
        if log_box is not None:
            lx1, _, _, ly2 = log_box
            exit_close = (0.18 <= camp_cx <= 0.82) and camp_w >= 0.20 and lx1 >= 0.48 and ly2 >= 0.38
        else:
            exit_close = (0.20 <= camp_cx <= 0.80) and camp_w >= 0.24 and camp_h >= 0.135 and cy2 >= 0.20
    return exit_close, oob
