"""Local YOLO turtle detection. No template fallback and no COCO class substitution."""
import warnings

# Тишина в консоли: ultralytics пишет «half is deprecated» через logging, а не через
# warnings, поэтому фильтры живут в quiet_warnings.py и закрывают оба канала.
import quiet_warnings

quiet_warnings.apply()

import math
import os
from pathlib import Path

import cv2
import numpy as np
from vision import ROOT, Detection


def normalize_daylight(image):
    """Adapt cold/dark dusk/night world frames toward sunny daytime BGR balance for YOLO.

    Leaves already-warm sunny daytime frames and dark UI menu screens (< 38 mean) untouched.
    """
    h = image.shape[0]
    sample = image[round(h * 0.25):round(h * 0.85), :]
    if sample.size == 0:
        return image
    cur = sample.mean(axis=(0, 1))
    if float(cur.mean()) < 38.0 or (cur[2] >= 165.0 and (cur[0] - cur[2]) <= 4.0):
        return image
    target = np.array([170.0, 185.0, 198.0], dtype=np.float32)
    gains = np.clip(target / np.maximum(cur.astype(np.float32), 35.0), 0.85, 2.8)
    ramp = np.arange(256, dtype=np.float32)
    out = np.empty_like(image)
    for channel in range(3):
        lut = np.clip(np.round(ramp * gains[channel]), 0, 255).astype(np.uint8)
        out[:, :, channel] = cv2.LUT(image[:, :, channel], lut)
    return out


class YoloDetector:
    def __init__(self, config, model_factory=None):
        settings = config.get("yolo")
        if not isinstance(settings, dict):
            raise TypeError("Missing yolo configuration")
        self.confidence = float(settings.get("confidence", .45))
        self.iou = float(settings.get("iou", .5))
        self.imgsz = int(settings.get("imgsz", 640))
        self.max_det = int(settings.get("max_det", 32))
        self.normalize_lighting = bool(settings.get("normalize_lighting", True))
        if not (0 < self.confidence <= 1 and 0 < self.iou <= 1):
            raise ValueError("YOLO confidence and IoU must be in (0, 1]")
        if self.imgsz < 320 or self.imgsz > 1280 or self.imgsz % 32:
            raise ValueError("YOLO imgsz must be a multiple of 32 in 320..1280")
        if not 1 <= self.max_det <= 100:
            raise ValueError("YOLO max_det must be in 1..100")
        weights = settings.get("weights")
        if not isinstance(weights, str) or not weights.strip():
            raise ValueError("Set yolo.weights to locally trained turtle weights")
        self.weights = Path(weights)
        if not self.weights.is_absolute():
            self.weights = ROOT / self.weights
        if self.weights.suffix != ".pt" or not self.weights.is_file():
            raise FileNotFoundError(f"Turtle weights not found: {self.weights}. Run train_yolo.py first.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
        self.device = settings.get("device", "auto")
        if model_factory is None:
            import torch
            from ultralytics import YOLO

            if self.device == "auto":
                gpu_ready = torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0] >= .25 * 2**30
                self.device = "0" if gpu_ready else "cpu"
            model_factory = YOLO
        elif self.device == "auto":
            self.device = "cpu"
        # FP16 на видеокарте: вдвое меньше видеопамяти и примерно вдвое быстрее.
        # На CPU half не поддерживается, поэтому там всегда False.
        want_half = bool(settings.get("half", True))
        self.half = want_half and str(self.device) != "cpu"
        self.model = model_factory(str(self.weights), task="detect")
        if getattr(self.model, "task", None) != "detect":
            raise ValueError("The checkpoint must be an object detection model")
        names = self.model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        if not isinstance(names, dict):
            raise TypeError("Invalid model class names")
        self.class_ids = [int(index) for index, name in names.items()
                          if str(name).strip().lower() == "turtle"]
        if len(self.class_ids) != 1:
            raise ValueError("Checkpoint must contain exactly one class named 'turtle'; train custom weights")

    def detect(self, image):
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("YOLO input must be a BGR uint8 HWC image")
        h, w = image.shape[:2]
        source = normalize_daylight(image) if self.normalize_lighting else image
        results = self.model.predict(
            source=np.ascontiguousarray(source), conf=self.confidence, iou=self.iou,
            imgsz=self.imgsz, device=self.device, classes=self.class_ids,
            max_det=self.max_det, half=self.half, verbose=False, save=False,
        )
        if len(results) != 1:
            raise RuntimeError("Expected exactly one YOLO result for one frame")
        boxes = results[0].boxes
        if boxes is None:
            return []
        # Ultralytics already maps letterboxed output back to input-image coordinates.
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        detections = []
        for coords, confidence, class_id in zip(xyxy, confidences, classes, strict=True):
            if not (np.isfinite(coords).all() and math.isfinite(float(confidence))
                    and math.isfinite(float(class_id))):
                continue
            if (class_id != int(class_id) or int(class_id) not in self.class_ids
                    or not self.confidence <= confidence <= 1):
                continue
            x1, y1, x2, y2 = coords
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            x1, y1, x2, y2 = map(int, (math.floor(x1), math.floor(y1),
                                      math.ceil(x2), math.ceil(y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            detections.append(Detection((x1, y1, x2-x1, y2-y1), float(confidence), "turtle"))
        return sorted(detections, key=lambda item: item.score, reverse=True)[:self.max_det]


def select_target(detections, width, height):
    """Compatibility wrapper for callers that do not need temporal association."""
    from targeting import select_target as ranked_selection
    return ranked_selection(detections, width, height)
