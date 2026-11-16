"""Foreground-only UI marker model. Correlation scores are not probabilities."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


@dataclass
class Marker:
    x: float
    y: float
    radius: float
    score: float
    margin: float = 0.0

    @property
    def center(self):
        return self.x, self.y


def highpass(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray-cv2.GaussianBlur(gray, (0, 0), 2)


def stroke_mask(size):
    axis = np.arange(size)-(size-1)/2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    radius = np.hypot(xx, yy)*23/size
    return (((radius >= 6.5) & (radius <= 10.5)) | (radius <= 2)).astype(np.uint8)


class MarkerDetector:
    def __init__(self, settings=None):
        settings = settings or {}
        path = Path(settings.get("model", "models/marker_contrast.npz"))
        self.path = path if path.is_absolute() else ROOT/path
        if not self.path.is_file() or not self.path.with_suffix(".json").is_file():
            raise FileNotFoundError("Marker model is missing; run train_marker.py")
        info = json.loads(self.path.with_suffix(".json").read_text("utf-8"))
        self.threshold = float(info["correlation_threshold"])
        if not .4 <= self.threshold <= .9:
            raise ValueError("Invalid marker correlation threshold")
        with np.load(self.path, allow_pickle=False) as model:
            template = model["template"].astype(np.float32)
        if template.shape != (23, 23) or not np.isfinite(template).all() or template.std() < .01:
            raise ValueError("Invalid foreground marker template")
        self.templates = []
        for size in (21, 23, 25):
            resized = cv2.resize(template, (size, size), interpolation=cv2.INTER_LINEAR)
            self.templates.append((resized, stroke_mask(size)))

    def detect(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Marker input must be uint8 BGR")
        height, width = image.shape[:2]
        if min(height, width) < 64:
            return []
        contrast = highpass(image)
        squared = contrast*contrast
        hits = []
        for template, mask in self.templates:
            size = template.shape[0]
            half = (size-1)/2
            response = cv2.matchTemplate(contrast, template, cv2.TM_CCORR_NORMED, mask=mask)
            # Near-zero variance can produce inf/NaN or spurious perfect matches.
            energy = cv2.matchTemplate(squared, mask.astype(np.float32), cv2.TM_CCORR)
            response[~np.isfinite(response)] = -1
            response[energy < float(mask.sum())*9] = -1
            response[:max(0, round(height*.14-half))] = -1
            response[max(0, round(height*.86-half)):] = -1
            # Text and hotbar icons can resemble tiny rings; they are never attack evidence.
            response[round(height*.60):, :round(width*.34)] = -1
            response[round(height*.75):, round(width*.83):] = -1
            local = response >= cv2.dilate(response, np.ones((9, 9), np.uint8))
            threshold = self.threshold if size == 23 else max(.7, self.threshold)
            ys, xs = np.where(local & (response >= threshold))
            if not len(xs):
                continue
            scores = response[ys, xs]
            for index in np.argsort(scores)[-12:]:
                score = float(scores[index])
                if score <= 1.0001:
                    hits.append(Marker(float(xs[index]+half), float(ys[index]+half),
                                       8.5*size/23, min(1, score), score-threshold))
        accepted = []
        for marker in sorted(hits, key=lambda hit: hit.score, reverse=True):
            if all(math.dist(marker.center, other.center) > 12 for other in accepted):
                accepted.append(marker)
        return accepted[:8]
