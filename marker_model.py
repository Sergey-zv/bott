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
    kind: str = "soft"

    @property
    def center(self):
        return self.x, self.y


def highpass(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (0, 0), 2)


def stroke_mask(size):
    axis = np.arange(size) - (size - 1) / 2
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    radius = np.hypot(xx, yy) * 23 / size
    return (((radius >= 6.5) & (radius <= 10.5)) | (radius <= 2)).astype(np.uint8)


class MarkerDetector:
    def __init__(self, settings=None):
        settings = settings or {}
        path = Path(settings.get("model", "models/marker_contrast.npz"))
        self.path = path if path.is_absolute() else ROOT / path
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

        self.reticle_templates = []
        self.locked_threshold = float(settings.get("locked_threshold", 0.48))
        self.soft_threshold = float(settings.get("soft_threshold", 0.48))
        self.max_center_saturation = float(settings.get("max_center_saturation", 100.0))
        reticle_path = settings.get("reticle_model", "models/reticle_templates.npz")
        if reticle_path:
            rpath = Path(reticle_path)
            rpath = rpath if rpath.is_absolute() else ROOT / rpath
            if rpath.is_file():
                meta_path = rpath.with_suffix(".json")
                if meta_path.is_file():
                    meta = json.loads(meta_path.read_text("utf-8"))
                    self.locked_threshold = float(settings.get("locked_threshold", meta.get("locked_threshold", 0.48)))
                    self.soft_threshold = float(settings.get("soft_threshold", meta.get("soft_threshold", 0.48)))
                    self.max_center_saturation = float(
                        settings.get("max_center_saturation", meta.get("max_center_saturation", 100.0))
                    )
                with np.load(rpath, allow_pickle=False) as rdata:
                    for key, kind, radius in (
                        ("locked_white", "locked", 10.5),
                        ("locked_grey", "locked", 10.5),
                        ("soft_legacy", "soft", 8.5),
                        ("soft_circle", "soft", 8.5),
                    ):
                        if key in rdata:
                            arr = rdata[key].astype(np.float32)
                            if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and arr.std() >= .01:
                                self.reticle_templates.append((kind, radius, arr))

    def _detect_reticles(self, image):
        height, width = image.shape[:2]
        contrast = highpass(image)
        sat_full = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
        hits = []
        for kind, radius, tmpl in self.reticle_templates:
            size = tmpl.shape[0]
            half = size // 2
            if height <= size + 2 or width <= size + 2:
                continue
            threshold = self.locked_threshold if kind == "locked" else self.soft_threshold
            response = cv2.matchTemplate(contrast, tmpl, cv2.TM_CCOEFF_NORMED)
            response[~np.isfinite(response)] = -1.0
            response[:max(0, round(height * .14) - half), :] = -1.0
            response[max(0, round(height * .86) - half):, :] = -1.0
            # Exclude [Мир] chat box (bottom-left) and hotbar (bottom-right).
            response[max(0, round(height * .64) - half):, :max(0, round(width * .27) - half)] = -1.0
            response[max(0, round(height * .75) - half):, max(0, round(width * .83) - half):] = -1.0
            center_sat = sat_full[half:height - half, half:width - half]
            response[center_sat > self.max_center_saturation + 15.0] = -1.0
            local = response >= cv2.dilate(response, np.ones((9, 9), np.uint8))
            ys, xs = np.where(local & (response >= threshold))
            if not len(xs):
                continue
            scores = response[ys, xs]
            for index in np.argsort(scores)[-12:]:
                score = float(scores[index])
                cx = int(xs[index] + half)
                cy = int(ys[index] + half)
                patch_sat = sat_full[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
                if patch_sat.size and float(np.median(patch_sat)) > self.max_center_saturation:
                    continue
                if score <= 1.0001:
                    hits.append(Marker(float(cx), float(cy), radius, min(1.0, score), score - threshold, kind=kind))
        # Highest template match wins at each position (break exact ties in favor of "locked").
        accepted = []
        for marker in sorted(hits, key=lambda h: (h.score, 1 if h.kind == "locked" else 0), reverse=True):
            if all(math.dist(marker.center, other.center) > 16.0 for other in accepted):
                accepted.append(marker)
        return accepted[:8]

    def detect(self, image):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Marker input must be uint8 BGR")
        height, width = image.shape[:2]
        if min(height, width) < 64:
            return []
        if self.reticle_templates:
            return self._detect_reticles(image)
        contrast = highpass(image)
        squared = contrast * contrast
        hits = []
        for template, mask in self.templates:
            size = template.shape[0]
            half = (size - 1) / 2
            response = cv2.matchTemplate(contrast, template, cv2.TM_CCORR_NORMED, mask=mask)
            # Near-zero variance can produce inf/NaN or spurious perfect matches.
            energy = cv2.matchTemplate(squared, mask.astype(np.float32), cv2.TM_CCORR)
            response[~np.isfinite(response)] = -1
            response[energy < float(mask.sum()) * 9] = -1
            response[:max(0, round(height * .14 - half))] = -1
            response[max(0, round(height * .86 - half)):] = -1
            # Text and hotbar icons can resemble tiny rings; they are never attack evidence.
            response[round(height * .60):, :round(width * .34)] = -1
            response[round(height * .75):, round(width * .83):] = -1
            local = response >= cv2.dilate(response, np.ones((9, 9), np.uint8))
            threshold = self.threshold if size == 23 else max(.7, self.threshold)
            ys, xs = np.where(local & (response >= threshold))
            if not len(xs):
                continue
            scores = response[ys, xs]
            for index in np.argsort(scores)[-12:]:
                score = float(scores[index])
                if score <= 1.0001:
                    hits.append(Marker(float(xs[index] + half), float(ys[index] + half),
                                       8.5 * size / 23, min(1, score), score - threshold))
        accepted = []
        for marker in sorted(hits, key=lambda hit: hit.score, reverse=True):
            if all(math.dist(marker.center, other.center) > 12 for other in accepted):
                accepted.append(marker)
        return accepted[:8]
