"""Positive world-screen evidence; missing HP is not proof of either life or death."""
from dataclasses import dataclass

import cv2
import numpy as np


def thin_bright(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((5, 3), np.uint8))


@dataclass
class ScreenState:
    world_visible: bool = False
    compass_visible: bool = False
    health_state: str = "unknown"
    health_fraction: float | None = None
    compass_score: float = 0.0


class ScreenRecognizer:
    def __init__(self, compass_template, low_health_fraction=.2):
        if not 0 < low_health_fraction < 1:
            raise ValueError("Low health fraction must be in (0, 1)")
        self.low_health_fraction = low_health_fraction
        references = compass_template if isinstance(compass_template, list) else [compass_template]
        self.templates = [thin_bright(reference) for reference in references]
        if not self.templates or any(not template.size or template.std() < 1 for template in self.templates):
            raise ValueError("Compass references must contain a visible center marker")
        self.templates.append(np.median(np.stack(self.templates), axis=0).astype(np.uint8))

    def compass(self, image):
        h, w = image.shape[:2]
        roi = image[round(h*.075):round(h*.14), round(w*.32):round(w*.68)]
        bright = thin_bright(roi)
        center = bright[:, round(bright.shape[1]*.42):round(bright.shape[1]*.58)]
        matches = []
        for template in self.templates:
            th, tw = template.shape
            if center.shape[0] >= th and center.shape[1] >= tw:
                result = cv2.matchTemplate(center, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, location = cv2.minMaxLoc(result)
                matches.append((score, location[1]+th/2))
        if not matches:
            return False, 0.0, False
        score, marker_y = max(matches)
        # The long thin compass line must cross the marker at its expected height.
        mask = (bright > 8).astype(np.uint8)
        coverage = np.max(np.array([
            (mask[max(0, row-1):min(mask.shape[0], row+2)].max(axis=0) > 0).mean()
            for row in range(mask.shape[0])
        ]))
        expected_y = (h*.104 - round(h*.075))
        aligned = abs(marker_y-expected_y) <= 7
        y_band_lo = max(0, round(expected_y) - 6)
        y_band_hi = min(bright.shape[0], round(expected_y) + 7)
        soft_mask = (bright[y_band_lo:y_band_hi] >= 4).astype(np.uint8)
        soft_cov = float(np.max([
            (soft_mask[max(0, row-1):min(soft_mask.shape[0], row+2)].max(axis=0) > 0).mean()
            for row in range(soft_mask.shape[0])
        ])) if soft_mask.shape[0] >= 3 else 0.0
        visible = (score >= .48 and coverage >= .58 and aligned) or (score >= .32 and coverage >= .82 and aligned)
        corroborated = (
            (score >= .30 and coverage >= .70 and aligned)
            or (score >= .16 and soft_cov >= .45 and aligned)
        )
        return bool(visible), float(score), bool(corroborated)

    def health(self, image):
        h, w = image.shape[:2]
        roi = image[round(h*.89):round(h*.912), round(w*.214):round(w*.425)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edge = cv2.Canny(gray, 22, 65)
        bands = cv2.dilate(edge, np.ones((3, 1), np.uint8))
        lines = np.flatnonzero((bands > 0).mean(axis=1) > .78)
        # A red background patch or bright sand/water ripple without the dark UI bar outline is not health evidence.
        pairs = [(a, b) for a in lines for b in lines if 7 <= b-a <= 11]
        if not pairs:
            return None
        top, bottom = min(pairs, key=lambda pair: abs((pair[1]-pair[0])-8))
        bot_band = gray[max(0, bottom-1):min(gray.shape[0], bottom+3)].min(axis=0).astype(float)
        interior = roi[top+1:bottom, 3:-3].astype(float)
        int_gray = gray[top+1:bottom, 3:-3]
        if not interior.size or float(bot_band.mean()) > 115.0 or float(int_gray.mean()) > 155.0:
            return None
        if float(np.median(np.abs(np.diff(bot_band)))) > 2.5:
            return None
        red = ((interior[:, :, 2] > interior[:, :, 1]*1.35)
               & (interior[:, :, 2] > 65))
        return float((red.mean(axis=0) > .35).mean())

    def observe(self, image, blocked=False):
        if blocked:
            return ScreenState()
        compass_visible, score, compass_line = self.compass(image)
        fraction = self.health(image)
        world_visible = compass_visible or (fraction is not None and compass_line)
        if fraction is not None:
            state = "low" if fraction <= self.low_health_fraction else "healthy"
        else:
            state = "hidden" if compass_visible else "unknown"
        return ScreenState(bool(world_visible), compass_visible, state, fraction, score)
