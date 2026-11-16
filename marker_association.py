"""A marker alone never creates a turtle or authorizes attacking stale coordinates."""
import math
from dataclasses import replace

from detection_metrics import iou


def marker_inside(marker, target):
    x, y, width, height = target.box
    return x <= marker.x <= x+width and y <= marker.y <= y+height


def recover_turtle(image, marker, detector):
    """One additional real detector call; map crop coordinates back to the frame."""
    height, width = image.shape[:2]
    crop_width, crop_height = min(512, width), min(384, height)
    left = max(0, min(width-crop_width, round(marker.x-crop_width/2)))
    top = max(0, min(height-crop_height, round(marker.y-crop_height/2)))
    recovered = []
    for target in detector.detect(image[top:top+crop_height, left:left+crop_width]):
        x, y, w, h = target.box
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            continue
        if not (0 <= x < x+w <= crop_width and 0 <= y < y+h <= crop_height):
            continue
        translated = replace(target, box=(x+left, y+top, w, h))
        if marker_inside(marker, translated):
            recovered.append(translated)
    return recovered


def merge_recovered(original, recovered):
    result = list(original)
    for target in recovered:
        duplicate = next((index for index, old in enumerate(result) if iou(old.box, target.box) >= .5), None)
        if duplicate is None:
            result.append(target)
        elif result[duplicate].score < target.score:
            result[duplicate] = target
    return result


class LockConfirmation:
    def __init__(self, frames=2, max_gap=.8):
        self.frames, self.max_gap = frames, max_gap
        self.reset()

    def reset(self):
        self.target_id = None
        self.last_seen = None
        self.streak = 0

    def update(self, marker, confirmed, target, target_id, pending, now):
        if (not confirmed or marker is None or target is None or target_id is None
                or pending or not marker_inside(marker, target)):
            self.reset()
            return False
        if (self.target_id != target_id or self.last_seen is None
                or now <= self.last_seen or now-self.last_seen > self.max_gap):
            self.streak = 0
        self.target_id, self.last_seen = target_id, now
        self.streak += 1
        return self.streak >= self.frames
