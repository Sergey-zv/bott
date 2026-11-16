"""Screen-space association, not 3D navigation or guaranteed object identity."""
import math
from dataclasses import dataclass

from detection_metrics import iou


def eligible(target, width, height):
    x, y, w, h = target.box
    if not all(math.isfinite(value) for value in (x, y, w, h, target.score)):
        return False
    if w <= 0 or h <= 0:
        return False
    cx, cy = target.center
    return .03 <= cx / width <= .97 and .08 <= cy / height <= .93


def contains_marker(target, markers):
    x, y, w, h = target.box
    return any(x <= mx <= x+w and y <= my <= y+h for mx, my in markers)


def priority(target, width, height):
    """Apparent size is only a proximity proxy, never a measured world distance."""
    _, _, w, h = target.box
    size = min(1.0, math.sqrt(w*h / (width*height)) / .25)
    cx, cy = target.center
    alignment = max(0.0, 1.0 - math.hypot((cx/width-.5)*1.6, (cy/height-.5)))
    return .55*size + .30*alignment + .15*target.score


def select_target(detections, width, height, markers=()):
    candidates = [target for target in detections if eligible(target, width, height)]
    marked = [target for target in candidates if contains_marker(target, markers)]
    return max(marked or candidates, key=lambda target: priority(target, width, height), default=None)


@dataclass
class Selection:
    target: object = None
    target_id: int | None = None
    pending: bool = False
    missing_for: float = 0.0


class TargetSelector:
    def __init__(self, width, height, settings=None):
        settings = settings or {}
        self.width, self.height = width, height
        self.memory_seconds = float(settings.get("memory_seconds", 1.2))
        self.association_distance = float(settings.get("association_distance", .07))
        self.max_scale_ratio = float(settings.get("max_scale_ratio", 3.0))
        if not (math.isfinite(self.memory_seconds) and 0 <= self.memory_seconds <= 3):
            raise ValueError("Target memory must be in 0..3 seconds")
        if not (0 < self.association_distance <= .25 and 1 <= self.max_scale_ratio <= 5):
            raise ValueError("Invalid target association settings")
        self.serial = 0
        self.reset()

    def reset(self):
        self.last_target = None
        self.last_seen = None
        self.last_update = None
        self.target_id = None
        self._camera_dx = 0.0
        self._camera_dy = 0.0

    def notify_camera_move(self, dx, dy=0):
        """Record bot-initiated relative camera motion so the next match tolerates expected screen shift."""
        if math.isfinite(dx) and math.isfinite(dy):
            self._camera_dx += float(dx)
            self._camera_dy += float(dy)

    def similarity(self, candidate, cam_dx=0.0, cam_dy=0.0):
        previous = self.last_target
        _, _, pw, ph = previous.box
        _, _, cw, ch = candidate.box
        ratio = cw*ch / (pw*ph)
        if not 1/self.max_scale_ratio <= ratio <= self.max_scale_ratio:
            return None
        overlap = iou(previous.box, candidate.box)
        pcx, pcy = previous.center
        ccx, ccy = candidate.center
        diag = math.hypot(self.width, self.height)
        distance = math.dist((pcx, pcy), (ccx, ccy)) / diag
        if overlap >= .08 or distance <= self.association_distance:
            return overlap*2 - distance - abs(math.log(ratio))*.1
        # Camera-turn compensation: turning right (cam_dx > 0) shifts world targets left (shift_x < 0).
        if cam_dx != 0.0 or cam_dy != 0.0:
            shift_x = ccx - pcx
            shift_y = ccy - pcy
            same_dir_x = (cam_dx == 0.0) or (shift_x * cam_dx <= 0.0) or (abs(shift_x) <= self.width * .06)
            max_shift_x = self.width * min(.58, self.association_distance + abs(cam_dx) * .005)
            max_shift_y = self.height * min(.34, self.association_distance + abs(cam_dy) * .005 + .06)
            if same_dir_x and abs(shift_x) <= max_shift_x and abs(shift_y) <= max_shift_y:
                # Prefer candidates closer to the expected horizontal direction and similar size.
                return -distance * .8 - abs(shift_y) / self.height * .4 - abs(math.log(ratio)) * .15
        return None

    def acquire(self, target, now):
        self.serial += 1
        self.target_id = self.serial
        self.last_target, self.last_seen = target, now
        return Selection(target, self.target_id)

    def update(self, detections, now, markers=()):
        if not math.isfinite(now):
            raise ValueError("Target timestamp must be finite")
        if self.last_update is not None and now < self.last_update:
            self.reset()
        self.last_update = now
        cam_dx, cam_dy = self._camera_dx, self._camera_dy
        candidates = [target for target in detections if eligible(target, self.width, self.height)]
        if self.last_seen is not None and now - self.last_seen > self.memory_seconds:
            self.last_target = None
            self.target_id = None
            self._camera_dx, self._camera_dy = 0.0, 0.0
        if self.last_target is not None:
            matches = [(self.similarity(target, cam_dx, cam_dy), target) for target in candidates]
            matches = [(score, target) for score, target in matches if score is not None]
            match = max(matches, key=lambda pair: pair[0], default=(None, None))[1]
            marked = [target for target in candidates if contains_marker(target, markers)]
            if marked:
                chosen = select_target(marked, self.width, self.height, markers)
                if chosen is not match:
                    self._camera_dx, self._camera_dy = 0.0, 0.0
                    return self.acquire(chosen, now)
            if match is not None:
                self.last_target, self.last_seen = match, now
                self._camera_dx, self._camera_dy = 0.0, 0.0
                return Selection(match, self.target_id)
            # Keep accumulated camera motion across missed/blurred frames so the target
            # still re-associates once it sharpens on the following frame.
            return Selection(None, self.target_id, True, now-self.last_seen)
        self._camera_dx, self._camera_dy = 0.0, 0.0
        chosen = select_target(candidates, self.width, self.height, markers)
        if chosen is not None:
            return self.acquire(chosen, now)
        self.last_seen = None
        return Selection()
