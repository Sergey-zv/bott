"""Recognition works on normalized 1280x720 frames; no game/process access."""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, image)[1].tofile(str(path))


def normalize(image, width=1280):
    h, w = image.shape[:2]
    if abs(w / h - 16 / 9) > 0.025:
        raise ValueError(f"Expected a 16:9 client area, got {w}x{h}")
    return cv2.resize(image, (width, round(width * 9 / 16)))


def crop(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[round(y1 * h):round(y2 * h), round(x1 * w):round(x2 * w)]


def edges(image):
    return cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 65, 150)


@dataclass
class Detection:
    box: tuple
    score: float
    name: str

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


@dataclass
class Observation:
    turtle: Detection | None = None
    turtles: list[Detection] = field(default_factory=list)
    harvest: bool = False
    busy: bool = False
    missing_knife: bool = False
    equipment: bool = False
    knife_list: bool = False
    knife_available: bool = False
    knife_equipped: bool = False
    hud: bool = False
    alive: bool = False
    green: bool = False
    green_center: tuple | None = None
    target_lock: bool = False
    world_visible: bool = False
    compass_visible: bool = False
    health_state: str = "unknown"
    health_fraction: float | None = None
    target_id: int | None = None
    target_pending: bool = False
    target_missing_for: float = 0.0
    markers: list = field(default_factory=list)
    marker_reason: str = "not_visible"
    marker_streak: int = 0
    marker_confirmed: bool = False
    marker_roi_attempted: bool = False
    scores: dict = field(default_factory=dict)


class Vision:
    def __init__(self, config, assets=None, detector=None):
        from marker_association import LockConfirmation
        from marker_detector import MarkerTracker
        from marker_model import MarkerDetector
        from screen_state import ScreenRecognizer
        from targeting import TargetSelector
        from yolo_detector import YoloDetector
        self.config = config
        self.width = config["analysis_width"]
        self.height = round(self.width * 9 / 16)
        self.assets = Path(assets or ROOT / "assets")
        self.templates = []
        self.detector = detector if detector is not None else YoloDetector(config)
        self.selector = TargetSelector(self.width, self.height, config.get("targeting"))
        self.marker_detector = MarkerDetector(config.get("marker"))
        self.marker_tracker = MarkerTracker(config.get("marker"))
        self.lock_confirmation = LockConfirmation()
        references = [read_image(path) for path in sorted(self.assets.glob("compass-center*.png"))]
        self.screen = ScreenRecognizer(references, config.get("low_health_fraction", .2))
        manifest = json.loads((self.assets / "manifest.json").read_text("utf-8"))
        for item in manifest:
            if item["kind"] in ("turtle", "target_lock"):
                continue
            image = read_image(self.assets / item["file"])
            self.templates.append((item, edges(image)))

    def reset_tracking(self):
        self.selector.reset()
        self.marker_tracker.reset()
        self.lock_confirmation.reset()

    def warmup(self):
        """Initialize model kernels without capturing the desktop or sending input."""
        self.detector.detect(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        self.reset_tracking()

    def observe(self, raw, now=None):
        from marker_association import marker_inside, merge_recovered, recover_turtle
        now = time.monotonic() if now is None else now
        image = normalize(raw, self.width)
        edge_image = edges(image)
        obs = Observation()
        obs.turtles = self.detector.detect(image)
        obs.scores["turtle"] = max((target.score for target in obs.turtles), default=0.0)
        for item, template in self.templates:
            kind = item["kind"]
            region = item.get("region", [0.04, 0.12, 0.96, 0.83])
            search = crop(edge_image, region)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            obs.scores[kind] = max(obs.scores.get(kind, 0), float(score))
            threshold = self.config["ui_threshold"]
            if score < threshold:
                continue
            setattr(obs, kind, True)
        blocked = obs.equipment or obs.knife_list
        screen = self.screen.observe(image, blocked=blocked)
        obs.world_visible = screen.world_visible
        obs.compass_visible = screen.compass_visible
        obs.health_state = screen.health_state
        obs.health_fraction = screen.health_fraction
        obs.hud = screen.health_fraction is not None
        obs.alive = screen.health_state == "healthy"
        obs.scores["compass"] = screen.compass_score
        if blocked:
            self.reset_tracking()
        if obs.world_visible:
            obs.markers = self.marker_detector.detect(image)
            tracked = self.marker_tracker.update(obs.markers, now)
        else:
            self.marker_tracker.reset()
            self.lock_confirmation.reset()
            tracked = self.marker_tracker.update([], now)
        obs.marker_reason = tracked.reason
        obs.marker_streak = tracked.streak
        obs.marker_confirmed = tracked.confirmed
        obs.scores["target_lock"] = max((marker.score for marker in obs.markers), default=0)
        marker = tracked.marker
        if (tracked.confirmed and marker is not None
                and self.config.get("marker", {}).get("roi_recovery", True)
                and not any(marker_inside(marker, target) for target in obs.turtles)):
            obs.marker_roi_attempted = True
            recovered = recover_turtle(image, marker, self.detector)
            obs.turtles = merge_recovered(obs.turtles, recovered)
        lock_locations = [marker.center] if tracked.confirmed and marker is not None else []
        selection = self.selector.update(obs.turtles if obs.world_visible else [], now, lock_locations)
        obs.turtle = selection.target
        obs.target_id = selection.target_id
        obs.target_pending = selection.pending
        obs.target_missing_for = selection.missing_for
        obs.target_lock = self.lock_confirmation.update(
            marker, tracked.confirmed, obs.turtle, obs.target_id, obs.target_pending, now)
        if tracked.confirmed and obs.turtle is None:
            obs.marker_reason = "marker_without_fresh_turtle"
        hsv = cv2.cvtColor(crop(image, [0.20, 0.25, 0.82, 0.85]), cv2.COLOR_BGR2HSV)
        green_mask = cv2.inRange(hsv, (35, 95, 150), (90, 255, 255))
        obs.green = green_mask.sum() / 255 > 15
        ys, xs = np.where(green_mask > 0)
        if len(xs):
            obs.green_center = (round((.20 + .62 * xs.mean() / green_mask.shape[1]) * self.width),
                                round((.25 + .60 * ys.mean() / green_mask.shape[0]) * self.height))
        return obs, image


def annotate(image, observation):
    image = image.copy()
    for marker in observation.markers:
        color = (0, 255, 0) if observation.target_lock else (255, 0, 255)
        cv2.circle(image, tuple(round(value) for value in marker.center), round(marker.radius)+3, color, 1)
    for target in observation.turtles:
        x, y, w, h = target.box
        color = (0, 255, 255) if target is observation.turtle else (255, 160, 0)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.putText(image, f"turtle {target.score:.3f}", (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if observation.green_center is not None:
        cv2.circle(image, tuple(round(v) for v in observation.green_center), 6, (0, 170, 0), -1)
    flags = [name for name in ("harvest", "busy", "missing_knife", "equipment",
                              "knife_list", "knife_available", "knife_equipped",
                              "hud", "alive", "green", "target_lock") if getattr(observation, name)]
    cv2.putText(image, " | ".join(flags), (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1)
    status = (f"world={observation.world_visible} HP={observation.health_state} "
              f"target={observation.target_id} pending={observation.target_pending} "
              f"missing={observation.target_missing_for:.2f}s")
    cv2.putText(image, status, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 1)
    marker_status = (f"marker={observation.marker_reason} streak={observation.marker_streak} "
                     f"ROI={observation.marker_roi_attempted} lock={observation.target_lock}")
    cv2.putText(image, marker_status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 1)
    return image
