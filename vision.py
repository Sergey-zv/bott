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


WORLD_TEXT_KINDS = ("harvest", "busy", "missing_knife")

_D_YY, _D_XX = np.mgrid[-5:6, -5:6]
_D_MANHATTAN = np.abs(_D_XX) + np.abs(_D_YY)
_DIAMOND_INNER = _D_MANHATTAN <= 2
_DIAMOND_CORNER = (
    ((np.abs(_D_XX) == 3) & (np.abs(_D_YY) == 3))
    | ((np.abs(_D_XX) == 4) & (np.abs(_D_YY) == 2))
    | ((np.abs(_D_XX) == 2) & (np.abs(_D_YY) == 4))
)
_DIAMOND_RING = (_D_MANHATTAN >= 4) & (_D_MANHATTAN <= 5)
_DIAMOND_KERNEL = np.zeros((11, 11), dtype=np.float32)
_DIAMOND_KERNEL[_D_MANHATTAN <= 3] = 1.0
_DIAMOND_KERNEL[_DIAMOND_RING] = -1.0
_DIAMOND_KERNEL -= _DIAMOND_KERNEL.mean()
_DIAMOND_KERNEL /= float(np.linalg.norm(_DIAMOND_KERNEL))


def detect_carcass_diamonds(image, turtles):
    """Detect the crisp 7x7 white interact diamond (◆) on sunlit dead carcasses inside turtle boxes."""
    if not turtles:
        return []
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    hits = []
    for turtle in turtles:
        bx, by, bw, bh = turtle.box
        if bw < 30 or bh < 25:
            continue
        pad_x, pad_y = max(6, round(bw * 0.12)), max(6, round(bh * 0.12))
        x1 = max(6, round(bx + pad_x))
        y1 = max(6, round(by + pad_y))
        x2 = min(w - 6, round(bx + bw - pad_x))
        y2 = min(h - 6, round(by + bh - pad_y))
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        cand_mask = ((val[y1:y2, x1:x2] >= 218) & (sat[y1:y2, x1:x2] <= 34)).astype(np.uint8)
        if np.count_nonzero(cand_mask) < 10:
            continue
        nl, _, stats, cents = cv2.connectedComponentsWithStats(cand_mask)
        best_in_box = None
        for idx in range(1, nl):
            cw, ch, area = int(stats[idx, 2]), int(stats[idx, 3]), int(stats[idx, 4])
            if not (5 <= cw <= 11 and 5 <= ch <= 11 and 14 <= area <= 52):
                continue
            fill = area / float(cw * ch)
            if not (0.42 <= fill <= 0.72):
                continue
            cx0 = round(x1 + cents[idx][0])
            cy0 = round(y1 + cents[idx][1])
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    cx, cy = cx0 + dx, cy0 + dy
                    if not (6 <= cx < w - 6 and 6 <= cy < h - 6):
                        continue
                    pv = val[cy - 5:cy + 6, cx - 5:cx + 6]
                    ps = sat[cy - 5:cy + 6, cx - 5:cx + 6]
                    pg = gray[cy - 5:cy + 6, cx - 5:cx + 6]
                    inner_v = float(pv[_DIAMOND_INNER].mean())
                    inner_s = float(ps[_DIAMOND_INNER].mean())
                    inner_std = float(pg[_DIAMOND_INNER].std())
                    ring_v = float(pv[_DIAMOND_RING].mean())
                    ring_s = float(ps[_DIAMOND_RING].mean())
                    corner_v = float(pv[_DIAMOND_CORNER].mean())
                    corner_s = float(ps[_DIAMOND_CORNER].mean())
                    dv = inner_v - ring_v
                    ds = ring_s - inner_s
                    if not (inner_v >= 225 and inner_s <= 26 and inner_std <= 11.0
                            and dv >= 18.0 and (inner_v - corner_v) >= 18.0
                            and (ds >= 20.0 or dv >= 35.0) and (corner_s - inner_s) >= 18.0):
                        continue
                    sig = pv - ps
                    p_norm = sig - sig.mean()
                    nrm = float(np.linalg.norm(p_norm))
                    corr = float((p_norm * _DIAMOND_KERNEL).sum() / nrm) if nrm > 1e-3 else 0.0
                    if corr >= 0.45 and (best_in_box is None or corr > best_in_box[0]):
                        best_in_box = (corr, cx, cy)
        if best_in_box is not None:
            hits.append((best_in_box[1], best_in_box[2]))
    return hits


def text_highpass(image):
    """Local high-pass luminance that makes white outlined UI text pop on any background."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray - cv2.GaussianBlur(gray, (7, 7), 0)


def masked_text_template(image):
    """Mask away noisy world background behind white UI prompts (cape/sand/shell)."""
    hp = text_highpass(image)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    glyph = ((hp >= 18.0) & (hsv[:, :, 2] >= 180) & (hsv[:, :, 1] <= 75)).astype(np.uint8)
    mask = cv2.dilate(glyph, np.ones((3, 3), np.uint8), iterations=1).astype(np.float32)
    count = float(mask.sum())
    if count < 10.0:
        return hp
    return (hp - float((hp * mask).sum() / count)) * mask


@dataclass
class Detection:
    box: tuple
    score: float
    name: str
    looted: bool = False

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


def packed_carcass(image, box, settings=None):
    """True for an already-butchered husk (grey-blue, desaturated, plated shell).

    A live turtle keeps a living grey-green/brown shell: green excess is about
    -1..+5 and most pixels are warm (R >= B). Once the carcass has been butchered
    the husk left in the world turns cold grey-blue: G falls below mean(R, B) by
    more than 1.5, more than 60% of pixels are blue-dominant, the median
    saturation drops to ~43 and the plated surface adds hue jumps. Only a large
    enough shell is judged, so small sunlit slivers and distant turtles are
    never misread as husks. Validated on 10 butchered husks (7 snow screenshots)
    vs 128 annotated live turtles and 6 glowing unbutchered carcasses: 10/10
    recall, 0 false positives.
    """
    settings = settings or {}
    min_px = int(settings.get("min_pixels", 2000))
    hue_jump = float(settings.get("hue_jump", 0.03))
    green_max = float(settings.get("green_excess_max", -1.5))
    sat_max = float(settings.get("saturation_median_max", 60.0))
    blue_min = float(settings.get("blue_dominant_min", 0.6))
    x, y, w, h = (int(round(v)) for v in box)
    hh, ww = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(ww, x + w), min(hh, y + h)
    if x2 - x1 < 24 or y2 - y1 < 18 or (x2 - x1) * (y2 - y1) < min_px:
        return False
    patch = image[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    if float((g - 0.5 * (r + b)).mean()) > green_max:
        return False
    if float((b > r).mean()) < blue_min:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    if float(np.median(hsv[:, :, 1])) > sat_max:
        return False
    hue = hsv[:, :, 0].astype(np.int16)
    return float((np.abs(np.diff(hue, axis=1)) > 25).mean()) >= hue_jump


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
    enemy_hp: bool = False
    enemy_hp_center: tuple | None = None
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
        marker_cfg = config.get("marker") or {}
        self.marker_enabled = bool(marker_cfg.get("enabled", True))
        self.marker_detector = MarkerDetector(marker_cfg) if self.marker_enabled else None
        self.marker_tracker = MarkerTracker(marker_cfg)
        self.lock_confirmation = LockConfirmation()
        references = [read_image(path) for path in sorted(self.assets.glob("compass-center*.png"))]
        self.screen = ScreenRecognizer(references, config.get("low_health_fraction", .2))
        self._last_green_center = None
        self._last_green_at = -100.0
        self._knife_toast_hp = None
        toast_path = self.assets / "missing_knife_toast.png"
        if toast_path.is_file():
            tg = cv2.cvtColor(read_image(toast_path), cv2.COLOR_BGR2GRAY).astype(np.float32)
            self._knife_toast_hp = tg - cv2.GaussianBlur(tg, (0, 0), 2.0)
        self._knife_icon_red = None
        icon_path = self.assets / "missing_knife_icon.png"
        if icon_path.is_file():
            ic = read_image(icon_path)
            self._knife_icon_red = np.clip(
                ic[:, :, 2].astype(np.float32) - np.maximum(ic[:, :, 1], ic[:, :, 0]).astype(np.float32),
                0.0, 255.0,
            )
        manifest = json.loads((self.assets / "manifest.json").read_text("utf-8"))
        for item in manifest:
            if item["kind"] in ("turtle", "target_lock"):
                continue
            image = read_image(self.assets / item["file"])
            if item["kind"] in WORLD_TEXT_KINDS:
                self.templates.append((item, masked_text_template(image)))
            else:
                self.templates.append((item, edges(image)))

    def reset_tracking(self):
        self.selector.reset()
        self.marker_tracker.reset()
        self.lock_confirmation.reset()
        self._last_green_center = None
        self._last_green_at = -100.0

    def notify_camera_move(self, dx, dy=0):
        self.selector.notify_camera_move(dx, dy)

    def warmup(self):
        """Initialize model kernels without capturing the desktop or sending input."""
        self.detector.detect(np.zeros((self.height, self.width, 3), dtype=np.uint8))
        self.reset_tracking()

    def observe(self, raw, now=None):
        from marker_association import marker_inside, merge_recovered, recover_turtle
        now = time.monotonic() if now is None else now
        image = normalize(raw, self.width)
        edge_image = edges(image)
        prompt_image = text_highpass(image)
        obs = Observation()
        obs.turtles = self.detector.detect(image)
        obs.scores["turtle"] = max((target.score for target in obs.turtles), default=0.0)
        # Mark already-butchered (looted) husks so the controller stops walking up to
        # grey dead shells over and over, and so green sparkles never re-target them.
        looted_settings = self.config.get("looted_carcass") or {}
        if looted_settings.get("enabled", True):
            for turtle in obs.turtles:
                turtle.looted = packed_carcass(image, turtle.box, looted_settings)
        prompt_threshold = self.config.get("prompt_threshold", 0.52)
        busy_threshold = self.config.get("busy_threshold", 0.43)
        harvest_threshold = self.config.get("harvest_threshold", 0.44)
        for item, template in self.templates:
            kind = item["kind"]
            # Knife sub-item templates only exist inside the equipment/knife UI menus.
            if kind in ("knife_available", "knife_equipped") and not (obs.equipment or obs.knife_list):
                continue
            is_world_text = kind in WORLD_TEXT_KINDS
            if kind in ("harvest", "busy"):
                # Wide world region so low/side-positioned [F] Разделать тушу / Отмена prompts never clip.
                region = [0.15, 0.25, 0.90, 0.92]
            else:
                region = item.get("region", [0.04, 0.12, 0.96, 0.83])
            search = crop(prompt_image if is_world_text else edge_image, region)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(result)
            obs.scores[kind] = max(obs.scores.get(kind, 0), float(score))
            if kind == "harvest":
                threshold = harvest_threshold
            elif kind == "busy":
                threshold = busy_threshold
            elif is_world_text:
                threshold = prompt_threshold
            else:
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
        if obs.world_visible and self.marker_enabled and self.marker_detector is not None:
            obs.markers = self.marker_detector.detect(image)
            tracked = self.marker_tracker.update(obs.markers, now)
        else:
            self.marker_tracker.reset()
            self.lock_confirmation.reset()
            tracked = self.marker_tracker.update([], now)
            if not self.marker_enabled:
                tracked.reason = "disabled"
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
        if obs.world_visible:
            # 1) Reliable broken/missing hunting knife detection via BOTH:
            #    (a) fixed top-right system toast ("Система / Требуется: Охотничий нож."), and
            #    (b) world-space red prohibited icon (🚫) + red text line on bright/dark shells.
            if not obs.missing_knife and self._knife_toast_hp is not None:
                tx1, ty1 = round(0.793 * self.width), round(0.271 * self.height)
                tx2, ty2 = round(0.988 * self.width), round(0.333 * self.height)
                t_roi = cv2.cvtColor(image[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                if t_roi.shape[0] >= self._knife_toast_hp.shape[0] and t_roi.shape[1] >= self._knife_toast_hp.shape[1]:
                    t_hp = t_roi - cv2.GaussianBlur(t_roi, (0, 0), 2.0)
                    t_score = float(cv2.matchTemplate(t_hp, self._knife_toast_hp, cv2.TM_CCOEFF_NORMED).max())
                    obs.scores["missing_knife_toast"] = t_score
                    if t_score >= self.config.get("missing_knife_toast_threshold", 0.72):
                        obs.missing_knife = True
                        obs.scores["missing_knife"] = max(obs.scores.get("missing_knife", 0.0), t_score)
            if not obs.missing_knife and self._knife_icon_red is not None:
                wx1, wy1 = round(0.25 * self.width), round(0.417 * self.height)
                wx2, wy2 = round(0.875 * self.width), round(0.889 * self.height)
                w_roi = image[wy1:wy2, wx1:wx2]
                if w_roi.shape[0] >= self._knife_icon_red.shape[0] and w_roi.shape[1] >= self._knife_icon_red.shape[1]:
                    w_red = np.clip(
                        w_roi[:, :, 2].astype(np.float32) - np.maximum(w_roi[:, :, 1], w_roi[:, :, 0]).astype(np.float32),
                        0.0, 255.0,
                    )
                    res_ic = cv2.matchTemplate(w_red, self._knife_icon_red, cv2.TM_CCOEFF_NORMED)
                    _, ic_score, _, ic_loc = cv2.minMaxLoc(res_ic)
                    mx, my = ic_loc
                    strip = w_red[my + 8:min(w_red.shape[0], my + 30), mx + 22:min(w_red.shape[1], mx + 195)]
                    red_cols = int(np.count_nonzero((strip >= 45.0).any(axis=0))) if strip.size else 0
                    obs.scores["missing_knife_icon"] = float(ic_score)
                    if ic_score >= 0.72 and red_cols >= 60:
                        obs.missing_knife = True
                        obs.scores["missing_knife"] = max(obs.scores.get("missing_knife", 0.0), float(ic_score))
            x1, y1 = round(0.06 * self.width), round(0.25 * self.height)
            x2, y2 = round(0.94 * self.width), round(0.86 * self.height)
            hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            green_mask = cv2.inRange(hsv, (35, 95, 150), (90, 255, 255))
            # Exclude the left [Мир] chat / potions / HP-bar area (y >= 0.60 always masked;
            # 0.54..0.60 masked outside YOLO turtle boxes so real dead turtles just above
            # the chat box like image-24 are still caught while 4-line chat text never matches!)
            # and exclude the bottom-right hotbar.
            chat_top_y = max(0, round(0.54 * self.height) - y1)
            chat_strict_y = max(0, round(0.60 * self.height) - y1)
            chat_right_x = max(0, round(0.37 * self.width) - x1)
            chat_band = green_mask[chat_top_y:chat_strict_y, :chat_right_x].copy()
            green_mask[chat_top_y:, :chat_right_x] = 0
            for t in obs.turtles:
                tx, ty, tw, th = t.box
                rx1 = max(0, round(tx - 15) - x1)
                rx2 = min(chat_right_x, round(tx + tw + 15) - x1)
                ry1 = max(chat_top_y, round(ty - 15) - y1)
                ry2 = min(chat_strict_y, round(ty + th + 15) - y1)
                if rx2 > rx1 and ry2 > ry1:
                    green_mask[ry1:ry2, rx1:rx2] = chat_band[ry1 - chat_top_y:ry2 - chat_top_y, rx1:rx2]
            green_mask[max(0, round(0.74 * self.height) - y1):, max(0, round(0.82 * self.width) - x1):] = 0
            grouped = cv2.dilate(green_mask, np.ones((5, 5), np.uint8))
            num_labels, labels, _, centroids = cv2.connectedComponentsWithStats(grouped)
            fg_x1, fg_y1 = round(0.10 * self.width), round(0.42 * self.height)
            fg_x2, fg_y2 = round(0.90 * self.width), round(0.86 * self.height)
            recent_green = (self._last_green_center is not None and (now - self._last_green_at) <= 2.0)

            def _carcass_priority(gx, gy, raw_pixels, on_turtle):
                # Prefer the closest (lowest-on-screen), most centered carcass with temporal
                # hysteresis so multiple dead turtles never cause left-right oscillation.
                score = 2.2 * (gy / self.height) - 0.7 * abs(gx / self.width - 0.5) + min(raw_pixels, 180) / 360.0
                if on_turtle:
                    score += 0.35
                if recent_green:
                    lx, ly = self._last_green_center
                    dist = ((gx - lx) ** 2 + (gy - ly) ** 2) ** 0.5
                    if dist <= 180.0:
                        score += 0.85 * (1.0 - dist / 180.0)
                return score

            chosen, best_priority = None, -1e9
            for label in range(1, num_labels):
                raw_pixels = int(np.count_nonzero(green_mask[labels == label]))
                if raw_pixels < 12:
                    continue
                gx = round(x1 + centroids[label][0])
                gy = round(y1 + centroids[label][1])
                on_turtle = any(
                    tx - 35 <= gx <= tx + tw + 35 and ty - 35 <= gy <= ty + th + 35
                    for t in obs.turtles for tx, ty, tw, th in (t.box,)
                )
                # A green blob sitting on an already-butchered grey husk must never be
                # chased (it is chat foliage behind the shell, not an unbutchered carcass).
                if on_turtle and all(
                    t.looted for t in obs.turtles
                    if t.box[0] - 35 <= gx <= t.box[0] + t.box[2] + 35
                    and t.box[1] - 35 <= gy <= t.box[1] + t.box[3] + 35
                ):
                    continue
                in_fg = (raw_pixels >= 18 and fg_x1 <= gx <= fg_x2 and fg_y1 <= gy <= fg_y2)
                if not (on_turtle or in_fg):
                    continue
                priority = _carcass_priority(gx, gy, raw_pixels, on_turtle)
                if priority > best_priority:
                    best_priority = priority
                    chosen = (gx, gy)
            if chosen is None and obs.turtles:
                # Fallback for bright midday sunlight where green carcass glow washes out,
                # leaving the crisp 7x7 white interact diamond (◆) visible on the shell!
                for dx_c, dy_c in detect_carcass_diamonds(
                    image, [t for t in obs.turtles if not t.looted]
                ):
                    priority = _carcass_priority(dx_c, dy_c, 60, True)
                    if priority > best_priority:
                        best_priority = priority
                        chosen = (dx_c, dy_c)
            if chosen is not None:
                obs.green = True
                obs.green_center = chosen
                self._last_green_center = chosen
                self._last_green_at = now
            elif not recent_green:
                self._last_green_center = None
            # Detect overhead dark-red HP bar of an engaged/damaged live enemy turtle (< 0.5 ms),
            # rejecting red cape/staff blobs via player-center exclusion and thin-bar crispness.
            ex1, ey1 = round(0.08 * self.width), round(0.08 * self.height)
            ex2, ey2 = round(0.92 * self.width), round(0.64 * self.height)
            eroi = image[ey1:ey2, ex1:ex2]
            eb = eroi[:, :, 0].astype(np.int16)
            eg = eroi[:, :, 1].astype(np.int16)
            er = eroi[:, :, 2].astype(np.int16)
            red_mask = ((er >= 80) & (er - eg >= 28) & (er - eb >= 28)
                        & (eg <= 95) & (eb <= 95)).astype(np.uint8)
            # Exclude player head/red-cape/red-staff silhouette in lower center of ROI.
            red_mask[max(0, round(0.44 * self.height) - ey1):,
                     max(0, round(0.42 * self.width) - ex1):max(0, round(0.58 * self.width) - ex1)] = 0
            n_bars, _, bar_stats, bar_centroids = cv2.connectedComponentsWithStats(red_mask)
            best_bar, best_bar_dist = None, float("inf")
            for idx in range(1, n_bars):
                bw = int(bar_stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(bar_stats[idx, cv2.CC_STAT_HEIGHT])
                barea = int(bar_stats[idx, cv2.CC_STAT_AREA])
                if bw < 10:
                    if not (2 <= bh <= 6 and bw >= 5 and bw / max(bh, 1) >= 1.5 and barea >= bw * bh * 0.55):
                        continue
                else:
                    if not (2 <= bh <= 6 and bw / max(bh, 1) >= 1.8 and barea >= bw * bh * 0.65):
                        continue
                bcx = round(ex1 + bar_centroids[idx][0])
                bcy = round(ey1 + bar_centroids[idx][1])
                bx1 = int(bar_stats[idx, cv2.CC_STAT_LEFT]) + ex1
                bx2 = bx1 + bw
                # Crisp thin UI bar: strips 4..6 px above and below must NOT be red cape/staff fabric
                # (strict low G/B <= 95 & R-G >= 40 so sunlit tan turtle shells never reject a real HP bar).
                above = image[max(0, bcy - 6):max(0, bcy - 3), bx1:bx2]
                below = image[min(self.height, bcy + 4):min(self.height, bcy + 7), bx1:bx2]
                red_surround = False
                for strip in (above, below):
                    if strip.size:
                        sr = strip[:, :, 2].astype(np.int16)
                        sg = strip[:, :, 1].astype(np.int16)
                        sb = strip[:, :, 0].astype(np.int16)
                        if float(((sr >= 90) & (sr - sg >= 40) & (sr - sb >= 40)
                                  & (sg <= 95) & (sb <= 95)).mean()) > 0.15:
                            red_surround = True
                            break
                if red_surround:
                    continue
                if bw < 10:
                    # Near-death low-HP sliver (5..9 px wide): verify the empty dark HP bar trough
                    # extends right AND the black enemy level diamond sits directly above.
                    trough = cv2.cvtColor(
                        image[max(0, bcy - 2):min(self.height, bcy + 3), bx2:min(self.width, bx1 + 68)],
                        cv2.COLOR_BGR2GRAY,
                    )
                    trough_cols = int(np.count_nonzero((trough < 75).any(axis=0))) if trough.size else 0
                    diamond = cv2.cvtColor(
                        image[max(0, bcy - 26):max(0, bcy - 4), max(0, bx1 + 15):min(self.width, bx1 + 52)],
                        cv2.COLOR_BGR2GRAY,
                    )
                    diamond_black = int(np.count_nonzero(diamond < 35)) if diamond.size else 0
                    if trough_cols < 38 or diamond_black < 120:
                        continue
                else:
                    patch = image[max(0, bcy - 22):min(self.height, bcy + 5),
                                  max(0, bcx - 25):min(self.width, bcx + 25)]
                    dark_px = int(np.count_nonzero(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) < 55))
                    if dark_px < 60:
                        continue
                dist = abs(bcx - self.width * 0.5)
                if dist < best_bar_dist:
                    best_bar_dist = dist
                    best_bar = (bcx, bcy)
            if best_bar is not None:
                obs.enemy_hp = True
                obs.enemy_hp_center = best_bar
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
    if observation.enemy_hp_center is not None:
        cv2.circle(image, tuple(round(v) for v in observation.enemy_hp_center), 6, (0, 0, 255), 2)
    flags = [name for name in ("harvest", "busy", "missing_knife", "equipment",
                              "knife_list", "knife_available", "knife_equipped",
                              "hud", "alive", "green", "enemy_hp", "target_lock") if getattr(observation, name)]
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
