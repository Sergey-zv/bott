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


def best_template_score(search, template, scales=(1.0,)):
    """Best TM_CCOEFF_NORMED score of one template over several scales.

    Small UI icons are fragile: the same knife icon rendered by the same game can be
    one pixel bigger/smaller (UI scale, brightness, driver filtering), and the Canny
    edge map of a 32x40 crop then drops from 1.0 to ~0.66. Matching a few nearby
    scales (and a wider search region) keeps such icons detectable instead of
    reporting "no spare knives" on a full list.
    """
    best = 0.0
    for scale in scales:
        try:
            factor = float(scale)
        except (TypeError, ValueError):
            continue
        if factor <= 0:
            continue
        sample = template
        if abs(factor - 1.0) > 1e-3:
            sample = cv2.resize(template, None, fx=factor, fy=factor,
                                interpolation=cv2.INTER_AREA)
        if sample.shape[0] > search.shape[0] or sample.shape[1] > search.shape[1]:
            continue
        result = cv2.matchTemplate(search, sample, cv2.TM_CCOEFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(result)
        best = max(best, float(score))
    return best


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
    """Detect the crisp 7x7 white interact diamond (◆) on dead carcasses inside/near turtle boxes."""
    if not turtles:
        return []
    h, w = image.shape[:2]
    hits = []
    for turtle in turtles:
        bx, by, bw, bh = turtle.box
        if bw < 30 or bh < 25:
            continue
        pad_x = max(6, round(bw * 0.08))
        pad_top = max(2, round(bh * 0.04))
        pad_bot = max(16, round(bh * 0.25))
        x1 = max(6, round(bx - pad_x))
        y1 = max(6, round(by - pad_top))
        x2 = min(w - 6, round(bx + bw + pad_x))
        y2 = min(h - 6, round(by + bh + pad_bot))
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        # Convert only the local turtle patch (+ 6px patch apron for 11x11 kernel)
        # instead of converting the entire 1280x720 frame to float32 gray + HSV.
        px1 = max(0, x1 - 6)
        py1 = max(0, y1 - 6)
        px2 = min(w, x2 + 6)
        py2 = min(h, y2 + 6)
        patch_bgr = image[py1:py2, px1:px2]
        gray_p = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hsv_p = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        val_p = hsv_p[:, :, 2].astype(np.float32)
        sat_p = hsv_p[:, :, 1].astype(np.float32)
        ox, oy = x1 - px1, y1 - py1
        v_roi = val_p[oy:oy + (y2 - y1), ox:ox + (x2 - x1)]
        s_roi = sat_p[oy:oy + (y2 - y1), ox:ox + (x2 - x1)]
        # Pass 1 catches dark/wet shells (val ~202..225); pass 2 isolates crisp white
        # diamonds sitting on bright sunlit water (even after 4:2:0 JPEG chroma bleed).
        m1 = ((v_roi >= 198) & (s_roi <= 44)).astype(np.uint8)
        m2 = (((v_roi - s_roi) >= 205) & (v_roi >= 230) & (s_roi <= 44)).astype(np.uint8)
        best_in_box = None
        for cand_mask in (m1, m2):
            if np.count_nonzero(cand_mask) < 10:
                continue
            nl, _, stats, cents = cv2.connectedComponentsWithStats(cand_mask)
            for idx in range(1, nl):
                cw, ch, area = int(stats[idx, 2]), int(stats[idx, 3]), int(stats[idx, 4])
                if not (5 <= cw <= 11 and 5 <= ch <= 11 and 14 <= area <= 52):
                    continue
                fill = area / float(cw * ch)
                if not (0.40 <= fill <= 0.74):
                    continue
                cx0 = round(x1 + cents[idx][0])
                cy0 = round(y1 + cents[idx][1])
                if cx0 < round(0.06 * w) or cy0 < round(0.14 * h):
                    continue
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        cx, cy = cx0 + dx, cy0 + dy
                        if not (6 <= cx < w - 6 and 6 <= cy < h - 6):
                            continue
                        lcx, lcy = cx - px1, cy - py1
                        if lcx < 5 or lcy < 5 or lcx + 6 > val_p.shape[1] or lcy + 6 > val_p.shape[0]:
                            continue
                        pv = val_p[lcy - 5:lcy + 6, lcx - 5:lcx + 6]
                        ps = sat_p[lcy - 5:lcy + 6, lcx - 5:lcx + 6]
                        pg = gray_p[lcy - 5:lcy + 6, lcx - 5:lcx + 6]
                        inner_v = float(pv[_DIAMOND_INNER].mean())
                        inner_s = float(ps[_DIAMOND_INNER].mean())
                        inner_std = float(pg[_DIAMOND_INNER].std())
                        ring_v = float(pv[_DIAMOND_RING].mean())
                        ring_s = float(ps[_DIAMOND_RING].mean())
                        corner_v = float(pv[_DIAMOND_CORNER].mean())
                        corner_s = float(ps[_DIAMOND_CORNER].mean())
                        dv = inner_v - ring_v
                        ds = ring_s - inner_s
                        dcv = inner_v - corner_v
                        dcs = corner_s - inner_s
                        high_contrast_bright = (
                            inner_v >= 240 and inner_s <= 38 and inner_std <= 6.0
                            and ds >= 18.0 and dcs >= 22.0
                            and (dv + ds) >= 42.0 and (dcv + dcs) >= 48.0
                        )
                        if not (inner_v >= 202 and inner_std <= 7.8 and dv >= 14.0 and dcv >= 14.0
                                and ds >= 4.0 and dcs >= 5.0
                                and (dv + ds) >= 28.0 and (dcv + dcs) >= 28.0
                                and (inner_s <= 28 or high_contrast_bright)):
                            continue
                        sig = pv - ps
                        p_norm = sig - sig.mean()
                        nrm = float(np.linalg.norm(p_norm))
                        corr = float((p_norm * _DIAMOND_KERNEL).sum() / nrm) if nrm > 1e-3 else 0.0
                        min_corr = 0.35 if high_contrast_bright else 0.43
                        if corr >= min_corr and (best_in_box is None or corr > best_in_box[0]):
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
    out_of_bounds: bool = False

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
    carcass_diamond: bool = False
    enemy_hp: bool = False
    enemy_hp_center: tuple | None = None
    target_lock: bool = False
    soft_marker: object | None = None
    locked_marker: object | None = None
    camera_locked: bool = False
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
    exit_close: bool = False
    exit_boxes: list[Detection] = field(default_factory=list)
    sky_high: bool = False
    sky_ratio: float = 0.0
    scores: dict = field(default_factory=dict)


def detect_sky_high(image):
    """Detect when the 3rd-person camera is pitched too high into the sky (~0.7 ms).

    Returns (sky_high: bool, top_sky_ratio: float).
    Checks the upper 2%..28% strip (excluding the compass bar) and 28%..48% band for smooth
    sky/cloud pixels (day blue, bright overcast haze, warm dawn/sunset, dark-blue night sky).
    Ground, rocks, trees, and water-with-bank-above keep top_sky <= 0.46 and high texture.
    """
    if image is None or image.size == 0 or image.ndim != 3:
        return False, 0.0
    h = image.shape[0]
    top_half = image[:max(2, h // 2)]
    small = cv2.resize(top_half, (320, 90), interpolation=cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    def _band_sky(y1_f, y2_f, skip_compass=False):
        ya = max(0, int(180 * y1_f))
        yb = min(90, int(180 * y2_f))
        xa, xb = int(320 * 0.04), int(320 * 0.96)
        if yb <= ya or xb <= xa:
            return 0.0, 99.0
        mask = np.ones((yb - ya, xb - xa), dtype=bool)
        if skip_compass:
            cy1 = max(0, int(180 * 0.03) - ya)
            cy2 = max(0, min(yb - ya, int(180 * 0.13) - ya))
            cx1 = int(320 * 0.28) - xa
            cx2 = int(320 * 0.72) - xa
            mask[cy1:cy2, cx1:cx2] = False
        sub_h = hsv[ya:yb, xa:xb, 0][mask]
        sub_s = hsv[ya:yb, xa:xb, 1][mask]
        sub_v = hsv[ya:yb, xa:xb, 2][mask]
        sub_g = grad[ya:yb, xa:xb][mask]
        sub_b = small[ya:yb, xa:xb, 0][mask].astype(np.int16)
        sub_r = small[ya:yb, xa:xb, 2][mask].astype(np.int16)

        smooth = sub_g < 34.0
        blue_sky = (sub_b >= sub_r - 8) & (sub_v >= 70) & (sub_h >= 80) & (sub_h <= 140)
        bright_haze = (sub_v >= 165) & (sub_s <= 68)
        warm_sky = (sub_g < 18.0) & (sub_v >= 175) & (sub_s <= 115) & (sub_h <= 32)
        night_sky = (sub_g < 12.0) & (sub_v <= 80) & (sub_b >= sub_r + 4) & (sub_s <= 175)
        sky = smooth & (blue_sky | bright_haze | warm_sky | night_sky)
        return float(sky.mean()), float(sub_g.mean())

    top_sky, top_grad = _band_sky(0.02, 0.28, skip_compass=True)
    mid_sky, _ = _band_sky(0.28, 0.48, skip_compass=False)
    sky_high = (top_sky >= 0.62 and top_grad <= 38.0) and (top_sky >= 0.78 or mid_sky >= 0.42)
    return bool(sky_high), round(top_sky, 3)


class Vision:
    def __init__(self, config, assets=None, detector=None, exit_guard=None):
        from exit_guard import ExitGuardDetector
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
        self.exit_guard = (
            exit_guard if exit_guard is not None
            else (ExitGuardDetector(config) if (config.get("exit_guard") or {}).get("enabled", False) else None)
        )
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
        self._exit_boxes = None
        self._exit_boxes_at = -1e9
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
        # Evaluate primary screen/menu headers before sub-items that depend on them.
        priority_order = {"equipment": 0, "knife_list": 1, "harvest": 2, "busy": 3, "missing_knife": 4}
        manifest.sort(key=lambda item: priority_order.get(item["kind"], 5))
        for item in manifest:
            if item["kind"] in ("turtle", "target_lock"):
                continue
            image = read_image(self.assets / item["file"])
            if item["kind"] in WORLD_TEXT_KINDS:
                self.templates.append((item, masked_text_template(image)))
            else:
                self.templates.append((item, edges(image)))
        self._edge_roi = self._union_template_region(world_text=False)
        self._prompt_roi = self._union_template_region(world_text=True)

    def _union_template_region(self, world_text: bool):
        boxes = []
        for item, _ in self.templates:
            kind = item["kind"]
            if (kind in WORLD_TEXT_KINDS) != world_text:
                continue
            if kind in ("harvest", "busy"):
                boxes.append((0.15, 0.25, 0.90, 0.99))
            else:
                boxes.append(tuple(item.get("region", [0.04, 0.12, 0.96, 0.83])))
        if not boxes:
            return None
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )

    @staticmethod
    def _cropped_transform(image, union_box, fn, pad=6):
        """Apply a spatial transform only inside the union ROI (+ apron for filter border parity)."""
        if union_box is None:
            return None, (0, 0)
        h, w = image.shape[:2]
        ux1, uy1, ux2, uy2 = union_box
        x1 = max(0, round(ux1 * w) - pad)
        y1 = max(0, round(uy1 * h) - pad)
        x2 = min(w, round(ux2 * w) + pad)
        y2 = min(h, round(uy2 * h) + pad)
        return fn(image[y1:y2, x1:x2]), (x1, y1)

    @staticmethod
    def _slice_from_roi(transformed, origin, full_w, full_h, region):
        ox, oy = origin
        rx1, ry1, rx2, ry2 = region
        x1 = max(0, round(rx1 * full_w) - ox)
        y1 = max(0, round(ry1 * full_h) - oy)
        x2 = min(transformed.shape[1], round(rx2 * full_w) - ox)
        y2 = min(transformed.shape[0], round(ry2 * full_h) - oy)
        return transformed[y1:y2, x1:x2]

    def reset_tracking(self):
        self.selector.reset()
        self.marker_tracker.reset()
        self.lock_confirmation.reset()
        self._last_green_center = None
        self._last_green_at = -100.0
        self._exit_boxes = None
        self._exit_boxes_at = -1e9

    def notify_camera_move(self, dx, dy=0):
        self.selector.notify_camera_move(dx, dy)

    def warmup(self):
        """Initialize model kernels without capturing the desktop or sending input."""
        blank = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.detector.detect(blank)
        if self.exit_guard is not None and getattr(self.exit_guard, "available", False):
            self.exit_guard.detect(blank)
        self.reset_tracking()

    def _marker_search_rois(self, turtles):
        """Build targeted reticle search boxes around detected turtles + central lock zone."""
        rois = [
            (round(self.width * 0.34), round(self.height * 0.20),
             round(self.width * 0.66), round(self.height * 0.66)),
        ]
        for t in turtles:
            if getattr(t, "out_of_bounds", False) or getattr(t, "looted", False):
                continue
            bx, by, bw, bh = t.box
            pad = 54
            rois.append((round(bx - pad), round(by - pad), round(bx + bw + pad), round(by + bh + pad)))
        return rois

    def observe(self, raw, now=None, state_hint=None):
        from marker_association import marker_inside, merge_recovered, recover_turtle
        now = time.monotonic() if now is None else now
        image = normalize(raw, self.width)
        fh, fw = image.shape[:2]
        edge_roi, edge_origin = self._cropped_transform(image, self._edge_roi, edges, pad=6)
        prompt_roi, prompt_origin = self._cropped_transform(image, self._prompt_roi, text_highpass, pad=6)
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
            # During live play (state_hint supplied), skip duplicate harvest template once matched.
            if state_hint is not None and kind == "harvest" and obs.harvest:
                continue
            is_world_text = kind in WORLD_TEXT_KINDS
            if kind in ("harvest", "busy"):
                # Wide world region so low/side-positioned [F] Разделать тушу / Отмена prompts never clip.
                region = [0.15, 0.25, 0.90, 0.99]
            else:
                region = item.get("region", [0.04, 0.12, 0.96, 0.83])
            if is_world_text:
                if prompt_roi is None:
                    continue
                search = self._slice_from_roi(prompt_roi, prompt_origin, fw, fh, region)
            else:
                if edge_roi is None:
                    continue
                search = self._slice_from_roi(edge_roi, edge_origin, fw, fh, region)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            scales = tuple(item.get("scales") or (1.0,))
            score = best_template_score(search, template, scales)
            obs.scores[kind] = max(obs.scores.get(kind, 0), float(score))
            if kind == "harvest":
                threshold = harvest_threshold
            elif kind == "busy":
                threshold = busy_threshold
            elif is_world_text:
                threshold = prompt_threshold
            else:
                threshold = self.config["ui_threshold"]
            # Per-kind override: config.json <kind>_threshold wins, then the manifest value.
            threshold = float(self.config.get(f"{kind}_threshold", item.get("threshold", threshold)))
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
        skip_markers = state_hint in ("HARVEST", "HARVEST_CONFIRM")
        if obs.world_visible and self.marker_enabled and self.marker_detector is not None and not skip_markers:
            if state_hint is not None and obs.turtles:
                rois = self._marker_search_rois(obs.turtles)
                try:
                    obs.markers = self.marker_detector.detect(image, search_rois=rois)
                except TypeError:
                    obs.markers = self.marker_detector.detect(image)
            else:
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
        locked_hits = [m for m in obs.markers if getattr(m, "kind", "soft") == "locked"]
        obs.locked_marker = max(locked_hits, key=lambda m: m.score, default=None)
        obs.camera_locked = obs.locked_marker is not None
        marker = obs.locked_marker if obs.locked_marker is not None else tracked.marker
        if (marker is not None and (tracked.confirmed or obs.camera_locked)
                and self.config.get("marker", {}).get("roi_recovery", True)
                and not any(marker_inside(marker, target) for target in obs.turtles)):
            obs.marker_roi_attempted = True
            recovered = recover_turtle(image, marker, self.detector)
            obs.turtles = merge_recovered(obs.turtles, recovered)
        if obs.world_visible and self.exit_guard is not None and getattr(self.exit_guard, "available", False):
            from exit_guard import evaluate_exit_guard
            # The exit boundary does not move between frames, but a second YOLO pass per frame
            # doubled inference latency (stale frames -> missed approaches). Run the exit model
            # only every refresh_seconds, and never stall active combat/harvesting frames.
            refresh = float((self.config.get("exit_guard") or {}).get("refresh_seconds", 1.0))
            defer_exit = (
                state_hint in ("ATTACK", "HARVEST", "HARVEST_CONFIRM", "LOOT")
                and self._exit_boxes is not None
            )
            if not defer_exit and (self._exit_boxes is None or (now - self._exit_boxes_at) >= refresh):
                self._exit_boxes = self.exit_guard.detect(image)
                self._exit_boxes_at = now
            obs.exit_boxes = self._exit_boxes
            obs.scores["exit_guard"] = max((box.score for box in obs.exit_boxes), default=0.0)
            obs.exit_close, oob_indices = evaluate_exit_guard(obs.exit_boxes, obs.turtles, self.width, self.height)
            for idx in oob_indices:
                obs.turtles[idx].out_of_bounds = True
        active_turtles = [t for t in obs.turtles if not getattr(t, "out_of_bounds", False)]
        lock_locations = ([obs.locked_marker.center] if obs.locked_marker is not None
                          else ([marker.center] if tracked.confirmed and marker is not None else []))
        selection = self.selector.update(active_turtles if obs.world_visible else [], now, lock_locations)
        obs.turtle = selection.target
        obs.target_id = selection.target_id
        obs.target_pending = selection.pending
        obs.target_missing_for = selection.missing_for
        obs.target_lock = self.lock_confirmation.update(
            marker, tracked.confirmed or obs.camera_locked, obs.turtle, obs.target_id, obs.target_pending, now)
        if obs.world_visible and not obs.camera_locked:
            soft_hits = [m for m in obs.markers if getattr(m, "kind", "soft") == "soft"]
            if soft_hits:
                live_active = [t for t in active_turtles if not getattr(t, "looted", False)]
                def _near_t(m, t, pad=32.0):
                    tx, ty, tw, th = t.box
                    return tx - pad <= m.x <= tx + tw + pad and ty - pad <= m.y <= ty + th + pad
                if obs.turtle is not None and not getattr(obs.turtle, "looted", False):
                    on_sel = [m for m in soft_hits if _near_t(m, obs.turtle)]
                    if on_sel:
                        obs.soft_marker = max(on_sel, key=lambda m: m.score)
                if obs.soft_marker is None and live_active:
                    on_any = [m for m in soft_hits if any(_near_t(m, t) for t in live_active)]
                    if on_any:
                        obs.soft_marker = max(on_any, key=lambda m: m.score)
                if obs.soft_marker is None:
                    centered = [
                        m for m in soft_hits
                        if m.score >= 0.52
                        and abs(m.x - self.width * 0.5) <= self.width * 0.16
                        and abs(m.y - self.height * 0.42) <= self.height * 0.18
                    ]
                    if centered:
                        obs.soft_marker = max(centered, key=lambda m: m.score)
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
            if not obs.missing_knife and self._knife_icon_red is not None and state_hint not in ("SEARCH", "APPROACH"):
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
            x1, y1 = round(0.06 * self.width), round(0.18 * self.height)
            x2, y2 = round(0.94 * self.width), round(0.86 * self.height)
            roi = image[y1:y2, x1:x2]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            # Two-tier carcass glow detection: bright saturated sparkle core + softer green halo
            # catches sunlit/distant/dusk carcasses (e.g. beach-02, 14-11-24, harvest-10/12) without catching grass.
            core_mask = cv2.inRange(hsv, (35, 90, 150), (90, 255, 255))
            halo_mask = cv2.inRange(hsv, (34, 75, 120), (90, 255, 255))
            # Exclude the left [Мир] chat / potions / HP-bar area (y >= 0.60 always masked;
            # 0.54..0.60 masked outside YOLO turtle boxes so real dead turtles just above
            # the chat box are still caught while 4-line chat text never matches!)
            # and exclude the bottom-right hotbar.
            chat_top_y = max(0, round(0.54 * self.height) - y1)
            chat_strict_y = max(0, round(0.60 * self.height) - y1)
            chat_right_x = max(0, round(0.37 * self.width) - x1)
            chat_band_core = core_mask[chat_top_y:chat_strict_y, :chat_right_x].copy()
            chat_band_halo = halo_mask[chat_top_y:chat_strict_y, :chat_right_x].copy()
            core_mask[chat_top_y:, :chat_right_x] = 0
            halo_mask[chat_top_y:, :chat_right_x] = 0
            for t in obs.turtles:
                tx, ty, tw, th = t.box
                rx1 = max(0, round(tx - 12) - x1)
                rx2 = min(chat_right_x, round(tx + tw + 12) - x1)
                ry1 = max(chat_top_y, round(ty - 12) - y1)
                ry2 = min(chat_strict_y, round(ty + th + 12) - y1)
                if rx2 > rx1 and ry2 > ry1:
                    core_mask[ry1:ry2, rx1:rx2] = chat_band_core[ry1 - chat_top_y:ry2 - chat_top_y, rx1:rx2]
                    halo_mask[ry1:ry2, rx1:rx2] = chat_band_halo[ry1 - chat_top_y:ry2 - chat_top_y, rx1:rx2]
            # Also keep compact, bright carcass glow orbs in the 0.54..0.60 buffer band above the
            # chat box even if YOLO momentarily misses the dead turtle box (chat text has maxV<=186
            # and fill<=0.15, whereas real carcass orbs have maxV>=225 and fill>=0.22).
            if int(np.count_nonzero(chat_band_core)) >= 10:
                band_grouped = cv2.dilate(chat_band_halo, np.ones((5, 5), np.uint8))
                bn, bl, bst, _ = cv2.connectedComponentsWithStats(band_grouped)
                band_hsv = hsv[chat_top_y:chat_strict_y, :chat_right_x]
                band_roi = roi[chat_top_y:chat_strict_y, :chat_right_x]
                for b_idx in range(1, bn):
                    bm = (bl == b_idx) & (chat_band_halo > 0)
                    bhp = int(np.count_nonzero(bm))
                    bcp = int(np.count_nonzero((bl == b_idx) & (chat_band_core > 0)))
                    bw_b = int(bst[b_idx, cv2.CC_STAT_WIDTH])
                    bh_b = int(bst[b_idx, cv2.CC_STAT_HEIGHT])
                    if bcp < 10 or bhp < 22 or bw_b > 28 or bh_b > 28:
                        continue
                    if bhp / max(1, bw_b * bh_b) < 0.22:
                        continue
                    bvh = band_hsv[bm]
                    bvb = band_roi[bm].astype(np.float32)
                    bge = float((bvb[:, 1] - 0.5 * (bvb[:, 0] + bvb[:, 2])).mean())
                    if int(bvh[:, 2].max()) >= 225 and int(bvh[:, 1].max()) >= 120 and bge >= 38.0:
                        core_mask[chat_top_y:chat_strict_y, :chat_right_x][bl == b_idx] = (
                            chat_band_core[bl == b_idx]
                        )
                        halo_mask[chat_top_y:chat_strict_y, :chat_right_x][bl == b_idx] = (
                            chat_band_halo[bl == b_idx]
                        )
            hotbar_y = max(0, round(0.74 * self.height) - y1)
            hotbar_x = max(0, round(0.82 * self.width) - x1)
            core_mask[hotbar_y:, hotbar_x:] = 0
            halo_mask[hotbar_y:, hotbar_x:] = 0
            grouped = cv2.dilate(halo_mask, np.ones((5, 5), np.uint8))
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(grouped)
            fg_x1, fg_y1 = round(0.125 * self.width), round(0.36 * self.height)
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
                blob_halo = (labels == label) & (halo_mask > 0)
                halo_pixels = int(np.count_nonzero(blob_halo))
                core_pixels = int(np.count_nonzero((labels == label) & (core_mask > 0)))
                if core_pixels < 5 or halo_pixels < 10:
                    continue
                vals_hsv = hsv[blob_halo]
                vals_bgr = roi[blob_halo].astype(np.float32)
                green_excess = float((vals_bgr[:, 1] - 0.5 * (vals_bgr[:, 0] + vals_bgr[:, 2])).mean())
                max_sat = int(vals_hsv[:, 1].max())
                max_val = int(vals_hsv[:, 2].max())
                sunlit_orb = (max_sat >= 92 and max_val >= 224 and green_excess >= 35.0)
                if not sunlit_orb and (max_sat < 125 or max_val < 175 or green_excess < 32.0):
                    continue
                bw = int(stats[label, cv2.CC_STAT_WIDTH])
                bh = int(stats[label, cv2.CC_STAT_HEIGHT])
                fill = halo_pixels / max(1, bw * bh)
                # Reject tall/sprawling sunlit beach grass tufts (fill <= 7%, bh >= 70 px);
                # real glowing carcass orbs are compact blobs (fill >= 11%, bh <= 55 px).
                if bh > 62 or bw > 80 or fill < 0.10:
                    continue
                gx = round(x1 + centroids[label][0])
                gy = round(y1 + centroids[label][1])
                matching_turtles = [
                    t for t in obs.turtles
                    if t.box[0] - 12 <= gx <= t.box[0] + t.box[2] + 12
                    and t.box[1] - 24 <= gy <= t.box[1] + t.box[3] + 12
                ]
                on_turtle = bool(matching_turtles)
                # A green blob sitting on an already-butchered grey husk must never be
                # chased (it is chat foliage behind the shell, not an unbutchered carcass).
                if on_turtle and all(t.looted for t in matching_turtles):
                    continue
                big_fg = (core_pixels >= 12 and halo_pixels >= 22
                          and (max_sat >= 130 or sunlit_orb) and max_val >= 205)
                small_fg = (core_pixels >= 6 and halo_pixels >= 10 and max_sat >= 155 and max_val >= 180
                            and green_excess >= 42.0)
                compact_sunlit_fg = (
                    sunlit_orb and core_pixels >= 6 and halo_pixels >= 26
                    and max_val >= 228 and bw <= 28 and bh <= 28 and fill >= 0.22
                )
                in_fg = (big_fg or small_fg or compact_sunlit_fg) and (
                    fg_x1 <= gx <= fg_x2 and fg_y1 <= gy <= fg_y2
                )
                if not (on_turtle or in_fg):
                    continue
                priority = _carcass_priority(gx, gy, halo_pixels, on_turtle)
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
                        obs.carcass_diamond = True
            if chosen is None:
                # Pale-sand / midday washed-out green carcass orb fallback: runs ONLY after
                # both the primary green detector and white-diamond fallback find nothing, so
                # sunlit moss/grass/harvest-diamond frames stay untouched while pale glowing
                # carcasses (S~85..100, V>=228, compact round orb fill>=0.24) are never lost.
                pale_core = cv2.inRange(hsv, (35, 76, 160), (90, 255, 255))
                pale_halo = cv2.inRange(hsv, (34, 64, 135), (90, 255, 255))
                pale_core[chat_strict_y:, :chat_right_x] = 0
                pale_halo[chat_strict_y:, :chat_right_x] = 0
                pale_core[hotbar_y:, hotbar_x:] = 0
                pale_halo[hotbar_y:, hotbar_x:] = 0
                if int(np.count_nonzero(pale_core)) >= 16:
                    pg = cv2.dilate(pale_halo, np.ones((5, 5), np.uint8))
                    pn, pl, pst, pctr = cv2.connectedComponentsWithStats(pg)
                    pale_y1 = round(0.24 * self.height)
                    for plb in range(1, pn):
                        pm = (pl == plb) & (pale_halo > 0)
                        php = int(np.count_nonzero(pm))
                        pcp = int(np.count_nonzero((pl == plb) & (pale_core > 0)))
                        if pcp < 16 or php < 35:
                            continue
                        pbw = int(pst[plb, cv2.CC_STAT_WIDTH])
                        pbh = int(pst[plb, cv2.CC_STAT_HEIGHT])
                        if not (10 <= pbw <= 32 and 10 <= pbh <= 32):
                            continue
                        pfill = php / max(1, pbw * pbh)
                        if pfill < 0.24 or (max(pbw, pbh) / max(1, min(pbw, pbh))) > 1.8:
                            continue
                        pvh = hsv[pm]
                        pvb = roi[pm].astype(np.float32)
                        pge_arr = pvb[:, 1] - 0.5 * (pvb[:, 0] + pvb[:, 2])
                        pge_mean = float(pge_arr.mean())
                        pge_max = float(pge_arr.max())
                        pmax_s = int(pvh[:, 1].max())
                        pmax_v = int(pvh[:, 2].max())
                        if pmax_s < 85 or pmax_v < 228 or pge_mean < 29.0 or pge_max < 40.0:
                            continue
                        gx = round(x1 + pctr[plb][0])
                        gy = round(y1 + pctr[plb][1])
                        matching_turtles = [
                            t for t in obs.turtles
                            if t.box[0] - 12 <= gx <= t.box[0] + t.box[2] + 12
                            and t.box[1] - 24 <= gy <= t.box[1] + t.box[3] + 12
                        ]
                        on_turtle = bool(matching_turtles)
                        if on_turtle and all(t.looted for t in matching_turtles):
                            continue
                        in_pale_fg = (
                            pcp >= 22 and php >= 48 and pmax_v >= 232 and pge_max >= 41.0
                            and pfill >= 0.26
                            and fg_x1 <= gx <= fg_x2 and pale_y1 <= gy <= fg_y2
                        )
                        if not (on_turtle or in_pale_fg):
                            continue
                        priority = _carcass_priority(gx, gy, php, on_turtle)
                        if priority > best_priority:
                            best_priority = priority
                            chosen = (gx, gy)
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
        # Detect camera pitched too high into the sky (runs even when glare hides the compass,
        # skipped only inside equipment/knife menus or when a turtle/carcass is already visible).
        if not obs.equipment and not obs.knife_list:
            sky_high, sky_ratio = detect_sky_high(image)
            obs.sky_ratio = sky_ratio
            obs.scores["sky"] = sky_ratio
            obs.sky_high = bool(
                sky_high and obs.turtle is None and not obs.green and not obs.harvest and not obs.busy
            )
        return obs, image


def annotate(image, observation):
    image = image.copy()
    for exit_box in observation.exit_boxes:
        x, y, w, h = exit_box.box
        color = (0, 0, 220) if exit_box.name == "exit_camp" else (255, 180, 0)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 1)
        cv2.putText(image, f"{exit_box.name} {exit_box.score:.2f}", (x, max(y + 14, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for marker in observation.markers:
        is_locked = getattr(marker, "kind", "soft") == "locked"
        color = (0, 255, 0) if is_locked else (255, 0, 255)
        center = tuple(round(value) for value in marker.center)
        cv2.circle(image, center, round(marker.radius) + 3, color, 2 if is_locked else 1)
        tag = "LOCK" if is_locked else "SOFT"
        cv2.putText(image, f"{tag} {marker.score:.2f}", (center[0] + 14, max(center[1] - 6, 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    for target in observation.turtles:
        x, y, w, h = target.box
        if getattr(target, "out_of_bounds", False):
            color = (128, 128, 128)
            label = f"OOB {target.score:.3f}"
        else:
            color = (0, 255, 255) if target is observation.turtle else (255, 160, 0)
            label = f"turtle {target.score:.3f}"
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        cv2.putText(image, label, (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if observation.green_center is not None:
        center = tuple(round(v) for v in observation.green_center)
        cv2.circle(image, center, 6, (0, 170, 0), -1)
        if observation.carcass_diamond:
            cv2.circle(image, center, 9, (255, 255, 255), 2)
    if observation.enemy_hp_center is not None:
        cv2.circle(image, tuple(round(v) for v in observation.enemy_hp_center), 6, (0, 0, 255), 2)
    flags = [name for name in ("harvest", "busy", "missing_knife", "equipment",
                              "knife_list", "knife_available", "knife_equipped",
                              "hud", "alive", "green", "carcass_diamond", "enemy_hp",
                              "camera_locked", "target_lock", "exit_close", "sky_high")
             if getattr(observation, name)]
    cv2.putText(image, " | ".join(flags), (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 1)
    status = (f"world={observation.world_visible} HP={observation.health_state} "
              f"target={observation.target_id} pending={observation.target_pending} "
              f"missing={observation.target_missing_for:.2f}s")
    cv2.putText(image, status, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 1)
    marker_status = (f"marker={observation.marker_reason} streak={observation.marker_streak} "
                     f"ROI={observation.marker_roi_attempted} cam_lock={observation.camera_locked} "
                     f"soft={observation.soft_marker is not None}")
    cv2.putText(image, marker_status, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 1)
    return image
