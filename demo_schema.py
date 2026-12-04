"""Shared schema for demonstration recording, causal intent labeling, and temporal features.

Bridges:
  - teach.py & bot.py (--learn-live)  [recording]
  - learn_from_demo.py                [parameter calibration & hard-frame mining]
  - train_policy.py & policy_model.py [imitation learning + DAgger fine-tuning]
  - policy_controller.py              [runtime inference]
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

SCHEMA_VERSION = 1

ACTION_CLASSES: tuple[str, ...] = (
    "IDLE",
    "WALK_W",
    "WALK_S",
    "STRAFE_A",
    "STRAFE_D",
    "TURN",
    "ATTACK",
    "LOCK",
    "HARVEST",
    "SKILL_R",
)
ACTION_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(ACTION_CLASSES)}
NUM_ACTIONS: int = len(ACTION_CLASSES)

MOUSE_SCALE_X: float = 450.0
MOUSE_SCALE_Y: float = 240.0
DEFAULT_HISTORY_LEN: int = 6
PER_FRAME_FEATURES: int = 42 + NUM_ACTIONS  # 52


def _clamp(value: float, lo: float, hi: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(lo, min(hi, float(value)))


def _serialize_turtle(det, width: int, height: int) -> dict:
    x, y, w, h = det.box
    cx = x + w * 0.5
    cy = y + h * 0.5
    return {
        "box": [int(round(x)), int(round(y)), int(round(w)), int(round(h))],
        "dx": round((cx - width * 0.5) / width, 4),
        "dy": round((cy - height * 0.5) / height, 4),
        "w": round(w / width, 4),
        "h": round(h / height, 4),
        "y2": round((y + h) / height, 4),
        "score": round(float(det.score), 4),
        "looted": bool(getattr(det, "looted", False)),
        "oob": bool(getattr(det, "out_of_bounds", False)),
    }


def serialize_observation(obs, width: int = 1280, height: int = 720) -> dict:
    """Serialize a Vision Observation into compact JSON-safe scene facts."""
    active_turtles = [t for t in getattr(obs, "turtles", ()) if not getattr(t, "out_of_bounds", False)]
    # Sort by apparent size (proximity proxy) descending so top-3 always include nearest turtles.
    sorted_turtles = sorted(
        active_turtles,
        key=lambda t: (t is getattr(obs, "turtle", None), t.box[2] * t.box[3], t.score),
        reverse=True,
    )
    selected = _serialize_turtle(obs.turtle, width, height) if getattr(obs, "turtle", None) is not None else None
    soft = getattr(obs, "soft_marker", None)
    locked = getattr(obs, "locked_marker", None)
    enemy_c = getattr(obs, "enemy_hp_center", None)
    green_c = getattr(obs, "green_center", None)
    scores = getattr(obs, "scores", None) or {}
    return {
        "width": int(width),
        "height": int(height),
        "world_visible": bool(getattr(obs, "world_visible", False)),
        "compass_visible": bool(getattr(obs, "compass_visible", False)),
        "health_state": str(getattr(obs, "health_state", "unknown")),
        "health_fraction": (
            round(float(obs.health_fraction), 4)
            if getattr(obs, "health_fraction", None) is not None else None
        ),
        "turtle": selected,
        "turtles_top": [_serialize_turtle(t, width, height) for t in sorted_turtles[:3]],
        "turtle_count": len(active_turtles),
        "target_id": getattr(obs, "target_id", None),
        "target_pending": bool(getattr(obs, "target_pending", False)),
        "target_missing_for": round(float(getattr(obs, "target_missing_for", 0.0)), 3),
        "camera_locked": bool(getattr(obs, "camera_locked", False)),
        "target_lock": bool(getattr(obs, "target_lock", False)),
        "soft_marker": (
            {
                "dx": round((soft.x - width * 0.5) / width, 4),
                "dy": round((soft.y - height * 0.5) / height, 4),
                "score": round(float(soft.score), 4),
            }
            if soft is not None else None
        ),
        "locked_marker": (
            {
                "dx": round((locked.x - width * 0.5) / width, 4),
                "dy": round((locked.y - height * 0.5) / height, 4),
                "score": round(float(locked.score), 4),
            }
            if locked is not None else None
        ),
        "enemy_hp": bool(getattr(obs, "enemy_hp", False)),
        "enemy_hp_center": (
            {
                "dx": round((enemy_c[0] - width * 0.5) / width, 4),
                "dy": round((enemy_c[1] - height * 0.5) / height, 4),
            }
            if enemy_c is not None else None
        ),
        "green": bool(getattr(obs, "green", False)),
        "green_center": (
            {
                "dx": round((green_c[0] - width * 0.5) / width, 4),
                "dy": round((green_c[1] - height * 0.5) / height, 4),
                "y_frac": round(green_c[1] / height, 4),
            }
            if green_c is not None else None
        ),
        "carcass_diamond": bool(getattr(obs, "carcass_diamond", False)),
        "harvest": bool(getattr(obs, "harvest", False)),
        "busy": bool(getattr(obs, "busy", False)),
        "missing_knife": bool(getattr(obs, "missing_knife", False)),
        "equipment": bool(getattr(obs, "equipment", False)),
        "knife_list": bool(getattr(obs, "knife_list", False)),
        "exit_close": bool(getattr(obs, "exit_close", False)),
        "scores": {
            k: round(float(scores.get(k, 0.0)), 4)
            for k in ("turtle", "harvest", "busy", "compass", "exit_guard", "target_lock")
        },
    }


def _green_near_turtle_dict(obs_dict: dict) -> bool:
    t = obs_dict.get("turtle")
    gc = obs_dict.get("green_center")
    if not obs_dict.get("green") or not t or not gc:
        return False
    w = max(0.05, float(t.get("w", 0.0)))
    h = max(0.05, float(t.get("h", 0.0)))
    return abs(float(gc["dx"]) - float(t["dx"])) <= w * 1.1 and abs(float(gc["dy"]) - float(t["dy"])) <= h * 1.1


def _soft_near_turtle_dict(obs_dict: dict) -> bool:
    t = obs_dict.get("turtle")
    sm = obs_dict.get("soft_marker")
    if not t or not sm:
        return False
    w = max(0.05, float(t.get("w", 0.0)))
    h = max(0.05, float(t.get("h", 0.0)))
    return abs(float(sm["dx"]) - float(t["dx"])) <= w * 0.9 and abs(float(sm["dy"]) - float(t["dy"])) <= h * 0.9


def label_human_action(input_dict: dict, obs_dict: dict, config: dict | None = None) -> dict:
    """Map raw human keys + mouse delta into a semantic action class and causal intent ('why')."""
    cfg = config or {}
    attack_key = str(cfg.get("attack_key", "LMB")).strip().upper()
    harvest_key = str(cfg.get("harvest_key", "F")).strip().upper()
    forward_key = str(cfg.get("forward_key", "W")).strip().upper()
    backward_key = str(cfg.get("backward_key", "S")).strip().upper()

    keys_held = set(input_dict.get("keys_held") or ())
    keys_tapped = set(input_dict.get("keys_tapped") or ())
    keys_any = keys_held | keys_tapped
    mouse_held = set(input_dict.get("mouse_held") or ())
    mouse_tapped = set(input_dict.get("mouse_tapped") or ())
    mouse_any = mouse_held | mouse_tapped

    dx = int(input_dict.get("mouse_dx", 0))
    dy = int(input_dict.get("mouse_dy", 0))
    in_menu = bool(obs_dict.get("equipment") or obs_dict.get("knife_list"))
    has_turtle = obs_dict.get("turtle") is not None
    has_green = bool(obs_dict.get("green") and obs_dict.get("green_center"))
    enemy_hp = bool(obs_dict.get("enemy_hp"))
    harvest_prompt = bool(obs_dict.get("harvest"))
    busy = bool(obs_dict.get("busy"))
    exit_close = bool(obs_dict.get("exit_close"))

    lmb_mode = attack_key in ("LMB", "LEFT", "MOUSE_LEFT")
    attack_pressed = ("LMB" in mouse_any) if lmb_mode else (attack_key in keys_any)
    lock_pressed = "MMB" in mouse_tapped
    harvest_pressed = (harvest_key in keys_tapped) or (harvest_key in keys_held and not in_menu)
    skill_pressed = bool(({"R", "SPACE"} & keys_tapped) or ("RMB" in mouse_tapped))

    action = "IDLE"
    reason = "idle"
    keep_held = False

    if in_menu:
        action = "IDLE"
        reason = "in_equipment_menu"
    elif harvest_pressed:
        action = "HARVEST"
        if harvest_prompt:
            reason = "harvest_prompt_visible"
        elif has_green:
            reason = "harvest_near_carcass"
        else:
            reason = "harvest_manual"
    elif lock_pressed:
        action = "LOCK"
        if obs_dict.get("soft_marker") is not None:
            reason = "lock_soft_reticle"
        elif has_turtle:
            reason = "lock_visible_turtle"
        else:
            reason = "lock_manual"
    elif attack_pressed:
        action = "ATTACK"
        keep_held = (not lmb_mode) and (attack_key in keys_held)
        if enemy_hp:
            reason = "attack_engaged_enemy"
        elif obs_dict.get("camera_locked"):
            reason = "attack_locked_turtle"
        elif has_turtle:
            reason = "attack_close_turtle"
        else:
            reason = "attack_without_box"
    elif skill_pressed:
        action = "SKILL_R"
        reason = "combat_skill_or_dodge" if (enemy_hp or has_turtle) else "movement_skill"
    elif forward_key in keys_any:
        action = "WALK_W"
        keep_held = forward_key in keys_held
        if has_green and not enemy_hp and (not has_turtle or _green_near_turtle_dict(obs_dict)):
            reason = "approach_carcass"
        elif has_turtle:
            reason = "approach_turtle"
        else:
            reason = "explore_forward"
    elif backward_key in keys_any:
        action = "WALK_S"
        keep_held = backward_key in keys_held
        reason = "step_back_carcass" if has_green else "step_back_reposition"
    elif "A" in keys_any:
        action = "STRAFE_A"
        keep_held = "A" in keys_held
        reason = "strafe_left"
    elif "D" in keys_any:
        action = "STRAFE_D"
        keep_held = "D" in keys_held
        reason = "strafe_right"
    elif abs(dx) >= 12 or abs(dy) >= 12:
        action = "TURN"
        if exit_close:
            reason = "turn_away_from_exit"
        elif has_turtle:
            reason = "aim_at_turtle"
        elif has_green:
            reason = "aim_at_carcass"
        else:
            reason = "scan_for_turtles"
    else:
        action = "IDLE"
        reason = "wait_harvest_animation" if busy else "idle"

    has_mouse = (abs(dx) >= 8 or abs(dy) >= 8) and not in_menu
    return {
        "action": action,
        "action_id": ACTION_TO_ID[action],
        "reason": reason,
        "keep_held": bool(keep_held),
        "mouse_dx": dx,
        "mouse_dy": dy,
        "mouse_dx_norm": round(_clamp(dx / MOUSE_SCALE_X, -1.0, 1.0), 4),
        "mouse_dy_norm": round(_clamp(dy / MOUSE_SCALE_Y, -1.0, 1.0), 4),
        "has_mouse_move": bool(has_mouse),
    }


def detect_hard_frame(obs_dict: dict, label_dict: dict) -> str | None:
    """Identify frames where human behavior reveals a vision miss worth retraining on."""
    if obs_dict.get("equipment") or obs_dict.get("knife_list"):
        return None
    action = label_dict.get("action")
    turtle = obs_dict.get("turtle")
    turtle_score = float(turtle["score"]) if turtle else 0.0
    if action in ("ATTACK", "LOCK") and (turtle is None or turtle_score < 0.45):
        return "missed_turtle_on_combat"
    if obs_dict.get("enemy_hp") and (turtle is None or turtle_score < 0.40):
        return "missed_turtle_with_enemy_hp"
    if action == "HARVEST" and not obs_dict.get("harvest") and not obs_dict.get("busy"):
        return "missed_harvest_prompt"
    if action in ("WALK_W", "ATTACK", "LOCK", "HARVEST") and not obs_dict.get("world_visible"):
        return "missed_world_visible"
    return None


class FeatureExtractor:
    """Stateful rolling temporal feature builder (zero future lookahead)."""

    def __init__(self, history_len: int = DEFAULT_HISTORY_LEN):
        self.history_len = max(1, int(history_len))
        self.feature_dim = PER_FRAME_FEATURES * self.history_len
        self.reset()

    def reset(self) -> None:
        self._history: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._prev_turtle: dict | None = None
        self._prev_hp: float | None = None
        self._prev_action_id: int = ACTION_TO_ID["IDLE"]
        self._prev_time: float | None = None

    def _frame_vector(self, obs_dict: dict, prev_action_id: int, dt: float) -> np.ndarray:
        vec = np.zeros(PER_FRAME_FEATURES, dtype=np.float32)
        t = obs_dict.get("turtle")
        if t is not None:
            dx = float(t["dx"])
            dy = float(t["dy"])
            w = float(t["w"])
            h = float(t["h"])
            y2 = float(t["y2"])
            vec[0] = 1.0
            vec[1] = _clamp(dx * 2.0, -1.0, 1.0)
            vec[2] = _clamp(dy * 2.0, -1.0, 1.0)
            vec[3] = _clamp(w * 2.5, 0.0, 1.0)
            vec[4] = _clamp(h * 2.5, 0.0, 1.0)
            vec[5] = _clamp(y2, 0.0, 1.0)
            vec[6] = _clamp(float(t.get("score", 0.0)), 0.0, 1.0)
            vec[7] = 1.0 if t.get("looted") else 0.0
            if self._prev_turtle is not None:
                vec[9] = _clamp((dx - float(self._prev_turtle["dx"])) * 4.0, -1.0, 1.0)
                vec[10] = _clamp((dy - float(self._prev_turtle["dy"])) * 4.0, -1.0, 1.0)
                vec[11] = _clamp((w - float(self._prev_turtle["w"])) * 10.0, -1.0, 1.0)
                vec[12] = _clamp((y2 - float(self._prev_turtle["y2"])) * 6.0, -1.0, 1.0)
        vec[8] = 1.0 if obs_dict.get("target_pending") else 0.0

        # Second turtle (helps policy see multiple turtles / cluster context)
        top = obs_dict.get("turtles_top") or ()
        if len(top) >= 2:
            t2 = top[1]
            vec[13] = 1.0
            vec[14] = _clamp(float(t2["dx"]) * 2.0, -1.0, 1.0)
            vec[15] = _clamp(float(t2["dy"]) * 2.0, -1.0, 1.0)
            vec[16] = _clamp(float(t2["w"]) * 2.5, 0.0, 1.0)

        vec[17] = _clamp(float(obs_dict.get("turtle_count", 0)) / 5.0, 0.0, 1.0)
        vec[18] = _clamp(float(obs_dict.get("target_missing_for", 0.0)) / 3.0, 0.0, 1.0)

        # Reticles & lock state
        vec[19] = 1.0 if obs_dict.get("camera_locked") else 0.0
        vec[20] = 1.0 if obs_dict.get("target_lock") else 0.0
        sm = obs_dict.get("soft_marker")
        if sm is not None:
            vec[21] = 1.0
            vec[22] = _clamp(float(sm["dx"]) * 2.0, -1.0, 1.0)
            vec[23] = _clamp(float(sm["dy"]) * 2.0, -1.0, 1.0)
            vec[24] = 1.0 if _soft_near_turtle_dict(obs_dict) else 0.0

        # Combat & player health
        vec[25] = 1.0 if obs_dict.get("enemy_hp") else 0.0
        ehp = obs_dict.get("enemy_hp_center")
        if ehp is not None:
            vec[26] = _clamp(float(ehp["dx"]) * 2.0, -1.0, 1.0)
            vec[27] = _clamp(float(ehp["dy"]) * 2.0, -1.0, 1.0)
        hp = obs_dict.get("health_fraction")
        if hp is not None:
            hp_f = _clamp(float(hp), 0.0, 1.0)
            vec[28] = hp_f
            if self._prev_hp is not None:
                vec[29] = _clamp((self._prev_hp - hp_f) * 10.0, -1.0, 1.0)
            self._prev_hp = hp_f
        else:
            vec[28] = 1.0

        # Carcass glow & harvest context
        gc = obs_dict.get("green_center")
        if obs_dict.get("green") and gc is not None:
            vec[30] = 1.0
            vec[31] = _clamp(float(gc["dx"]) * 2.0, -1.0, 1.0)
            vec[32] = _clamp(float(gc["dy"]) * 2.0, -1.0, 1.0)
            vec[33] = _clamp(float(gc.get("y_frac", 0.5)), 0.0, 1.0)
        vec[34] = 1.0 if obs_dict.get("carcass_diamond") else 0.0
        vec[35] = 1.0 if _green_near_turtle_dict(obs_dict) else 0.0

        # UI prompts & world safety
        scores = obs_dict.get("scores") or {}
        vec[36] = 1.0 if obs_dict.get("harvest") else 0.0
        vec[37] = 1.0 if obs_dict.get("busy") else 0.0
        vec[38] = 1.0 if obs_dict.get("exit_close") else 0.0
        vec[39] = 1.0 if obs_dict.get("world_visible") else 0.0
        vec[40] = _clamp(float(scores.get("harvest", 0.0)), 0.0, 1.0)
        vec[41] = _clamp(dt / 0.5, 0.0, 2.0) - 0.5

        # Previous action one-hot (gives short-term memory of what we just did)
        if 0 <= prev_action_id < NUM_ACTIONS:
            vec[42 + prev_action_id] = 1.0

        self._prev_turtle = t
        return vec

    def step(self, obs_dict: dict, now: float, prev_action_id: int | None = None) -> np.ndarray:
        """Append one observation and return the flattened (history_len * PER_FRAME_FEATURES) vector."""
        if self._prev_time is None or now < self._prev_time or (now - self._prev_time) > 2.5:
            if self._prev_time is not None and (now < self._prev_time or (now - self._prev_time) > 2.5):
                self.reset()
            dt = 0.12
        else:
            dt = max(0.01, now - self._prev_time)
        self._prev_time = now
        aid = self._prev_action_id if prev_action_id is None else int(prev_action_id)
        frame_vec = self._frame_vector(obs_dict, aid, dt)
        if not self._history:
            for _ in range(self.history_len):
                self._history.append(frame_vec)
        else:
            self._history.append(frame_vec)
        return np.concatenate(list(self._history), axis=0)

    def notify_action(self, action_id: int) -> None:
        if 0 <= int(action_id) < NUM_ACTIONS:
            self._prev_action_id = int(action_id)
