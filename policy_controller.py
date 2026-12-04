"""Hybrid Safe Policy Controller: learned neural policy + deterministic safety FSM.

Safety guarantees ALWAYS enforced by deterministic Controller:
  - Emergency stop / low-health stop / unknown-screen recovery
  - Broken hunting knife replacement (MISSING -> KNIFE_OPEN -> KNIFE_SLOT -> KNIFE_SELECT -> ESC)
  - Active harvesting animation protection (obs.busy never interrupted; harvests accurately counted)
  - Exit-guard beach boundary turn-away protection
  - Confidence gating & anti-stuck fallback to FSM whenever policy is unsure
"""
from __future__ import annotations

import logging
from pathlib import Path

from controller import Action, Controller
from demo_schema import ACTION_TO_ID, FeatureExtractor, serialize_observation
from policy_model import PolicyModel, PolicyPrediction
from vision import ROOT

logger = logging.getLogger(__name__)


class PolicyController:
    """Drop-in replacement for Controller that uses a trained PolicyModel inside a safety shell."""

    def __init__(self, config: dict, policy: PolicyModel | None = None):
        self.c = config
        self.fsm = Controller(config)
        policy_cfg = config.get("policy") or {}
        self.min_confidence = float(policy_cfg.get("min_confidence", 0.42))
        self.temperature = float(policy_cfg.get("temperature", 1.0))
        self.stuck_idle_seconds = float(policy_cfg.get("stuck_idle_seconds", 2.0))
        self.allow_vertical_mouse = bool(policy_cfg.get("allow_vertical_mouse", True))
        self.skill_key = str(policy_cfg.get("skill_key", "R")).strip().upper()
        self.policy: PolicyModel | None = policy
        if self.policy is None:
            model_rel = policy_cfg.get("model", "models/policy.npz")
            model_path = Path(model_rel)
            if not model_path.is_absolute():
                model_path = ROOT / model_path
            if model_path.is_file() or model_path.with_suffix(".pt").is_file():
                target = model_path if model_path.is_file() else model_path.with_suffix(".pt")
                self.policy = PolicyModel.load(target)
            else:
                logger.warning("Policy weights not found at %s; running deterministic FSM fallback.", model_path)
        history_len = self.policy.history_len if self.policy is not None else 6
        self.features = FeatureExtractor(history_len=history_len)
        self._state_label = "SEARCH"
        self._last_action_source = "fsm"
        self._last_pred: PolicyPrediction | None = None
        self._idle_since: float | None = None
        self._next_attack_at: float = -100.0
        self._next_mmb_at: float = -100.0
        self._exit_streak: int = 0
        self._exit_cooldown_until: float = -100.0
        self.policy_steps = 0
        self.fsm_steps = 0
        self.safety_steps = 0

    @property
    def state(self) -> str:
        if self.fsm.state == "STOPPED":
            return "STOPPED"
        return self._state_label

    @property
    def reason(self) -> str:
        return self.fsm.reason

    @property
    def harvests(self) -> int:
        return self.fsm.harvests

    @property
    def attack_held(self) -> float:
        return self.fsm.attack_held

    @property
    def last_decision_info(self) -> dict:
        pred = self._last_pred
        return {
            "source": self._last_action_source,
            "state": self.state,
            "policy_action": pred.action if pred is not None else None,
            "confidence": round(pred.confidence, 3) if pred is not None else None,
        }

    def stop(self, reason: str) -> Action:
        self._state_label = "STOPPED"
        return self.fsm.stop(reason)

    def notify_camera_move(self, dx: float, dy: float = 0.0) -> None:
        self.fsm.notify_camera_move(dx, dy)

    def reset_policy_history(self) -> None:
        self.features.reset()
        self._idle_since = None

    def notify_human_action(self, obs, now: float, action_id: int) -> None:
        """Keep feature history aligned while the user manually takes over control (DAgger)."""
        width = int(self.c.get("analysis_width", 1280))
        height = round(width * 9 / 16)
        obs_dict = obs if isinstance(obs, dict) else serialize_observation(obs, width, height)
        self.features.step(obs_dict, now)
        self.features.notify_action(action_id)
        self._idle_since = None

    def _needs_safety_fsm(self, obs) -> bool:
        if self.fsm.state == "STOPPED":
            return True
        if self.fsm.state.startswith("KNIFE_") or self.fsm.state in ("MISSING", "HARVEST", "HARVEST_CONFIRM"):
            return True
        if obs.missing_knife or obs.equipment or obs.knife_list or obs.busy:
            return True
        stop_low_hp = bool(self.c.get("stop_on_low_health", False))
        if stop_low_hp and obs.health_state == "low":
            return True
        # Unknown screen: delegate to deterministic recovery/timeout logic.
        evidence_min = float(self.c.get("world_evidence_min_score", 0.55))
        detected_world = bool(obs.turtles) and max(t.score for t in obs.turtles) >= evidence_min
        if not obs.world_visible and not obs.harvest and not obs.busy and not detected_world:
            return True
        return False

    def _record_fsm_action(self, action: Action) -> None:
        if action.kind == "hold" and str(action.value).upper() == str(self.c.get("forward_key", "W")).upper():
            self.features.notify_action(ACTION_TO_ID["WALK_W"])
        elif action.kind == "hold" and str(action.value).upper() == str(self.c.get("backward_key", "S")).upper():
            self.features.notify_action(ACTION_TO_ID["WALK_S"])
        elif action.kind == "mouse_tap" and str(action.value).lower() == "middle":
            self.features.notify_action(ACTION_TO_ID["LOCK"])
        elif action.kind == "mouse_tap" and str(action.value).lower() == "left":
            self.features.notify_action(ACTION_TO_ID["ATTACK"])
        elif action.kind == "tap" and str(action.value).upper() == str(self.c.get("harvest_key", "F")).upper():
            self.features.notify_action(ACTION_TO_ID["HARVEST"])
        elif action.kind == "move":
            self.features.notify_action(ACTION_TO_ID["TURN"])
        else:
            self.features.notify_action(ACTION_TO_ID["IDLE"])

    def _translate_prediction(self, pred: PolicyPrediction, obs, now: float) -> Action | None:
        """Convert a PolicyPrediction into a safe bounded Action, or None to delegate to FSM."""
        act_name = pred.action
        max_turn_x = int(self.c.get("max_turn_x", 450))
        max_turn_y = int(self.c.get("max_turn_y", 180)) if self.allow_vertical_mouse else 0
        max_steer_x = int(self.c.get("max_steer_x", 150))
        max_steer_y = int(self.c.get("max_steer_y", 60)) if self.allow_vertical_mouse else 0
        raw_dx = pred.mouse_dx
        raw_dy = pred.mouse_dy if self.allow_vertical_mouse else 0

        if act_name == "IDLE":
            if self._idle_since is None:
                self._idle_since = now
            if (now - self._idle_since) >= self.stuck_idle_seconds:
                return None  # Anti-stuck: delegate to FSM scan/search
            self.features.notify_action(ACTION_TO_ID["IDLE"])
            return Action("release")

        self._idle_since = None

        if act_name == "HARVEST":
            # Only trigger F when there is actual harvest/carcass evidence nearby, and hand off
            # immediately to deterministic HARVEST state so the animation is never interrupted.
            if obs.harvest or (obs.green and obs.green_center is not None) or obs.carcass_diamond:
                self.fsm.saw_busy = False
                self.fsm.transition("HARVEST", now, 0.5)
                self.features.notify_action(ACTION_TO_ID["HARVEST"])
                return Action("tap", self.c.get("harvest_key", "F"), 0.10)
            return None

        if act_name == "LOCK":
            if obs.camera_locked or now < self._next_mmb_at:
                # Already locked or cooling down: never accidentally unlock!
                return None
            if obs.turtle is None and obs.soft_marker is None:
                return None
            self._next_mmb_at = now + float(self.c.get("mmb_cooldown_seconds", 1.6))
            self.features.notify_action(ACTION_TO_ID["LOCK"])
            return Action("mouse_tap", "middle", 0.05)

        if act_name == "ATTACK":
            lmb_mode = str(self.c.get("attack_key", "LMB")).strip().upper() in ("LMB", "LEFT", "MOUSE_LEFT")
            if lmb_mode:
                if now < self._next_attack_at:
                    return Action("release")
                press = float(self.c.get("lmb_press_seconds", 0.045))
                interval = float(self.c.get("lmb_interval_seconds", 0.22))
                self._next_attack_at = now + interval
                self.fsm.attack_held += max(press, interval)
                self.features.notify_action(ACTION_TO_ID["ATTACK"])
                return Action("mouse_tap", "left", press)
            dur = float(self.c.get("attack_pulse", 0.55))
            self.fsm.attack_held += dur
            self.features.notify_action(ACTION_TO_ID["ATTACK"])
            return Action("hold", self.c["attack_key"], dur, keep_held=pred.keep_held_prob >= 0.5)

        if act_name == "WALK_W":
            if obs.camera_locked:
                steer = None
            else:
                sx = max(-max_steer_x, min(max_steer_x, raw_dx)) if abs(raw_dx) >= 12 else 0
                sy = max(-max_steer_y, min(max_steer_y, raw_dy)) if abs(raw_dy) >= 14 and max_steer_y > 0 else 0
                steer = (sx, sy) if (sx or sy) else None
            keep_held = pred.keep_held_prob >= 0.5
            pulse = float(self.c.get("approach_pulse", 0.28) if keep_held else self.c.get("approach_close_pulse", 0.14))
            self.features.notify_action(ACTION_TO_ID["WALK_W"])
            return Action("hold", self.c.get("forward_key", "W"), pulse, steer=steer, keep_held=keep_held)

        if act_name == "WALK_S":
            self.features.notify_action(ACTION_TO_ID["WALK_S"])
            return Action("hold", self.c.get("backward_key", "S"), 0.18, keep_held=False)

        if act_name == "STRAFE_A":
            self.features.notify_action(ACTION_TO_ID["STRAFE_A"])
            return Action("hold", "A", 0.18, keep_held=False)

        if act_name == "STRAFE_D":
            self.features.notify_action(ACTION_TO_ID["STRAFE_D"])
            return Action("hold", "D", 0.18, keep_held=False)

        if act_name == "TURN":
            if obs.camera_locked:
                return None
            tx = max(-max_turn_x, min(max_turn_x, raw_dx)) if abs(raw_dx) >= 10 else 0
            ty = max(-max_turn_y, min(max_turn_y, raw_dy)) if abs(raw_dy) >= 14 and max_turn_y > 0 else 0
            if tx == 0 and ty == 0:
                return None
            self.features.notify_action(ACTION_TO_ID["TURN"])
            return Action("move", (tx, ty))

        if act_name == "SKILL_R":
            self.features.notify_action(ACTION_TO_ID["SKILL_R"])
            if self.skill_key in ("RMB", "RIGHT"):
                return Action("mouse_tap", "right", 0.05)
            return Action("tap", self.skill_key, 0.08)

        return None

    def step(self, obs, now: float) -> Action:
        width = int(self.c.get("analysis_width", 1280))
        height = round(width * 9 / 16)
        obs_dict = serialize_observation(obs, width, height)
        feat = self.features.step(obs_dict, now)

        # 1) Hard deterministic safety shell (menus, knife swap, harvest busy, unknown screen, low HP).
        if self._needs_safety_fsm(obs) or self.policy is None:
            action = self.fsm.step(obs, now)
            self._record_fsm_action(action)
            self._last_pred = None
            if self.policy is None:
                self._last_action_source = "fsm"
                self._state_label = self.fsm.state
                self.fsm_steps += 1
            else:
                self._last_action_source = "safety"
                self._state_label = f"SAFE:{self.fsm.state}"
                self.safety_steps += 1
            return action

        # 2) Beach exit-boundary guard: never let the policy walk out of the beach zone.
        exit_cfg = self.c.get("exit_guard") or {}
        if getattr(obs, "exit_close", False):
            self._exit_streak += 1
        else:
            self._exit_streak = 0
        if (
            self._exit_streak >= int(exit_cfg.get("confirm_frames", 2))
            and now >= self._exit_cooldown_until
            and not obs.enemy_hp
        ):
            self._exit_streak = 0
            self._exit_cooldown_until = now + float(exit_cfg.get("cooldown_seconds", 3.0))
            direction = int(self.c.get("scan_direction", 1))
            direction = direction if direction in (-1, 1) else 1
            turn_step = int(exit_cfg.get("turn_step", 720))
            self._last_action_source = "safety"
            self._state_label = "SAFE:EXIT_TURN"
            self.safety_steps += 1
            self.features.notify_action(ACTION_TO_ID["TURN"])
            return Action("move", (turn_step * direction, 0))

        # 3) Query trained behavioral policy.
        pred = self.policy.predict(feat, temperature=self.temperature)
        self._last_pred = pred

        if pred.confidence >= self.min_confidence:
            action = self._translate_prediction(pred, obs, now)
            if action is not None:
                self._last_action_source = "policy"
                self._state_label = f"POLICY:{pred.action}"
                self.policy_steps += 1
                # Keep FSM health/unknown timers fresh in background without overriding state.
                self.fsm.unknown_since = None
                return action

        # 4) Low-confidence / cooldown / anti-stuck fallback to deterministic FSM.
        action = self.fsm.step(obs, now)
        self._record_fsm_action(action)
        self._last_action_source = "fsm"
        self._state_label = f"FSM:{self.fsm.state}"
        self.fsm_steps += 1
        return action
