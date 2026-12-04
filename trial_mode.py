"""Explicit experimental input limits. This is not approval for normal auto-farming."""
import math

from controller import Action


class TrialBudget:
    WAIT_SECONDS = 120
    ACTIVE_SECONDS = 45
    MAX_ACTIONS = 120
    MAX_FORWARD_SECONDS = 10.0
    MAX_ATTACK_SECONDS = 12.0
    MAX_CAMERA_COUNTS = 12000
    MAX_HARVEST_TAPS = 3
    MAX_HARVESTS = 1

    def __init__(self, now, max_harvests=1, active_seconds=None, stop_on_low_health=False):
        self.created = now
        self.started = None
        self.stop_on_low_health = bool(stop_on_low_health)
        self.max_harvests = max(1, min(5, int(max_harvests)))
        extra = self.max_harvests - 1
        default_active = self.ACTIVE_SECONDS + 15 * extra
        self.active_seconds = max(15, min(120, int(default_active if active_seconds is None else active_seconds)))
        self.max_actions = min(400, self.MAX_ACTIONS + 80 * extra)
        self.max_forward_seconds = self.MAX_FORWARD_SECONDS + 4.5 * extra
        self.max_attack_seconds = self.MAX_ATTACK_SECONDS + 6.0 * extra
        self.max_camera_counts = self.MAX_CAMERA_COUNTS + 4000 * extra
        self.max_harvest_taps = self.MAX_HARVEST_TAPS * self.max_harvests
        self.max_lock_taps = 20 * self.max_harvests
        self.actions = 0
        self.forward_seconds = 0.0
        self.attack_seconds = 0.0
        self.camera_counts = 0
        self.harvest_taps = 0
        self.lock_taps = 0
        self.last_attack_evidence = None
        self._prev_health = None
        self.last_combat_damage_at = None
        self.reason = None

    def arm(self, now):
        # F8 resume never grants another window or replenishes input budgets.
        if self.started is None and not self.expired(now):
            self.started = now

    def expired(self, now):
        if self.reason:
            return True
        if self.started is None:
            return now-self.created >= self.WAIT_SECONDS
        return now-self.started >= self.active_seconds

    def stop(self, reason):
        self.reason = reason
        return Action("stop", reason)

    def _approve_camera_delta(self, delta, limit_x, limit_y):
        dx, dy = delta
        if not all(math.isfinite(value) for value in (dx, dy)):
            return None, "Invalid trial mouse movement"
        dx = max(-limit_x, min(limit_x, int(dx)))
        dy = max(-limit_y, min(limit_y, int(dy)))
        counts = abs(dx) + abs(dy)
        if self.camera_counts + counts > self.max_camera_counts:
            return None, "Trial camera budget exhausted"
        self.camera_counts += counts
        return (dx, dy), None

    def approve(self, action, observation, now, completed_harvests=0):
        hp = getattr(observation, "health_fraction", None)
        if hp is not None:
            if self._prev_health is not None and (self._prev_health - hp) >= 0.025:
                self.last_combat_damage_at = now
            self._prev_health = hp
        if self.expired(now):
            return self.stop("Trial time limit" if self.started is not None else "Trial start timed out")
        if completed_harvests >= self.max_harvests:
            msg = ("Trial completed one confirmed harvest" if self.max_harvests == 1
                   else f"Trial completed {self.max_harvests} confirmed harvests")
            return self.stop(msg)
        if action.kind in ("release", "stop"):
            return action
        if self.started is None:
            return self.stop("Trial is not armed")
        if self.actions >= self.max_actions:
            return self.stop("Trial action budget exhausted")
        valid_hp = ("healthy", "hidden") if self.stop_on_low_health else ("healthy", "low", "hidden")
        if (not observation.world_visible or observation.health_state not in valid_hp
                or observation.equipment or observation.knife_list):
            return self.stop("Trial requires a positively recognized world screen")
        has_carcass_glow = bool(observation.green and observation.green_center is not None)
        has_carcass_at_feet = bool(has_carcass_glow and observation.green_center[1] >= 720 * 0.68)
        has_live_enemy = bool(getattr(observation, "enemy_hp", False))
        has_camera_lock = bool(
            getattr(observation, "camera_locked", False)
            or getattr(observation, "locked_marker", None) is not None
        )
        has_soft_reticle = bool(getattr(observation, "soft_marker", None) is not None)
        is_attack_action = (
            (action.kind == "hold" and action.value == "R")
            or (action.kind == "mouse_tap" and str(action.value or "left").strip().lower() in ("left", "lmb"))
        )
        under_defensive_attack = (
            is_attack_action
            and self.last_combat_damage_at is not None
            and (now - self.last_combat_damage_at) <= 3.5
        )
        attack_vfx_carry = (
            is_attack_action
            and self.last_attack_evidence is not None
            and (now - self.last_attack_evidence) <= 1.8
        )
        pending_scan_ok = action.kind == "move" and getattr(observation, "target_missing_for", 0.0) >= 0.45
        overshoot_step_ok = action.kind == "hold" and action.value == "S"
        pending_lock_ok = has_camera_lock or (action.kind == "mouse_tap" and has_soft_reticle)
        if (observation.target_pending and not has_carcass_glow and not has_live_enemy
                and not attack_vfx_carry and not under_defensive_attack and not pending_scan_ok
                and not overshoot_step_ok and not pending_lock_ok):
            return Action("release")
        if action.kind == "move":
            clamped, error = self._approve_camera_delta(action.value, 720, 60)
            if error:
                return self.stop(error)
            result = Action("move", clamped, duration=float(getattr(action, "duration", 0.0) or 0.0))
        elif action.kind == "hold" and action.value in ("W", "S", "R"):
            max_pulse = .60 if action.value == "R" else .30
            if not math.isfinite(action.duration) or not 0 < action.duration <= max_pulse:
                return self.stop(f"Trial key hold exceeds {int(max_pulse * 1000)} ms")
            if action.value in ("W", "S"):
                if action.value == "W" and observation.turtle is None and not has_carcass_glow and not has_camera_lock:
                    return self.stop("Trial requires a fresh target or carcass glow before movement")
                if self.forward_seconds + action.duration > self.max_forward_seconds + 1e-9:
                    return self.stop("Trial movement budget exhausted")
                self.forward_seconds += action.duration
            else:
                if observation.turtle is not None or has_live_enemy or has_camera_lock or under_defensive_attack:
                    self.last_attack_evidence = now
                elif not attack_vfx_carry:
                    return self.stop("Trial requires a fresh target before movement or attack")
                if self.attack_seconds + action.duration > self.max_attack_seconds + 1e-9:
                    return self.stop("Trial attack budget exhausted")
                self.attack_seconds += action.duration
            steer = getattr(action, "steer", None)
            if steer is not None:
                steer, error = self._approve_camera_delta(steer, 160, 35)
                if error:
                    return self.stop(error)
            result = Action(
                "hold",
                action.value,
                action.duration,
                steer=steer,
                keep_held=bool(getattr(action, "keep_held", False)),
            )
        elif action.kind == "mouse_tap":
            btn = str(action.value or "left").strip().lower()
            dur = float(action.duration or 0.05)
            if btn in ("middle", "mmb"):
                if observation.turtle is None and not has_soft_reticle:
                    return self.stop("Trial requires a fresh target before locking camera")
                if self.lock_taps >= self.max_lock_taps:
                    return self.stop("Trial lock tap budget exhausted")
                if not math.isfinite(dur) or not 0 < dur <= 0.12:
                    return self.stop("Trial lock tap exceeds 120 ms")
                self.lock_taps += 1
                result = action
            elif btn in ("left", "lmb"):
                if observation.turtle is not None or has_live_enemy or has_camera_lock or under_defensive_attack:
                    self.last_attack_evidence = now
                elif not attack_vfx_carry:
                    return self.stop("Trial requires a fresh target before movement or attack")
                if not math.isfinite(dur) or not 0 < dur <= 0.15:
                    return self.stop("Trial LMB tap exceeds 150 ms")
                charge = max(dur, 0.20)
                if self.attack_seconds + charge > self.max_attack_seconds + 1e-9:
                    return self.stop("Trial attack budget exhausted")
                self.attack_seconds += charge
                result = action
            else:
                return self.stop("Trial forbids inventory, clicks, and unrelated keys")
        elif action.kind == "tap" and action.value == "F":
            post_kill_at_feet = (
                self.attack_seconds >= 1.2
                and not has_live_enemy
                and observation.turtle is not None
                and (observation.turtle.box[2] >= 1280 * 0.19 or observation.turtle.center[1] >= 720 * 0.68)
            )
            if (not observation.harvest and not has_carcass_at_feet and not post_kill_at_feet) or observation.busy:
                return self.stop("Trial harvest requires the butchering prompt or carcass at feet, not a cancel prompt")
            if self.harvest_taps >= self.max_harvest_taps:
                return self.stop("Trial harvest tap budget exhausted")
            if action.duration and (not math.isfinite(action.duration) or not 0 < action.duration <= .1):
                return self.stop("Trial harvest tap exceeds 100 ms")
            self.harvest_taps += 1
            result = action
        else:
            return self.stop("Trial forbids inventory, clicks, and unrelated keys")
        self.actions += 1
        return result

    def summary(self):
        return {
            "armed": self.started is not None, "approved_actions": self.actions,
            "requested_forward_seconds": round(self.forward_seconds, 3),
            "requested_attack_seconds": round(self.attack_seconds, 3),
            "requested_camera_counts": self.camera_counts,
            "harvest_taps": self.harvest_taps, "lock_taps": self.lock_taps,
            "reason": self.reason,
            "note": "Approved action durations are budgets, not measured in-game effects.",
        }
