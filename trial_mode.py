"""Explicit experimental input limits. This is not approval for normal auto-farming."""
import math

from controller import Action


class TrialBudget:
    WAIT_SECONDS = 120
    ACTIVE_SECONDS = 30
    MAX_ACTIONS = 30
    MAX_FORWARD_SECONDS = 2
    MAX_ATTACK_SECONDS = 5
    MAX_CAMERA_COUNTS = 800

    def __init__(self, now):
        self.created = now
        self.started = None
        self.actions = 0
        self.forward_seconds = 0.0
        self.attack_seconds = 0.0
        self.camera_counts = 0
        self.harvest_taps = 0
        self.reason = None

    def arm(self, now):
        # F8 resume never grants another 30 seconds or replenishes input budgets.
        if self.started is None and not self.expired(now):
            self.started = now

    def expired(self, now):
        if self.reason:
            return True
        if self.started is None:
            return now-self.created >= self.WAIT_SECONDS
        return now-self.started >= self.ACTIVE_SECONDS

    def stop(self, reason):
        self.reason = reason
        return Action("stop", reason)

    def approve(self, action, observation, now, completed_harvests=0):
        if self.expired(now):
            return self.stop("Trial time limit" if self.started is not None else "Trial start timed out")
        if completed_harvests >= 1:
            return self.stop("Trial completed one confirmed harvest")
        if action.kind in ("release", "stop"):
            return action
        if self.started is None:
            return self.stop("Trial is not armed")
        if self.actions >= self.MAX_ACTIONS:
            return self.stop("Trial action budget exhausted")
        if (not observation.world_visible or observation.health_state not in ("healthy", "hidden")
                or observation.equipment or observation.knife_list):
            return self.stop("Trial requires a positively recognized world screen")
        if observation.target_pending:
            return Action("release")
        if action.kind == "move":
            dx, dy = action.value
            if not all(math.isfinite(value) for value in (dx, dy)):
                return self.stop("Invalid trial mouse movement")
            dx, dy = max(-65, min(65, int(dx))), max(-35, min(35, int(dy)))
            counts = abs(dx)+abs(dy)
            if self.camera_counts + counts > self.MAX_CAMERA_COUNTS:
                return self.stop("Trial camera budget exhausted")
            self.camera_counts += counts
            result = Action("move", (dx, dy))
        elif action.kind == "hold" and action.value in ("W", "R"):
            if not math.isfinite(action.duration) or not 0 < action.duration <= .3:
                return self.stop("Trial key hold exceeds 300 ms")
            if observation.turtle is None:
                return self.stop("Trial requires a fresh target before movement or attack")
            if action.value == "W":
                if self.forward_seconds + action.duration > self.MAX_FORWARD_SECONDS:
                    return self.stop("Trial movement budget exhausted")
                self.forward_seconds += action.duration
            else:
                if self.attack_seconds + action.duration > self.MAX_ATTACK_SECONDS:
                    return self.stop("Trial attack budget exhausted")
                self.attack_seconds += action.duration
            result = action
        elif action.kind == "tap" and action.value == "F":
            if not observation.harvest or observation.busy:
                return self.stop("Trial harvest requires the butchering prompt, not a cancel prompt")
            if self.harvest_taps:
                return self.stop("Trial allows only one harvest attempt")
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
            "requested_forward_seconds": self.forward_seconds,
            "requested_attack_seconds": self.attack_seconds,
            "requested_camera_counts": self.camera_counts,
            "harvest_taps": self.harvest_taps, "reason": self.reason,
            "note": "Approved action durations are budgets, not measured in-game effects.",
        }
