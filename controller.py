"""Pure state machine. Actions are executed separately, never in this module."""
import math
from dataclasses import dataclass


@dataclass
class Action:
    kind: str
    value: object = None
    duration: float = 0


class Controller:
    def __init__(self, config):
        self.c = config
        self.state = "SEARCH"
        self.entered = 0
        self.next_at = 0
        self.stable = 0
        self.previous_target = None
        self.last_scan = -100
        self.unknown_since = None
        self.failures = 0
        self.harvests = 0
        self.saw_busy = False
        self.reason = ""
        self.engagement_id = None
        self.lock_lost_since = None
        self.lock_return_frames = 0
        self.attack_held = 0.0
        self.harvest_attempts = 0

    def transition(self, state, now, delay=0):
        self.state = state
        self.entered = now
        self.next_at = now + delay
        self.stable = 0
        self.previous_target = None
        if state == "SEARCH":
            self.engagement_id = None
        if state != "ATTACK":
            self.lock_lost_since = None
            self.lock_return_frames = 0
        if state == "ATTACK":
            self.attack_held = 0.0
        if state not in ("HARVEST", "HARVEST_CONFIRM", "LOOT"):
            self.harvest_attempts = 0
        return Action("release")

    def stop(self, reason):
        self.reason = reason
        self.state = "STOPPED"
        return Action("stop", reason)

    def fail_target(self, now, reason):
        self.failures += 1
        if self.failures >= self.c["max_failures"]:
            return self.stop(reason)
        self.last_scan = -100
        return self.transition("SEARCH", now, 0.5)

    def confirmed(self, flag):
        self.stable = self.stable + 1 if flag else 0
        return self.stable >= self.c["stable_frames"]

    def step(self, obs, now):
        if self.state == "STOPPED":
            return Action("release")
        menu_state = self.state.startswith("KNIFE_")
        if not menu_state and obs.health_state == "low":
            return self.stop("Visible health below safe threshold")
        world_ready = (obs.world_visible and obs.health_state in ("healthy", "hidden")
                       and not obs.equipment and not obs.knife_list)
        if not menu_state and not world_ready:
            self.stable = 0
            self.previous_target = None
            if self.state == "ATTACK":
                self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                self.lock_return_frames = 0
            if self.unknown_since is None:
                self.unknown_since = now
            if now - self.unknown_since > self.c["unknown_timeout"]:
                return self.stop("Game screen is not positively recognized")
            return Action("release")
        self.unknown_since = None
        if now < self.next_at:
            return Action("release")

        if menu_state:
            return self.menu_step(obs, now)
        if obs.missing_knife:
            if self.state != "MISSING":
                return self.transition("MISSING", now)
            if self.confirmed(True):
                self.transition("KNIFE_OPEN", now, 1)
                return Action("tap", self.c["equipment_key"])
            return Action("release")
        if self.state == "MISSING":
            return self.transition("SEARCH", now)
        if obs.busy and self.state != "HARVEST":
            self.saw_busy = True
            return self.transition("HARVEST", now)
        if obs.harvest and self.state not in ("HARVEST", "HARVEST_CONFIRM"):
            return self.transition("HARVEST_CONFIRM", now)
        if self.state == "HARVEST_CONFIRM":
            if obs.busy:
                self.saw_busy = True
                return self.transition("HARVEST", now)
            if not obs.harvest:
                return self.transition("SEARCH", now)
            if self.confirmed(obs.harvest):
                self.saw_busy = False
                self.transition("HARVEST", now, 0.5)
                return Action("tap", self.c["harvest_key"])
            return Action("release")
        if self.state == "HARVEST":
            if obs.busy:
                self.saw_busy = True
                if now - self.entered > self.c["harvest_timeout"]:
                    return self.stop("Harvest animation timed out")
                return Action("release")
            if self.saw_busy:
                # The butcher animation ended. If the butcher prompt/carcass glow is
                # still up, the first F did not finish the job: retry a bounded number
                # of times. Otherwise confirm the harvest.
                if obs.green or obs.harvest:
                    if self.harvest_attempts < self.c.get("max_harvest_attempts", 3) \
                            and now - self.entered < self.c["harvest_timeout"]:
                        if self.confirmed(obs.green or obs.harvest):
                            self.harvest_attempts += 1
                            self.saw_busy = False
                            self.transition("HARVEST", now, .4)
                            return Action("tap", self.c["harvest_key"])
                        return Action("release")
                    return self.fail_target(now, "Harvest did not complete")
                if self.confirmed(not obs.harvest):
                    self.harvests += 1
                    self.failures = 0
                    return self.transition("SEARCH", now, 1)
                return Action("release")
            if now - self.entered > self.c["harvest_timeout"]:
                return self.fail_target(now, "Harvest did not complete")
            return Action("release")
        target = obs.turtle
        if self.state in ("APPROACH", "ATTACK"):
            if target is None and obs.target_pending:
                if now-self.entered > self.c[
                    "attack_timeout" if self.state == "ATTACK" else "approach_timeout"
                ]:
                    return self.fail_target(now, "Target recovery timed out")
                if self.state == "ATTACK":
                    self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                    self.lock_return_frames = 0
                return Action("release")
            if target is not None and obs.target_id != self.engagement_id:
                return self.transition("SEARCH", now)
        if self.state == "SEARCH":
            if obs.target_pending:
                self.stable = 0
                self.previous_target = None
                return Action("release")
            if target:
                center = target.center
                same = (self.previous_target is not None and
                        (obs.target_id == self.engagement_id if obs.target_id is not None
                         else math.dist(center, self.previous_target) < 60))
                self.stable = self.stable + 1 if same else 1
                self.previous_target = center
                self.engagement_id = obs.target_id
                if self.stable >= self.c["stable_frames"]:
                    return self.transition("APPROACH", now)
                return Action("release")
            self.stable = 0
            self.previous_target = None
            if now - self.last_scan >= self.c["scan_interval"]:
                self.last_scan = now
                return Action("move", (self.c["scan_step"], 0))
            return Action("release")
        if self.state == "APPROACH":
            if now - self.entered > self.c["approach_timeout"]:
                return self.fail_target(now, "Cannot approach a target")
            if not target:
                # Never fail on a single-frame or brief miss: a turtle that flickers
                # out of one frame must not throw the whole walk away. Stay in APPROACH
                # (releasing keys) until the grace window expires.
                if now - self.entered < self.c.get("approach_grace_seconds", 1.5):
                    return Action("release")
                return self.fail_target(now, "Target lost")
            close_width = self.c.get("close_width_fraction", .105)
            require_lock = self.c.get("attack_requires_target_lock", True)
            x, y = target.center
            dx = x - self.c["analysis_width"] * .5
            dy = y - self.c["analysis_width"] * 9 / 16 * .45
            if abs(dx) > self.c["analysis_width"] * self.c["aim_tolerance"]:
                self.next_at = now + 0.15
                return Action("move", (
                    max(-90, min(90, round(dx * self.c["mouse_gain_x"]))),
                    max(-35, min(35, round(dy * self.c["mouse_gain_y"] *
                                            (-1 if self.c["invert_y"] else 1))))))
            if target.box[2] / self.c["analysis_width"] >= close_width:
                if not require_lock or self.confirmed(obs.target_lock):
                    return self.transition("ATTACK", now)
                return Action("release")
            self.next_at = now + self.c["approach_pulse"] + .15
            return Action("hold", self.c["forward_key"], self.c["approach_pulse"])
        if self.state == "ATTACK":
            if now - self.entered > self.c["attack_timeout"]:
                return self.fail_target(now, "Attack timed out")
            if not target:
                # Same tolerance as approach: a turtle that flickers for a frame or two
                # must not abort the kill. Release R and re-check until the grace window.
                if now - self.entered < self.c.get("attack_grace_seconds", 1.5):
                    return Action("release")
                return self.fail_target(now, "Target lost during attack")
            if self.c.get("attack_requires_target_lock", True):
                if not obs.target_lock:
                    self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                    self.lock_return_frames = 0
                    if now-self.lock_lost_since > self.c.get("target_lock_grace_seconds", .6):
                        return self.fail_target(now, "Target marker lost during attack")
                    return Action("release")
                if self.lock_lost_since is not None:
                    self.lock_return_frames += 1
                    if self.lock_return_frames < self.c["stable_frames"]:
                        return Action("release")
                    self.lock_lost_since = None
                    self.lock_return_frames = 0
            if abs(target.center[0] / self.c["analysis_width"] - .5) > .15:
                return self.fail_target(now, "Target moved out of aim")
            # The user's intent: hold R for ~kill_hold_seconds and then move on.
            remaining = self.c.get("kill_hold_seconds", 4.5) - self.attack_held
            if remaining <= 0:
                # If a fresh green carcass is visible, walk to it and butcher. Otherwise
                # return to search (the corpse may be out of view or still alive).
                if obs.green and obs.green_center is not None:
                    return self.transition("LOOT", now)
                return self.transition("SEARCH", now, .5)
            duration = min(self.c["attack_pulse"], remaining)
            self.attack_held += duration
            return Action("hold", self.c["attack_key"], duration)
        if self.state == "LOOT":
            # After the kill: walk to the green carcass so the butcher prompt is in
            # range. When the prompt/busy anim appears, the earlier HARVEST_* branches
            # take over automatically.
            if now - self.entered > self.c.get("loot_timeout", 10):
                return self.fail_target(now, "Carcass could not be reached")
            if obs.busy or obs.harvest:
                return Action("release")
            green = obs.green_center
            if green is not None:
                gx, gy = green
                dx = gx - self.c["analysis_width"] * .5
                if abs(dx) > self.c["analysis_width"] * self.c["aim_tolerance"]:
                    self.next_at = now + 0.15
                    return Action("move", (
                        max(-90, min(90, round(dx * self.c["mouse_gain_x"]))),
                        max(-35, min(35, round((gy - self.c["analysis_width"] * 9 / 16 * .45)
                                                * self.c["mouse_gain_y"] *
                                                (-1 if self.c["invert_y"] else 1))))))
                self.next_at = now + self.c["approach_pulse"] + .15
                return Action("hold", self.c["forward_key"], self.c["approach_pulse"])
            # No green glow yet: keep checking, but never walk forward blind.
            return Action("release")
        return self.stop(f"Unknown state: {self.state}")

    def menu_step(self, obs, now):
        if now - self.entered > 5:
            return self.stop(f"Equipment menu confirmation failed: {self.state}")
        if self.state == "KNIFE_OPEN":
            # I was already sent when MISSING was confirmed. Wait for the equipment
            # window, then click the knife slot (the knife list opens after the click).
            if obs.equipment:
                self.transition("KNIFE_SLOT", now, .6)
                return Action("click", self.c["knife_slot"])
        elif self.state == "KNIFE_SLOT":
            # The knife menu is open. Phase 6: if no knife is available, stop.
            if obs.knife_list:
                if not obs.knife_available:
                    if self.confirmed(not obs.knife_available):
                        return self.stop("No spare hunting knives detected")
                    return Action("release")
                # Wait ~1.5s for the menu to settle, then a single F selects the knife.
                if now - self.entered < 1.5:
                    return Action("release")
                self.confirmed(False)
                self.transition("KNIFE_SELECT", now, .5)
                return Action("tap", self.c["equip_key"])
        elif self.state == "KNIFE_SELECT":
            if obs.knife_list and not obs.knife_available:
                return self.stop("No spare hunting knives detected")
            if obs.knife_equipped or obs.equipment or obs.knife_list:
                self.transition("KNIFE_ESC1", now, .5)
                return Action("tap", "ESC")
        elif self.state == "KNIFE_ESC1":
            # First ESC closes the knife menu (if still open) / equipment.
            self.transition("KNIFE_ESC2", now, .4)
            return Action("tap", "ESC")
        elif self.state == "KNIFE_ESC2":
            # Second ESC closes the equipment window; verify the world is visible.
            if obs.world_visible and not obs.equipment and not obs.knife_list:
                return self.transition("SEARCH", now, .5)
            if obs.equipment or obs.knife_list:
                self.transition("KNIFE_ESC2", now, .4)
                return Action("tap", "ESC")
        return Action("release")
