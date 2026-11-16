"""Pure state machine. Actions are executed separately, never in this module."""
import math
from dataclasses import dataclass


@dataclass
class Action:
    kind: str
    value: object = None
    duration: float = 0
    steer: tuple | None = None
    keep_held: bool = False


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
        self.attack_since_close = 0.0
        self.attack_started_with_green = False
        self.attack_saw_enemy_hp = False
        self.harvest_attempts = 0
        self.last_target_seen = 0
        self.last_camera_turn_at = None
        self.last_seen_side = 1
        self.loot_last_seen = 0
        self.loot_arrived_since = None
        self.loot_nudges = 0
        self.loot_last_nudge = 0
        self.loot_f_taps = 0
        self.loot_last_f = 0
        self.loot_from_kill = False
        self.loot_needs_nudge = False
        self.loot_turn_green_pos = None
        self.loot_static_turns = 0
        self.loot_scan_counts = 0
        self.loot_last_scan = -100.0
        self.loot_last_green_y = 0.0
        self.loot_overshoot_f_tried = False
        self.loot_overshoot_recovered = False
        self.ignore_green_until = -100.0
        self.green_confirm = 0
        self.scan_settle_remaining = 0
        self.enemy_hp_streak = 0
        self.no_enemy_hp_streak = 0
        self.prev_health = None
        self.last_damage_at = -100.0
        self.under_attack_until = -100.0

    def transition(self, state, now, delay=0):
        prev_state = self.state
        self.state = state
        self.entered = now
        self.next_at = now + delay
        self.stable = 0
        self.previous_target = None
        self.last_target_seen = now
        self.loot_last_seen = now
        self.loot_arrived_since = None
        self.loot_nudges = 0
        self.loot_last_nudge = now
        self.loot_f_taps = 0
        self.loot_last_f = now
        self.loot_from_kill = (state == "LOOT" and prev_state == "ATTACK")
        self.loot_needs_nudge = (state == "LOOT" and prev_state == "HARVEST")
        self.loot_turn_green_pos = None
        self.loot_static_turns = 0
        self.loot_scan_counts = 0
        self.loot_last_scan = -100.0
        self.loot_last_green_y = 0.0
        self.loot_overshoot_f_tried = False
        self.loot_overshoot_recovered = False
        self.green_confirm = 0
        self.scan_settle_remaining = 0
        if state == "SEARCH":
            self.engagement_id = None
            self.last_camera_turn_at = None
        if state != "ATTACK":
            self.lock_lost_since = None
            self.lock_return_frames = 0
        if state == "ATTACK":
            self.attack_held = 0.0
            self.attack_since_close = 0.0
            self.attack_saw_enemy_hp = False
            self.no_enemy_hp_streak = 0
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

    def _frame_size(self):
        width = self.c["analysis_width"]
        return width, round(width * 9 / 16)

    def _aim_delta(self, point, max_x=None, max_y=None):
        width, height = self._frame_size()
        x, y = point
        dx = x - width * 0.5
        dy = y - height * self.c.get("aim_y_fraction", 0.48)
        tol_x = width * self.c.get("aim_tolerance", 0.055)
        tol_y = height * self.c.get("aim_tolerance_y", 0.14)
        limit_x = int(self.c.get("max_turn_x", 45) if max_x is None else max_x)
        limit_y = int(self.c.get("max_turn_y", 18) if max_y is None else max_y)
        if abs(dx) <= tol_x:
            mdx = 0
        else:
            raw_x = round(dx * self.c["mouse_gain_x"])
            if raw_x == 0:
                raw_x = 4 if dx > 0 else -4
            mdx = max(-limit_x, min(limit_x, raw_x))
        if abs(dy) <= tol_y or limit_y <= 0 or self.c["mouse_gain_y"] <= 0:
            mdy = 0
        else:
            sign = -1 if self.c["invert_y"] else 1
            raw_y = round(dy * self.c["mouse_gain_y"] * sign)
            if raw_y == 0:
                raw_y = 2 * sign if dy > 0 else -2 * sign
            mdy = max(-limit_y, min(limit_y, raw_y))
        return dx, dy, mdx, mdy

    def _steer_delta(self, point):
        _, _, mdx, mdy = self._aim_delta(
            point,
            max_x=self.c.get("max_steer_x", 24),
            max_y=self.c.get("max_steer_y", 10),
        )
        return (mdx, mdy) if (mdx or mdy) else None

    @staticmethod
    def _green_near_target(obs, target):
        if not obs.green or obs.green_center is None or target is None:
            return False
        tx, ty, tw, th = target.box
        gx, gy = obs.green_center
        pad_x = max(55.0, tw * 0.55)
        pad_y = max(55.0, th * 0.55)
        return (tx - pad_x <= gx <= tx + tw + pad_x) and (ty - pad_y <= gy <= ty + th + pad_y)

    @staticmethod
    def _is_looted(target):
        return bool(target is not None and getattr(target, "looted", False))

    def _move_toward(self, point, now, allow_walk=True, cone_fraction=None, pulse=None, keep_held=True):
        width, _ = self._frame_size()
        dx, _, mdx, mdy = self._aim_delta(point)
        cone = self.c.get("steer_cone_fraction", 0.22) if cone_fraction is None else cone_fraction
        steer_cone = width * cone
        if abs(dx) > steer_cone or not allow_walk:
            if mdx or mdy:
                self.last_camera_turn_at = now
                return Action("move", (mdx, mdy))
            return Action("release")
        steer = self._steer_delta(point)
        if steer is not None:
            self.last_camera_turn_at = now
        return Action(
            "hold",
            self.c["forward_key"],
            self.c["approach_pulse"] if pulse is None else pulse,
            steer=steer,
            keep_held=keep_held,
        )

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
        if self.state == "HARVEST" and obs.busy:
            self.saw_busy = True
        # Track damaged/aggroed live enemy HP bar and player HP drops from incoming bites.
        if obs.enemy_hp:
            self.enemy_hp_streak += 1
            self.no_enemy_hp_streak = 0
        else:
            self.enemy_hp_streak = 0
            self.no_enemy_hp_streak += 1
        took_damage = False
        if obs.health_fraction is not None:
            if self.prev_health is not None and (self.prev_health - obs.health_fraction) >= 0.025:
                took_damage = True
            self.prev_health = obs.health_fraction
        if took_damage:
            self.last_damage_at = now
            self.under_attack_until = now + 3.5

        if now < self.next_at and not took_damage:
            return Action("release")

        if menu_state:
            return self.menu_step(obs, now)
        if obs.missing_knife:
            # A broken/missing hunting knife is ALWAYS fixed: the bot stops hunting, opens
            # the Equipment menu and re-selects a spare knife before touching the next carcass.
            if self.state != "MISSING":
                return self.transition("MISSING", now)
            if self.confirmed(True):
                self.transition("KNIFE_OPEN", now, 1)
                return Action("tap", self.c["equipment_key"])
            return Action("release")
        if self.state == "MISSING":
            return self.transition("SEARCH", now)
        # Live-enemy defense override: if a damaged/aggroed turtle approaches (enemy_hp) or
        # bites us (took_damage) during SEARCH/LOOT/HARVEST_CONFIRM or an interrupted/idle
        # HARVEST, immediately switch to ATTACK and finish it with AoE R before looting!
        live_threat = (
            not self.c.get("attack_requires_target_lock", False)
            and (took_damage or self.enemy_hp_streak >= 2)
        )
        if live_threat and self.state in ("SEARCH", "LOOT", "HARVEST_CONFIRM", "HARVEST"):
            if self.state != "HARVEST" or took_damage or not obs.busy:
                self.attack_started_with_green = bool(obs.green)
                self.engagement_id = obs.target_id
                return self.transition("ATTACK", now)
        if obs.busy and self.state != "HARVEST":
            self.saw_busy = True
            return self.transition("HARVEST", now)
        # Never let a dead carcass [F] prompt hijack an active ATTACK or defensive AoE fight!
        if (obs.harvest and not obs.enemy_hp and now >= self.under_attack_until
                and self.state not in ("ATTACK", "HARVEST", "HARVEST_CONFIRM")):
            return self.transition("HARVEST_CONFIRM", now)
        if self.state == "HARVEST_CONFIRM":
            if obs.busy:
                self.saw_busy = True
                return self.transition("HARVEST", now)
            if not obs.harvest:
                if obs.green and obs.green_center is not None:
                    return self.transition("LOOT", now)
                return self.transition("SEARCH", now)
            need = int(self.c.get("harvest_confirm_frames", 1))
            self.stable = self.stable + 1 if obs.harvest else 0
            if self.stable >= need:
                self.saw_busy = False
                self.transition("HARVEST", now, 0.5)
                return Action("tap", self.c["harvest_key"], 0.10)
            return Action("release")
        if self.state == "HARVEST":
            if obs.busy:
                self.saw_busy = True
                if now - self.entered > self.c["harvest_timeout"]:
                    return self.stop("Harvest animation timed out")
                return Action("release")
            if self.saw_busy:
                # The butcher animation ended. Retry F only if the butcher prompt is
                # actually still up (never because of unrelated green pixels).
                if obs.harvest:
                    if self.harvest_attempts < self.c.get("max_harvest_attempts", 3) \
                            and now - self.entered < self.c["harvest_timeout"]:
                        if self.confirmed(obs.harvest):
                            self.harvest_attempts += 1
                            self.saw_busy = False
                            self.transition("HARVEST", now, .4)
                            return Action("tap", self.c["harvest_key"])
                        return Action("release")
                    return self.fail_target(now, "Harvest did not complete")
                if self.confirmed(not obs.harvest):
                    self.harvests += 1
                    self.failures = 0
                    delay = 0.35 if (obs.green and obs.green_center is not None) else 0.85
                    return self.transition("SEARCH", now, delay)
                return Action("release")
            # Initial F tap did not start the butcher animation yet: retry ONLY if [F] prompt
            # is still visibly up (never press F while prompt is gone, which would press Cancel!).
            if obs.harvest and now - self.entered >= 2.2:
                if self.harvest_attempts < self.c.get("max_harvest_attempts", 3):
                    self.stable += 1
                    if self.stable >= int(self.c.get("harvest_confirm_frames", 1)):
                        self.harvest_attempts += 1
                        self.transition("HARVEST", now, .5)
                        return Action("tap", self.c["harvest_key"], 0.10)
                    return Action("release")
                return self.fail_target(now, "Harvest prompt did not start animation")
            # Wait the full ~4.6s animation duration before leaving HARVEST without busy so
            # we NEVER walk away (W) and cancel an active 3.8s butchering animation!
            if not obs.harvest and now - self.entered > self.c.get("harvest_no_busy_timeout", 4.6):
                if obs.green and obs.green_center is not None:
                    return self.transition("LOOT", now)
                return self.fail_target(now, "Harvest did not start")
            if now - self.entered > self.c["harvest_timeout"]:
                return self.fail_target(now, "Harvest did not complete")
            return Action("release")

        width, height = self._frame_size()
        target = obs.turtle
        # Already-butchered grey husks are never harvestable: if the game shows no [F]
        # prompt on them, leave the spot instead of standing there forever waiting.
        if self._is_looted(target) and not obs.harvest and not obs.busy:
            if self.state in ("APPROACH", "ATTACK"):
                return self.transition("SEARCH", now, 0.4)
            if self.state == "LOOT" and now - self.entered > 1.6:
                return self.transition("SEARCH", now, 0.6)
        if self.state in ("APPROACH", "ATTACK"):
            if target is None and obs.target_pending:
                if now - self.entered > self.c[
                    "attack_timeout" if self.state == "ATTACK" else "approach_timeout"
                ]:
                    return self.fail_target(now, "Target recovery timed out")
                # During an active attack, spell VFX often briefly hide the turtle shell:
                # keep holding R if the live enemy HP bar is visible, we JUST took a bite
                # (< 0.95s ago — never 3.5s after a kill!), OR inside the short blind-hold
                # window after an attack started (unless target_lock is strictly required).
                active_bite = (now - self.last_damage_at) < 0.95
                in_active_vfx = (
                    self.state == "ATTACK"
                    and not self.c.get("attack_requires_target_lock", False)
                    and (
                        obs.enemy_hp
                        or active_bite
                        or (self.attack_held > 0
                            and now - self.last_target_seen < self.c.get("attack_blind_hold_seconds", 0.45))
                    )
                )
                if not in_active_vfx:
                    if self.state == "ATTACK":
                        self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                        self.lock_return_frames = 0
                    return Action("release")
            if target is not None and obs.target_id != self.engagement_id:
                if self.state == "APPROACH" and (
                    self.engagement_id is None
                    or (self.last_camera_turn_at is not None and now - self.last_camera_turn_at <= 2.2)
                ):
                    # Camera turn caused TargetSelector to re-acquire the same approach target.
                    self.engagement_id = obs.target_id
                    self.last_target_seen = now
                    return Action("release")
                if (self.state == "ATTACK"
                        and (self.attack_held > 0 or obs.enemy_hp or now < self.under_attack_until)
                        and not self.c.get("attack_requires_target_lock", False)
                        and (obs.enemy_hp or now < self.under_attack_until
                             or abs(target.center[0] - width * 0.5) <= width * self.c.get("attack_aim_tolerance", .26))):
                    # Spell VFX caused TargetSelector to re-acquire the same live turtle in front of us.
                    self.engagement_id = obs.target_id
                    self.last_target_seen = now
                else:
                    return self.transition("SEARCH", now)

        if self.state == "SEARCH":
            # Dead turtle with green sparkle already visible (and no live enemy bar): prioritize
            # walking straight to loot & butcher it instead of spinning away or re-attacking a corpse.
            if not obs.enemy_hp and now >= self.ignore_green_until and obs.green and obs.green_center is not None:
                self.green_confirm += 1
                self.last_scan = now
                self.scan_settle_remaining = 0
                if self.green_confirm >= 2:
                    return self.transition("LOOT", now)
                return Action("release")
            self.green_confirm = 0
            if obs.target_pending and obs.target_missing_for < 0.45:
                self.stable = 0
                self.previous_target = None
                return Action("release")
            if self._is_looted(target):
                # Skip grey butchered husks entirely: keep sweeping for another turtle.
                self.stable = 0
                self.previous_target = None
            elif target:
                center = target.center
                self.last_seen_side = -1 if center[0] < width * 0.5 else 1
                same = (self.previous_target is not None and
                        (obs.target_id == self.engagement_id if obs.target_id is not None
                         else math.dist(center, self.previous_target) < 80))
                self.stable = self.stable + 1 if same else 1
                if self.stable >= 2:
                    self.last_scan = now
                self.scan_settle_remaining = 0
                self.previous_target = center
                self.engagement_id = obs.target_id
                if self.stable >= self.c["stable_frames"]:
                    return self.transition("APPROACH", now)
                return Action("release")
            self.stable = 0
            self.previous_target = None
            if self.scan_settle_remaining > 0:
                # Hold the camera still for a clean unblurred frame after each scan turn.
                self.scan_settle_remaining -= 1
                return Action("release")
            if now - self.last_scan >= self.c["scan_interval"]:
                self.last_scan = now
                self.last_camera_turn_at = now
                self.scan_settle_remaining = int(self.c.get("scan_settle_frames", 1))
                fixed_dir = int(self.c.get("scan_direction", 0))
                direction = fixed_dir if fixed_dir in (-1, 1) else self.last_seen_side
                return Action("move", (self.c["scan_step"] * direction, 0))
            return Action("release")

        if self.state == "APPROACH":
            if now - self.entered > self.c["approach_timeout"]:
                return self.fail_target(now, "Cannot approach a target")
            if not target:
                # Grace window measured from when the target was last seen, not state entry.
                if now - self.last_target_seen < self.c.get("approach_grace_seconds", 1.5):
                    return Action("release")
                return self.fail_target(now, "Target lost")
            self.last_target_seen = now
            self.last_seen_side = -1 if target.center[0] < width * 0.5 else 1
            # If the approached turtle turns out to be a dead glowing carcass (no enemy HP bar),
            # go straight to LOOT instead of wasting R attacking a corpse.
            if not obs.enemy_hp and self._green_near_target(obs, target):
                self.green_confirm += 1
                if self.green_confirm >= 2:
                    return self.transition("LOOT", now)
                return Action("release")
            self.green_confirm = 0
            attack_width = self.c.get("attack_width_fraction", self.c.get("close_width_fraction", .135))
            min_y2 = self.c.get("attack_min_y2", 0.64)
            attack_aim_tol = width * self.c.get("attack_aim_tolerance", .26)
            require_lock = self.c.get("attack_requires_target_lock", False)
            dx = target.center[0] - width * 0.5
            w_frac = target.box[2] / width
            y2_frac = (target.box[1] + target.box[3]) / height
            # Ground-distance gate (y2_frac): wide sideways turtles far up the beach
            # (y2 = 0.35..0.50) MUST keep walking closer with W until their feet enter
            # the player's AoE magic ring (y2 >= 0.64, or y2 >= 0.60 when w >= 0.135).
            in_range = (
                (y2_frac >= min_y2 and w_frac >= 0.09)
                or (w_frac >= attack_width and y2_frac >= min_y2 - 0.04)
                or (obs.enemy_hp and w_frac >= attack_width * 0.85 and y2_frac >= min_y2 - 0.06)
                or (obs.target_lock and require_lock)
            )
            if in_range:
                if abs(dx) <= attack_aim_tol or (obs.target_lock and require_lock):
                    if not require_lock or self.confirmed(obs.target_lock):
                        self.attack_started_with_green = self._green_near_target(obs, target)
                        return self.transition("ATTACK", now)
                    steer = self._steer_delta(target.center)
                    if steer is not None:
                        self.last_camera_turn_at = now
                        return Action("move", steer)
                    return Action("release")
                # Already within attack distance, just off to the edge: stop walking forward
                # and turn the camera briskly onto the turtle so we never run past it.
                return self._move_toward(target.center, now, allow_walk=False)
            return self._move_toward(target.center, now, allow_walk=True)

        if self.state == "ATTACK":
            if now - self.entered > self.c["attack_timeout"]:
                return self.fail_target(now, "Attack timed out")
            if obs.enemy_hp:
                self.attack_saw_enemy_hp = True
            min_early = self.c.get("min_attack_before_loot_seconds", 1.0)
            kill_hold = self.c.get("kill_hold_seconds", 2.5)
            # Only treat incoming bites as an active melee threat for 0.95s after the actual
            # hit — never keep shooting empty air for 3.5s after the turtle already died!
            active_bite = (now - self.last_damage_at) < 0.95
            # If the [F] butcher prompt already popped up with no live enemy fighting us,
            # the turtle in front of us is definitely dead -> stop casting R and harvest!
            if (self.attack_held >= min_early and obs.harvest
                    and not obs.enemy_hp and not active_bite):
                self.under_attack_until = -100.0
                return self.transition("HARVEST_CONFIRM", now)
            # Kill confirmation #1: we saw the live enemy's red HP bar during this fight and
            # now it has vanished for 3 consecutive frames -> turtle is dead, stop casting R!
            if (self.attack_held >= min_early and self.attack_saw_enemy_hp
                    and not obs.enemy_hp and self.no_enemy_hp_streak >= 3
                    and not active_bite):
                self.under_attack_until = -100.0
                return self.transition("LOOT", now)
            # Kill confirmation #2: live enemy HP bar is gone and fresh green carcass glow appears!
            enemy_clear = (not obs.enemy_hp and not active_bite
                           and (self.no_enemy_hp_streak >= 2 or self.attack_held >= kill_hold))
            if (self.attack_held >= min_early and enemy_clear
                    and obs.green and obs.green_center is not None
                    and ((not self.attack_started_with_green or self.attack_saw_enemy_hp)
                         and (target is None or self._green_near_target(obs, target)))):
                self.under_attack_until = -100.0
                return self.transition("LOOT", now)
            if target is not None or obs.enemy_hp or active_bite:
                self.last_target_seen = now
            if target is None:
                # Live enemy HP bar visible OR we just took a melee bite (< 0.95s ago): keep
                # holding AoE R (Взрыв маны) to finish off the approaching damaged turtle!
                if (obs.enemy_hp or active_bite) and not self.c.get("attack_requires_target_lock", False):
                    anchor = obs.enemy_hp_center if obs.enemy_hp else None
                    steer = (self._steer_delta(anchor)
                             if anchor is not None and abs(anchor[0] - width * 0.5) > width * 0.14 else None)
                    duration = self.c["attack_pulse"]
                    self.attack_held += duration
                    self.attack_since_close += duration
                    if steer is not None:
                        self.last_camera_turn_at = now
                    return Action("hold", self.c["attack_key"], duration, steer=steer, keep_held=True)
                # Keep holding R ONLY through a very brief VFX flicker (default 0.45s),
                # never spraying R into empty air after the turtle has died and vanished!
                blind_window = self.c.get("attack_blind_hold_seconds", 0.45)
                remaining = kill_hold - self.attack_held
                if (self.attack_held > 0 and remaining > 0
                        and not self.c.get("attack_requires_target_lock", False)
                        and now - self.last_target_seen < blind_window):
                    duration = min(self.c["attack_pulse"], remaining)
                    self.attack_held += duration
                    self.attack_since_close += duration
                    keep_held = (remaining - duration) > 0.01
                    return Action("hold", self.c["attack_key"], duration, keep_held=keep_held)
                # Once we already attacked >= min_early (1.0s) and there is NO turtle, NO enemy HP,
                # and NO fresh bite past blind_window -> turtle is dead/gone: stop immediately and LOOT!
                if self.attack_held >= min_early and (
                    (obs.green and obs.green_center is not None)
                    or self.c.get("loot_after_attack", True)
                ):
                    self.under_attack_until = -100.0
                    return self.transition("LOOT", now)
                if now - self.last_target_seen < self.c.get("attack_grace_seconds", 2.0):
                    return Action("release")
                return self.fail_target(now, "Target lost during attack")
            self.last_seen_side = -1 if target.center[0] < width * 0.5 else 1
            if self.c.get("attack_requires_target_lock", False):
                if not obs.target_lock:
                    self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                    self.lock_return_frames = 0
                    if now - self.lock_lost_since > self.c.get("target_lock_grace_seconds", .6):
                        return self.fail_target(now, "Target marker lost during attack")
                    return Action("release")
                if self.lock_lost_since is not None:
                    self.lock_return_frames += 1
                    if self.lock_return_frames < self.c["stable_frames"]:
                        return Action("release")
                    self.lock_lost_since = None
                    self.lock_return_frames = 0
            max_drift = self.c.get("attack_max_drift", .42)
            if abs(target.center[0] / width - .5) > max_drift and not obs.enemy_hp and now >= self.under_attack_until:
                return self.fail_target(now, "Target moved out of aim")
            remaining = kill_hold - self.attack_held
            # If the live enemy HP bar is STILL visible or we're actively being bitten right now,
            # keep holding R past kill_hold_seconds until the turtle actually dies!
            if remaining <= 0 and not obs.enemy_hp and not active_bite:
                self.under_attack_until = -100.0
                if obs.green and obs.green_center is not None:
                    return self.transition("LOOT", now)
                loot_stop_w = self.c.get("loot_stop_width_fraction", 0.20)
                if self.c.get("loot_after_attack", True) and target.box[2] / width < loot_stop_w:
                    return self.transition("LOOT", now)
                return self.transition("SEARCH", now, .5)
            dx = target.center[0] - width * 0.5
            # R does not require pixel-perfect aim: only steer gently if target drifts off-center.
            steer = self._steer_delta(target.center) if abs(dx) > width * 0.11 else None
            # Close distance immediately if the turtle is clearly outside magic AoE radius
            # (either too small OR too high up the beach — e.g. wide sideways turtle 4-5m away!),
            # unless we are actively being bitten in melee right now.
            min_cast_width = self.c.get("attack_width_fraction", 0.135) * 0.85
            min_y2 = self.c.get("attack_min_y2", 0.64)
            attack_y = self.c.get("attack_y_fraction", 0.60)
            w_frac = target.box[2] / width
            y2_frac = (target.box[1] + target.box[3]) / height
            too_far = (y2_frac < min_y2 - 0.08) or (w_frac < min_cast_width and y2_frac < min_y2)
            if too_far and now >= self.under_attack_until:
                return self._move_toward(target.center, now, allow_walk=True)
            # Attack-and-close: if we are at medium range (especially when magic hasn't
            # triggered enemy_hp yet), step briskly closer with W without ever walking past it.
            close_width = self.c.get("close_width_fraction", .165)
            close_interval = self.c.get("attack_close_interval", 0.80)
            if (close_interval > 0 and self.attack_since_close >= close_interval
                    and w_frac < close_width
                    and target.center[1] / height < attack_y
                    and abs(dx) <= width * 0.22):
                self.attack_since_close = 0.0
                if steer is not None:
                    self.last_camera_turn_at = now
                step_dur = min(0.3, float(self.c.get("attack_close_step", 0.30)))
                return Action("hold", self.c["forward_key"], step_dur, steer=steer, keep_held=False)
            live_fight = obs.enemy_hp or active_bite
            duration = self.c["attack_pulse"] if live_fight else min(self.c["attack_pulse"], remaining)
            self.attack_held += duration
            self.attack_since_close += duration
            if steer is not None:
                self.last_camera_turn_at = now
            keep_held = live_fight or ((remaining - duration) > 0.01)
            return Action("hold", self.c["attack_key"], duration, steer=steer, keep_held=keep_held)

        if self.state == "LOOT":
            # After the kill: walk directly onto the green glowing carcass so
            # [F] Разделать тушу pops up (earlier HARVEST_* branches then take over).
            if now - self.entered > self.c.get("loot_timeout", 10):
                return self.fail_target(now, "Carcass could not be reached")
            if obs.busy or obs.harvest:
                return Action("release")
            loot_cone = self.c.get("loot_steer_cone_fraction", 0.14)
            if obs.green and obs.green_center is not None:
                self.loot_last_seen = now
                self.loot_from_kill = True
                self.loot_scan_counts = 0
                self.scan_settle_remaining = 0
                gx, gy = obs.green_center
                gy_frac = gy / height
                self.loot_last_green_y = gy_frac
                stop_y = float(self.c.get("loot_stop_y_fraction", 0.65))
                slow_y = float(self.c.get("loot_slow_y_fraction", 0.54))
                if gy_frac >= stop_y:
                    # Carcass sparkle is right at our feet: align horizontally first, never
                    # sprint past it. If returning from a timed-out HARVEST, take ONE small
                    # nudge closer before trying F; once we press F, immediately transition
                    # to HARVEST so we NEVER cancel a running 3.8s animation with W or a 2nd F!
                    _, _, mdx, _ = self._aim_delta((gx, gy))
                    if mdx:
                        self.last_camera_turn_at = now
                        act = Action("move", (mdx, 0))
                        if abs(mdx) >= 40:
                            if (self.loot_turn_green_pos is not None
                                    and math.dist((gx, gy), self.loot_turn_green_pos) < 15):
                                self.loot_static_turns += 1
                                if self.loot_static_turns >= 4:
                                    self.ignore_green_until = now + 4.0
                                    return self.transition("SEARCH", now, 0.2)
                            else:
                                self.loot_static_turns = 1
                            self.loot_turn_green_pos = (gx, gy)
                        return act
                    self.loot_static_turns = 0
                    self.loot_turn_green_pos = None
                    if self.loot_needs_nudge and self.loot_nudges < 1:
                        self.loot_needs_nudge = False
                        self.loot_nudges += 1
                        self.loot_arrived_since = now
                        return Action("hold", self.c["forward_key"], 0.14, keep_held=False)
                    if self.loot_arrived_since is None:
                        self.loot_arrived_since = now
                        self.loot_last_nudge = now
                        self.loot_last_f = now
                        return Action("release")
                    if now - self.loot_arrived_since >= 0.45:
                        self.saw_busy = False
                        self.transition("HARVEST", now, 0.5)
                        return Action("tap", self.c["harvest_key"], 0.10)
                    return Action("release")
                self.loot_arrived_since = None
                if gy_frac < slow_y:
                    # Walking to a distinct next carcass: grant fresh F taps, nudges, and overshoot recovery.
                    self.loot_f_taps = 0
                    self.loot_nudges = 0
                    self.loot_needs_nudge = False
                    self.loot_overshoot_f_tried = False
                    self.loot_overshoot_recovered = False
                    act = self._move_toward((gx, gy), now, allow_walk=True, cone_fraction=loot_cone)
                else:
                    # Controlled braking zone (0.54..0.65): short discrete steps (keep_held=False)
                    # so momentum NEVER carries the character straight over and past the carcass!
                    slow_pulse = float(self.c.get("loot_slow_pulse", 0.13))
                    act = self._move_toward(
                        (gx, gy), now, allow_walk=True, cone_fraction=loot_cone,
                        pulse=slow_pulse, keep_held=False,
                    )
                # Static-UI safeguard: a real 3D carcass shifts horizontally when the camera
                # rotates. If green_center stays frozen (<15 px) across 4 big camera turns,
                # it is fixed 2D HUD text (e.g. chat) — bail out to SEARCH instead of spinning!
                if act.kind == "move" and abs(act.value[0]) >= 40:
                    if (self.loot_turn_green_pos is not None
                            and math.dist((gx, gy), self.loot_turn_green_pos) < 15):
                        self.loot_static_turns += 1
                        if self.loot_static_turns >= 4:
                            self.ignore_green_until = now + 4.0
                            return self.transition("SEARCH", now, 0.2)
                    else:
                        self.loot_static_turns = 1
                    self.loot_turn_green_pos = (gx, gy)
                else:
                    self.loot_static_turns = 0
                    self.loot_turn_green_pos = None
                return act
            # When the green sparkle pulses off momentarily (and we have not started the
            # 360-degree post-kill green sweep yet), fall back to a visible carcass box
            # right in front of us unless we are sweeping around for loot.
            if self.loot_scan_counts == 0 and target is not None and not obs.target_pending:
                loot_stop_w = self.c.get("loot_stop_width_fraction", 0.20)
                at_feet = (target.box[2] / width >= loot_stop_w) or (target.center[1] / height >= 0.68)
                if at_feet:
                    self.loot_last_seen = now
                    _, _, mdx, _ = self._aim_delta(target.center)
                    if mdx:
                        self.last_camera_turn_at = now
                        return Action("move", (mdx, 0))
                    if self.loot_arrived_since is None:
                        self.loot_arrived_since = now
                        self.loot_last_f = now
                        return Action("release")
                    # If we walked onto a dead turtle we just killed (or tracked via green glow)
                    # and our character body blocked the green sparkle/text, press F and enter
                    # HARVEST cleanly without interrupting it!
                    if (self.loot_from_kill and not obs.enemy_hp
                            and now - self.loot_arrived_since >= 0.6):
                        self.saw_busy = False
                        self.transition("HARVEST", now, 0.5)
                        return Action("tap", self.c["harvest_key"], 0.10)
                    if now - self.loot_arrived_since >= self.c.get("loot_settle_seconds", 2.0):
                        return self.transition("SEARCH", now, .4)
                    return Action("release")
                # If we just finished killing and no green sparkle appeared in front after
                # loot_search_delay_seconds, do NOT chase a distant living turtle — fall
                # through to the 360-degree green-sparkle sweep!
                if not self.loot_from_kill:
                    self.loot_last_seen = now
                    self.loot_arrived_since = None
                    return self._move_toward(target.center, now, allow_walk=True, cone_fraction=loot_cone)
            # Overshoot recovery: if we were just walking right onto a close glowing carcass
            # (gy >= 0.56) and it vanished (character stepped onto/past the shell, hiding the
            # sparkle beneath our body or behind our boots), first probe F once (which either
            # starts harvesting or pops up the "Требуется: Охотничий нож." system toast!) and
            # if still not harvesting, take ONE short step back with S to bring it back in view!
            if (self.loot_scan_counts == 0 and self.loot_last_green_y >= 0.56
                    and (now - self.loot_last_seen) >= 0.35):
                if not self.loot_overshoot_f_tried:
                    self.loot_overshoot_f_tried = True
                    self.next_at = now + 0.45
                    return Action("tap", self.c["harvest_key"], 0.10)
                if not self.loot_overshoot_recovered:
                    self.loot_overshoot_recovered = True
                    self.loot_last_seen = now
                    return Action("hold", self.c.get("backward_key", "S"), 0.28, keep_held=False)
            # Post-kill 360-degree green-sparkle sweep: wait briefly for the sparkle to
            # fade in, then rotate a full 360 degrees in one direction looking for green loot.
            # If found, the green branch above takes over; if a full 360 finds nothing,
            # cleanly return to SEARCH (no failure!) and keep hunting/killing turtles.
            search_delay = float(self.c.get("loot_search_delay_seconds", 0.65))
            if self.loot_scan_counts == 0 and (now - self.loot_last_seen) < search_delay:
                return Action("release")
            full_circle = int(self.c.get("loot_scan_360_counts", 2520))
            if self.loot_scan_counts >= full_circle:
                return self.transition("SEARCH", now, 0.2)
            if self.scan_settle_remaining > 0:
                self.scan_settle_remaining -= 1
                return Action("release")
            if now - self.loot_last_scan >= self.c["scan_interval"]:
                self.loot_last_scan = now
                self.last_camera_turn_at = now
                self.scan_settle_remaining = int(self.c.get("scan_settle_frames", 1))
                step = int(self.c["scan_step"])
                fixed_dir = int(self.c.get("scan_direction", 0))
                direction = fixed_dir if fixed_dir in (-1, 1) else self.last_seen_side
                self.loot_scan_counts += abs(step)
                return Action("move", (step * direction, 0))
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
            # The knife menu is open. If no spare knife is available, stop safely.
            if obs.knife_list:
                if not obs.knife_available:
                    if self.confirmed(not obs.knife_available):
                        return self.stop("No spare hunting knives detected")
                    return Action("release")
                # Wait ~1.5s for the menu to settle, then a single F equips the first knife.
                if now - self.entered < 1.5:
                    return Action("release")
                self.confirmed(False)
                self.transition("KNIFE_SELECT", now, .5)
                return Action("tap", self.c["equip_key"])
        elif self.state == "KNIFE_SELECT":
            if obs.knife_list and not obs.knife_available:
                return self.stop("No spare hunting knives detected")
            if obs.world_visible and not obs.equipment and not obs.knife_list:
                return self.transition("SEARCH", now, .5)
            if obs.knife_equipped or obs.equipment or obs.knife_list:
                self.transition("KNIFE_ESC1", now, .5)
                return Action("tap", "ESC")
        elif self.state == "KNIFE_ESC1":
            # Only press a second ESC if a menu is still open — never press ESC in the
            # open world (which would open the game pause menu).
            if obs.world_visible and not obs.equipment and not obs.knife_list:
                return self.transition("SEARCH", now, .5)
            if obs.equipment or obs.knife_list:
                self.transition("KNIFE_ESC2", now, .4)
                return Action("tap", "ESC")
        elif self.state == "KNIFE_ESC2":
            # Verify the world is visible; retry ESC only if equipment/list is still up.
            if obs.world_visible and not obs.equipment and not obs.knife_list:
                return self.transition("SEARCH", now, .5)
            if obs.equipment or obs.knife_list:
                self.transition("KNIFE_ESC2", now, .4)
                return Action("tap", "ESC")
        return Action("release")
