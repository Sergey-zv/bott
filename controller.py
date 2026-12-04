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
        self.failure_times = []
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
        # Плавный подъём камеры после добычи: см. _request_camera_lift / _camera_lift_step
        self.camera_lift = None
        # Мягкие потери цели в бою: см. fail_attack_target
        self.attack_lost_since = -1e9
        self.attack_lost_retries = 0
        # Рывки камерой, когда игровой экран не распознан (см. ветку unknown)
        self.lost_nudges = 0
        # Полный оборот в SEARCH без цели: сколько уже повернули и поднимали ли уже
        # камеру. Подымаем строго 1 раз за цикл до следующей разделки.
        self.search_scan_counts = 0
        self.search_lifts = 0
        self.search_circle_lifted = False
        self.search_empty_circles_after_lift = 0
        self.search_circle_dropped = False
        # Защита от задраной в небо камеры: визуальный детектор неба + слепые удары.
        self.sky_high_streak = 0
        self.last_sky_drop_at = -100.0
        self.sky_drops_in_row = 0
        self.damage_blind_hits = 0
        self.damage_blind_last_at = -100.0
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
        self.health_drop_streak = 0
        self.last_damage_at = -100.0
        self.under_attack_until = -100.0
        self.recent_kills = []
        self.last_attack_target = None
        self.search_green_seen_at = -100.0
        self.search_green_pos = None
        self.approach_green_streak = 0
        self.approach_walked = False
        self.approach_last_w = 0.0
        self.approach_last_y2 = 0.0
        self.approach_overshoot_recovered = False
        self.loot_last_green_pos = None
        self.loot_last_green_at = -100.0
        self.loot_walked = False
        self.loot_harvest_bounces = 0
        self.knife_open_retries = 0
        self.knife_slot_clicks = 0
        self.knife_slot_click_at = None
        self.blind_since = None
        self.exit_streak = 0
        self.exit_cooldown_until = -100.0
        self.next_mmb_at = -100.0
        self.mmb_blind_delay_until = -100.0
        self.mmb_attempts = 0
        self.mmb_tap_at = None
        self.mmb_failed_taps = 0
        self.attack_saw_lock = False
        self.no_lock_streak = 0
        # Anti-stall / anti-overshoot bookkeeping for walking and combat (see _move_toward).
        self.turn_progress_abs = None
        self.turn_progress_at = None
        self.approach_best_w = 0.0
        self.approach_best_at = None
        self.attack_close_steps = 0
        self.attack_reach_steps = 0
        self.attack_contact_at = None
        self.attack_last_box = None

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
        if self.loot_from_kill and self.attack_held > 0:
            # Реальный завершённый бой сбрасывает накопившиеся старые потери цели.
            self.failure_times.clear()
            self.failures = 0
        self.loot_needs_nudge = (state == "LOOT" and prev_state == "HARVEST")
        self.loot_turn_green_pos = None
        self.loot_static_turns = 0
        self.loot_scan_counts = 0
        self.loot_last_scan = -100.0
        self.loot_last_green_y = 0.0
        self.loot_overshoot_f_tried = False
        self.loot_overshoot_recovered = False
        self.loot_last_green_pos = None
        self.loot_last_green_at = -100.0
        self.loot_walked = False
        self.green_confirm = 0
        self.search_green_seen_at = -100.0
        self.search_green_pos = None
        self.approach_green_streak = 0
        self.approach_walked = False
        self.approach_last_w = 0.0
        self.approach_last_y2 = 0.0
        self.approach_overshoot_recovered = False
        self.scan_settle_remaining = 0
        self.turn_progress_abs = None
        self.turn_progress_at = None
        if state == "SEARCH":
            self.engagement_id = None
            self.last_camera_turn_at = None
            self.exit_streak = 0
            # Новая серия поиска: счётчик градусов начинаем заново, но search_circle_lifted
            # НЕ сбрасываем, чтобы при частых переходах APPROACH/LOOT -> SEARCH камера не
            # задиралась вверх бесконечно (сбрасывается только после разделки).
            self.search_scan_counts = 0
            self.mmb_attempts = 0
            self.mmb_failed_taps = 0
            self.mmb_tap_at = None
        if state == "APPROACH":
            # Every approach is its own engagement: give MMB a fresh lock budget and a fresh
            # progress window instead of carrying exhausted counters across targets.
            self.approach_best_w = 0.0
            self.approach_best_at = None
            self.mmb_blind_delay_until = -100.0
            self.mmb_attempts = 0
            self.mmb_failed_taps = 0
            self.mmb_tap_at = None
        if state != "ATTACK":
            self.lock_lost_since = None
            self.lock_return_frames = 0
        if state == "ATTACK":
            self.attack_held = 0.0
            self.attack_since_close = 0.0
            self.attack_saw_enemy_hp = False
            self.no_enemy_hp_streak = 0
            self.last_attack_target = None
            self.attack_saw_lock = False
            self.no_lock_streak = 0
            self.attack_close_steps = 0
            self.attack_reach_steps = 0
            self.attack_contact_at = now
            self.attack_last_box = None
            self.mmb_attempts = 0
            self.mmb_failed_taps = 0
            self.mmb_tap_at = None
        if state not in ("HARVEST", "HARVEST_CONFIRM", "LOOT"):
            self.harvest_attempts = 0
            self.loot_harvest_bounces = 0
        if state == "KNIFE_OPEN":
            self.knife_open_retries = 0
        if state == "KNIFE_SLOT":
            # Клик по слоту мог быть уже отправлен в момент перехода (см. menu_step):
            # считаем это нулевой попыткой, ретраи — только если список не открылся.
            self.knife_slot_clicks = 0
            self.knife_slot_click_at = now
        return Action("release")

    def stop(self, reason):
        self.reason = reason
        self.state = "STOPPED"
        return Action("stop", reason)

    def fail_target(self, now, reason):
        # Считаем только провалы внутри скользящего окна (по умолчанию 30 с), чтобы
        # редкие «Target lost» за долгую сессию фарма не накапливались до остановки бота.
        window = float(self.c.get("failure_window_seconds", 30.0))
        if window > 0:
            self.failure_times = [t for t in self.failure_times if (now - t) <= window]
        self.failure_times.append(now)
        self.failures = len(self.failure_times)
        if self.failures >= self.c["max_failures"]:
            if self.c.get("stop_on_target_failures", True):
                return self.stop(reason)
            self.failure_times.clear()
            self.failures = 0
        self.last_scan = -100
        return self.transition("SEARCH", now, 0.5)

    def fail_attack_target(self, now, reason):
        """Цель потеряна во время боя: сначала пробуем найти её снова.

        Раньше первая же потеря цели в атаке увеличивала счётчик провалов, и после
        max_failures бот вставал с «Target lost during attack». На практике это обычное
        дело: черепаха ушла за куст, камера качнулась, промелькнул HUD. Теперь таких
        «мягких» потерь разрешено attack_lost_max_retries за attack_lost_window_seconds,
        и только потом это считается настоящим провалом.
        """
        window = float(self.c.get("attack_lost_window_seconds", 45.0))
        limit = int(self.c.get("attack_lost_max_retries", 2))
        if now - self.attack_lost_since > window:
            self.attack_lost_since = now
            self.attack_lost_retries = 0
        if self.attack_lost_retries < limit:
            self.attack_lost_retries += 1
            self.attack_held = 0.0
            self.last_scan = -100
            self.transition("SEARCH", now, 0.3)
            return Action("release")
        return self.fail_target(now, reason)

    def _request_camera_lift(self, now):
        """Запомнить, что после добычи нужно плавно приподнять камеру.

        Камера после разделки смотрит вниз на тушу, поэтому следующую черепаху бот
        ищет «под ногами» и теряет время. Подъём делается несколькими короткими
        движениями мыши, чтобы картинка не дёргалась.
        """
        if not self.c.get("camera_lift_after_harvest", True):
            return
        steps = max(1, int(self.c.get("camera_lift_steps", 4)))
        total = float(self.c.get("camera_lift_pixels", 60))
        self.camera_lift = {
            "left": steps,
            "step": max(1, int(round(total / steps))),
            "at": now + float(self.c.get("camera_lift_delay_seconds", 1.2)),
        }

    def _camera_up_sign(self):
        return -1 if self.c.get("camera_lift_up", True) else 1

    def _search_circle_step(self, turned_pixels, obs=None):
        """Один полный оборот в SEARCH без цели — аккуратный подъём 1 раз и защита от неба.

        После 1-го полного оборота без черепах приподнимаем взгляд на умеренные
        search_circle_lift_pixels (120 px, а не резкие 290 px) ОДИН раз — если только
        камера уже не смотрит в небо (obs.sky_high). Если после подъёма прошло ещё
        search_empty_circles_before_drop (2) полных пустых круга — мягко опускаем
        камеру обратно вниз на землю, чтобы не застрять взглядом над головами черепах.
        """
        if not self.c.get("search_circle_lift", True):
            return None
        lift = abs(int(self.c.get("search_circle_lift_pixels", 120)))
        if not lift:
            return None
        self.search_scan_counts += turned_pixels
        full_circle = int(self.c.get("search_scan_360_counts", 3600))
        if full_circle <= 0 or self.search_scan_counts < full_circle:
            return None
        self.search_scan_counts = 0
        up = self._camera_up_sign()
        move_dur = float(self.c.get("scan_move_duration", 0.22))
        if obs is not None and getattr(obs, "sky_high", False):
            # Уже смотрим в небо — вместо подъёма опускаем взгляд к земле!
            self.search_circle_lifted = True
            drop = abs(int(self.c.get("sky_drop_pixels", 180)))
            return Action("move", (0, -up * drop), duration=move_dur)
        if self.search_circle_lifted:
            # Уже поднимали камеру: если после этого ещё 2 круга никого не видно,
            # возможно взгляд всё-таки высоковат — мягко опускаем обратно 1 раз.
            empty_limit = int(self.c.get("search_empty_circles_before_drop", 2))
            if empty_limit > 0 and not self.search_circle_dropped:
                self.search_empty_circles_after_lift += 1
                if self.search_empty_circles_after_lift >= empty_limit:
                    self.search_circle_dropped = True
                    drop = abs(int(self.c.get("search_circle_drop_pixels", 220)))
                    return Action("move", (0, -up * drop), duration=move_dur)
            return None
        max_lifts = int(self.c.get("search_circle_lift_max", 1))
        if max_lifts <= 0:
            return None
        effective_max = max_lifts if self.c.get("search_circle_lift_repeat", False) else 1
        if self.search_lifts >= effective_max:
            self.search_circle_lifted = True
            return None
        self.search_lifts += 1
        if self.search_lifts >= effective_max:
            self.search_circle_lifted = True
        return Action("move", (0, up * lift), duration=move_dur)

    def _sky_pitch_recovery_step(self, obs, now):
        """Определяем, что камера задрана слишком высоко (в небо), и плавно опускаем вниз."""
        if not self.c.get("sky_pitch_recovery", True):
            return None
        if (obs.equipment or obs.knife_list or obs.busy or obs.harvest
                or obs.turtle is not None or obs.green or self.state == "STOPPED"):
            self.sky_high_streak = 0
            self.sky_drops_in_row = 0
            return None
        if not getattr(obs, "sky_high", False):
            self.sky_high_streak = 0
            self.sky_drops_in_row = 0
            return None
        # Камера смотрит в небо — сразу отменяем любой запланированный подъём вверх!
        self.camera_lift = None
        self.sky_high_streak += 1
        if self.state != "SEARCH":
            return None
        confirm = max(1, int(self.c.get("sky_confirm_frames", 2)))
        if self.sky_high_streak < confirm:
            return None
        cooldown = float(self.c.get("sky_drop_cooldown_seconds", 0.65))
        if now - self.last_sky_drop_at < cooldown:
            return None
        max_drops = max(1, int(self.c.get("sky_max_consecutive_drops", 5)))
        if self.sky_drops_in_row >= max_drops:
            return None
        self.last_sky_drop_at = now
        self.last_camera_turn_at = now
        self.last_scan = now
        self.sky_drops_in_row += 1
        self.search_circle_lifted = True
        down = -self._camera_up_sign()
        drop = abs(int(self.c.get("sky_drop_pixels", 180)))
        move_dur = float(self.c.get("scan_move_duration", 0.18))
        return Action("move", (0, down * drop), duration=move_dur)

    def _camera_lift_step(self, obs, now):
        """Выдать очередной шаг подъёма камеры или None, если поднимать нечего.

        Важно: после добычи бот обычно уходит в LOOT (собирает лут) и только потом в
        SEARCH. Раньше задача отменялась сразу на входе в LOOT, поэтому камера не
        поднималась вовсе — теперь в LOOT просто ждём и поднимаем в SEARCH.
        """
        lift = self.camera_lift
        if lift is None:
            return None
        if (obs.enemy_hp or obs.busy or obs.harvest or obs.missing_knife
                or obs.equipment or obs.knife_list or getattr(obs, "sky_high", False)
                or self.state == "STOPPED"):
            # Реальная помеха (бой/меню/разделка) или камера уже задрана в небо — отменяем подъём.
            self.camera_lift = None
            return None
        max_wait = float(self.c.get("camera_lift_max_wait_seconds", 12.0))
        if now - lift["at"] > max_wait:
            self.camera_lift = None        # слишком долго не доходили до SEARCH
            return None
        if self.state != "SEARCH":
            return None                    # ждём, пока соберётся лут
        if now < lift["at"]:
            return None
        lift["left"] -= 1
        lift["at"] = now + float(self.c.get("camera_lift_step_seconds", 0.09))
        if lift["left"] <= 0:
            self.camera_lift = None
        self.last_camera_turn_at = now
        sign = -1 if self.c.get("camera_lift_up", True) else 1
        return Action("move", (0, sign * int(lift["step"])))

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

    def _record_recent_kill(self, target, now, ttl=8.0):
        if target is None:
            return
        bx, by, bw, bh = target.box
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        for idx, (ox, oy, _, _, _) in enumerate(self.recent_kills):
            if math.dist((cx, cy), (ox, oy)) <= 55.0:
                self.recent_kills[idx] = (cx, cy, bw, bh, now + ttl)
                return
        self.recent_kills.append((cx, cy, bw, bh, now + ttl))

    def _is_recently_killed(self, target, now):
        if target is None or not self.recent_kills:
            return False
        bx, by, bw, bh = target.box
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        area = max(1.0, bw * bh)
        for ox, oy, ow, oh, expires in self.recent_kills:
            if now >= expires:
                continue
            radius = max(75.0, min(ow, oh) * 0.65)
            oarea = max(1.0, ow * oh)
            if math.dist((cx, cy), (ox, oy)) <= radius and 0.45 <= (area / oarea) <= 2.2:
                return True
        return False

    def notify_camera_move(self, dx, dy=0):
        """Shift or prune 2D screen-space recent_kills when the camera rotates."""
        if not self.recent_kills or (not dx and not dy):
            return
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return
        # Large camera sweep invalidates old 2D screen coordinates completely.
        if abs(dx) >= 360 or abs(dy) >= 240:
            self.recent_kills.clear()
            return
        width, height = self._frame_size()
        gain_x = float(self.c.get("mouse_gain_x", 0.75))
        shift_x = (-float(dx) / gain_x) if gain_x > 0.05 else 0.0
        gain_y = float(self.c.get("mouse_gain_y", 0.0))
        sign_y = -1.0 if self.c.get("invert_y", False) else 1.0
        shift_y = (-float(dy) / (gain_y * sign_y)) if gain_y > 0.05 else 0.0
        updated = []
        for ox, oy, ow, oh, expires in self.recent_kills:
            nx, ny = ox + shift_x, oy + shift_y
            if -ow <= nx <= width + ow and -oh <= ny <= height + oh:
                updated.append((nx, ny, ow, oh, expires))
        self.recent_kills = updated

    def _clear_combat_threat(self, obs):
        self.last_damage_at = -100.0
        self.under_attack_until = -100.0
        self.health_drop_streak = 0
        if obs.health_fraction is not None:
            self.prev_health = obs.health_fraction

    def _is_lmb_mode(self):
        return str(self.c.get("attack_key", "R")).strip().upper() in ("LMB", "LEFT", "MOUSE_LEFT")

    @staticmethod
    def _is_camera_locked(obs):
        return bool(getattr(obs, "camera_locked", False) or getattr(obs, "locked_marker", None) is not None)

    @staticmethod
    def _soft_reticle_for_target(obs, target):
        soft = getattr(obs, "soft_marker", None)
        if soft is None:
            return None
        if target is None:
            return soft
        tx, ty, tw, th = target.box
        pad_x = max(35.0, tw * 0.25)
        pad_y = max(35.0, th * 0.25)
        if (tx - pad_x <= soft.x <= tx + tw + pad_x) and (ty - pad_y <= soft.y <= ty + th + pad_y):
            return soft
        if math.dist((soft.x, soft.y), target.center) <= max(70.0, tw * 0.65):
            return soft
        return None

    def _try_mmb_lock(self, obs, target, now, allow_turtle_lock=False):
        if self._is_camera_locked(obs):
            self.mmb_tap_at = None
            return None
        # Verify the previous tap: if the game never switched to the locked reticle, retry soon
        # instead of waiting the full cooldown (a tap eaten by the window/animation used to
        # burn 1.6s of the engagement and often the whole lock budget).
        verify = float(self.c.get("mmb_verify_seconds", 0.9))
        if self.mmb_tap_at is not None and now - self.mmb_tap_at >= verify:
            self.mmb_tap_at = None
            self.mmb_failed_taps += 1
            fast = self.mmb_failed_taps <= int(self.c.get("mmb_fast_retries", 3))
            retry = float(self.c.get("mmb_retry_seconds", 0.6) if fast
                          else self.c.get("mmb_cooldown_seconds", 1.6))
            self.next_mmb_at = min(self.next_mmb_at, now + retry)
        if now < self.next_mmb_at:
            return None
        has_soft = self._soft_reticle_for_target(obs, target) is not None
        if not has_soft:
            if now < self.mmb_blind_delay_until:
                return None
            if not (allow_turtle_lock and self.c.get("mmb_lock_on_turtle", True) and target is not None):
                return None
            max_attempts = int(self.c.get("mmb_max_attempts", 10))
            if self.mmb_attempts >= max_attempts:
                return None
            if (self._is_looted(target)
                    or self._is_recently_killed(target, now)
                    or (not obs.enemy_hp and self._green_near_target(obs, target))):
                return None
            width, height = self._frame_size()
            w_frac = target.box[2] / width
            dx = abs(target.center[0] - width * 0.5)
            dy = abs(target.center[1] - height * 0.5)
            # First taps keep the wide cone (the game accepts a lock with the turtle near the
            # reticle). But once a tap failed to produce a visible lock, aim precisely before
            # tapping again: firing MMB at a 300px offset just burns the attempt budget.
            recenter = self.mmb_attempts >= int(self.c.get("mmb_recenter_after_attempts", 7))
            if recenter:
                aim_tol = width * float(self.c.get("mmb_recenter_tolerance", 0.10))
                aim_tol_y = height * float(self.c.get("mmb_recenter_tolerance_y", 0.16))
            else:
                aim_tol = width * float(self.c.get("mmb_aim_tolerance", 0.28))
                aim_tol_y = height * float(self.c.get("mmb_lock_tolerance_y", 0.35))
            min_w = float(self.c.get("mmb_min_width_fraction", 0.018))
            if dx > aim_tol or dy > aim_tol_y or w_frac < min_w:
                return None
        self.next_mmb_at = now + float(self.c.get("mmb_cooldown_seconds", 1.6))
        self.mmb_attempts += 1
        self.mmb_tap_at = now
        self.last_camera_turn_at = now
        return Action("mouse_tap", "middle", 0.05)

    def _target_in_attack_range(self, obs, target):
        if target is None:
            return False
        width, height = self._frame_size()
        w_frac = target.box[2] / width
        y2_frac = (target.box[1] + target.box[3]) / height
        attack_width = self.c.get("attack_width_fraction", self.c.get("close_width_fraction", .135))
        min_y2 = self.c.get("attack_min_y2", 0.56)
        require_lock = self.c.get("attack_requires_target_lock", False)
        if self._is_lmb_mode():
            foot_y2 = self.c.get("attack_foot_y2", 0.62)
            return (
                (w_frac >= attack_width and y2_frac >= min_y2)
                or (y2_frac >= foot_y2 and w_frac >= 0.135)
                or (obs.enemy_hp and w_frac >= 0.145 and y2_frac >= min_y2)
                or (obs.target_lock and require_lock)
            )
        return (
            (y2_frac >= min_y2 and w_frac >= 0.085)
            or (w_frac >= attack_width and y2_frac >= min_y2 - 0.08)
            or (obs.enemy_hp and w_frac >= attack_width * 0.80 and y2_frac >= min_y2 - 0.08)
            or (obs.target_lock and require_lock)
        )

    def _move_toward(self, point, now, allow_walk=True, cone_fraction=None, pulse=None,
                     keep_held=True, walk_assist=False, max_turn_x=None, move_duration=0.0):
        width, _ = self._frame_size()
        dx, _, mdx, mdy = self._aim_delta(point, max_x=max_turn_x)
        cone = self.c.get("steer_cone_fraction", 0.22) if cone_fraction is None else cone_fraction
        steer_cone = width * cone
        walk_pulse = self.c["approach_pulse"] if pulse is None else pulse
        if allow_walk and walk_assist and abs(dx) > steer_cone:
            # 1) Turning strictly in place meant execute() released W for a pure camera turn and
            #    re-pressed it next frame: the character stuttered instead of running up to target.
            #    Keep W held and steer inside the same action while the error is still walkable.
            abs_dx = abs(dx)
            if self.turn_progress_abs is None or abs_dx <= self.turn_progress_abs - 15:
                self.turn_progress_abs = abs_dx
                self.turn_progress_at = now
            # 2) If the camera turn does not shrink the aim error (wrong mouse gain, overshoot
            #    oscillation, edge of the map), walking is better than spinning forever.
            stalled = (self.turn_progress_at is not None
                       and now - self.turn_progress_at >= float(self.c.get("turn_stall_seconds", 0.9)))
            walk_cone = width * float(self.c.get("walk_steer_cone_fraction", 0.30))
            if abs_dx <= walk_cone or stalled:
                steer = self._steer_delta(point)
                if steer is not None:
                    self.last_camera_turn_at = now
                    return Action("hold", self.c["forward_key"], walk_pulse,
                                  steer=steer, keep_held=keep_held)
        if abs(dx) > steer_cone or not allow_walk:
            if mdx or mdy:
                self.last_camera_turn_at = now
                return Action("move", (mdx, mdy), duration=float(move_duration or 0.0))
            return Action("release")
        steer = self._steer_delta(point)
        if steer is not None:
            self.last_camera_turn_at = now
        return Action(
            "hold",
            self.c["forward_key"],
            walk_pulse,
            steer=steer,
            keep_held=keep_held,
        )

    def step(self, obs, now):
        if self.state == "STOPPED":
            return Action("release")
        menu_state = self.state.startswith("KNIFE_")
        stop_low_hp = bool(self.c.get("stop_on_low_health", False))
        if not menu_state and stop_low_hp and obs.health_state == "low":
            return self.stop("Visible health below safe threshold")
        valid_hp = ("healthy", "hidden") if stop_low_hp else ("healthy", "low", "hidden")
        world_ready = (obs.world_visible and obs.health_state in valid_hp
                       and not obs.equipment and not obs.knife_list)
        # [F] «Разделать тушу» / «Отмена» — это положительное доказательство игрового экрана:
        # во время разделки камера направлена вниз, и компас с полосой HP бывают перекрыты
        # интерфейсом (прогресс-бар, всплывающая панель, блик неба). Раньше одиночная потеря
        # компаса на недолгие 4.5 с убивала ВСЮ сессию прямо посреди разделки, хотя промпт был
        # уверенно виден (harvest=0.57) и бот даже не успевал нажать F.
        prompt_world = bool(obs.harvest or obs.busy) and not obs.equipment and not obs.knife_list
        # Второе доказательство игрового экрана: YOLO уверенно нашла черепаху. На рабочем столе,
        # в меню и в чужом окне черепах нет, поэтому детекция >= порога означает «это игра».
        # Спасает LOOT/SEARCH, где камера смотрит вниз, компас перекрыт (в логе compass=0.33)
        # и бот умирал через 4.5 с, хотя цель видна с score=0.89.
        evidence_min = float(self.c.get("world_evidence_min_score", 0.55))
        detected_world = (bool(obs.turtles)
                          and max(target.score for target in obs.turtles) >= evidence_min
                          and not obs.equipment and not obs.knife_list)
        screen_alive = prompt_world or detected_world
        # Страховка: даже при живом доказательстве (промпт/детекция) бесконечно «слепнуть»
        # нельзя — если компас не вернулся за unknown_hard_timeout, останавливаемся.
        if world_ready:
            if self.lost_nudges > 0:
                self.last_scan = -100
            self.blind_since = None
            self.lost_nudges = 0
        elif screen_alive and not menu_state:
            self.blind_since = now if self.blind_since is None else self.blind_since
            hard = float(self.c.get("unknown_hard_timeout", 45.0))
            if now - self.blind_since > hard:
                self.blind_since = None
                return self.stop(
                    f"Мир не виден {hard:.0f} с подряд (компас не восстанавливается) — "
                    f"проверь, не свернули ли игру")
        keep_fsm = screen_alive and self.state in (
            "SEARCH", "APPROACH", "ATTACK", "LOOT", "HARVEST", "HARVEST_CONFIRM")
        if not menu_state and not world_ready and not keep_fsm:
            self.stable = 0
            self.previous_target = None
            if screen_alive:
                # Мир не подтверждён компасом, но есть независимое доказательство (промпт
                # разделки или уверенная детекция черепахи): это перекрытый HUD, а не потеря
                # экрана. Ждём возврата компаса, но не копим таймер до stop.
                self.unknown_since = None
                return Action("release")
            if self.state == "ATTACK":
                self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                self.lock_return_frames = 0
            if self.unknown_since is None:
                self.unknown_since = now
            # When the dark HP bar is clearly visible (no equipment/knife menu), a missing
            # top compass is usually a temporary bright sky/cloud glare. Nudge the camera
            # slightly after 1.5s to restore compass alignment instead of stalling in place.
            hp_visible = obs.health_state in ("healthy", "low") and not obs.equipment and not obs.knife_list
            timeout = max(float(self.c["unknown_timeout"]), 8.5) if hp_visible else float(self.c["unknown_timeout"])
            if now - self.unknown_since > timeout:
                return self.stop("Game screen is not positively recognized")
            if (now - self.unknown_since) >= 1.5 and (now - self.last_scan) >= 1.2:
                self.last_scan = now
                self.last_camera_turn_at = now
                self.lost_nudges += 1
                if self.lost_nudges % 2 == 1:
                    # Если вверху кадра сплошное небо/блик — камера задрана слишком высоко,
                    # нужно опустить взгляд вниз к земле; иначе камера смотрит в землю — поднимаем.
                    lift = int(self.c.get("lost_camera_lift_pixels", 180))
                    if getattr(obs, "sky_high", False):
                        down = -self._camera_up_sign()
                        return Action("move", (0, down * abs(lift)))
                    return Action("move", (0, -abs(lift)))
                direction = int(self.c.get("scan_direction", 1))
                direction = direction if direction in (-1, 1) else self.last_seen_side
                return Action("move", (240 * direction, 0))
            return Action("release")
        self.unknown_since = None
        if self.recent_kills:
            self.recent_kills = [entry for entry in self.recent_kills if entry[4] > now]
        if self.state == "ATTACK" and obs.turtle is not None:
            self.last_attack_target = obs.turtle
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
            if self.prev_health is not None:
                drop = self.prev_health - obs.health_fraction
                if drop >= 0.05 or (drop >= 0.025 and (obs.enemy_hp or self.state == "ATTACK")):
                    took_damage = True
                    self.health_drop_streak = 0
                    self.prev_health = obs.health_fraction
                elif drop >= 0.025:
                    # Guard against 1-frame grass/shadow flicker over the HP bar outside combat.
                    self.health_drop_streak += 1
                    if self.health_drop_streak >= 2:
                        took_damage = True
                        self.health_drop_streak = 0
                        self.prev_health = obs.health_fraction
                else:
                    self.health_drop_streak = 0
                    self.prev_health = obs.health_fraction
            else:
                self.prev_health = obs.health_fraction
        if took_damage:
            self.last_damage_at = now
            self.under_attack_until = now + 3.5

        if obs.turtle is not None or obs.enemy_hp:
            self.damage_blind_hits = 0

        if now < self.next_at and not took_damage:
            return Action("release")

        # Если камера задрана слишком высоко в небо — плавно опускаем её к земле.
        sky_action = self._sky_pitch_recovery_step(obs, now)
        if sky_action is not None:
            return sky_action

        # Плавный подъём камеры после добычи (несколько коротких движений мыши вверх).
        lift_action = self._camera_lift_step(obs, now)
        if lift_action is not None:
            return lift_action

        if menu_state:
            return self.menu_step(obs, now)
        if obs.missing_knife:
            # A broken/missing hunting knife is ALWAYS fixed: the bot stops hunting, opens
            # the Equipment menu and re-selects a spare knife before touching the next carcass.
            if self.state != "MISSING":
                return self.transition("MISSING", now)
            if self.confirmed(True):
                self.transition("KNIFE_OPEN", now, 1.0)
                return Action("tap", self.c["equipment_key"], 0.12)
            return Action("release")
        if self.state == "MISSING":
            return self.transition("SEARCH", now)
        # Live-enemy defense override: if a damaged/aggroed turtle approaches (enemy_hp) or
        # bites us (took_damage) during SEARCH/LOOT/HARVEST_CONFIRM or an interrupted/idle
        # HARVEST, immediately engage (lock + close up in LMB mode, or AoE R in R mode)!
        live_threat = (
            not self.c.get("attack_requires_target_lock", False)
            and (took_damage or self.enemy_hp_streak >= 2)
        )
        if live_threat and self.state in ("SEARCH", "LOOT", "HARVEST_CONFIRM", "HARVEST"):
            if self.state != "HARVEST" or took_damage or not obs.busy:
                if self._is_lmb_mode():
                    if obs.turtle is not None and not self._is_looted(obs.turtle):
                        self.engagement_id = obs.target_id
                        if self._target_in_attack_range(obs, obs.turtle):
                            self.attack_started_with_green = bool(obs.green)
                            return self.transition("ATTACK", now)
                        return self.transition("APPROACH", now)
                    if obs.enemy_hp:
                        self.attack_started_with_green = bool(obs.green)
                        self.engagement_id = obs.target_id
                        return self.transition("ATTACK", now)
                    self.transition("SEARCH", now)
                    self.last_scan = now
                    self.last_camera_turn_at = now
                    if now - self.damage_blind_last_at > 8.0:
                        self.damage_blind_hits = 0
                    self.damage_blind_hits += 1
                    self.damage_blind_last_at = now
                    down = -self._camera_up_sign()
                    drop = abs(int(self.c.get("damage_camera_drop_pixels", 220)))
                    if getattr(obs, "sky_high", False):
                        # Камера смотрит в небо, а под ногами нас бьют — срочно опускаем взгляд!
                        self.camera_lift = None
                        self.search_circle_lifted = True
                        return Action("move", (0, down * drop), duration=0.14)
                    if self.damage_blind_hits >= 2:
                        # Второй удар подряд без видимого врага: опускаем камеру + разворачиваемся.
                        self.camera_lift = None
                        self.search_circle_lifted = True
                        return Action("move", (self.c["scan_step"] * self.last_seen_side, down * drop), duration=0.16)
                    return Action("move", (self.c["scan_step"] * self.last_seen_side, 0))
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
                    self._request_camera_lift(now)
                    self.search_circle_lifted = False
                    self.search_lifts = 0
                    self.search_empty_circles_after_lift = 0
                    self.search_circle_dropped = False
                    self.failure_times.clear()
                    self.failures = 0
                    self._record_recent_kill(obs.turtle or self.last_attack_target, now, ttl=6.0)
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
                if obs.green and obs.green_center is not None and self.loot_harvest_bounces < 1:
                    self.loot_harvest_bounces += 1
                    return self.transition("LOOT", now)
                if obs.green and obs.green_center is not None:
                    self.ignore_green_until = now + 5.0
                # Carcass already vanished or unreachable after retry -> resume hunting
                # cleanly instead of bouncing LOOT <-> HARVEST back and forth.
                if not obs.green:
                    self.search_circle_lifted = False
                    self.search_lifts = 0
                    self.search_empty_circles_after_lift = 0
                    self.search_circle_dropped = False
                    if self.failure_times:
                        self.failure_times.pop(0)
                        self.failures = len(self.failure_times)
                    else:
                        self.failures = max(0, self.failures - 1)
                self._record_recent_kill(obs.turtle or self.last_attack_target, now, ttl=6.0)
                return self.transition("SEARCH", now, 0.5)
            if now - self.entered > self.c["harvest_timeout"]:
                return self.fail_target(now, "Harvest did not complete")
            return Action("release")

        width, height = self._frame_size()
        target = obs.turtle
        # Already-butchered grey husks are never harvestable: if the game shows no [F]
        # prompt on them (and no live enemy HP / active melee bite), leave instead of waiting.
        if self._is_looted(target) and not obs.harvest and not obs.busy and not obs.enemy_hp and now >= self.under_attack_until:
            if self.state in ("APPROACH", "ATTACK"):
                return self.transition("SEARCH", now, 0.4)
            if self.state == "LOOT" and now - self.entered > 1.6:
                return self.transition("SEARCH", now, 0.6)
        if self.state in ("APPROACH", "ATTACK"):
            camera_locked = self._is_camera_locked(obs)
            if target is None and obs.target_pending:
                if self.state == "APPROACH":
                    progress_window = float(self.c.get("approach_progress_window_seconds", 3.0))
                    closing = (self.approach_best_at is not None
                               and (now - self.approach_best_at) <= progress_window)
                    hard_cap = float(self.c.get("approach_max_seconds", 40.0))
                    timed_out = (
                        now - self.entered > hard_cap
                        or (now - self.entered > self.c["approach_timeout"]
                            and not closing and not obs.enemy_hp and not camera_locked)
                    )
                    if timed_out:
                        # Потеря далёкой цели на подходе (pending) не должна аварийно
                        # останавливать фарм: спокойно сбрасываем цель и ищем новую.
                        self.last_scan = -100
                        return self.transition("SEARCH", now, 0.5)
                elif now - self.entered > self.c["attack_timeout"]:
                    return self.fail_attack_target(now, "Target recovery timed out")
                # During an active attack, VFX/hair often briefly hide the turtle shell:
                # keep attacking if camera is locked onto the live target, the enemy HP bar is
                # visible, we JUST took a bite (< 0.95s ago), OR inside the brief blind window.
                active_bite = (now - self.last_damage_at) < 0.95
                in_active_vfx = (
                    self.state == "ATTACK"
                    and not self.c.get("attack_requires_target_lock", False)
                    and (
                        camera_locked
                        or obs.enemy_hp
                        or active_bite
                        or (self.attack_held > 0
                            and now - self.last_target_seen < self.c.get("attack_blind_hold_seconds", 0.45))
                    )
                )
                min_early = self.c.get("min_attack_before_loot_seconds", 1.0)
                kill_ready = (
                    self.state == "ATTACK"
                    and not camera_locked
                    and ((obs.harvest and not obs.enemy_hp and not active_bite)
                         or self.attack_held >= min_early)
                )
                approach_recover_ready = (
                    self.state == "APPROACH"
                    and self.approach_walked
                    and (self.approach_last_w >= 0.085 or self.approach_last_y2 >= 0.50)
                    and not self.approach_overshoot_recovered
                    and (now - self.last_target_seen) >= 0.45
                )
                approach_locked_walk = (
                    self.state == "APPROACH"
                    and camera_locked
                    and self.approach_last_w < 0.14
                    and (now - self.last_target_seen) < 0.90
                )
                if not in_active_vfx and not kill_ready and not approach_recover_ready and not approach_locked_walk:
                    if self.state == "ATTACK":
                        self.lock_lost_since = now if self.lock_lost_since is None else self.lock_lost_since
                        self.lock_return_frames = 0
                    return Action("release")
            if target is not None and obs.target_id != self.engagement_id:
                if self.state == "APPROACH" and (
                    camera_locked
                    or (self.approach_walked and abs(target.center[0] - width * 0.5) <= width * 0.28)
                ):
                    # Walking forward or camera-locked bumped tracker ID -> seamlessly keep target.
                    self.engagement_id = obs.target_id
                    self.last_target_seen = now
                    self.mmb_attempts = 0
                elif self.state == "APPROACH" and (
                    self.engagement_id is None
                    or (self.last_camera_turn_at is not None and now - self.last_camera_turn_at <= 2.2)
                ):
                    # Camera turn caused TargetSelector to re-acquire the same approach target.
                    self.engagement_id = obs.target_id
                    self.last_target_seen = now
                    self.mmb_attempts = 0
                    return Action("release")
                if (self.state == "ATTACK"
                        and (self.attack_held > 0 or obs.enemy_hp or camera_locked or now < self.under_attack_until)
                        and not self.c.get("attack_requires_target_lock", False)
                        and (obs.enemy_hp or camera_locked or now < self.under_attack_until
                             or abs(target.center[0] - width * 0.5) <= width * self.c.get("attack_aim_tolerance", .26))):
                    # Spell VFX or camera lock caused TargetSelector to re-acquire the same live turtle.
                    self.engagement_id = obs.target_id
                    self.last_target_seen = now
                else:
                    return self.transition("SEARCH", now)

        if self.state == "SEARCH":
            # Dead turtle with green sparkle already visible (and no live enemy bar): prioritize
            # walking straight to loot & butcher it — UNLESS a live targetable turtle is right in
            # front of us (with ⊙ soft reticle, or a clear centered live turtle before green_confirm).
            live_target_front = (
                target is not None
                and not self._is_looted(target)
                and not self._is_recently_killed(target, now)
                and not self._green_near_target(obs, target)
            )
            prefer_live_over_green = (
                live_target_front
                and self._soft_reticle_for_target(obs, target) is not None
            )
            if not obs.enemy_hp and not prefer_live_over_green and now >= self.ignore_green_until:
                if obs.green and obs.green_center is not None:
                    green_pos = obs.green_center
                    self.green_confirm += 1
                    self.search_green_seen_at = now
                    self.search_green_pos = green_pos
                    self.last_scan = now
                    self.scan_settle_remaining = 0
                    if self.green_confirm >= 2:
                        self.transition("LOOT", now)
                        self.loot_last_green_pos = green_pos
                        self.loot_last_green_at = now
                        return Action("release")
                    if abs(green_pos[0] - width * 0.5) > width * 0.16:
                        _, _, mdx, _ = self._aim_delta(green_pos)
                        if mdx:
                            self.last_camera_turn_at = now
                            return Action("move", (mdx, 0))
                    return Action("release")
                if self.green_confirm > 0 and (now - self.search_green_seen_at) <= 1.10:
                    # Bridge sparkle pulse-off during 360 scan (~4 frames at 4.5 FPS) so a flickering
                    # carcass never gets skipped or overridden by a live turtle!
                    self.last_scan = now
                    self.stable = 0
                    self.previous_target = None
                    return Action("release")
            self.green_confirm = 0
            self.search_green_pos = None
            if obs.target_pending and obs.target_missing_for < 0.45:
                self.stable = 0
                self.previous_target = None
                return Action("release")
            if (self._is_looted(target) and not obs.enemy_hp and now >= self.under_attack_until) or (
                    not obs.enemy_hp and self._is_recently_killed(target, now)):
                # Skip grey butchered husks and stationary freshly-killed corpses instead of re-attacking them.
                self.stable = 0
                self.previous_target = None
            elif target:
                self.exit_streak = 0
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
                far_walk_w = float(self.c.get("mmb_far_walk_first_width", 0.075))
                w_frac = target.box[2] / width
                has_soft = self._soft_reticle_for_target(obs, target) is not None
                fast_turtle_lock = (
                    self.c.get("mmb_lock_on_turtle", True)
                    and target.score >= 0.85
                    and w_frac >= float(self.c.get("fast_lock_min_width", 0.052))
                    and abs(center[0] - width * 0.5) <= width * 0.22
                    and not self._green_near_target(obs, target)
                )
                if ((not self._is_camera_locked(obs) and has_soft)
                        or fast_turtle_lock):
                    self.transition("APPROACH", now)
                    self.engagement_id = obs.target_id
                    mmb_act = self._try_mmb_lock(obs, target, now, allow_turtle_lock=fast_turtle_lock)
                    if mmb_act is not None:
                        return mmb_act
                    return Action("release")
                if self.stable >= self.c["stable_frames"]:
                    self.transition("APPROACH", now)
                    self.engagement_id = obs.target_id
                    if not has_soft and w_frac < far_walk_w:
                        # Далёкая черепаха (w < 0.075) без мягкого прицела ⊙: не жмём слепой СКМ
                        # до первого шага W, иначе когда персонаж стоит лицом к камере, игра
                        # сбросит камеру на 180° назад за спину персонажа и потеряет черепаху!
                        self.mmb_blind_delay_until = now + float(
                            self.c.get("mmb_far_walk_first_seconds", 1.8)
                        )
                        return Action("release")
                    mmb_act = self._try_mmb_lock(obs, target, now, allow_turtle_lock=True)
                    if mmb_act is not None:
                        return mmb_act
                    return Action("release")
                return Action("release")
            self.stable = 0
            self.previous_target = None
            if getattr(obs, "exit_close", False):
                exit_cfg = self.c.get("exit_guard") or {}
                need = int(exit_cfg.get("confirm_frames", 2))
                self.exit_streak += 1
                if self.exit_streak >= need and now >= self.exit_cooldown_until:
                    self.exit_streak = 0
                    self.exit_cooldown_until = now + float(exit_cfg.get("cooldown_seconds", 3.0))
                    self.last_scan = now
                    self.last_camera_turn_at = now
                    self.scan_settle_remaining = int(self.c.get("scan_settle_frames", 1))
                    fixed_dir = int(self.c.get("scan_direction", 0))
                    direction = fixed_dir if fixed_dir in (-1, 1) else self.last_seen_side
                    turn_step = int(exit_cfg.get("turn_step", 720))
                    return Action("move", (turn_step * direction, 0))
                if now >= self.exit_cooldown_until:
                    return Action("release")
            else:
                self.exit_streak = 0
            if self.scan_settle_remaining > 0:
                # Hold the camera still for a clean unblurred frame after each scan turn.
                self.scan_settle_remaining -= 1
                return Action("release")
            search_interval = float(
                self.c.get("search_scan_interval", max(float(self.c["scan_interval"]), 0.85))
            )
            if now - self.last_scan >= search_interval:
                self.last_scan = now
                self.last_camera_turn_at = now
                self.scan_settle_remaining = int(self.c.get("scan_settle_frames", 1))
                fixed_dir = int(self.c.get("scan_direction", 0))
                direction = fixed_dir if fixed_dir in (-1, 1) else self.last_seen_side
                step = int(self.c["scan_step"])
                lift_action = self._search_circle_step(abs(step), obs=obs)
                if lift_action is not None:
                    return lift_action
                move_dur = float(self.c.get("scan_move_duration", 0.22))
                return Action("move", (step * direction, 0), duration=move_dur)
            return Action("release")

        if self.state == "APPROACH":
            # Approach is allowed to outlive approach_timeout only while the turtle is really
            # getting closer (distant targets on a slow laptop used to trigger a false "Cannot
            # approach a target" and a re-scan loop instead of simply walking up to the turtle).
            progress_window = float(self.c.get("approach_progress_window_seconds", 3.0))
            closing = (self.approach_best_at is not None
                       and (now - self.approach_best_at) <= progress_window)
            hard_cap = float(self.c.get("approach_max_seconds", 40.0))
            if now - self.entered > hard_cap or (
                    now - self.entered > self.c["approach_timeout"] and not closing):
                return self.fail_target(now, "Cannot approach a target")
            if obs.harvest and not obs.enemy_hp and now >= self.under_attack_until:
                return self.transition("HARVEST_CONFIRM", now)
            camera_locked = self._is_camera_locked(obs)
            if not target:
                if not camera_locked and getattr(obs, "soft_marker", None) is not None:
                    mmb_act = self._try_mmb_lock(obs, None, now)
                    if mmb_act is not None:
                        return mmb_act
                if camera_locked and self.approach_last_w >= self.c.get("attack_width_fraction", 0.165) and self.approach_last_y2 >= self.c.get("attack_min_y2", 0.50):
                    return self.transition("ATTACK", now)
                if (camera_locked and self.approach_last_w < 0.14
                        and (now - self.last_target_seen) < 2.20):
                    self.approach_walked = True
                    return Action(
                        "hold",
                        self.c["forward_key"],
                        float(self.c.get("approach_close_pulse", 0.14)),
                        keep_held=False,
                    )
                if (self.approach_walked
                        and (self.approach_last_w >= 0.085 or self.approach_last_y2 >= 0.50)
                        and not self.approach_overshoot_recovered
                        and (now - self.last_target_seen) >= 0.45):
                    self.approach_overshoot_recovered = True
                    self.last_target_seen = now
                    return Action("hold", self.c.get("backward_key", "S"), 0.22, keep_held=False)
                # Grace window measured from when the target was last seen, not state entry.
                if now - self.last_target_seen < self.c.get("approach_grace_seconds", 1.5):
                    return Action("release")
                return self.fail_target(now, "Target lost")
            self.last_target_seen = now
            self.approach_overshoot_recovered = False
            self.last_seen_side = -1 if target.center[0] < width * 0.5 else 1
            # If the approached turtle turns out to be a dead glowing carcass — or we spot a
            # harvestable glowing carcass along the way (no live enemy HP) — go straight to LOOT!
            if (not obs.enemy_hp and not camera_locked and now >= self.ignore_green_until
                    and obs.green and obs.green_center is not None
                    and (self._green_near_target(obs, target)
                         or obs.green_center[1] / height >= 0.42)):
                green_pos = obs.green_center
                self.approach_green_streak += 1
                if self.approach_green_streak >= 2:
                    self.transition("LOOT", now)
                    self.loot_last_green_pos = green_pos
                    self.loot_last_green_at = now
                    return Action("release")
                return Action("release")
            self.approach_green_streak = 0
            if not obs.enemy_hp and not camera_locked and self._is_recently_killed(target, now):
                return self.transition("SEARCH", now, 0.2)
            attack_aim_tol = width * self.c.get("attack_aim_tolerance", .26)
            require_lock = self.c.get("attack_requires_target_lock", False)
            dx = target.center[0] - width * 0.5
            w_frac = target.box[2] / width
            y2_frac = (target.box[1] + target.box[3]) / height
            self.approach_last_w = w_frac
            self.approach_last_y2 = y2_frac
            # Remember the best (closest) view of the target: the approach deadline is only
            # enforced while we actually stop gaining ground.
            if w_frac >= self.approach_best_w + 0.008:
                self.approach_best_w = w_frac
                self.approach_best_at = now
            in_range = self._target_in_attack_range(obs, target)
            if in_range:
                if camera_locked or abs(dx) <= attack_aim_tol or (obs.target_lock and require_lock):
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
            # Lock the in-game camera onto the turtle with MMB while approaching (or when
            # the ⊙ reticle appears), without blocking ATTACK once already in melee range!
            mmb_act = self._try_mmb_lock(obs, target, now, allow_turtle_lock=True)
            if mmb_act is not None:
                return mmb_act
            if camera_locked:
                # Camera is locked onto the turtle: walk straight forward with W without
                # sending mouse turns that would fight the in-game target lock.
                if w_frac < 0.115 and y2_frac < 0.50:
                    act = Action("hold", self.c["forward_key"], self.c["approach_pulse"], keep_held=True)
                else:
                    close_pulse = float(self.c.get("approach_close_pulse", 0.14))
                    act = Action("hold", self.c["forward_key"], close_pulse, keep_held=False)
            elif w_frac < 0.095 and y2_frac < 0.62:
                far_turn = int(self.c.get("far_approach_max_turn_x", 160))
                act = self._move_toward(
                    target.center, now, allow_walk=True, walk_assist=True,
                    max_turn_x=far_turn, move_duration=0.14,
                )
            else:
                # Medium/close approach braking zone: discrete non-held steps so slow YOLO
                # inference (~400ms) never sprints straight past the turtle!
                close_pulse = float(self.c.get("approach_close_pulse", 0.14))
                mid_turn = int(self.c.get("approach_max_turn_x", 240))
                act = self._move_toward(
                    target.center, now, allow_walk=True, pulse=close_pulse,
                    keep_held=False, walk_assist=True, max_turn_x=mid_turn,
                )
            if act.kind == "hold" and act.value == self.c["forward_key"]:
                self.approach_walked = True
            return act

        if self.state == "ATTACK":
            if now - self.entered > self.c["attack_timeout"]:
                return self.fail_target(now, "Attack timed out")
            camera_locked = self._is_camera_locked(obs)
            if camera_locked:
                self.attack_saw_lock = True
                self.no_lock_streak = 0
            else:
                self.no_lock_streak += 1
            if obs.enemy_hp:
                self.attack_saw_enemy_hp = True
            min_early = self.c.get("min_attack_before_loot_seconds", 1.0)
            kill_hold = self.c.get("kill_hold_seconds", 2.5)
            # Only treat incoming bites as an active melee threat for 0.95s after the actual
            # hit — never keep attacking empty air for 3.5s after the turtle already died!
            active_bite = (now - self.last_damage_at) < 0.95
            kill_target = target or self.last_attack_target
            # If the [F] butcher prompt already popped up with no live enemy fighting us,
            # the turtle in front of us is definitely dead -> stop attacking and harvest!
            if obs.harvest and not obs.enemy_hp and not active_bite:
                self._record_recent_kill(kill_target, now)
                self._clear_combat_threat(obs)
                return self.transition("HARVEST_CONFIRM", now)
            # Kill confirmation #0: camera lock detached automatically on victory!
            if (self.attack_held >= min_early and self.attack_saw_lock
                    and not camera_locked and self.no_lock_streak >= 3
                    and not obs.enemy_hp and not active_bite):
                green_pos = obs.green_center if (obs.green and obs.green_center is not None) else None
                self._record_recent_kill(kill_target, now)
                self._clear_combat_threat(obs)
                self.transition("LOOT", now)
                if green_pos is not None:
                    self.loot_last_green_pos = green_pos
                    self.loot_last_green_at = now
                return Action("release")
            # Kill confirmation #1: we saw the live enemy's red HP bar during this fight and
            # now it has vanished for 3 consecutive frames -> turtle is dead, stop attacking!
            if (self.attack_held >= min_early and self.attack_saw_enemy_hp
                    and not obs.enemy_hp and self.no_enemy_hp_streak >= 3
                    and not active_bite):
                green_pos = obs.green_center if (obs.green and obs.green_center is not None) else None
                self._record_recent_kill(kill_target, now)
                self._clear_combat_threat(obs)
                self.transition("LOOT", now)
                if green_pos is not None:
                    self.loot_last_green_pos = green_pos
                    self.loot_last_green_at = now
                return Action("release")
            # Kill confirmation #2: live enemy HP bar is gone and fresh green carcass glow appears!
            enemy_clear = (not obs.enemy_hp and not active_bite
                           and (self.no_enemy_hp_streak >= 2 or self.attack_held >= kill_hold))
            green_on_kill = (
                obs.green and obs.green_center is not None
                and (target is None
                     or self._green_near_target(obs, target)
                     or (obs.green_center[1] / height >= 0.48
                         and abs(obs.green_center[0] / width - 0.5) <= 0.30))
            )
            if (self.attack_held >= min_early and enemy_clear and green_on_kill
                    and (not self.attack_started_with_green or self.attack_saw_enemy_hp)):
                green_pos = obs.green_center
                self._record_recent_kill(kill_target, now)
                self._clear_combat_threat(obs)
                self.transition("LOOT", now)
                self.loot_last_green_pos = green_pos
                self.loot_last_green_at = now
                return Action("release")
            if target is not None or obs.enemy_hp or active_bite or camera_locked:
                self.last_target_seen = now
            # --- Contact tracking: swinging at a turtle from just outside melee reach deals no
            # damage, so the fight dragged on until attack_timeout (22s) while the bot kept
            # clicking empty air. Track any evidence of a landed hit and close the gap instead.
            if target is not None:
                if (obs.enemy_hp or active_bite or obs.harvest
                        or (obs.green and obs.green_center is not None)):
                    self.attack_contact_at = now
                elif self.attack_last_box is not None:
                    px, py, pw, ph = self.attack_last_box
                    bx, by, bw, bh = target.box
                    pcx, pcy = px + pw * 0.5, py + ph * 0.5
                    ccx, ccy = bx + bw * 0.5, by + bh * 0.5
                    if abs(bw - pw) >= 5 or abs(ccy - pcy) >= 8 or abs(ccx - pcx) >= 8:
                        self.attack_contact_at = now
                self.attack_last_box = target.box
            no_progress = float(self.c.get("attack_no_progress_seconds", 4.0))
            reach_max = int(self.c.get("attack_reach_steps_max", 3))
            if (target is not None and reach_max > 0
                    and self.attack_contact_at is not None
                    and now - self.attack_contact_at >= no_progress
                    and not obs.enemy_hp and not active_bite
                    and self.attack_reach_steps < reach_max):
                self.attack_reach_steps += 1
                self.attack_contact_at = now
                steer = None if camera_locked else self._steer_delta(target.center)
                if steer is not None:
                    self.last_camera_turn_at = now
                step = min(0.30, float(self.c.get("attack_reach_step", 0.18)))
                return Action("hold", self.c["forward_key"], step, steer=steer, keep_held=False)
            # --- Hard cap on a single ATTACK state: never keep swinging for the whole
            # attack_timeout when nothing indicates a live fight (no enemy HP bar, no bites and
            # already in melee range). Bounded, self-correcting: LOOT/SEARCH re-evaluate the world.
            hard_fight = obs.enemy_hp or active_bite
            w_frac_now = target.box[2] / width if target is not None else 0.0
            y2_frac_now = (target.box[1] + target.box[3]) / height if target is not None else 0.0
            deep_melee = (w_frac_now >= float(self.c.get("attack_width_fraction", 0.165))
                          and y2_frac_now >= float(self.c.get("attack_min_y2", 0.50)))
            attack_cap = float(self.c.get("attack_max_seconds", 5.0))
            if hard_fight:
                attack_cap *= 2.0
            elif deep_melee:
                attack_cap *= 1.4
            if self.attack_held >= attack_cap:
                # Short TTL: if it turns out the turtle is still alive, the next SEARCH frame
                # may re-engage it immediately instead of blacklisting it for 8 seconds.
                self._record_recent_kill(kill_target, now, ttl=2.5)
                self._clear_combat_threat(obs)
                green_pos = obs.green_center if (obs.green and obs.green_center is not None) else None
                if green_pos is not None or deep_melee:
                    self.transition("LOOT", now)
                    if green_pos is not None:
                        self.loot_last_green_pos = green_pos
                        self.loot_last_green_at = now
                    return Action("release")
                return self.transition("SEARCH", now, 0.3)
            # Opportunistic MMB lock if soft reticle appears after entering close range.
            mmb_act = self._try_mmb_lock(obs, target, now)
            if mmb_act is not None:
                return mmb_act
            lmb_mode = self._is_lmb_mode()
            lmb_press = float(self.c.get("lmb_press_seconds", 0.045))
            lmb_interval = float(self.c.get("lmb_interval_seconds", 0.22))
            lmb_step_time = max(lmb_press, lmb_interval)
            if target is None:
                if (obs.enemy_hp or active_bite or camera_locked) and not self.c.get("attack_requires_target_lock", False):
                    if lmb_mode:
                        if not camera_locked and obs.enemy_hp_center is not None and abs(obs.enemy_hp_center[0] - width * 0.5) > width * 0.16:
                            _, _, mdx, _ = self._aim_delta(obs.enemy_hp_center)
                            if mdx:
                                self.last_camera_turn_at = now
                                return Action("move", (mdx, 0))
                        self.attack_held += lmb_step_time
                        self.attack_since_close += lmb_step_time
                        self.next_at = now + lmb_interval
                        return Action("mouse_tap", "left", lmb_press)
                    anchor = obs.enemy_hp_center if obs.enemy_hp else None
                    steer = (self._steer_delta(anchor)
                             if not camera_locked and anchor is not None and abs(anchor[0] - width * 0.5) > width * 0.14 else None)
                    duration = self.c["attack_pulse"]
                    self.attack_held += duration
                    self.attack_since_close += duration
                    if steer is not None:
                        self.last_camera_turn_at = now
                    return Action("hold", self.c["attack_key"], duration, steer=steer, keep_held=True)
                blind_window = self.c.get("attack_blind_hold_seconds", 0.45)
                remaining = kill_hold - self.attack_held
                if (self.attack_held > 0 and remaining > 0
                        and not self.c.get("attack_requires_target_lock", False)
                        and now - self.last_target_seen < blind_window):
                    if lmb_mode:
                        self.attack_held += lmb_step_time
                        self.attack_since_close += lmb_step_time
                        self.next_at = now + lmb_interval
                        return Action("mouse_tap", "left", lmb_press)
                    duration = min(self.c["attack_pulse"], remaining)
                    self.attack_held += duration
                    self.attack_since_close += duration
                    keep_held = (remaining - duration) > 0.01
                    return Action("hold", self.c["attack_key"], duration, keep_held=keep_held)
                if self.attack_held >= min_early and (
                    (obs.green and obs.green_center is not None)
                    or self.c.get("loot_after_attack", True)
                ):
                    green_pos = obs.green_center if (obs.green and obs.green_center is not None) else None
                    self._record_recent_kill(kill_target, now)
                    self._clear_combat_threat(obs)
                    self.transition("LOOT", now)
                    if green_pos is not None:
                        self.loot_last_green_pos = green_pos
                        self.loot_last_green_at = now
                    return Action("release")
                if now - self.last_target_seen < self.c.get("attack_grace_seconds", 2.0):
                    return Action("release")
                return self.fail_attack_target(now, "Target lost during attack")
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
            drift = abs(target.center[0] / width - .5)
            if not camera_locked and drift > max_drift and not obs.enemy_hp and now >= self.under_attack_until:
                if self.attack_saw_enemy_hp and drift <= 0.47:
                    return self._move_toward(target.center, now, allow_walk=False)
                return self.fail_target(now, "Target moved out of aim")
            remaining = kill_hold - self.attack_held
            live_fight = obs.enemy_hp or active_bite or camera_locked
            if remaining <= 0 and not live_fight:
                self._record_recent_kill(kill_target, now)
                self._clear_combat_threat(obs)
                if obs.green and obs.green_center is not None:
                    green_pos = obs.green_center
                    self.transition("LOOT", now)
                    self.loot_last_green_pos = green_pos
                    self.loot_last_green_at = now
                    return Action("release")
                loot_stop_w = self.c.get("loot_stop_width_fraction", 0.20)
                if self.c.get("loot_after_attack", True) and target.box[2] / width < loot_stop_w:
                    return self.transition("LOOT", now)
                return self.transition("SEARCH", now, .5)
            dx = target.center[0] - width * 0.5
            steer = None if camera_locked else (self._steer_delta(target.center) if abs(dx) > width * 0.11 else None)
            w_frac = target.box[2] / width
            y2_frac = (target.box[1] + target.box[3]) / height
            if lmb_mode:
                attack_width = self.c.get("attack_width_fraction", 0.165)
                min_y2 = self.c.get("attack_min_y2", 0.50)
                foot_y2 = self.c.get("attack_foot_y2", 0.62)
                too_far = (y2_frac < min_y2) or (w_frac < attack_width * 0.85 and y2_frac < foot_y2)
                if too_far and not active_bite:
                    if camera_locked:
                        close_pulse = float(self.c.get("approach_close_pulse", 0.14))
                        return Action("hold", self.c["forward_key"], close_pulse, keep_held=False)
                    return self._move_toward(target.center, now, allow_walk=True)
                close_width = self.c.get("close_width_fraction", 0.20)
                close_interval = self.c.get("attack_close_interval", 0.55)
                close_steps_max = int(self.c.get("attack_close_steps_max", 6))
                if (close_interval > 0 and self.attack_since_close >= close_interval
                        and not obs.enemy_hp
                        and self.attack_close_steps < close_steps_max
                        and w_frac < close_width and y2_frac < foot_y2
                        and (camera_locked or abs(dx) <= width * 0.22)):
                    self.attack_since_close = 0.0
                    self.attack_close_steps += 1
                    if steer is not None:
                        self.last_camera_turn_at = now
                    step_dur = min(0.3, float(self.c.get("attack_close_step", 0.24)))
                    return Action("hold", self.c["forward_key"], step_dur, steer=steer, keep_held=False)
                if not camera_locked and abs(dx) > width * 0.14:
                    return self._move_toward(target.center, now, allow_walk=False)
                self.attack_held += lmb_step_time
                self.attack_since_close += lmb_step_time
                self.next_at = now + lmb_interval
                return Action("mouse_tap", "left", lmb_press)
            min_cast_width = self.c.get("attack_width_fraction", 0.135) * 0.85
            min_y2 = self.c.get("attack_min_y2", 0.64)
            attack_y = self.c.get("attack_y_fraction", 0.60)
            too_far = (y2_frac < min_y2 - 0.08) or (w_frac < min_cast_width and y2_frac < min_y2)
            if too_far and now >= self.under_attack_until:
                return self._move_toward(target.center, now, allow_walk=True)
            close_width = self.c.get("close_width_fraction", .165)
            close_interval = self.c.get("attack_close_interval", 0.80)
            if (close_interval > 0 and self.attack_since_close >= close_interval
                    and self.attack_close_steps < int(self.c.get("attack_close_steps_max", 6))
                    and w_frac < close_width
                    and target.center[1] / height < attack_y
                    and abs(dx) <= width * 0.22):
                self.attack_since_close = 0.0
                self.attack_close_steps += 1
                if steer is not None:
                    self.last_camera_turn_at = now
                step_dur = min(0.3, float(self.c.get("attack_close_step", 0.30)))
                return Action("hold", self.c["forward_key"], step_dur, steer=steer, keep_held=False)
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
            live_target = (
                target is not None
                and not self._is_looted(target)
                and not self._is_recently_killed(target, now)
                and not self._green_near_target(obs, target)
            )
            if live_target and (
                self._soft_reticle_for_target(obs, target) is not None
                or self.loot_harvest_bounces >= 1
            ):
                if self.loot_harvest_bounces >= 1:
                    self.ignore_green_until = now + 5.0
                self.transition("APPROACH", now)
                self.engagement_id = obs.target_id
                mmb_act = self._try_mmb_lock(obs, target, now, allow_turtle_lock=True)
                if mmb_act is not None:
                    return mmb_act
                return Action("release")
            loot_cone = self.c.get("loot_steer_cone_fraction", 0.14)
            if obs.green and obs.green_center is not None:
                self.loot_last_seen = now
                self.loot_from_kill = True
                self.loot_scan_counts = 0
                self.scan_settle_remaining = 0
                gx, gy = obs.green_center
                self.loot_last_green_pos = (gx, gy)
                self.loot_last_green_at = now
                gy_frac = gy / height
                self.loot_last_green_y = gy_frac
                stop_y = float(self.c.get("loot_stop_y_fraction", 0.59))
                slow_y = float(self.c.get("loot_slow_y_fraction", 0.44))
                if gy_frac >= stop_y:
                    # Carcass sparkle is right at our feet: align horizontally first, never
                    # sprint past it. If we already stepped onto/past it (gy >= 0.80, or
                    # returning from a timed-out HARVEST with gy >= 0.78), step back with S!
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
                        if gy_frac >= 0.78:
                            return Action("hold", self.c.get("backward_key", "S"), 0.16, keep_held=False)
                        return Action("hold", self.c["forward_key"], 0.08, keep_held=False)
                    if gy_frac >= 0.80 and not self.loot_overshoot_recovered:
                        self.loot_overshoot_recovered = True
                        self.loot_arrived_since = now
                        return Action("hold", self.c.get("backward_key", "S"), 0.16, keep_held=False)
                    if self.loot_arrived_since is None:
                        self.loot_arrived_since = now
                        self.loot_last_nudge = now
                        self.loot_last_f = now
                        return Action("release")
                    if now - self.loot_arrived_since >= float(self.c.get("loot_arrived_settle_seconds", 0.20)):
                        self.saw_busy = False
                        self.transition("HARVEST", now, 0.5)
                        return Action("tap", self.c["harvest_key"], 0.10)
                    return Action("release")
                self.loot_arrived_since = None
                if gy_frac < slow_y:
                    # Far carcass (gy < 0.44): run briskly with keep_held=True so the bot
                    # closes the gap quickly, then brake smoothly once gy reaches slow_y!
                    self.loot_f_taps = 0
                    self.loot_nudges = 0
                    self.loot_needs_nudge = False
                    self.loot_overshoot_f_tried = False
                    self.loot_overshoot_recovered = False
                    approach_pulse = float(self.c.get("loot_approach_pulse", 0.24))
                    act = self._move_toward(
                        (gx, gy), now, allow_walk=True, cone_fraction=loot_cone,
                        pulse=approach_pulse, keep_held=True,
                    )
                else:
                    # Controlled braking zone (0.44..0.59): short discrete steps (keep_held=False)
                    # so momentum NEVER carries the character straight over and past the carcass!
                    slow_pulse = float(self.c.get("loot_slow_pulse", 0.11))
                    act = self._move_toward(
                        (gx, gy), now, allow_walk=True, cone_fraction=loot_cone,
                        pulse=slow_pulse, keep_held=False,
                    )
                if act.kind == "hold" and act.value == self.c["forward_key"]:
                    self.loot_walked = True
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
            # Bridge a sparkle pulse-off while turning/walking from mid/far range so we never
            # drop the carcass, re-enter 360 spinning, or turn onto a distant living turtle.
            stop_y = float(self.c.get("loot_stop_y_fraction", 0.59))
            slow_y = float(self.c.get("loot_slow_y_fraction", 0.45))
            if (self.loot_scan_counts == 0 and self.loot_last_green_pos is not None
                    and self.loot_last_green_y < min(stop_y, 0.56)
                    and (now - self.loot_last_green_at) <= 1.10):
                self.loot_last_seen = now
                bridge_pulse = float(self.c.get("loot_slow_pulse", 0.10))
                act_bridge = self._move_toward(
                    self.loot_last_green_pos, now,
                    allow_walk=(self.loot_last_green_y < slow_y),
                    cone_fraction=loot_cone, pulse=bridge_pulse, keep_held=False,
                )
                if act_bridge.kind == "hold" and act_bridge.value == self.c["forward_key"]:
                    self.loot_walked = True
                return act_bridge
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
                near_tracked_carcass = (
                    self.loot_last_green_pos is None
                    or math.dist(target.center, self.loot_last_green_pos) <= 140.0
                )
                if not self.loot_from_kill and near_tracked_carcass:
                    self.loot_last_seen = now
                    self.loot_arrived_since = None
                    far_box = (target.center[1] / height) < float(self.c.get("loot_slow_y_fraction", 0.44))
                    pulse = float(self.c.get("loot_approach_pulse", 0.24)) if far_box else float(self.c.get("loot_slow_pulse", 0.11))
                    return self._move_toward(
                        target.center, now, allow_walk=True, cone_fraction=loot_cone,
                        pulse=pulse, keep_held=far_box,
                    )
            # Overshoot recovery: if we were walking right onto a close glowing carcass
            # (gy >= 0.56) and it vanished (character stepped onto/past the shell, hiding the
            # sparkle beneath our body or behind our boots), first probe F once (which either
            # starts harvesting or pops up the "Требуется: Охотничий нож." system toast!) and
            # if still not harvesting, take ONE short step back with S to bring it back in view!
            if (self.loot_scan_counts == 0 and self.loot_walked
                    and self.loot_last_green_y >= 0.56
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
            full_circle = int(self.c.get("loot_scan_360_counts", 2560))
            if self.loot_scan_counts >= full_circle:
                return self.transition("SEARCH", now, 0.2)
            if self.scan_settle_remaining > 0:
                self.scan_settle_remaining -= 1
                return Action("release")
            loot_interval = float(
                self.c.get("loot_scan_interval", max(float(self.c["scan_interval"]), 0.45))
            )
            if now - self.loot_last_scan >= loot_interval:
                self.loot_last_scan = now
                self.last_camera_turn_at = now
                self.scan_settle_remaining = int(self.c.get("scan_settle_frames", 1))
                step = int(self.c.get("loot_scan_step", self.c["scan_step"]))
                fixed_dir = int(self.c.get("scan_direction", 0))
                direction = fixed_dir if fixed_dir in (-1, 1) else self.last_seen_side
                self.loot_scan_counts += abs(step)
                move_dur = float(self.c.get("scan_move_duration", 0.22))
                return Action("move", (step * direction, 0), duration=move_dur)
            return Action("release")

        return self.stop(f"Unknown state: {self.state}")

    def menu_step(self, obs, now):
        # Бюджет времени на ОДНО состояние меню. Раньше было жёстко 5 с: на медленном ПК
        # (кадр ~650 мс) инвентарь не успевал открыться/отрисоваться и бот убивал сессию
        # с «Equipment menu confirmation failed: KNIFE_SLOT». Теперь настраивается:
        #   menu_timeout                 — сколько ждать каждое состояние (по умолчанию 8 с);
        #   knife_slot_settle_seconds    — пауза после клика по слоту ножа (по умолчанию 1.5 с).
        timeout = float(self.c.get("menu_timeout", 8.0))
        if self.state == "KNIFE_SLOT":
            timeout += float(self.c.get("knife_slot_settle_seconds", 1.5))
        if now - self.entered > timeout:
            if obs.missing_knife:
                # Ножа реально нет, а меню не поддалось — дальше фармить бессмысленно.
                return self.stop(
                    f"Не удалось достать нож за {timeout:.0f} с "
                    f"(состояние {self.state}): проверь слот ножа и knife_slot в config.json")
            # Меню просто не успело отрисоваться — не убиваем сессию, вернёмся к поиску.
            return self.fail_target(now, f"Equipment menu timeout: {self.state}")
        if self.state == "KNIFE_OPEN":
            # I was already sent when MISSING was confirmed. Wait for the equipment
            # window, then click the knife slot (the knife list opens after the click).
            if obs.knife_list:
                return self.transition("KNIFE_SLOT", now, .6)
            if obs.equipment:
                self.transition("KNIFE_SLOT", now, .6)
                return Action("click", self.c["knife_slot"])
            # Retry pressing I if the game missed the first tap (e.g. ping/animation/lag).
            # ВАЖНО: повторный I при уже открывающемся окне его ЗАКРЫВАЕТ, поэтому интервал
            # ретрая намеренно больше, чем анимация инвентаря (было 1.6 с — на медленном ПК
            # окно не успевало распознаться и второй I его закрывал).
            retry_interval = float(self.c.get("knife_open_retry_seconds", 2.5))
            max_retries = int(self.c.get("knife_open_max_retries", 2))
            if (self.knife_open_retries < max_retries
                    and now - self.entered >= retry_interval * (self.knife_open_retries + 1)):
                self.knife_open_retries += 1
                self.next_at = now + 0.8
                return Action("tap", self.c["equipment_key"], 0.12)
        elif self.state == "KNIFE_SLOT":
            # The knife menu is open. If no spare knife is available, stop safely.
            settle = float(self.c.get("knife_slot_settle_seconds", 1.5))
            if obs.knife_list:
                if not obs.knife_available:
                    # Right after the slot click the breadcrumb («Снаряжение > Охотничий
                    # нож») is drawn before the icon grid finishes rendering. Раньше бот
                    # проверял пустоту сразу и с 2-3 кадров писал «No spare hunting
                    # knives detected» на полном списке из ~50 ножей. Ждём settle-окно,
                    # и только потом считаем подтверждения.
                    if now - self.entered < settle:
                        return Action("release")
                    if self.confirmed(not obs.knife_available):
                        return self.stop("No spare hunting knives detected")
                    return Action("release")
                # Wait for the menu to settle, then a single F equips the first knife.
                self.confirmed(False)
                if now - self.entered < settle:
                    return Action("release")
                self.transition("KNIFE_SELECT", now, .5)
                return Action("tap", self.c["equip_key"])
            # The list did not open: the click may have missed the slot (window moved,
            # slot not drawn yet). Retry the click instead of burning the whole menu
            # timeout and then stopping in SEARCH with a still-broken knife.
            retry_interval = float(self.c.get("knife_slot_retry_seconds", 2.5))
            max_retries = max(0, int(self.c.get("knife_slot_click_max_retries", 1)))
            if (self.knife_slot_clicks < max_retries
                    and self.knife_slot_click_at is not None
                    and now - self.knife_slot_click_at >= retry_interval):
                self.knife_slot_clicks += 1
                self.knife_slot_click_at = now
                self.next_at = now + 0.5
                return Action("click", self.c["knife_slot"])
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
