"""Конечный автомат Сборщика цветов v2: зачистка плотных клумб ([F] + ромбики ◆),
цикл «прошёл -> поискал -> подошёл -> всё собрал -> по новой», авто-смена серпа и защита HP."""
from __future__ import annotations

import math

from controller import Action

SICKLE_MENU_STATES = ("SICKLE_OPEN", "SICKLE_SLOT", "SICKLE_SELECT", "SICKLE_ESC1", "SICKLE_ESC2")


class FlowerController:
    """Надёжный FSM для сбора цветов с зачисткой плотных клумб, активным патрулём и авто-серпом."""

    def __init__(self, config):
        self.c = config
        self.state = "SEARCH"
        self.reason = ""
        self.state_since = 0.0
        self.harvests = 0
        self.attack_held = 0.0

        # Трекинг цели и сканирования
        self.stable = 0
        self.engagement_id = None
        self.last_target_at = -100.0
        self.last_target_was_close = False
        self.last_target_was_near = False
        self.approach_blind_steps = 0
        self.approach_best_metric = 0.0
        self.approach_best_at = None
        self.turn_progress_abs = None
        self.turn_progress_at = None
        self.last_camera_turn_at = -100.0

        # Зачистка плотной клумбы по ромбикам ◆ и антизастревание
        self.diamond_started_at = None
        self.diamond_ignore_until = -100.0
        self.harvest_ignore_until = -100.0
        self.cluster_stuck_since = None
        self.last_harvest_or_unstuck_at = None
        self.unstuck_count = 0
        self.unstuck_turned = False
        self.unstuck_run_override = None

        # Поиск и цикл «прошёл -> поискал» (SEARCH <-> PATROL <-> RETURN_HOME)
        self.next_scan = 0.0
        self.scan_accum = 0
        self.search_circle_lifts_done = 0
        self.pending_post_action_turn = 0
        self.patrol_count = 0
        self.patrol_turned = False
        self.empty_patrols = 0
        self.just_returned_home = False

        # Одометрия курса/позиции и возврат в обратном направлении к поляне
        self.heading_rad = 0.0
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.home_x = 0.0
        self.home_y = 0.0
        self.last_harvest_pos: tuple[float, float] | None = None
        self.return_target: tuple[float, float] | None = None
        self.return_anchor_label = "home"
        self._held_move_key: str | None = None
        self._held_move_since: float | None = None
        self._held_move_scale = 1.0

        # Сбор цветка ([F] -> [F] Отмена -> готово)
        self.gather_attempts = 0
        self.gather_settled = False
        self.gather_f_pressed_at = None
        self.saw_busy = False

        # Авто-экипировка запасного серпа (Снаряжение -> Серп -> F -> ESC -> ESC)
        self.missing_tool_streak = 0
        self.sickle_open_retries = 0
        self.sickle_slot_clicks = 0
        self.sickle_slot_click_at = None
        self.sickle_empty_streak = 0
        self.sickle_next_at = -100.0
        self.sickle_next_retry_at = -100.0

        # Защита камеры от неба + обзорный наклон камеры вниз при подходе к цветам
        self.sky_pitch_at = -100.0
        self.water_lift_at = -100.0
        self.water_frames = 0
        self.rock_wall_frames = 0
        self.wall_stuck_since: float | None = None
        self.last_frame_motion: float | None = None
        self.unstuck_need_backstep = False
        self.unstuck_backstep_done = True
        self.local_scan_remaining = 0
        self.upward_pitch_accum = 0
        self._pending_lift_steps = 0
        self._pending_lift_per_step = 0
        self.camera_dip_px = 0
        self._restoring_camera_dip = False

        # Безопасность: неизвестный экран / диалог с NPC и HP/мобы
        self.unknown_since = None
        self.unknown_nudges = 0
        self.unknown_esc_sent = 0
        self.low_hp_streak = 0
        self.hp_drop_streak = 0
        self.evade_damage_streak = 0
        self.hp_history: list[tuple[float, float]] = []
        self.evade_times: list[float] = []
        self.evade_turned = False
        self.evade_start_hp: float | None = None

    def _frame_size(self) -> tuple[float, float]:
        width = float(self.c.get("analysis_width", 1280))
        return width, width * 9.0 / 16.0

    def _counts_per_360(self) -> float:
        return max(360.0, float(self.c.get("search_scan_360_counts", 3600)))

    def _down_sign(self) -> int:
        return -1 if self.c.get("invert_y", False) else 1

    def _dip_remaining(self) -> int:
        if not bool(self.c.get("camera_dip_enabled", True)):
            return 0
        target = max(0, int(self.c.get("camera_dip_pixels", 160)))
        return max(0, target - self.camera_dip_px)

    def _take_dip_dy(self) -> int:
        rem = self._dip_remaining()
        if rem <= 0:
            return 0
        step_lim = max(40, int(self.c.get("camera_dip_step_pixels", 160)))
        step = min(rem, step_lim)
        self.camera_dip_px += step
        return self._down_sign() * step

    def _restore_camera_dip(self, now: float) -> Action | None:
        if self.camera_dip_px <= 0:
            return None
        step_lim = max(40, int(self.c.get("camera_dip_step_pixels", 160)))
        step = min(self.camera_dip_px, step_lim)
        self.camera_dip_px = max(0, self.camera_dip_px - step)
        self._restoring_camera_dip = True
        self.last_camera_turn_at = now
        return Action("move", (0, -self._down_sign() * step), duration=0.14)

    def notify_camera_move(self, dx, dy=0):
        """Учитываем фактические сдвиги камеры: вертикаль (анти-небо) + горизонталь (курс одометрии)."""
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return
        dy_int = int(round(dy))
        if self._restoring_camera_dip:
            self._restoring_camera_dip = False
        else:
            up_move = -dy_int * self._down_sign()
            if up_move > 0:
                self.upward_pitch_accum += up_move
            elif up_move < 0:
                self.upward_pitch_accum = max(0, self.upward_pitch_accum + up_move)
        if dx:
            rad_per_count = (2.0 * math.pi) / self._counts_per_360()
            self.heading_rad = (self.heading_rad + float(dx) * rad_per_count) % (2.0 * math.pi)

    def _advance_position(self, key: str, dt: float, scale: float = 1.0):
        if dt <= 0 or not math.isfinite(dt):
            return
        fwd = str(self.c.get("forward_key", "W")).upper()
        bwd = str(self.c.get("backward_key", "S")).upper()
        k = str(key or "").upper()
        if k == fwd:
            direction = 1.0
        elif k == bwd:
            direction = -1.0
        else:
            return
        step = direction * dt * scale
        self.pos_x += step * math.cos(self.heading_rad)
        self.pos_y += step * math.sin(self.heading_rad)

    def notify_released(self, now: float | None = None):
        """Закрыть удержанную клавишу движения и досчитать остаток пройденного времени."""
        if self._held_move_key is not None and self._held_move_since is not None and now is not None:
            tail = max(0.0, min(0.8, float(now) - self._held_move_since))
            self._advance_position(self._held_move_key, tail, scale=self._held_move_scale)
        self._held_move_key = None
        self._held_move_since = None

    def notify_executed_action(self, action: Action, now: float):
        """Обновить оценочную позицию (в секундах бега) после фактического исполнения Action."""
        if action.kind == "hold":
            key = str(action.value or "").upper()
            dur = float(action.duration or 0.0)
            scale = 0.75 if self.state in ("APPROACH", "SWEEP_CLUSTER", "GATHER") else 1.0
            # Если мы упёрлись в стену/скалу и мир почти не движется — не портим домашнюю одометрию фейковым бегом!
            if (self.last_frame_motion is not None
                    and self.last_frame_motion < 1.5
                    and key == str(self.c.get("forward_key", "W")).upper()
                    and self.state in ("PATROL", "RETURN_HOME", "APPROACH")):
                scale = 0.0
            if action.keep_held:
                if self._held_move_key == key and self._held_move_since is not None:
                    dt = max(dur, min(1.5, float(now) - self._held_move_since))
                    self._advance_position(key, dt, scale=scale)
                else:
                    if self._held_move_key is not None:
                        self.notify_released(now)
                    self._advance_position(key, dur, scale=scale)
                self._held_move_key = key
                self._held_move_since = float(now)
                self._held_move_scale = scale
            else:
                if self._held_move_key is not None:
                    self.notify_released(now)
                self._advance_position(key, dur, scale=scale)
        elif action.kind in ("release", "stop", "move", "tap", "click"):
            self.notify_released(now)

    def distance_from_home(self) -> float:
        return math.hypot(self.pos_x - self.home_x, self.pos_y - self.home_y)

    def heading_degrees(self) -> float:
        return math.degrees(self.heading_rad) % 360.0

    def _angle_and_turn_to(self, tx: float, ty: float) -> tuple[float, float, int]:
        vx = tx - self.pos_x
        vy = ty - self.pos_y
        dist = math.hypot(vx, vy)
        target_hdg = math.atan2(vy, vx)
        delta = ((target_hdg - self.heading_rad + math.pi) % (2.0 * math.pi)) - math.pi
        turn_px = int(round(delta * (self._counts_per_360() / (2.0 * math.pi))))
        return dist, delta, turn_px

    def _choose_return_target(self) -> tuple[tuple[float, float], str] | None:
        """Выбрать якорь возврата: родная поляна (home) или последняя точка со сбором цветов."""
        min_dist = float(self.c.get("return_min_distance_seconds", 3.0))
        leash = float(self.c.get("max_leash_seconds", 9.0))
        d_home = self.distance_from_home()
        if d_home >= leash:
            return (self.home_x, self.home_y), "home"
        if self.last_harvest_pos is not None:
            lx, ly = self.last_harvest_pos
            if math.hypot(self.pos_x - lx, self.pos_y - ly) >= min_dist:
                return (lx, ly), "last_flower"
        if d_home >= min_dist:
            return (self.home_x, self.home_y), "home"
        return None

    def _enter_return_home(self, now: float, target: tuple[float, float] | None = None,
                           label: str = "home") -> Action:
        if target is None:
            chosen = self._choose_return_target()
            if chosen is not None:
                target, label = chosen
            else:
                target, label = (self.home_x, self.home_y), "home"
        self.return_target = target
        self.return_anchor_label = label
        self.last_harvest_or_unstuck_at = now
        self.transition("RETURN_HOME", now)
        return Action("release")

    def stop(self, reason: str) -> Action:
        self.state = "STOPPED"
        self.reason = reason
        return Action("stop", reason)

    def transition(self, state: str, now: float):
        self.state = state
        self.state_since = now
        self.turn_progress_abs = None
        self.turn_progress_at = None
        self.wall_stuck_since = None
        if state == "SEARCH":
            self.stable = 0
            self.engagement_id = None
            self.gather_attempts = 0
            self.gather_settled = False
            self.saw_busy = False
            self.gather_f_pressed_at = None
            self.approach_best_metric = 0.0
            self.approach_best_at = None
            self.diamond_started_at = None
            self.scan_accum = 0
        elif state == "PATROL":
            self.stable = 0
            self.engagement_id = None
            self.patrol_count += 1
            self.patrol_turned = False
            self.scan_accum = 0
        elif state == "SWEEP_CLUSTER":
            self.diamond_started_at = now
            if self.cluster_stuck_since is None:
                self.cluster_stuck_since = now
            self.gather_attempts = 0
            self.saw_busy = False
            self.search_circle_lifts_done = 0
        elif state == "APPROACH":
            self.approach_best_metric = 0.0
            self.approach_best_at = now
            self.last_target_at = now
            self.last_target_was_near = False
            self.approach_blind_steps = 0
            if self.cluster_stuck_since is None:
                self.cluster_stuck_since = now
            self.gather_attempts = 0
            self.saw_busy = False
            self.search_circle_lifts_done = 0
        elif state == "GATHER":
            self.gather_settled = False
            self.saw_busy = False
            self.gather_f_pressed_at = None
            self.diamond_started_at = None
            if self.cluster_stuck_since is None:
                self.cluster_stuck_since = now
            self.search_circle_lifts_done = 0
        elif state == "GATHER_CONFIRM":
            self.saw_busy = False
            self.gather_f_pressed_at = now
        elif state == "UNSTUCK":
            self.stable = 0
            self.engagement_id = None
            self.unstuck_backstep_done = not self.unstuck_need_backstep
            self.unstuck_need_backstep = False
            self.gather_attempts = 0
            self.saw_busy = False
            self.diamond_started_at = None
            self.cluster_stuck_since = None
            self.unstuck_turned = False
            self._pending_lift_steps = 0
        elif state == "RETURN_HOME":
            self.stable = 0
            self.engagement_id = None
            self.gather_attempts = 0
            self.saw_busy = False
            self.diamond_started_at = None
            self.cluster_stuck_since = None
            self.scan_accum = 0
            self._pending_lift_steps = 0
        elif state == "EVADE":
            self.evade_turned = False
            self._pending_lift_steps = 0
        elif state == "SICKLE_OPEN":
            self.sickle_open_retries = 0
            self.sickle_next_at = now + 0.4
            self.sickle_next_retry_at = now + float(self.c.get("sickle_open_retry_seconds", 2.5))
            self._pending_lift_steps = 0
        elif state == "SICKLE_SLOT":
            self.sickle_slot_clicks = 0
            self.sickle_slot_click_at = now
            self.sickle_empty_streak = 0
            self.sickle_next_at = now + 0.5
        elif state == "SICKLE_SELECT":
            self.sickle_empty_streak = 0
            self.sickle_next_at = now + 0.55
        elif state == "SICKLE_ESC1":
            self.sickle_next_at = now + 0.50
        elif state == "SICKLE_ESC2":
            self.sickle_next_at = now + 0.50

    def _aim_delta(self, point, max_x=None) -> tuple[float, float, int, int]:
        width, height = self._frame_size()
        dx = point[0] - width * 0.5
        dy = point[1] - height * float(self.c.get("aim_y_fraction", 0.48))
        tol_x = width * float(self.c.get("aim_tolerance", 0.055))
        tol_y = height * float(self.c.get("aim_tolerance_y", 0.14))
        limit_x = int(self.c.get("max_turn_x", 450)) if max_x is None else int(max_x)
        limit_y = int(self.c.get("max_turn_y", 0))
        gain_x = float(self.c.get("mouse_gain_x", 0.36))
        gain_y = float(self.c.get("mouse_gain_y", 0.0))
        mdx = 0 if abs(dx) <= tol_x else int(max(-limit_x, min(limit_x, round(dx * gain_x))))
        if abs(dy) <= tol_y or limit_y <= 0 or gain_y <= 0:
            mdy = 0
        else:
            sign = -1 if self.c.get("invert_y", False) else 1
            mdy = int(max(-limit_y, min(limit_y, round(dy * gain_y * sign))))
        return dx, dy, mdx, mdy

    def _steer_delta(self, point, max_x=None) -> tuple[int, int] | None:
        _, _, mdx, mdy = self._aim_delta(point, max_x=max_x)
        sx_lim = int(self.c.get("max_steer_x", 150))
        if max_x is not None:
            sx_lim = min(sx_lim, int(max_x))
        sy_lim = int(self.c.get("max_steer_y", 0))
        sx = int(max(-sx_lim, min(sx_lim, mdx)))
        sy = int(max(-sy_lim, min(sy_lim, mdy))) if sy_lim > 0 else 0
        return (sx, sy) if (sx or sy) else None

    def _move_toward(self, point, now: float, pulse=None, keep_held=True,
                     max_turn_x=None, move_duration=0.0, extra_dy: int = 0) -> Action:
        width, _ = self._frame_size()
        dx, _, mdx, mdy = self._aim_delta(point, max_x=max_turn_x)
        cone = float(self.c.get("steer_cone_fraction", 0.20))
        steer_cone = width * cone
        walk_pulse = float(self.c.get("approach_pulse", 0.28)) if pulse is None else float(pulse)
        fwd = self.c.get("forward_key", "W")
        def _merge_steer(base):
            if not extra_dy:
                return base
            sx, sy = base if base is not None else (0, 0)
            return (sx, sy + int(extra_dy))
        if abs(dx) > steer_cone:
            abs_dx = abs(dx)
            if self.turn_progress_abs is None or abs_dx <= self.turn_progress_abs - 15:
                self.turn_progress_abs = abs_dx
                self.turn_progress_at = now
            stalled = (
                self.turn_progress_at is not None
                and now - self.turn_progress_at >= float(self.c.get("turn_stall_seconds", 0.9))
            )
            walk_cone = width * float(self.c.get("walk_steer_cone_fraction", 0.30))
            if abs_dx <= walk_cone or stalled:
                steer = _merge_steer(self._steer_delta(point, max_x=max_turn_x))
                if steer is not None:
                    self.last_camera_turn_at = now
                return Action("hold", fwd, walk_pulse, steer=steer, keep_held=keep_held)
            if mdx or mdy or extra_dy:
                self.last_camera_turn_at = now
                return Action("move", (mdx, mdy + int(extra_dy)), duration=float(move_duration or 0.0))
            return Action("release")
        steer = _merge_steer(self._steer_delta(point, max_x=max_turn_x))
        if steer is not None:
            self.last_camera_turn_at = now
        return Action("hold", fwd, walk_pulse, steer=steer, keep_held=keep_held)

    def _sickle_menu_step(self, obs, now: float) -> Action:
        """Авто-экипировка запасного серпа: I -> клик по слоту Серпа -> 1x F -> ESC -> ESC.

        После нажатия F игра экипирует серп (ставит зелёную «E» и меняет кнопку на «Заменить»),
        но ОСТАЁТСЯ в списке «Снаряжение > Серп». Поэтому F нажимается ровно один раз, после чего
        выполняются 1-й ESC (назад в «Снаряжение») и 2-й ESC (выход в мир) с проверкой экрана.
        """
        timeout = float(self.c.get("menu_timeout", 8.0))
        if self.state == "SICKLE_SLOT":
            timeout += float(self.c.get("sickle_slot_settle_seconds", 1.4))
        if now - self.state_since > timeout:
            return self.stop(
                f"Не удалось экипировать запасной серп за {timeout:.0f} с "
                f"(состояние {self.state}): проверьте наличие серпов и sickle_slot"
            )

        equip_open = bool(getattr(obs, "equipment", False))
        sickle_list = bool(getattr(obs, "sickle_list", False))
        sickle_avail = bool(getattr(obs, "sickle_available", False))
        world_visible = bool(getattr(obs, "world_visible", False))

        # Защита от слишком быстрых повторных нажатий, пока интерфейс игры отрисовывает переход
        if now < self.sickle_next_at:
            return Action("release")

        if self.state == "SICKLE_OPEN":
            if sickle_list:
                self.transition("SICKLE_SLOT", now)
                return Action("release")
            if equip_open:
                self.transition("SICKLE_SLOT", now)
                return Action("click", self.c.get("sickle_slot", [0.2238, 0.7333]))
            if now >= self.sickle_next_retry_at and self.sickle_open_retries < 2:
                self.sickle_open_retries += 1
                self.sickle_next_retry_at = now + float(self.c.get("sickle_open_retry_seconds", 2.5))
                return Action("tap", self.c.get("equipment_key", "I"), 0.12)
            return Action("release")

        if self.state == "SICKLE_SLOT":
            settle = float(self.c.get("sickle_slot_settle_seconds", 1.4))
            if sickle_list:
                if not sickle_avail:
                    if now - self.state_since < settle:
                        return Action("release")
                    self.sickle_empty_streak += 1
                    confirm_n = max(1, int(self.c.get("sickle_empty_confirm_frames", 3)))
                    if self.sickle_empty_streak >= confirm_n:
                        return self.stop("No spare sickles detected — запасные серпы закончились")
                    return Action("release")
                self.sickle_empty_streak = 0
                if now - self.state_since < settle:
                    return Action("release")
                # Нажимаем F ровно ОДИН раз и переходим к закрытию меню по ESC
                self.transition("SICKLE_SELECT", now)
                return Action("tap", self.c.get("equip_key", "F"))
            retry_iv = float(self.c.get("sickle_slot_retry_seconds", 2.5))
            max_retries = max(0, int(self.c.get("sickle_slot_click_max_retries", 1)))
            if (self.sickle_slot_clicks < max_retries
                    and self.sickle_slot_click_at is not None
                    and now - self.sickle_slot_click_at >= retry_iv):
                self.sickle_slot_clicks += 1
                self.sickle_slot_click_at = now
                self.sickle_next_at = now + 0.5
                return Action("click", self.c.get("sickle_slot", [0.2238, 0.7333]))
            return Action("release")

        if self.state == "SICKLE_SELECT":
            if sickle_list and not sickle_avail:
                return self.stop("No spare sickles detected — запасные серпы закончились")
            if world_visible and not equip_open and not sickle_list:
                self.missing_tool_streak = 0
                self.transition("SEARCH", now)
                return Action("release")
            if equip_open or sickle_list:
                self.transition("SICKLE_ESC1", now)
                return Action("tap", "ESC")
            return Action("release")

        if self.state == "SICKLE_ESC1":
            # Нажимаем 2-й ESC ТОЛЬКО если окно меню ещё открыто (никогда не жмём ESC в мире!)
            if world_visible and not equip_open and not sickle_list:
                self.missing_tool_streak = 0
                self.transition("SEARCH", now)
                return Action("release")
            if equip_open or sickle_list:
                self.transition("SICKLE_ESC2", now)
                return Action("tap", "ESC")
            return Action("release")

        if self.state == "SICKLE_ESC2":
            if world_visible and not equip_open and not sickle_list:
                self.missing_tool_streak = 0
                self.transition("SEARCH", now)
                return Action("release")
            if equip_open or sickle_list:
                self.sickle_next_at = now + 0.60
                return Action("tap", "ESC")
            return Action("release")

        return Action("release")

    def _check_safety(self, obs, now: float) -> Action | None:
        if self.state == "STOPPED":
            return Action("stop", self.reason)

        # Авто-смена серпа в меню «Снаряжение» управляется отдельным циклом
        if self.state in SICKLE_MENU_STATES:
            return self._sickle_menu_step(obs, now)

        # 1. Проверка критически низкого HP и удара моба (с защитой от 1-кадрового fade-out полоски HP)
        hp = getattr(obs, "health_fraction", None)
        low_hp_thr = float(self.c.get("low_health_fraction", 0.25))
        is_low_hp = getattr(obs, "health_state", "unknown") == "low" or (hp is not None and hp <= low_hp_thr)
        if is_low_hp:
            self.low_hp_streak += 1
            confirm_low = max(1, int(self.c.get("low_health_confirm_frames", 3)))
            if self.low_hp_streak >= confirm_low:
                return self.stop(f"Low health ({hp:.0%}) — mob threat" if hp is not None else "Low health — mob threat")
            return Action("release")
        self.low_hp_streak = 0

        if hp is not None and math.isfinite(hp):
            window = float(self.c.get("hp_drop_window_seconds", 6.0))
            self.hp_history = [(t, v) for t, v in self.hp_history if now - t <= window]
            peak_hp = max((v for _, v in self.hp_history), default=hp)
            confirm_drop = max(1, int(self.c.get("hp_drop_confirm_frames", 2)))

            if self.state == "EVADE":
                if self.evade_start_hp is not None and (self.evade_start_hp - hp) >= 0.04:
                    self.evade_damage_streak += 1
                    if self.evade_damage_streak >= confirm_drop:
                        return self.stop(
                            f"Sustained mob damage during evade (HP {self.evade_start_hp:.0%} -> {hp:.0%})"
                        )
                else:
                    self.evade_damage_streak = 0
                self.hp_history.append((now, hp))
            else:
                drop = peak_hp - hp
                drop_thr = float(self.c.get("hp_drop_threshold", 0.08))
                if drop >= drop_thr:
                    self.hp_drop_streak += 1
                    if self.hp_drop_streak >= confirm_drop:
                        mode = str(self.c.get("on_mob_hit", "evade_then_stop")).strip().lower()
                        evade_min_hp = float(self.c.get("evade_min_hp", 0.45))
                        evade_window = float(self.c.get("evade_window_seconds", 60.0))
                        max_evades = int(self.c.get("max_evades_per_window", 2))
                        self.evade_times = [t for t in self.evade_times if now - t <= evade_window]
                        if mode == "stop" or hp <= evade_min_hp or len(self.evade_times) >= max_evades:
                            return self.stop(
                                f"Mob damage detected (HP dropped {peak_hp:.0%} -> {hp:.0%}); stopping safely"
                            )
                        self.evade_times.append(now)
                        self.evade_start_hp = hp
                        self.evade_damage_streak = 0
                        self.hp_drop_streak = 0
                        self.hp_history = [(now, hp)]
                        self.transition("EVADE", now)
                        return Action("release")
                    return Action("release")
                self.hp_drop_streak = 0
                self.hp_history.append((now, hp))
        else:
            self.hp_drop_streak = 0
            self.evade_damage_streak = 0

        # 2. Отсутствие / поломка серпа («Нужно экипировать: Серп»)
        if getattr(obs, "missing_tool", False):
            self.missing_tool_streak += 1
            confirm = max(1, int(self.c.get("missing_tool_confirm_frames", 2)))
            if self.missing_tool_streak >= confirm:
                if bool(self.c.get("auto_equip_sickle", True)):
                    self.transition("SICKLE_OPEN", now)
                    return Action("tap", self.c.get("equipment_key", "I"), 0.12)
                return self.stop("Missing gathering tool — equip a new sickle/tool")
            return Action("release")
        self.missing_tool_streak = 0

        # 3. Защита от случайно открытого меню/инвентаря
        if getattr(obs, "equipment", False) or getattr(obs, "sickle_list", False):
            self._pending_lift_steps = 0
            if self.unknown_since is None:
                self.unknown_since = now
            if now - self.unknown_since >= float(self.c.get("unknown_timeout", 4.5)):
                return self.stop("Menu or equipment window remained open")
            return Action("release")

        # 4. Защита камеры от задирания в небо
        if getattr(obs, "sky_high", False):
            self._pending_lift_steps = 0
            self.camera_dip_px = 0
            self.unknown_since = None
            cd = float(self.c.get("sky_pitch_cooldown_seconds", 0.45))
            if now - self.sky_pitch_at >= cd:
                self.sky_pitch_at = now
                down_px = abs(int(self.c.get("sky_pitch_down_pixels", 120)))
                self.last_camera_turn_at = now
                return Action("move", (0, self._down_sign() * down_px), duration=0.14)
            return Action("release")

        # 4.5. Защита от камеры, уткнувшейся вниз в светлое мелководье/песок (Q1sB01wbg5)
        if getattr(obs, "water_floor", False) and bool(self.c.get("water_avoid_enabled", True)):
            self._pending_lift_steps = 0
            self.camera_dip_px = 0
            self.local_scan_remaining = 0
            self.unknown_since = None
            cd = float(self.c.get("sky_pitch_cooldown_seconds", 0.45))
            if now - self.water_lift_at >= cd:
                self.water_lift_at = now
                lift_px = abs(int(self.c.get("water_floor_lift_pixels", 200)))
                self.last_camera_turn_at = now
                return Action("move", (0, -self._down_sign() * lift_px), duration=0.16)
            return Action("release")

        # 4.6. Уход с водоёма (fALxAC1uz8): если стоим в воде и на берегу перед нами цветов нет — уходим обратно!
        if (bool(self.c.get("water_avoid_enabled", True))
                and getattr(obs, "in_water", False)
                and not getattr(obs, "harvest", False)
                and not getattr(obs, "busy", False)
                and getattr(obs, "flower", None) is None
                and self.state not in ("UNSTUCK", "RETURN_HOME", "EVADE", "GATHER", "GATHER_CONFIRM")):
            self.water_frames += 1
            confirm_w = max(1, int(self.c.get("water_avoid_confirm_frames", 2)))
            if self.water_frames >= confirm_w:
                self.water_frames = 0
                self.local_scan_remaining = 0
                if bool(self.c.get("return_home_enabled", True)):
                    chosen = self._choose_return_target()
                    if chosen is not None:
                        (tx, ty), label = chosen
                        return self._enter_return_home(now, target=(tx, ty), label=label)
                return self._enter_unstuck(now, ignore_seconds=4.0, run_seconds=2.4, ignore_harvest=False)
        else:
            self.water_frames = 0

        # 4.7. Упёрлись вплотную в серую скалу / гору (image-4, ZGeeWy4W9W): отлипаем назад S и уходим!
        if (bool(self.c.get("rock_wall_avoid_enabled", True))
                and getattr(obs, "rock_wall", False)
                and not getattr(obs, "harvest", False)
                and not getattr(obs, "busy", False)
                and getattr(obs, "flower", None) is None
                and self.state not in ("UNSTUCK", "EVADE", "GATHER", "GATHER_CONFIRM")):
            self.rock_wall_frames += 1
            confirm_r = max(1, int(self.c.get("rock_wall_confirm_frames", 2)))
            if self.rock_wall_frames >= confirm_r:
                self.rock_wall_frames = 0
                self.local_scan_remaining = 0
                self.camera_dip_px = 0
                self.unstuck_need_backstep = True
                return self._enter_unstuck(now, ignore_seconds=4.5, run_seconds=2.4, ignore_harvest=False)
        else:
            self.rock_wall_frames = 0

        # 4.8. Универсальный визуальный детектор «бегу вперёд, но упёрся в препятствие (гора/камень/дерево/забор)!»
        fm = getattr(obs, "frame_motion", None)
        self.last_frame_motion = fm
        fwd_key = str(self.c.get("forward_key", "W")).upper()
        if (bool(self.c.get("wall_stuck_enabled", True))
                and fm is not None
                and self.state in ("PATROL", "RETURN_HOME", "APPROACH")
                and self._held_move_key == fwd_key
                and not getattr(obs, "harvest", False)
                and not getattr(obs, "busy", False)
                and (now - self.last_camera_turn_at) >= 0.35):
            mot_thr = float(self.c.get("wall_stuck_motion_threshold", 2.2))
            if fm < mot_thr:
                if self.wall_stuck_since is None:
                    self.wall_stuck_since = now
                elif (now - self.wall_stuck_since) >= float(self.c.get("wall_stuck_seconds", 1.8)):
                    self.wall_stuck_since = None
                    self.local_scan_remaining = 0
                    self.unstuck_need_backstep = True
                    return self._enter_unstuck(now, ignore_seconds=4.5, run_seconds=2.4, ignore_harvest=False)
            else:
                self.wall_stuck_since = None
        else:
            self.wall_stuck_since = None

        # 5. Видимость игрового мира (сдвиг камеры от веток + авто-ESC при случайном диалоге с NPC!)
        if not getattr(obs, "world_visible", False):
            if self.unknown_since is None:
                self.unknown_since = now
                self.unknown_nudges = 0
                self.unknown_esc_sent = 0
            elapsed_unk = now - self.unknown_since
            timeout_unk = float(self.c.get("unknown_timeout", 9.0))
            if elapsed_unk >= timeout_unk:
                return self.stop("Game world not visible")
            if elapsed_unk >= 1.8 and self.unknown_nudges == 0:
                self.unknown_nudges = 1
                self.last_camera_turn_at = now
                return Action("move", (180, 80), duration=0.14)
            if bool(self.c.get("unknown_dialog_esc_enabled", True)):
                esc1 = float(self.c.get("unknown_dialog_esc1_seconds", 3.2))
                esc2 = float(self.c.get("unknown_dialog_esc2_seconds", 5.2))
                if elapsed_unk >= esc1 and self.unknown_esc_sent == 0:
                    self.unknown_esc_sent = 1
                    return Action("tap", "ESC")
                if elapsed_unk >= esc2 and self.unknown_esc_sent == 1:
                    self.unknown_esc_sent = 2
                    return Action("tap", "ESC")
            if elapsed_unk >= 6.8 and self.unknown_nudges == 1:
                self.unknown_nudges = 2
                self.last_camera_turn_at = now
                return Action("move", (-240, 100), duration=0.16)
            return Action("release")

        # Если мы только что закрыли случайный диалог с NPC через ESC — отворачиваемся и отбегаем от NPC!
        exited_dialog = self.unknown_esc_sent > 0
        self.unknown_since = None
        self.unknown_nudges = 0
        self.unknown_esc_sent = 0
        if exited_dialog:
            return self._enter_unstuck(now)
        return None

    def _is_close_enough_to_gather(self, target) -> bool:
        width, height = self._frame_size()
        w_frac = target.box[2] / width
        y2_frac = (target.box[1] + target.box[3]) / height
        min_w = float(self.c.get("gather_width_fraction", 0.115))
        min_y2 = float(self.c.get("gather_min_y2", 0.62))
        foot_y2 = float(self.c.get("gather_foot_y2", 0.70))
        return (w_frac >= min_w and y2_frac >= min_y2) or (y2_frac >= foot_y2 and w_frac >= min_w * 0.75)

    def _is_in_slow_zone(self, target) -> bool:
        width, height = self._frame_size()
        w_frac = target.box[2] / width
        y2_frac = (target.box[1] + target.box[3]) / height
        return (
            w_frac >= float(self.c.get("gather_slow_width_fraction", 0.085))
            or y2_frac >= float(self.c.get("gather_slow_y2", 0.56))
        )

    def _is_near_flower(self, target) -> bool:
        """Цветок достаточно близко, чтобы собрать его в первую очередь до перехода к дальним полянам."""
        if target is None:
            return False
        width, height = self._frame_size()
        w_frac = target.box[2] / width
        y2_frac = (target.box[1] + target.box[3]) / height
        return (
            y2_frac >= float(self.c.get("near_flower_min_y2", 0.44))
            or w_frac >= float(self.c.get("near_flower_min_w", 0.075))
        )

    def _enter_unstuck(self, now: float, ignore_seconds: float | None = None,
                       run_seconds: float | None = None,
                       ignore_harvest: bool = True) -> Action:
        """Уходим от забора / скалы / залипшего [F] (NPC) / недосягаемого куста: разворот ~140° + отбег.

        ignore_harvest=True ставим ТОЛЬКО когда реально не сработал [F] (NPC или багнутый куст)
        или после закрытия диалога NPC через ESC — чтобы не банить живые [F] после отхода от скалы/воды!
        """
        ig = float(self.c.get("gather_fail_ignore_seconds", 6.0)) if ignore_seconds is None else float(ignore_seconds)
        if ignore_harvest:
            self.harvest_ignore_until = now + ig
        self.diamond_ignore_until = now + ig
        self.last_harvest_or_unstuck_at = now
        self.unstuck_count += 1
        self.unstuck_run_override = run_seconds
        self.transition("UNSTUCK", now)
        return Action("release")

    def _trigger_gather_now(self, obs, now: float) -> Action:
        """Молниеносный перехват живого [F]:
        - если персонаж не бежит на зажатой W/S — жмём F СРАЗУ в этом кадре (0 мс задержки!);
        - если бежит на зажатой W — мгновенно отпускаем W и на следующем же кадре жмём F без паузы.
        """
        self.local_scan_remaining = 0
        settle = max(0.0, float(self.c.get("gather_settle_seconds", 0.0)))
        if self._held_move_key is None and settle <= 0.0:
            self.gather_settled = True
            self.gather_attempts += 1
            self.last_target_was_close = True
            key = self.c.get("harvest_key", "F")
            self.transition("GATHER_CONFIRM", now)
            return Action("tap", key)
        self.transition("GATHER", now)
        if settle <= 0.0:
            self.gather_settled = True
        return Action("release")

    def _after_successful_harvest(self, obs, now: float) -> Action:
        """После успешного сбора: НЕ отворачиваться, пока в плотной клумбе остались цветы!"""
        self.harvests += 1
        self.diamond_ignore_until = -100.0
        self.harvest_ignore_until = -100.0
        self.cluster_stuck_since = None
        self.last_harvest_or_unstuck_at = now
        self.empty_patrols = 0
        self.just_returned_home = False
        # Запоминаем точку реального цветка и мягко центрируем якорь поляны (в пределах max_drift от старта)
        self.last_harvest_pos = (self.pos_x, self.pos_y)
        nx = self.home_x + 0.12 * (self.pos_x - self.home_x)
        ny = self.home_y + 0.12 * (self.pos_y - self.home_y)
        max_drift = float(self.c.get("home_max_drift_seconds", 5.0))
        d_start = math.hypot(nx, ny)
        if d_start > max_drift > 0:
            nx = nx * (max_drift / d_start)
            ny = ny * (max_drift / d_start)
        self.home_x, self.home_y = nx, ny
        if bool(getattr(obs, "harvest", False)):
            return self._trigger_gather_now(obs, now)
        if getattr(obs, "nearest_diamond", None) is not None:
            self.local_scan_remaining = 0
            self.transition("SWEEP_CLUSTER", now)
            return Action("release")
        fl = getattr(obs, "flower", None)
        if fl is not None and self._is_near_flower(fl):
            self.local_scan_remaining = 0
            self.pending_post_action_turn = 0
            self.transition("SEARCH", now)
            return Action("release")
        # Собрали цветок — сперва делаем круг осмотра 360° вокруг себя, чтобы добрать ВСЕ ближайшие,
        # и только потом поднимаем камеру и бежим к дальним полянам без ромбиков!
        if bool(self.c.get("local_scan_after_harvest", True)):
            self.local_scan_remaining = int(self.c.get("search_scan_360_counts", 3600))
        else:
            self.local_scan_remaining = 0
        self.pending_post_action_turn = int(self.c.get("post_gather_turn_x", 260))
        self.transition("SEARCH", now)
        return Action("release")

    def step(self, obs, now: float) -> Action:
        if self.last_harvest_or_unstuck_at is None:
            self.last_harvest_or_unstuck_at = now

        guard = self._check_safety(obs, now)
        if guard is not None:
            return guard

        # ── EVADE: разворот и отбег от ударившего моба ─────────────────────
        if self.state == "EVADE":
            if not self.evade_turned:
                self.evade_turned = True
                turn_px = int(self.c.get("evade_turn_pixels", 1100))
                self.last_camera_turn_at = now
                return Action("move", (turn_px, 0), duration=0.18)
            run_s = float(self.c.get("evade_run_seconds", 2.2))
            if now - self.state_since < run_s:
                return Action("hold", self.c.get("forward_key", "W"), 0.35, keep_held=True)
            if getattr(obs, "health_fraction", None) is not None:
                self.hp_history = [(now, obs.health_fraction)]
            self.evade_start_hp = None
            self.transition("SEARCH", now)
            return Action("release")

        # ── UNSTUCK: разворот прочь от забора / скалы / залипшего [F] + отбег (если далеко — в сторону дома!) ──
        if self.state == "UNSTUCK":
            if bool(getattr(obs, "busy", False)):
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            # Если UNSTUCK был НЕ от сломанного [F]/NPC (harvest не в бане!) и прямо перед нами
            # появился настоящий цветок с [F] (не в воде и не на скале) — сразу собираем его!
            if (bool(getattr(obs, "harvest", False))
                    and now >= self.harvest_ignore_until
                    and not getattr(obs, "rock_wall", False)
                    and not getattr(obs, "in_water", False)):
                self.unstuck_run_override = None
                return self._trigger_gather_now(obs, now)
            if not self.unstuck_backstep_done:
                self.unstuck_backstep_done = True
                back_s = max(0.20, float(self.c.get("unstuck_backstep_seconds", 0.45)))
                return Action("hold", self.c.get("backward_key", "S"), back_s, keep_held=False)
            rest = self._restore_camera_dip(now)
            if rest is not None:
                return rest
            if not self.unstuck_turned:
                self.unstuck_turned = True
                sign = 1 if (self.unstuck_count % 2 == 1) else -1
                chosen = self._choose_return_target() if bool(self.c.get("return_home_enabled", True)) else None
                if chosen is not None:
                    (tx, ty), _ = chosen
                    _, _, base_turn = self._angle_and_turn_to(tx, ty)
                    # Обходим препятствие под углом ~30° в сторону родной поляны/последнего цветка
                    offset = sign * int(round(self._counts_per_360() / 12.0))
                    half_circle = int(round(self._counts_per_360() * 0.5))
                    turn_px = base_turn + offset
                    if turn_px > half_circle:
                        turn_px -= int(round(self._counts_per_360()))
                    elif turn_px < -half_circle:
                        turn_px += int(round(self._counts_per_360()))
                    if abs(turn_px) < 400:
                        turn_px = sign * abs(int(self.c.get("unstuck_turn_pixels", 1250)))
                else:
                    turn_px = sign * abs(int(self.c.get("unstuck_turn_pixels", 1250)))
                self.last_camera_turn_at = now
                return Action("move", (turn_px, 0), duration=0.20)
            run_s = (
                float(self.unstuck_run_override)
                if self.unstuck_run_override is not None
                else float(self.c.get("unstuck_run_seconds", 2.4))
            )
            if now - self.state_since < run_s:
                return Action("hold", self.c.get("forward_key", "W"), 0.40, keep_held=True)
            self.unstuck_run_override = None
            self.next_scan = now + 0.15
            self.transition("SEARCH", now)
            return Action("release")

        flower = getattr(obs, "flower", None)
        nearest_diamond = getattr(obs, "nearest_diamond", None)
        diamonds_usable = nearest_diamond is not None and now >= self.diamond_ignore_until
        harvest_prompt = bool(getattr(obs, "harvest", False))
        harvest_usable = harvest_prompt and now >= self.harvest_ignore_until
        busy = bool(getattr(obs, "busy", False))

        # ── RETURN_HOME: возврат в обратном направлении к поляне / последнему цветку ──
        if self.state == "RETURN_HOME":
            if busy:
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            if harvest_usable:
                return self._trigger_gather_now(obs, now)
            if diamonds_usable:
                self.transition("SWEEP_CLUSTER", now)
                return Action("release")
            if flower is not None:
                self.transition("APPROACH", now)
                self.engagement_id = obs.target_id
                return Action("release")
            rest = self._restore_camera_dip(now)
            if rest is not None:
                return rest
            tx, ty = self.return_target if self.return_target is not None else (self.home_x, self.home_y)
            dist, delta, turn_px = self._angle_and_turn_to(tx, ty)
            arrive_dist = float(self.c.get("return_arrive_distance_seconds", 1.6))
            max_ret_s = float(self.c.get("return_max_seconds", 10.0))
            if dist <= arrive_dist or (now - self.state_since) >= max_ret_s:
                self.empty_patrols = 0
                self.just_returned_home = True
                self.last_harvest_or_unstuck_at = now
                self.next_scan = now + 0.15
                self.transition("SEARCH", now)
                return Action("release")
            if abs(delta) > 0.35:
                max_step = max(180, int(self.c.get("return_turn_max_step", 600)))
                step_px = int(max(-max_step, min(max_step, turn_px)))
                if step_px == 0:
                    step_px = max_step if delta >= 0 else -max_step
                self.last_camera_turn_at = now
                return Action("move", (step_px, 0), duration=0.18)
            steer = None
            if abs(delta) > 0.10:
                sx_lim = int(self.c.get("max_steer_x", 150))
                sx = int(max(-sx_lim, min(sx_lim, turn_px)))
                if sx:
                    steer = (sx, 0)
                    self.last_camera_turn_at = now
            pulse_s = float(self.c.get("return_pulse_seconds", 0.20))
            return Action("hold", self.c.get("forward_key", "W"), pulse_s, steer=steer, keep_held=True)

        # Глобальное антизастревание: если слишком долго нет ни одного сбора — возвращаемся к поляне или уходим!
        global_stuck_s = float(self.c.get("global_stuck_seconds", 45.0))
        if (global_stuck_s > 0
                and self.state not in ("GATHER", "GATHER_CONFIRM")
                and not busy
                and (now - self.last_harvest_or_unstuck_at) >= global_stuck_s):
            if bool(self.c.get("return_home_enabled", True)):
                chosen = self._choose_return_target()
                if chosen is not None:
                    (tx, ty), label = chosen
                    return self._enter_return_home(now, target=(tx, ty), label=label)
            return self._enter_unstuck(
                now,
                run_seconds=max(2.8, float(self.c.get("unstuck_run_seconds", 2.4))),
                ignore_harvest=False,
            )

        # ── GATHER_CONFIRM: ждём [F] Отмена и его исчезновение ─────────────
        if self.state == "GATHER_CONFIRM":
            if busy:
                self.saw_busy = True
                return Action("release")
            if self.saw_busy:
                return self._after_successful_harvest(obs, now)
            elapsed = now - (self.gather_f_pressed_at if self.gather_f_pressed_at is not None else self.state_since)
            no_busy_timeout = float(self.c.get("gather_no_busy_timeout", 3.5))
            total_timeout = float(self.c.get("gather_timeout", 14.0))
            if elapsed >= total_timeout or elapsed >= no_busy_timeout:
                if (bool(self.c.get("confirm_on_disappear", True))
                        and self.last_target_was_close
                        and flower is None and not harvest_prompt and not diamonds_usable):
                    return self._after_successful_harvest(obs, now)
                max_attempts = int(self.c.get("max_gather_attempts", 3))
                if self.gather_attempts < max_attempts and (harvest_usable or diamonds_usable or flower is not None):
                    if harvest_usable:
                        return self._trigger_gather_now(obs, now)
                    if diamonds_usable:
                        self.transition("SWEEP_CLUSTER", now)
                        return Action("release")
                    self.transition("GATHER", now)
                    nudge = float(self.c.get("gather_nudge_step", 0.14))
                    return Action("hold", self.c.get("forward_key", "W"), nudge, keep_held=False)
                # 3 попытки [F] не запустили сбор (NPC / недосягаемый куст) — разворот + отбег с игнором [F]!
                return self._enter_unstuck(now, ignore_harvest=True)
            return Action("release")

        # ── GATHER: пауза стабилизации (если задана) + ОДНОКРАТНОЕ нажатие F ──
        if self.state == "GATHER":
            if busy:
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            settle = max(0.0, float(self.c.get("gather_settle_seconds", 0.0)))
            if not self.gather_settled and settle > 0.0 and (now - self.state_since) < settle:
                self.gather_settled = True
                return Action("release")
            self.gather_settled = True
            self.gather_attempts += 1
            self.last_target_was_close = bool(
                harvest_prompt or (flower is not None and self._is_close_enough_to_gather(flower))
            )
            key = self.c.get("harvest_key", "F")
            self.transition("GATHER_CONFIRM", now)
            return Action("tap", key)

        # ── SWEEP_CLUSTER: методичная зачистка плотной клумбы по ромбикам ◆ ─
        if self.state == "SWEEP_CLUSTER":
            if busy:
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            if harvest_usable:
                return self._trigger_gather_now(obs, now)
            cluster_stuck_s = float(self.c.get("cluster_stuck_seconds", 12.0))
            if (cluster_stuck_s > 0
                    and self.cluster_stuck_since is not None
                    and (now - self.cluster_stuck_since) >= cluster_stuck_s):
                # Не смогли собрать ни одного цветка в клумбе за 12 с (упёрлись в забор/куст) — уходим!
                return self._enter_unstuck(now, ignore_harvest=False)
            if not diamonds_usable:
                # Все ромбики вблизи собраны — проверяем, есть ли ещё клумба, иначе ищем дальше
                self.transition("SEARCH", now)
                return Action("release")
            stuck_s = float(self.c.get("diamond_stuck_seconds", 4.2))
            if self.diamond_started_at is not None and (now - self.diamond_started_at) >= stuck_s:
                # Ромбик недосягаем (например, за забором/камнем) — разворачиваемся и отходим
                return self._enter_unstuck(now, ignore_seconds=4.5, run_seconds=1.8, ignore_harvest=False)
            _, height = self._frame_size()
            pt = (nearest_diamond[0], nearest_diamond[1])
            very_close = pt[1] >= height * 0.58
            pulse = float(self.c.get("diamond_close_pulse", 0.11)) if very_close else float(
                self.c.get("diamond_step_pulse", 0.16)
            )
            return self._move_toward(
                pt, now,
                pulse=pulse,
                keep_held=False,
                max_turn_x=int(self.c.get("diamond_max_turn_x", 170)),
                move_duration=0.12,
                extra_dy=self._take_dip_dy(),
            )

        # ── APPROACH: бодрый подход к дальней/средней клумбе ───────────────
        if self.state == "APPROACH":
            if busy:
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            if harvest_usable:
                return self._trigger_gather_now(obs, now)
            cluster_stuck_s = float(self.c.get("cluster_stuck_seconds", 12.0))
            if (cluster_stuck_s > 0
                    and self.cluster_stuck_since is not None
                    and (now - self.cluster_stuck_since) >= cluster_stuck_s):
                return self._enter_unstuck(now, ignore_harvest=False)
            if diamonds_usable:
                # Подошли к клумбе — загорелись белые ромбики ◆! Переходим в точную зачистку клумбы.
                self.transition("SWEEP_CLUSTER", now)
                return Action("release")
            if flower is not None:
                if (self.engagement_id is not None
                        and obs.target_id is not None
                        and obs.target_id != self.engagement_id
                        and (now - self.last_camera_turn_at) <= 2.2):
                    self.engagement_id = obs.target_id
                self.last_target_at = now
                self.approach_blind_steps = 0
                width, height = self._frame_size()
                w_frac = flower.box[2] / width
                y2_frac = (flower.box[1] + flower.box[3]) / height
                metric = max(w_frac, y2_frac * 0.40)
                if metric >= self.approach_best_metric + 0.008:
                    self.approach_best_metric = metric
                    self.approach_best_at = now
                in_slow = self._is_in_slow_zone(flower)
                if in_slow:
                    self.last_target_was_near = True
                if self._is_close_enough_to_gather(flower):
                    self.transition("GATHER", now)
                    return Action("release")
                no_prog = float(self.c.get("approach_no_progress_seconds", 7.5))
                timeout = float(self.c.get("approach_timeout", 16.0))
                if (now - self.state_since) >= timeout or (
                    self.approach_best_at is not None and (now - self.approach_best_at) >= no_prog
                ):
                    return self._enter_unstuck(now, ignore_seconds=4.5, run_seconds=1.8, ignore_harvest=False)
                if not in_slow:
                    far_turn = int(self.c.get("far_approach_max_turn_x", 160))
                    return self._move_toward(
                        flower.center, now,
                        pulse=float(self.c.get("approach_pulse", 0.18)),
                        keep_held=True,
                        max_turn_x=far_turn,
                        move_duration=0.14,
                    )
                mid_turn = int(self.c.get("approach_max_turn_x", 220))
                return self._move_toward(
                    flower.center, now,
                    pulse=float(self.c.get("approach_close_pulse", 0.14)),
                    keep_held=False,
                    max_turn_x=mid_turn,
                    extra_dy=self._take_dip_dy(),
                )
            # Цветок временно пропал (часто скрылся прямо за спиной персонажа!):
            # 1) сначала опускаем камеру вниз, чтобы заглянуть поверх персонажа прямо к ногам;
            # 2) если цветок уже был близко — делаем 1–2 коротких дошага вперёд до [F]/◆, не сбрасываясь в SEARCH!
            grace = float(self.c.get("approach_grace_seconds", 2.6))
            if now - self.last_target_at <= grace:
                dip_dy = self._take_dip_dy()
                if dip_dy:
                    self.last_camera_turn_at = now
                    return Action("move", (0, dip_dy), duration=0.14)
                max_blind = max(0, int(self.c.get("approach_blind_steps", 2)))
                if self.last_target_was_near and self.approach_blind_steps < max_blind:
                    self.approach_blind_steps += 1
                    step_pulse = float(self.c.get("approach_blind_step_pulse", 0.22))
                    return Action("hold", self.c.get("forward_key", "W"), step_pulse, keep_held=False)
                return Action("release")
            self.transition("SEARCH", now)
            return Action("release")

        # ── PATROL: «прошёл -> поискал» (бег короткими импульсами с осмотром КАЖДОГО кадра!) ──
        if self.state == "PATROL":
            if busy:
                self.transition("GATHER_CONFIRM", now)
                self.saw_busy = True
                return Action("release")
            if harvest_usable:
                return self._trigger_gather_now(obs, now)
            if diamonds_usable:
                self.transition("SWEEP_CLUSTER", now)
                return Action("release")
            if flower is not None:
                self.transition("APPROACH", now)
                self.engagement_id = obs.target_id
                return Action("release")
            rest = self._restore_camera_dip(now)
            if rest is not None:
                return rest
            # После возврата домой поворачиваем на новый сектор (~105°), чтобы не идти снова в тот же тупик
            if not self.patrol_turned:
                if self.just_returned_home:
                    self.just_returned_home = False
                    self.patrol_turned = True
                    sector_turn = abs(int(self.c.get("patrol_sector_turn_pixels", 1050)))
                    sign = 1 if (self.patrol_count % 2 == 0) else -1
                    self.last_camera_turn_at = now
                    return Action("move", (sign * sector_turn, 0), duration=0.20)
                # Лёгкое чередующееся изменение курса между перебегами, чтобы обходить поляну широко
                jitter = int(self.c.get("patrol_turn_jitter", 280))
                if jitter > 0 and self.patrol_count > 1:
                    self.patrol_turned = True
                    sign = 1 if (self.patrol_count % 2 == 0) else -1
                    self.last_camera_turn_at = now
                    return Action("move", (sign * jitter, 0), duration=0.16)
            self.patrol_turned = True
            leash = float(self.c.get("max_leash_seconds", 9.0))
            if bool(self.c.get("return_home_enabled", True)) and self.distance_from_home() >= leash:
                self.empty_patrols += 1
                self.next_scan = now + 0.15
                self.transition("SEARCH", now)
                return Action("release")
            run_s = float(self.c.get("patrol_run_seconds", 2.4))
            if now - self.state_since < run_s:
                pulse_s = float(self.c.get("patrol_pulse_seconds", 0.20))
                return Action("hold", self.c.get("forward_key", "W"), pulse_s, keep_held=True)
            # Пробежали участок — останавливаемся и осматриваемся на 360°!
            self.empty_patrols += 1
            self.next_scan = now + 0.15
            self.transition("SEARCH", now)
            return Action("release")

        # ── SEARCH: осмотр 360° -> переход в PATROL, если пусто ────────────
        if busy:
            self.transition("GATHER_CONFIRM", now)
            self.saw_busy = True
            return Action("release")

        if harvest_usable:
            return self._trigger_gather_now(obs, now)

        if diamonds_usable:
            self.local_scan_remaining = 0
            self.transition("SWEEP_CLUSTER", now)
            return Action("release")

        if self._pending_lift_steps > 0:
            max_up = int(self.c.get("max_upward_pitch_pixels", 260))
            if self.upward_pitch_accum >= max_up or flower is not None:
                self._pending_lift_steps = 0
            else:
                self._pending_lift_steps -= 1
                self.last_camera_turn_at = now
                return Action("move", (0, -abs(self._pending_lift_per_step)), duration=0.10)

        if self.pending_post_action_turn:
            turn = self.pending_post_action_turn
            self.pending_post_action_turn = 0
            if self.local_scan_remaining > 0:
                self.local_scan_remaining = max(0, self.local_scan_remaining - abs(turn))
            self.next_scan = now + float(self.c.get("search_scan_interval", 0.75))
            self.last_camera_turn_at = now
            return Action("move", (turn, 0), duration=float(self.c.get("scan_move_duration", 0.20)))

        # Во время ближнего пост-сборного круга (local_scan_remaining > 0) берём сперва ВСЕ ближайшие
        # цветы (и [F]/◆ выше), и только досмотрев 360° вокруг себя, переходим к дальним полянам!
        if flower is not None and (self.local_scan_remaining <= 0 or self._is_near_flower(flower)):
            self.local_scan_remaining = 0
            self.search_circle_lifts_done = 0
            self.stable += 1
            if self.stable >= max(1, int(self.c.get("stable_frames", 2))):
                self.transition("APPROACH", now)
                self.engagement_id = obs.target_id
                if self._is_close_enough_to_gather(flower):
                    self.transition("GATHER", now)
                return Action("release")
            return Action("release")

        self.stable = 0

        # Вышли из клумбы (и ближний круг 360° завершён) — возвращаем камеру в исходное положение!
        restore_delay = float(self.c.get("camera_dip_restore_in_search_seconds", 0.9))
        if (self.camera_dip_px > 0
                and self.local_scan_remaining <= 0
                and (now - self.state_since) >= restore_delay):
            rest = self._restore_camera_dip(now)
            if rest is not None:
                return rest

        scan_interval = float(self.c.get("search_scan_interval", 0.75))
        if now >= self.next_scan:
            step = int(self.c.get("scan_step", 460)) * int(self.c.get("scan_direction", 1))
            self.next_scan = now + scan_interval
            if self.local_scan_remaining > 0:
                self.local_scan_remaining = max(0, self.local_scan_remaining - abs(step))
                # Завершив ближний круг 360° без новых ближайших цветов, сначала восстанавливаем камеру
                # и проверяем дальние цветы — не уходя раньше времени в PATROL!
                if self.local_scan_remaining == 0:
                    self.scan_accum = 0
                    rest = self._restore_camera_dip(now)
                    if rest is not None:
                        return rest
                self.last_camera_turn_at = now
                return Action("move", (step, 0), duration=float(self.c.get("scan_move_duration", 0.20)))
            self.scan_accum += abs(step)
            full_circle = int(self.c.get("search_scan_360_counts", 3600))
            if self.scan_accum >= full_circle:
                self.scan_accum = 0
                max_lifts = int(self.c.get("search_circle_lift_max", 1))
                max_up = int(self.c.get("max_upward_pitch_pixels", 260))
                if (bool(self.c.get("search_circle_lift", True))
                        and self.search_circle_lifts_done < max_lifts
                        and self.upward_pitch_accum < max_up):
                    self.search_circle_lifts_done += 1
                    total_px = abs(int(self.c.get("camera_lift_pixels", 90)))
                    steps = max(1, int(self.c.get("camera_lift_steps", 4)))
                    self._pending_lift_per_step = max(1, round(total_px / steps))
                    self._pending_lift_steps = steps
                if bool(self.c.get("return_home_enabled", True)):
                    leash = float(self.c.get("max_leash_seconds", 9.0))
                    empty_thr = max(1, int(self.c.get("return_after_empty_patrols", 1)))
                    chosen = self._choose_return_target()
                    if self.distance_from_home() >= leash:
                        return self._enter_return_home(now, target=(self.home_x, self.home_y), label="home")
                    if self.empty_patrols >= empty_thr and chosen is not None:
                        (tx, ty), label = chosen
                        return self._enter_return_home(now, target=(tx, ty), label=label)
                if bool(self.c.get("patrol_after_full_circle", True)):
                    self.transition("PATROL", now)
                    return Action("release")
            self.last_camera_turn_at = now
            return Action("move", (step, 0), duration=float(self.c.get("scan_move_duration", 0.20)))

        return Action("release")
