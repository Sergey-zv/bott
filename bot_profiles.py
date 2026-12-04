"""Реестр режимов фарма (Кости, Лесоруб, Сборщик цветов) и слияние их конфигов."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass


@dataclass(frozen=True)
class BotProfile:
    key: str
    menu_number: str
    title: str
    description: str
    implemented: bool = True
    stub_message: str = ""


PROFILES: dict[str, BotProfile] = {
    "bones": BotProfile(
        key="bones",
        menu_number="1",
        title="Кости",
        description="Фарм черепах (бой, разделка туш, смена ножа)",
        implemented=True,
    ),
    "lumberjack": BotProfile(
        key="lumberjack",
        menu_number="2",
        title="Лесоруб",
        description="Рубка деревьев (в разработке — заглушка)",
        implemented=False,
        stub_message=(
            "Режим «Лесоруб» пока находится в разработке (заглушка).\n"
            "Выберите «1. Кости» или «3. Сборщик цветов»."
        ),
    ),
    "flowers": BotProfile(
        key="flowers",
        menu_number="3",
        title="Сборщик цветов",
        description="Поиск клумб, зачистка по ромбикам и [F], авто-смена серпа и защита HP",
        implemented=True,
    ),
}

_ALIASES: dict[str, str] = {
    "1": "bones",
    "bones": "bones",
    "bone": "bones",
    "turtle": "bones",
    "turtles": "bones",
    "кости": "bones",
    "черепахи": "bones",
    "2": "lumberjack",
    "lumberjack": "lumberjack",
    "wood": "lumberjack",
    "tree": "lumberjack",
    "trees": "lumberjack",
    "лесоруб": "lumberjack",
    "дерево": "lumberjack",
    "деревья": "lumberjack",
    "3": "flowers",
    "flower": "flowers",
    "flowers": "flowers",
    "herb": "flowers",
    "herbs": "flowers",
    "цветы": "flowers",
    "сборщик цветов": "flowers",
}


DEFAULT_FLOWER_CONFIG: dict = {
    "yolo": {
        "weights": "models/flowers.pt",
        "confidence": 0.24,
        "iou": 0.50,
        "imgsz": 640,
        "device": "auto",
        "max_det": 16,
        "normalize_lighting": True,
        "half": True,
        "class_names": ["flower"],
    },
    # Гибридное зрение: если models/flowers.pt ещё не обучена, работает на встроенном детекторе
    # клумб (фиолетовые/жёлтые/белые-на-зелёном) + белые ромбики ◆ + универсальный шаблон [F].
    # Если models/flowers.pt обучена, YOLO используется как основной детектор клумб, а цветные
    # клумбы и ромбики ◆ дополняют его на плотных полянах.
    "allow_color_fallback": True,
    "use_color_patches_with_yolo": False,
    "use_vivid_distant_flowers_with_yolo": True,
    "filter_water_and_glare": True,
    "detect_diamonds": True,
    "water_avoid_enabled": True,
    "water_avoid_confirm_frames": 2,
    "water_floor_lift_pixels": 200,
    "rock_wall_avoid_enabled": True,
    "rock_wall_confirm_frames": 2,
    "wall_stuck_enabled": True,
    "wall_stuck_motion_threshold": 2.2,
    "wall_stuck_seconds": 1.8,
    "unstuck_backstep_seconds": 0.45,
    "local_scan_after_harvest": True,
    "near_flower_min_y2": 0.44,
    "near_flower_min_w": 0.075,
    "source_dir": "flower_shots",
    "annotations_file": "annotations_flowers.json",
    "assets_dir": "assets/flowers",
    "exit_guard_enabled": False,
    # Пороги UI-шаблонов цветов и серпа (откалиброваны на 31 реальном скриншоте 1920x1080 -> 1280x720)
    "key_f_threshold": 0.68,
    "key_f_min_dark": 0.45,
    "cancel_word_threshold": 0.56,
    "prompt_threshold": 0.48,
    "busy_threshold": 0.46,
    "missing_tool_threshold": 0.56,
    "missing_tool_icon_threshold": 0.72,
    "missing_tool_confirm_frames": 2,
    "sickle_list_threshold": 0.65,
    "sickle_available_threshold": 0.50,
    "sickle_empty_threshold": 0.58,
    "stable_frames": 2,
    "targeting": {
        "memory_seconds": 2.4,
        "association_distance": 0.22,
        "max_scale_ratio": 4.5,
    },
    # Авто-экипировка запасного серпа (Снаряжение -> слот Серп -> F Экипировать -> Esc)
    "auto_equip_sickle": True,
    "equipment_key": "I",
    "equip_key": "F",
    "sickle_slot": [0.2238, 0.7333],
    "menu_timeout": 8.0,
    "sickle_open_retry_seconds": 2.5,
    "sickle_slot_settle_seconds": 1.4,
    "sickle_slot_retry_seconds": 2.5,
    "sickle_slot_click_max_retries": 1,
    "sickle_empty_confirm_frames": 3,
    # Подход к клумбе и зачистка по ромбикам ◆ («квадратикам»)
    "far_approach_max_turn_x": 160,
    "approach_max_turn_x": 220,
    "diamond_max_turn_x": 170,
    "diamond_step_pulse": 0.16,
    "diamond_close_pulse": 0.11,
    "diamond_stuck_seconds": 4.2,
    # Навигация (одометрия курса/позиции) и возврат в обратном направлении, когда нет цветов
    "return_home_enabled": True,
    "return_min_distance_seconds": 3.0,
    "return_arrive_distance_seconds": 1.6,
    "max_leash_seconds": 9.0,
    "return_after_empty_patrols": 1,
    "return_max_seconds": 10.0,
    "return_turn_max_step": 600,
    "return_pulse_seconds": 0.20,
    "home_max_drift_seconds": 5.0,
    "patrol_sector_turn_pixels": 1050,
    # Антизастревание (заборы, NPC с [F], недосягаемые кусты)
    "gather_fail_ignore_seconds": 6.0,
    "cluster_stuck_seconds": 12.0,
    "global_stuck_seconds": 45.0,
    "unstuck_turn_pixels": 1250,
    "unstuck_run_seconds": 2.4,
    "steer_cone_fraction": 0.20,
    "walk_steer_cone_fraction": 0.30,
    "turn_stall_seconds": 0.9,
    "approach_pulse": 0.18,
    "approach_close_pulse": 0.14,
    "approach_grace_seconds": 2.6,
    "approach_blind_steps": 2,
    "approach_blind_step_pulse": 0.22,
    "approach_timeout": 16.0,
    "approach_no_progress_seconds": 7.5,
    # Обзорный наклон камеры вниз при подходе/сборе клумбы и точный возврат в исходное положение
    "camera_dip_enabled": True,
    "camera_dip_pixels": 160,
    "camera_dip_step_pixels": 160,
    "camera_dip_restore_in_search_seconds": 0.9,
    "gather_slow_width_fraction": 0.085,
    "gather_slow_y2": 0.56,
    "gather_width_fraction": 0.115,
    "gather_min_y2": 0.62,
    "gather_foot_y2": 0.70,
    # Сбор цветка (нажать F один раз -> дождаться «[F] Отмена» -> дождаться завершения)
    "harvest_key": "F",
    "gather_settle_seconds": 0.0,
    "gather_timeout": 14.0,
    "gather_no_busy_timeout": 3.5,
    "max_gather_attempts": 3,
    "confirm_on_disappear": True,
    "gather_nudge_step": 0.14,
    "post_gather_turn_x": 260,
    "turn_away_step": 460,
    # Поиск и цикл «прошёл -> поискал -> подошёл -> всё собрал -> по новой»
    "scan_step": 460,
    "search_scan_interval": 0.75,
    "scan_move_duration": 0.20,
    "scan_direction": 1,
    "search_scan_360_counts": 3600,
    "patrol_after_full_circle": True,
    "patrol_run_seconds": 2.4,
    "patrol_pulse_seconds": 0.20,
    "patrol_turn_jitter": 280,
    "search_circle_lift": True,
    "search_circle_lift_max": 1,
    "camera_lift_pixels": 90,
    "camera_lift_steps": 4,
    "sky_pitch_down_pixels": 120,
    "sky_pitch_cooldown_seconds": 0.45,
    "max_upward_pitch_pixels": 260,
    # Защита от мобов по HP (с подтверждением по кадрам от однокадрового fade-out полоски HP)
    "low_health_fraction": 0.25,
    "low_health_confirm_frames": 3,
    "on_mob_hit": "evade_then_stop",  # "evade_then_stop" или "stop"
    "hp_drop_threshold": 0.08,
    "hp_drop_confirm_frames": 2,
    "hp_drop_window_seconds": 6.0,
    "evade_min_hp": 0.45,
    "evade_turn_pixels": 1100,
    "evade_run_seconds": 2.2,
    "max_evades_per_window": 2,
    "evade_window_seconds": 60.0,
    # Общие лимиты безопасности и автовыход из случайного диалога с NPC
    "unknown_timeout": 9.0,
    "unknown_dialog_esc_enabled": True,
    "unknown_dialog_esc1_seconds": 3.2,
    "unknown_dialog_esc2_seconds": 5.2,
    "max_without_harvest_seconds": 900,
    "max_session_minutes": 9000,
}


def normalize_bot_profile(raw: str | None) -> str:
    if raw is None:
        return "bones"
    key = str(raw).strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    valid = ", ".join(PROFILES.keys())
    raise ValueError(f"Неизвестный режим бота: {raw!r}. Доступно: {valid}")


def get_profile(raw: str | None) -> BotProfile:
    return PROFILES[normalize_bot_profile(raw)]


def _deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def merge_flower_config(root_config: dict) -> dict:
    """Собрать полный рабочий конфиг для Сборщика цветов поверх config.json.

    Наследует аппаратные/игровые параметры из config.json (window_title, mouse_gain_x,
    analysis_width, клавиши движения, equipment_key, equip_key, yolo.device/half),
    не меняя сам config.json.
    """
    inherited_keys = (
        "window_title",
        "analysis_width",
        "max_frame_age_seconds",
        "ui_threshold",
        "mouse_gain_x",
        "mouse_gain_y",
        "max_turn_x",
        "max_turn_y",
        "max_steer_x",
        "max_steer_y",
        "mouse_micro_step",
        "mouse_step_delay",
        "invert_y",
        "aim_tolerance",
        "aim_tolerance_y",
        "aim_y_fraction",
        "forward_key",
        "backward_key",
        "harvest_key",
        "equipment_key",
        "equip_key",
        "allow_control",
        "calibration_confirmed",
        "max_session_minutes",
    )
    merged = deepcopy(DEFAULT_FLOWER_CONFIG)
    for key in inherited_keys:
        if key in root_config:
            merged[key] = deepcopy(root_config[key])
    root_yolo = root_config.get("yolo") or {}
    for ykey in ("device", "half", "normalize_lighting"):
        if ykey in root_yolo:
            merged["yolo"][ykey] = deepcopy(root_yolo[ykey])
    user_flowers = root_config.get("flowers") or {}
    if isinstance(user_flowers, dict):
        merged = _deep_merge(merged, user_flowers)
    return merged


def format_menu_text() -> str:
    lines = [
        "==================================================",
        "  ВЫБОР БОТА ДЛЯ ФАРМА (ArcheAge Chronicles)",
        "==================================================",
    ]
    for profile in PROFILES.values():
        lines.append(f"  {profile.menu_number}. {profile.title:<15} — {profile.description}")
    lines.extend([
        "  0. Выход",
        "==================================================",
        "  В боте: F8 старт/продолжить, F9 пауза (x2 меню), F10 меню",
        "==================================================",
    ])
    return "\n".join(lines)


def choose_bot_profile(input_fn=input, output_fn=print) -> str | None:
    """Интерактивное консольное меню выбора бота. Возвращает key или None при выходе."""
    while True:
        output_fn("")
        output_fn(format_menu_text())
        try:
            choice = input_fn("Выберите режим (1/2/3, 0 — выход): ").strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if choice in ("0", "q", "exit", "выход"):
            return None
        try:
            profile = get_profile(choice)
        except ValueError:
            output_fn(f"[!] Неверный выбор: {choice!r}. Введите 1, 2, 3 или 0.")
            continue
        if not profile.implemented:
            output_fn("")
            output_fn(f"[i] {profile.stub_message}")
            continue
        return profile.key


class HotkeyController:
    """Антидребезг и логика переключения режимов по горячим клавишам F8 / F9 / F10.

    - F10 (в любой момент)                -> немедленный выход из текущего бота в меню выбора.
    - F9, если бот уже на паузе / не начат -> выход из текущего бота в меню выбора.
    - F9 во время активной работы         -> пауза (удержание клавиши не вызывает выход);
                                             повторное нажатие F9 после отпускания -> выход в меню.
    - F8 в сфокусированном окне игры      -> старт / продолжить.
    """

    def __init__(self, f9_double_min_gap: float = 0.25,
                 initial_f9: bool = False, initial_f10: bool = False):
        self.f9_double_min_gap = float(f9_double_min_gap)
        self._f8_prev = False
        self._f9_prev = bool(initial_f9)
        self._f10_prev = bool(initial_f10)
        self._paused_at = -100.0

    def update(self, *, f8: bool, f9: bool, f10: bool, focused: bool,
               started: bool, paused: bool, now: float) -> str | None:
        """Вернуть событие: 'exit_f10', 'exit_f9', 'pause', 'pause_unfocused', 'resume' или None."""
        f8_edge = bool(f8) and not self._f8_prev
        f9_edge = bool(f9) and not self._f9_prev
        f10_edge = bool(f10) and not self._f10_prev
        self._f8_prev = bool(f8)
        self._f9_prev = bool(f9)
        self._f10_prev = bool(f10)

        if f10_edge:
            return "exit_f10"

        if f9_edge:
            # Если бот ещё не запускался по F8 или уже стоит на паузе — выходим в меню выбора бота
            if (not started) or (paused and (now - self._paused_at) >= self.f9_double_min_gap):
                return "exit_f9"
            self._paused_at = now
            return "pause"

        if not focused and not paused:
            self._paused_at = now
            return "pause_unfocused"

        if f8_edge and focused:
            return "resume"

        return None

