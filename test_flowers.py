"""Тесты мульти-режимного меню (Кости / Лесоруб / Сборщик цветов) и Сборщика цветов v2."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from bot_profiles import (
    DEFAULT_FLOWER_CONFIG,
    PROFILES,
    HotkeyController,
    choose_bot_profile,
    get_profile,
    merge_flower_config,
    normalize_bot_profile,
)
from controller import Action
from flower_controller import FlowerController
from flower_dataset import build_flower_dataset, load_flower_annotations
from flower_vision import (
    FlowerModelNotReadyError,
    FlowerObservation,
    FlowerVision,
    FlowerYoloDetector,
    annotate_flower,
)
from vision import ROOT, Detection


def flower_cfg(**overrides):
    base = merge_flower_config({
        "window_title": "ArcheAge Chronicles",
        "analysis_width": 1280,
        "mouse_gain_x": 0.36,
        "harvest_key": "F",
        "equipment_key": "I",
        "equip_key": "F",
        "forward_key": "W",
        "backward_key": "S",
        "allow_control": True,
        "calibration_confirmed": True,
    })
    base.update(overrides)
    return base


def det(x1, y1, x2, y2, score=0.82, name="flower"):
    return Detection((x1, y1, x2 - x1, y2 - y1), score, name)


def obs_world(flower=None, target_id=1, harvest=False, busy=False, missing_tool=False,
              equipment=False, sickle_list=False, sickle_available=False, sickle_empty=False,
              diamonds=None, world_visible=True, health_state="healthy",
              health_fraction=1.0, sky_high=False, sky_ratio=0.10,
              in_water=False, water_floor=False, rock_wall=False, frame_motion=None):
    d_list = list(diamonds or ())
    return FlowerObservation(
        flowers=[flower] if flower is not None else [],
        flower=flower,
        diamonds=d_list,
        nearest_diamond=d_list[0] if d_list else None,
        target_id=target_id if flower is not None else None,
        harvest=harvest,
        busy=busy,
        missing_tool=missing_tool,
        equipment=equipment,
        sickle_list=sickle_list,
        sickle_available=sickle_available,
        sickle_empty=sickle_empty,
        world_visible=world_visible,
        compass_visible=world_visible,
        health_state=health_state,
        health_fraction=health_fraction,
        hud=health_fraction is not None,
        alive=health_state == "healthy",
        sky_high=sky_high,
        sky_ratio=sky_ratio,
        in_water=in_water,
        water_floor=water_floor,
        rock_wall=rock_wall,
        frame_motion=frame_motion,
        scores={"flower": flower.score if flower is not None else 0.0, "sky": sky_ratio},
    )


class BotProfileTests(unittest.TestCase):
    def test_aliases_and_lumberjack_stub(self):
        self.assertEqual(normalize_bot_profile("1"), "bones")
        self.assertEqual(normalize_bot_profile("кости"), "bones")
        self.assertEqual(normalize_bot_profile("2"), "lumberjack")
        self.assertEqual(normalize_bot_profile("Лесоруб"), "lumberjack")
        self.assertEqual(normalize_bot_profile("3"), "flowers")
        self.assertEqual(normalize_bot_profile("Сборщик цветов"), "flowers")

        self.assertTrue(get_profile("bones").implemented)
        self.assertFalse(get_profile("lumberjack").implemented)
        self.assertIn("Лесоруб", get_profile("lumberjack").stub_message)
        self.assertTrue(get_profile("flowers").implemented)
        self.assertEqual(list(PROFILES.keys()), ["bones", "lumberjack", "flowers"])

    def test_interactive_menu_handles_stub_and_selection(self):
        answers = iter(["99", "2", "3"])
        printed = []
        chosen = choose_bot_profile(input_fn=lambda _: next(answers), output_fn=printed.append)
        self.assertEqual(chosen, "flowers")
        joined = "\n".join(printed)
        self.assertIn("Неверный выбор", joined)
        self.assertIn("Лесоруб", joined)
        self.assertIn("заглушка", joined)

        exit_choice = choose_bot_profile(input_fn=lambda _: "0", output_fn=lambda _: None)
        self.assertIsNone(exit_choice)

    def test_merge_flower_config_inherits_calibrated_root_without_overwriting_weights(self):
        root = {
            "window_title": "ArcheAge Chronicles",
            "analysis_width": 1280,
            "mouse_gain_x": 0.36,
            "yolo": {"weights": "models/turtles.pt", "device": "0", "half": True},
            "flowers": {"gather_timeout": 18.0, "on_mob_hit": "stop"},
        }
        merged = merge_flower_config(root)
        self.assertEqual(merged["mouse_gain_x"], 0.36)
        self.assertEqual(merged["yolo"]["device"], "0")
        self.assertEqual(merged["yolo"]["weights"], "models/flowers.pt")
        self.assertEqual(merged["gather_timeout"], 18.0)
        self.assertEqual(merged["on_mob_hit"], "stop")

    def test_hotkey_controller_f9_and_f10_exit_to_menu(self):
        # 1) F9 до старта (F8 ещё не нажимали) -> сразу выход в меню
        hk = HotkeyController(f9_double_min_gap=0.25)
        self.assertEqual(
            hk.update(f8=False, f9=True, f10=False, focused=False, started=False, paused=True, now=1.0),
            "exit_f9",
        )

        # 2) Во время активной работы: 1-е нажатие F9 -> пауза (удержание не выходит),
        #    отпустили + 2-е нажатие F9 -> выход в меню
        hk2 = HotkeyController(f9_double_min_gap=0.25)
        self.assertEqual(
            hk2.update(f8=True, f9=False, f10=False, focused=True, started=False, paused=True, now=1.0),
            "resume",
        )
        self.assertEqual(
            hk2.update(f8=False, f9=True, f10=False, focused=True, started=True, paused=False, now=2.0),
            "pause",
        )
        # Удержание F9 не должно сработать как второе нажатие
        self.assertIsNone(
            hk2.update(f8=False, f9=True, f10=False, focused=True, started=True, paused=True, now=2.5),
        )
        # Отпускаем F9
        self.assertIsNone(
            hk2.update(f8=False, f9=False, f10=False, focused=True, started=True, paused=True, now=2.6),
        )
        # Повторное нажатие F9 -> выход в меню выбора другого бота!
        self.assertEqual(
            hk2.update(f8=False, f9=True, f10=False, focused=True, started=True, paused=True, now=2.8),
            "exit_f9",
        )

        # 3) F10 в любой момент -> мгновенный выход в меню (но залипший при старте F10 игнорируется)
        hk3 = HotkeyController(initial_f10=True)
        self.assertIsNone(
            hk3.update(f8=False, f9=False, f10=True, focused=True, started=True, paused=False, now=1.0),
        )
        self.assertIsNone(
            hk3.update(f8=False, f9=False, f10=False, focused=True, started=True, paused=False, now=1.1),
        )
        self.assertEqual(
            hk3.update(f8=False, f9=False, f10=True, focused=True, started=True, paused=False, now=1.2),
            "exit_f10",
        )

    def test_bot_control_banner_has_no_9000_limit_and_farm_cmd_loops_to_menu(self):
        bot_src = (ROOT / "bot.py").read_text("utf-8")
        self.assertNotIn("лимит %d мин", bot_src)
        self.assertIn("if args.menu:", bot_src)
        self.assertIn("choose_bot_profile()", bot_src)
        self.assertIn("_wait_hotkeys_released()", bot_src)
        for cmd_name in ("farm.cmd", "farm_learned.cmd"):
            raw = (ROOT / cmd_name).read_bytes()
            # 100% чистый ASCII + CRLF (исключает баг Windows cmd.exe с goto + UTF-8 chcp 65001)
            raw.decode("ascii")
            self.assertIn(b"\r\n", raw)
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))
            self.assertIn(b"--menu", raw)


class FlowerControllerTests(unittest.TestCase):
    def test_full_gather_cycle_caps_edge_turn_and_confirms_via_busy(self):
        bot = FlowerController(flower_cfg(mouse_gain_x=0.75))
        far_edge = det(1140, 340, 1196, 382, score=0.80)  # dx=+528, w=0.044

        # 2 стабильных кадра переводят SEARCH -> APPROACH
        bot.step(obs_world(flower=far_edge, target_id=10), 1.0)
        self.assertEqual(bot.state, "SEARCH")
        bot.step(obs_world(flower=far_edge, target_id=10), 1.2)
        self.assertEqual(bot.state, "APPROACH")

        # Поворот к далёкому цветку у края ограничен <= 160 px (никакого перелёта!)
        act_turn = bot.step(obs_world(flower=far_edge, target_id=10), 1.4)
        self.assertEqual(act_turn.kind, "move")
        self.assertGreater(act_turn.value[0], 0)
        self.assertLessEqual(act_turn.value[0], 160)

        # Цветок в центре, средний/дальний размер -> бежим W (keep_held=True)
        mid = det(605, 310, 675, 355, score=0.85)  # w=0.055, y2=0.493
        act_walk = bot.step(obs_world(flower=mid, target_id=10), 1.8)
        self.assertEqual((act_walk.kind, act_walk.value), ("hold", "W"))
        self.assertTrue(act_walk.keep_held)
        bot.notify_executed_action(act_walk, 1.8)

        # Подошли вплотную (появилась подсказка [F]) -> мгновенный тормоз W -> на следующем кадре СРАЗУ tap("F")!
        close = det(560, 370, 720, 470, score=0.90)  # w=0.125, y2=0.653
        act_stop = bot.step(obs_world(flower=close, target_id=10, harvest=True), 2.2)
        self.assertEqual(act_stop.kind, "release")
        self.assertEqual(bot.state, "GATHER")
        bot.notify_released(2.2)
        act_f = bot.step(obs_world(flower=close, target_id=10, harvest=True), 2.25)
        self.assertEqual((act_f.kind, act_f.value), ("tap", "F"))
        self.assertEqual(bot.state, "GATHER_CONFIRM")

        # Идёт полоска/анимация сбора ([F] Отмена -> busy=True), затем исчезает -> harvests == 1!
        act_wait = bot.step(obs_world(flower=close, target_id=10, busy=True), 3.0)
        self.assertEqual(act_wait.kind, "release")
        self.assertEqual(bot.harvests, 0)

        bot.step(obs_world(flower=None, busy=False), 4.2)
        self.assertEqual(bot.harvests, 1)
        self.assertEqual(bot.state, "SEARCH")

    def test_dense_cluster_sweeps_diamonds_without_turning_away(self):
        bot = FlowerController(flower_cfg())
        # 1) Собираем первый цветок в плотной клумбе (стоим на месте -> мгновенный tap("F") в том же кадре!)
        act_f1 = bot.step(obs_world(harvest=True, diamonds=[(720, 430, 80.0)]), 1.0)
        self.assertEqual((act_f1.kind, act_f1.value), ("tap", "F"))
        self.assertEqual(bot.state, "GATHER_CONFIRM")
        bot.step(obs_world(busy=True), 1.8)
        # Первый цветок собран, но рядом остался белый ромбик ◆ -> СРАЗУ в SWEEP_CLUSTER (без отворота!)
        bot.step(obs_world(busy=False, diamonds=[(700, 430, 75.0)]), 3.0)
        self.assertEqual(bot.harvests, 1)
        self.assertEqual(bot.state, "SWEEP_CLUSTER")
        self.assertEqual(bot.pending_post_action_turn, 0)

        # В SWEEP_CLUSTER делаем аккуратный шажок к ромбику -> загорается [F] -> мгновенно собираем 2-й цветок!
        act_step = bot.step(obs_world(diamonds=[(655, 430, 75.0)]), 3.2)
        self.assertEqual((act_step.kind, act_step.value), ("hold", "W"))
        self.assertFalse(act_step.keep_held)

        act_f2 = bot.step(obs_world(harvest=True), 3.5)
        self.assertEqual((act_f2.kind, act_f2.value), ("tap", "F"))
        self.assertEqual(bot.state, "GATHER_CONFIRM")
        bot.step(obs_world(busy=True), 4.2)
        bot.step(obs_world(busy=False), 5.4)
        self.assertEqual(bot.harvests, 2)

    def test_stuck_diamond_unblocks_cleanly(self):
        bot = FlowerController(flower_cfg(diamond_stuck_seconds=2.0))
        bot.step(obs_world(diamonds=[(650, 420, 70.0)]), 1.0)
        self.assertEqual(bot.state, "SWEEP_CLUSTER")
        bot.step(obs_world(diamonds=[(650, 420, 70.0)]), 3.2)
        self.assertEqual(bot.state, "UNSTUCK")
        act_turn = bot.step(obs_world(diamonds=[(650, 420, 70.0)]), 3.4)
        self.assertEqual(act_turn.kind, "move")  # развернулись от недоступного ромбика за забором
        act_run = bot.step(obs_world(diamonds=[(650, 420, 70.0)]), 3.7)
        self.assertEqual((act_run.kind, act_run.value), ("hold", "W"))

    def test_patrol_walk_after_full_360_scan_and_interrupts_on_flower(self):
        bot = FlowerController(flower_cfg(
            scan_step=1200,
            search_scan_360_counts=3600,
            search_scan_interval=0.5,
            search_circle_lift=False,
            patrol_after_full_circle=True,
            patrol_run_seconds=2.0,
            patrol_pulse_seconds=0.36,
        ))
        actions = []
        t = 1.0
        for _ in range(5):
            actions.append(bot.step(obs_world(), t))
            t += 0.6
        self.assertEqual(bot.state, "PATROL")
        walks = [a for a in actions if a.kind == "hold" and a.value == "W"]
        self.assertGreaterEqual(len(walks), 1)
        # Во время бега в PATROL заметили дальнюю клумбу -> мгновенно переходим в APPROACH!
        bot.step(obs_world(flower=det(580, 320, 660, 380)), t + 0.2)
        self.assertEqual(bot.state, "APPROACH")

    def test_missing_tool_auto_equips_spare_sickle_and_resumes_farming(self):
        bot = FlowerController(flower_cfg(
            auto_equip_sickle=True,
            missing_tool_confirm_frames=2,
            sickle_slot=[0.2238, 0.7333],
            sickle_slot_settle_seconds=0.5,
        ))
        # 2 кадра «Нужно экипировать: Серп» -> tap("I") -> SICKLE_OPEN
        act1 = bot.step(obs_world(missing_tool=True), 1.0)
        self.assertEqual(act1.kind, "release")
        act_open = bot.step(obs_world(missing_tool=True), 1.2)
        self.assertEqual((act_open.kind, act_open.value), ("tap", "I"))
        self.assertEqual(bot.state, "SICKLE_OPEN")

        # Открылось «Снаряжение» -> после короткой паузы click по слоту Серпа -> SICKLE_SLOT
        act_click = bot.step(obs_world(world_visible=False, equipment=True, sickle_empty=True), 1.8)
        self.assertEqual(act_click.kind, "click")
        self.assertEqual(act_click.value, [0.2238, 0.7333])
        self.assertEqual(bot.state, "SICKLE_SLOT")

        # Открылся список «Снаряжение > Серп» с запасным серпом -> ждём settle -> 1x tap("F") -> SICKLE_SELECT
        act_wait = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=True), 2.0)
        self.assertEqual(act_wait.kind, "release")
        act_equip = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=True), 2.5)
        self.assertEqual((act_equip.kind, act_equip.value), ("tap", "F"))
        self.assertEqual(bot.state, "SICKLE_SELECT")

        # Как на реальном скриншоте image-3.png: после F игра ОСТАЁТСЯ в «Снаряжение > Серп» (sickle_list=True)!
        # Бот НЕ жмёт F повторно, а после короткой паузы жмёт 1-й ESC (выход в «Снаряжение»)
        act_pause = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=True), 2.7)
        self.assertEqual(act_pause.kind, "release")
        act_esc1 = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=True), 3.1)
        self.assertEqual((act_esc1.kind, act_esc1.value), ("tap", "ESC"))
        self.assertEqual(bot.state, "SICKLE_ESC1")

        # Вышли в «Снаряжение» (sickle_list=False, equipment=True) -> 2-й ESC (выход в игровой мир)
        act_esc2 = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=False, sickle_empty=False), 3.7)
        self.assertEqual((act_esc2.kind, act_esc2.value), ("tap", "ESC"))
        self.assertEqual(bot.state, "SICKLE_ESC2")

        # Мир снова виден -> возврат в SEARCH (без лишнего ESC в открытом мире!)
        act_done = bot.step(obs_world(world_visible=True, equipment=False), 4.3)
        self.assertEqual(act_done.kind, "release")
        self.assertEqual(bot.state, "SEARCH")

    def test_missing_tool_stops_when_no_spare_sickles_left(self):
        bot = FlowerController(flower_cfg(
            auto_equip_sickle=True,
            missing_tool_confirm_frames=1,
            sickle_slot_settle_seconds=0.4,
            sickle_empty_confirm_frames=2,
        ))
        bot.step(obs_world(missing_tool=True), 1.0)
        bot.step(obs_world(world_visible=False, equipment=True, sickle_empty=True), 1.6)
        # Список серпов пуст (sickle_available=False) -> после settle + 2 подтверждений -> STOPPED!
        bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=False), 2.2)
        act_stop = bot.step(obs_world(world_visible=False, equipment=True, sickle_list=True, sickle_available=False), 2.4)
        self.assertEqual(bot.state, "STOPPED")
        self.assertEqual(act_stop.kind, "stop")
        self.assertIn("sickle", bot.reason.lower())

    def test_missing_tool_stop_mode_when_auto_equip_disabled(self):
        bot = FlowerController(flower_cfg(auto_equip_sickle=False, missing_tool_confirm_frames=2))
        act1 = bot.step(obs_world(missing_tool=True), 1.0)
        self.assertEqual(act1.kind, "release")
        bot.step(obs_world(missing_tool=False), 1.2)
        self.assertEqual(bot.missing_tool_streak, 0)
        bot.step(obs_world(missing_tool=True), 1.4)
        act_stop = bot.step(obs_world(missing_tool=True), 1.6)
        self.assertEqual(bot.state, "STOPPED")
        self.assertEqual(act_stop.kind, "stop")

    def test_mob_hit_evades_then_stops_if_sustained_damage(self):
        bot = FlowerController(flower_cfg(
            on_mob_hit="evade_then_stop",
            hp_drop_threshold=0.08,
            hp_drop_confirm_frames=2,
        ))
        bot.step(obs_world(health_fraction=1.0), 1.0)
        # 1-й кадр просадки ждёт подтверждения, 2-й кадр подряд -> EVADE
        bot.step(obs_world(health_fraction=0.85), 1.3)
        self.assertNotEqual(bot.state, "EVADE")
        bot.step(obs_world(health_fraction=0.85), 1.5)
        self.assertEqual(bot.state, "EVADE")

        act_turn = bot.step(obs_world(health_fraction=0.85), 1.7)
        self.assertEqual(act_turn.kind, "move")
        act_run = bot.step(obs_world(health_fraction=0.85), 2.0)
        self.assertEqual((act_run.kind, act_run.value), ("hold", "W"))

        # 2 кадра подряд урона во время отбега -> STOPPED
        bot.step(obs_world(health_fraction=0.76), 2.2)
        act_stop = bot.step(obs_world(health_fraction=0.76), 2.4)
        self.assertEqual(bot.state, "STOPPED")
        self.assertEqual(act_stop.kind, "stop")
        self.assertIn("damage", bot.reason.lower())

    def test_mob_hit_stop_mode_and_low_health_confirmed_stop(self):
        bot_strict = FlowerController(flower_cfg(
            on_mob_hit="stop",
            hp_drop_threshold=0.08,
            hp_drop_confirm_frames=2,
        ))
        bot_strict.step(obs_world(health_fraction=0.95), 1.0)
        bot_strict.step(obs_world(health_fraction=0.82), 1.3)
        self.assertNotEqual(bot_strict.state, "STOPPED")
        act = bot_strict.step(obs_world(health_fraction=0.82), 1.5)
        self.assertEqual(bot_strict.state, "STOPPED")
        self.assertEqual(act.kind, "stop")

        bot_low = FlowerController(flower_cfg(low_health_fraction=0.25, low_health_confirm_frames=3))
        # Регрессия бага 11:08:38: 1–2 кадра ложного fade-out (9%) НЕ останавливают бота!
        bot_low.step(obs_world(health_fraction=1.0), 1.0)
        bot_low.step(obs_world(health_state="low", health_fraction=0.09), 1.25)
        self.assertNotEqual(bot_low.state, "STOPPED")
        bot_low.step(obs_world(health_state="hidden", health_fraction=None), 1.50)
        self.assertEqual(bot_low.low_hp_streak, 0)
        self.assertNotEqual(bot_low.state, "STOPPED")

        # А 3 подтверждённых кадра подряд настоящего низкого HP останавливают надёжно!
        bot_low.step(obs_world(health_state="low", health_fraction=0.20), 2.0)
        bot_low.step(obs_world(health_state="low", health_fraction=0.20), 2.25)
        self.assertNotEqual(bot_low.state, "STOPPED")
        act_low = bot_low.step(obs_world(health_state="low", health_fraction=0.20), 2.50)
        self.assertEqual(bot_low.state, "STOPPED")
        self.assertEqual(act_low.kind, "stop")

    def test_sky_high_pitches_camera_down_even_when_compass_glared(self):
        bot = FlowerController(flower_cfg(sky_pitch_down_pixels=120))
        act = bot.step(obs_world(world_visible=False, sky_high=True, sky_ratio=0.72), 1.0)
        self.assertEqual(act.kind, "move")
        self.assertEqual(act.value[0], 0)
        self.assertGreater(act.value[1], 0)

    def test_gather_retry_then_soft_turn_away_without_stopping(self):
        bot = FlowerController(flower_cfg(
            gather_no_busy_timeout=1.5,
            max_gather_attempts=2,
            confirm_on_disappear=False,
        ))
        close = det(560, 370, 720, 470, score=0.9)
        bot.transition("GATHER", 0.0)
        bot.gather_settled = True

        act1 = bot.step(obs_world(flower=close), 0.2)
        self.assertEqual((act1.kind, act1.value), ("tap", "F"))
        act_retry = bot.step(obs_world(flower=close), 2.0)
        self.assertEqual(bot.state, "GATHER")
        self.assertEqual((act_retry.kind, act_retry.value), ("hold", "W"))

        bot.gather_settled = True
        act2 = bot.step(obs_world(flower=close), 2.3)
        self.assertEqual((act2.kind, act2.value), ("tap", "F"))
        bot.step(obs_world(flower=close), 4.1)
        self.assertEqual(bot.state, "UNSTUCK")
        act_away = bot.step(obs_world(flower=None), 4.3)
        self.assertEqual(act_away.kind, "move")
        self.assertNotEqual(bot.state, "STOPPED")


class _FakeTensor:
    def __init__(self, arr):
        self._arr = np.array(arr, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class _FakeYoloModel:
    task = "detect"
    names = {0: "flower"}

    def predict(self, source, **kwargs):
        return [_FakeResult(_FakeBoxes([[100, 200, 180, 280]], [0.87], [0]))]


class FlowerVisionAndDatasetTests(unittest.TestCase):
    def test_missing_weights_raises_friendly_error_when_fallback_disabled(self):
        cfg = flower_cfg(allow_color_fallback=False)
        cfg["yolo"]["weights"] = "models/__does_not_exist_flowers__.pt"
        with self.assertRaises(FlowerModelNotReadyError) as ctx:
            FlowerVision(cfg)
        self.assertIn("train_flowers.cmd", str(ctx.exception))

    def test_hybrid_fallback_runs_without_yolo_weights(self):
        cfg = flower_cfg(allow_color_fallback=True)
        cfg["yolo"]["weights"] = "models/__does_not_exist_flowers__.pt"
        vis = FlowerVision(cfg)
        self.assertFalse(vis.yolo_active)

    def test_detector_and_annotate_with_mock_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_pt = Path(tmp) / "flowers.pt"
            fake_pt.write_bytes(b"fake")
            cfg = flower_cfg()
            cfg["yolo"]["weights"] = str(fake_pt)
            det_obj = FlowerYoloDetector(cfg, model_factory=lambda *a, **k: _FakeYoloModel())
            frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
            found = det_obj.detect(frame)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].name, "flower")
            self.assertEqual(found[0].box, (100, 200, 80, 80))

            overlay = annotate_flower(frame, obs_world(flower=found[0], harvest=True, diamonds=[(650, 420, 75.0)]))
            self.assertEqual(overlay.shape, frame.shape)

    def test_bundled_flower_annotations_and_dataset_export(self):
        # Проверяем, что реальные размеченные 23 кадра в annotations_flowers.json + flower_shots/ валидны
        data = load_flower_annotations(ROOT / "annotations_flowers.json")
        self.assertGreaterEqual(len(data["images"]), 22)
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = build_flower_dataset(out=Path(tmp) / "ds_flowers", augment=False)
            self.assertTrue(yaml_path.is_file())
            self.assertIn("0: flower", yaml_path.read_text("utf-8"))

    def test_real_flower_and_sickle_screenshots_25_of_25(self):
        uploads = Path("/home/user/uploads")
        if not (uploads / "image-12.jpeg").is_file() or not (uploads / "image-1.png").is_file():
            self.skipTest("Real flower screenshot archive not present on this machine")
        cfg = flower_cfg(allow_color_fallback=True)
        cfg["yolo"]["weights"] = "models/__none__.pt"
        vis = FlowerVision(cfg)
        cases = [
            ("image-12.jpeg", "HARVEST"),
            ("image-13.jpeg", "HARVEST"),
            ("image-14.jpeg", "HARVEST"),
            ("image-15.jpeg", "HARVEST"),
            ("image-16.jpeg", "HARVEST"),
            ("image-17.jpeg", "HARVEST"),
            ("image-18.jpeg", "HARVEST"),
            ("image-19.jpeg", "HARVEST"),
            ("image-20.jpeg", "HARVEST"),
            ("image-21.jpeg", "WORLD"),
            ("image-22.jpeg", "WORLD"),
            ("image-23.jpeg", "HARVEST"),
            ("image-24.jpeg", "HARVEST"),
            ("image-1.png", "SICKLE_LIST"),
            ("image-3.png", "SICKLE_LIST"),
            ("ArcheAgeChronicles_6x9MxOxoX5.png", "EQUIP_EMPTY"),
            ("ArcheAgeChronicles_46CrEshGsZ.png", "EQUIP_EMPTY"),
            ("ArcheAgeChronicles_xkgBWpTzfW.jpg", "MISS_SICKLE"),
            ("ArcheAgeChronicles_FVuJNWTTI2.jpg", "MISS_SICKLE"),
            ("ArcheAgeChronicles_5nUV4cgj0O.jpg", "MISS_SICKLE"),
            ("ArcheAgeChronicles_SnSm56UrsA.jpg", "BUSY"),
            ("ArcheAgeChronicles_H4hg6mi28o.jpg", "BUSY"),
            ("ArcheAgeChronicles_5DgOynkV4h.jpg", "BUSY"),
            ("ArcheAgeChronicles_psKeMk8pmR.jpg", "BUSY"),
            ("ArcheAgeChronicles_Qq0gdJk73d.jpg", "WORLD"),
            ("ArcheAgeChronicles_5rsRI2ys3h.jpg", "WORLD"),
        ]
        for idx, (name, exp) in enumerate(cases):
            im = cv2.imread(str(uploads / name))
            obs, _ = vis.observe(im, now=float(idx + 1))
            with self.subTest(image=name, expected=exp):
                if exp == "HARVEST":
                    self.assertTrue(obs.world_visible)
                    self.assertTrue(obs.harvest)
                    self.assertFalse(obs.busy)
                    self.assertFalse(obs.missing_tool)
                elif exp == "BUSY":
                    self.assertTrue(obs.world_visible)
                    self.assertTrue(obs.busy)
                    self.assertFalse(obs.harvest)
                elif exp == "MISS_SICKLE":
                    self.assertTrue(obs.world_visible)
                    self.assertTrue(obs.missing_tool)
                    self.assertFalse(obs.harvest)
                elif exp == "WORLD":
                    self.assertTrue(obs.world_visible)
                    self.assertFalse(obs.harvest)
                    self.assertFalse(obs.busy)
                    self.assertFalse(obs.missing_tool)
                    self.assertGreaterEqual(len(obs.flowers), 1)
                elif exp == "SICKLE_LIST":
                    self.assertTrue(obs.equipment)
                    self.assertTrue(obs.sickle_list)
                    self.assertTrue(obs.sickle_available)
                elif exp == "EQUIP_EMPTY":
                    self.assertTrue(obs.equipment)
                    self.assertFalse(obs.sickle_list)
                    self.assertTrue(obs.sickle_empty)

    def test_stuck_harvest_prompt_triggers_unstuck_and_ignores_broken_f(self):
        # Регрессия Остановки №1 (01:10..01:18): [F] горит на NPC/багнутом кусте, busy не появляется
        c = FlowerController(flower_cfg(
            gather_no_busy_timeout=2.0,
            max_gather_attempts=3,
            gather_fail_ignore_seconds=6.0,
            unstuck_turn_pixels=1250,
            unstuck_run_seconds=2.0,
        ))
        t = 10.0
        obs = obs_world(harvest=True, busy=False)
        saw_unstuck = False
        unstuck_turned = False
        unstuck_ran = False
        f_taps = 0
        for _ in range(40):
            t += 0.6
            act = c.step(obs, t)
            if act.kind == "tap" and act.value == "F":
                f_taps += 1
            if c.state == "UNSTUCK":
                saw_unstuck = True
                if act.kind == "move" and abs(act.value[0]) >= 1000:
                    unstuck_turned = True
                elif act.kind == "hold" and act.value == "W":
                    unstuck_ran = True
                    break
        self.assertEqual(f_taps, 3)
        self.assertTrue(saw_unstuck)
        self.assertTrue(unstuck_turned)
        self.assertTrue(unstuck_ran)

    def test_world_visible_fallback_via_hp_bar_and_camera_nudge(self):
        # Регрессия Остановки №2 (08:19:29 на 530-м цветке): компас закрыт веткой/солнцем, но HP-бар виден!
        uploads = Path("/home/user/uploads")
        if (uploads / "image-12.jpeg").is_file():
            im = cv2.imread(str(uploads / "image-12.jpeg"))
            # Полностью закрашиваем верхний компас (имитируем солнце/листву)
            h, w = im.shape[:2]
            im[0:int(0.14 * h), int(0.30 * w):int(0.70 * w)] = 255
            cfg = flower_cfg(allow_color_fallback=True)
            cfg["yolo"]["weights"] = "models/__none__.pt"
            vis = FlowerVision(cfg)
            obs, _ = vis.observe(im, now=1.0)
            self.assertFalse(obs.compass_visible)
            self.assertTrue(obs.hud)
            self.assertTrue(obs.world_visible)

        # Если скрыты И компас, И HP — контроллер делает сдвиги камеры и ESC (от диалога NPC) перед unknown_timeout=9.0
        c = FlowerController(flower_cfg(unknown_timeout=9.0))
        obs_lost = obs_world(world_visible=False)
        nudges = 0
        escs = 0
        stopped = False
        for t in (1.0, 2.9, 4.3, 6.4, 8.0, 10.2):
            act = c.step(obs_lost, t)
            if act.kind == "move":
                nudges += 1
            elif act.kind == "tap" and act.value == "ESC":
                escs += 1
            if act.kind == "stop":
                stopped = True
                break
        self.assertEqual(nudges, 2)
        self.assertEqual(escs, 2)
        self.assertTrue(stopped)

    def test_flickering_diamonds_at_fence_triggers_cluster_unstuck(self):
        # Регрессия Остановки №3 (09:28:05 frame-026481.jpg): ромбики мигают у забора D=1 -> 0 -> 1
        c = FlowerController(flower_cfg(
            cluster_stuck_seconds=10.0,
            diamond_stuck_seconds=4.2,
            unstuck_turn_pixels=1250,
            unstuck_run_seconds=2.0,
        ))
        saw_unstuck = False
        t = 1.0
        for i in range(30):
            t += 0.6
            # Чередуем 2 кадра с ромбиком и 1 кадр без — раньше сбрасывало diamond_started_at вечно!
            ds = [(700, 500, 60.0)] if (i % 3 != 2) else []
            obs = obs_world(diamonds=ds)
            c.step(obs, t)
            if c.state == "UNSTUCK":
                saw_unstuck = True
                break
        self.assertTrue(saw_unstuck)

    def test_fence_armor_screenshot_zero_false_diamonds_and_config_defaults(self):
        # Дефолт use_color_patches_with_yolo выключен, max_without_harvest_seconds не перетирается старым 480
        self.assertFalse(DEFAULT_FLOWER_CONFIG["use_color_patches_with_yolo"])
        merged = merge_flower_config({"max_without_harvest_seconds": 480})
        self.assertEqual(merged["max_without_harvest_seconds"], 900)
        self.assertEqual(merged["unknown_timeout"], 9.0)

        fence = Path("/home/user/uploads/raw-026481.jpg")
        if fence.is_file():
            im = cv2.imread(str(fence))
            cfg = flower_cfg(allow_color_fallback=True)
            cfg["yolo"]["weights"] = "models/__none__.pt"
            vis = FlowerVision(cfg)
            obs, _ = vis.observe(im, now=1.0)
            self.assertEqual(obs.diamonds, [])
            self.assertIsNone(obs.nearest_diamond)

    def _exec_step(self, bot, obs, t):
        act = bot.step(obs, t)
        if act.kind == "move":
            bot.notify_camera_move(*act.value)
        elif act.kind == "hold" and act.steer is not None:
            bot.notify_camera_move(*act.steer)
        bot.notify_executed_action(act, t)
        return act

    def test_odometry_tracks_heading_and_position_across_turns_and_walk(self):
        c = FlowerController(flower_cfg(search_scan_360_counts=3600))
        c.notify_executed_action(Action("hold", "W", 3.0, keep_held=False), 3.0)
        self.assertAlmostEqual(c.pos_x, 3.0, places=2)
        self.assertAlmostEqual(c.pos_y, 0.0, places=2)
        c.notify_camera_move(900, 0)  # +90°
        self.assertAlmostEqual(c.heading_degrees(), 90.0, places=1)
        c.notify_executed_action(Action("hold", "W", 4.0, keep_held=False), 7.0)
        self.assertAlmostEqual(c.pos_x, 3.0, places=2)
        self.assertAlmostEqual(c.pos_y, 4.0, places=2)
        self.assertAlmostEqual(c.distance_from_home(), 5.0, places=2)

    def test_empty_patrol_triggers_return_home_and_walks_back_to_origin(self):
        c = FlowerController(flower_cfg(
            search_scan_360_counts=3600,
            scan_step=1200,
            search_scan_interval=0.2,
            search_circle_lift=False,
            return_home_enabled=True,
            return_min_distance_seconds=3.0,
            return_arrive_distance_seconds=1.6,
            return_after_empty_patrols=1,
            return_turn_max_step=600,
            return_pulse_seconds=0.4,
            global_stuck_seconds=120.0,
        ))
        # Имитируем: ушли вперёд на 5.0 с по пустой местности после 1 пустого патруля
        c.pos_x, c.pos_y, c.heading_rad = 5.0, 0.0, 0.0
        c.empty_patrols = 1
        t = 1.0
        saw_return = False
        returned_to_search = False
        empty_obs = obs_world()
        for _ in range(45):
            t += 0.35
            self._exec_step(c, empty_obs, t)
            if c.state == "RETURN_HOME":
                saw_return = True
            elif saw_return and c.state == "SEARCH":
                returned_to_search = True
                break
        self.assertTrue(saw_return)
        self.assertTrue(returned_to_search)
        self.assertLessEqual(c.distance_from_home(), 1.65)
        self.assertTrue(c.just_returned_home)

    def test_return_home_immediately_interrupts_when_flower_appears(self):
        c = FlowerController(flower_cfg(return_home_enabled=True))
        c.pos_x, c.pos_y = 6.0, 0.0
        c._enter_return_home(1.0, target=(0.0, 0.0), label="home")
        self.assertEqual(c.state, "RETURN_HOME")
        # На обратном пути заметили цветок — мгновенно переходим в APPROACH!
        act = c.step(obs_world(flower=det(580, 320, 680, 420, score=0.85), target_id=7), 1.4)
        self.assertEqual(c.state, "APPROACH")
        self.assertEqual(act.kind, "release")

    def test_return_home_targets_last_harvest_and_rotates_sector_on_next_patrol(self):
        c = FlowerController(flower_cfg(
            return_home_enabled=True,
            return_min_distance_seconds=3.0,
            max_leash_seconds=9.0,
            patrol_sector_turn_pixels=1050,
        ))
        # Собрали цветок в (2.0, 1.0), затем ушли к (6.5, 1.0)
        c.pos_x, c.pos_y = 2.0, 1.0
        c._after_successful_harvest(obs_world(), 2.0)
        self.assertEqual(c.last_harvest_pos, (2.0, 1.0))
        c.pos_x, c.pos_y = 6.5, 1.0
        chosen = c._choose_return_target()
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen[0], (2.0, 1.0))
        self.assertEqual(chosen[1], "last_flower")

        # После возврата домой следующий PATROL поворачивает на новый сектор (±1050 px)
        c.just_returned_home = True
        c.transition("PATROL", 10.0)
        act_sector = c.step(obs_world(), 10.2)
        self.assertEqual(act_sector.kind, "move")
        self.assertEqual(abs(act_sector.value[0]), 1050)
        self.assertFalse(c.just_returned_home)

    def test_unstuck_turns_back_toward_home_when_far_away(self):
        c = FlowerController(flower_cfg(
            return_home_enabled=True,
            return_min_distance_seconds=3.0,
            search_scan_360_counts=3600,
        ))
        # Ушли вперёд на 6 с и уткнулись в забор (смотрим в сторону 0°, дом строго сзади на 180°)
        c.pos_x, c.pos_y, c.heading_rad = 6.0, 0.0, 0.0
        c._enter_unstuck(1.0)
        act = c.step(obs_world(), 1.2)
        self.assertEqual(act.kind, "move")
        # Должен развернуться в обратную полусферу (~150° = 1500 px) в сторону дома, а не в случайный лес!
        self.assertGreaterEqual(abs(act.value[0]), 1300)

    def test_camera_dip_on_close_approach_and_exact_restore_after_cluster(self):
        c = FlowerController(flower_cfg(
            camera_dip_enabled=True,
            camera_dip_pixels=160,
            camera_dip_restore_in_search_seconds=0.8,
            approach_grace_seconds=2.6,
            approach_blind_steps=2,
        ))
        # Подходим к ближнему/среднему цветку -> на бегу опускаем камеру вниз на +160 px!
        c.transition("APPROACH", 1.0)
        near = det(580, 340, 700, 420, score=0.75)  # w=0.094, y2=0.583 -> slow zone
        act_walk = self._exec_step(c, obs_world(flower=near, target_id=1), 1.2)
        self.assertEqual((act_walk.kind, act_walk.value), ("hold", "W"))
        self.assertIsNotNone(act_walk.steer)
        self.assertEqual(act_walk.steer[1], 160)
        self.assertEqual(c.camera_dip_px, 160)

        # Цветок скрылся за спиной персонажа -> делаем дошаг W вперёд, а не сбрасываемся в SEARCH!
        act_blind = self._exec_step(c, obs_world(flower=None), 1.6)
        self.assertEqual(c.state, "APPROACH")
        self.assertEqual((act_blind.kind, act_blind.value), ("hold", "W"))

        # Вышли из клумбы в пустой SEARCH -> через 0.9 с возвращаем камеру ровно на -160 px в исходное!
        c.transition("SEARCH", 5.0)
        act_rest = self._exec_step(c, obs_world(flower=None), 6.0)
        self.assertEqual(act_rest.kind, "move")
        self.assertEqual(act_rest.value, (0, -160))
        self.assertEqual(c.camera_dip_px, 0)
        self.assertEqual(c.upward_pitch_accum, 0)  # возврат dip не загрязняет анти-небо!

    def test_npc_dialog_auto_esc_and_walk_away(self):
        # Регрессия лога 11:36:51: случайно открыли диалог с NPC (world=False, HP=unknown)
        c = FlowerController(flower_cfg(
            unknown_timeout=9.0,
            unknown_dialog_esc_enabled=True,
            unknown_dialog_esc1_seconds=3.2,
            gather_fail_ignore_seconds=6.0,
        ))
        c.step(obs_world(world_visible=False), 10.0)
        act_nudge = c.step(obs_world(world_visible=False), 12.0)
        self.assertEqual(act_nudge.kind, "move")
        # На 3.2 с бот сам нажимает ESC, чтобы закрыть диалог с NPC!
        act_esc = c.step(obs_world(world_visible=False), 13.4)
        self.assertEqual((act_esc.kind, act_esc.value), ("tap", "ESC"))
        # Мир вернулся -> бот СРАЗУ уходит в UNSTUCK с игнором [F] от этого NPC (не умирает и не жмёт F снова!)
        c.step(obs_world(world_visible=True, harvest=True), 13.8)
        self.assertEqual(c.state, "UNSTUCK")
        self.assertGreater(c.harvest_ignore_until, 18.0)

    def test_water_floor_does_not_trigger_sky_and_lifts_camera_up(self):
        """Светлое мелководье (Q1sB01wbg5) НЕ должно считаться небом — камера поднимается вверх, а не вниз!"""
        import cv2
        import vision
        from flower_vision import FlowerVision

        p = Path(__file__).resolve().parent / "flower_shots" / "flower_water_neg_01.jpg"
        if not p.exists():
            self.skipTest("flower_water_neg_01.jpg not found")
        im = vision.normalize(cv2.imread(str(p)), 1280)
        cfg = merge_flower_config({"exit_guard": {"enabled": False}})
        fv = FlowerVision(cfg)
        fv.yolo_active = True

        class _NoDet:
            def detect(self, _im):
                return []

        fv.detector = _NoDet()
        obs, _ = fv.observe(im, now=10.0)
        self.assertFalse(obs.sky_high)
        self.assertTrue(obs.water_floor)
        self.assertTrue(obs.in_water)
        self.assertEqual(obs.flowers, [])
        self.assertEqual(obs.diamonds, [])

        c = FlowerController(flower_cfg(water_avoid_enabled=True, water_floor_lift_pixels=200))
        c.camera_dip_px = 160
        act = c.step(obs, 10.0)
        self.assertEqual(act.kind, "move")
        self.assertEqual(act.value[0], 0)
        # Поднимаем камеру ВВЕРХ (dy < 0), а не вдавливаем в воду!
        self.assertLess(act.value[1], 0)
        self.assertEqual(c.camera_dip_px, 0)

    def test_shallow_water_rejects_fake_yolo_and_escapes_to_shore(self):
        """На водоёме (fALxAC1uz8) ложные боксы YOLO на воде/щите отсеиваются, а бот уходит на берег."""
        import cv2
        import vision
        from flower_vision import FlowerVision

        p = Path(__file__).resolve().parent / "flower_shots" / "flower_water_neg_02.jpg"
        if not p.exists():
            self.skipTest("flower_water_neg_02.jpg not found")
        im = vision.normalize(cv2.imread(str(p)), 1280)
        cfg = merge_flower_config({"exit_guard": {"enabled": False}})
        fv = FlowerVision(cfg)
        fv.yolo_active = True

        class _FakeWaterYolo:
            def detect(self, _im):
                return [
                    Detection((595, 360, 90, 95), 0.91, "flower"),   # зелёный щит персонажа
                    Detection((900, 460, 80, 60), 0.86, "flower"),   # бирюзовая вода
                ]

        fv.detector = _FakeWaterYolo()
        obs, _ = fv.observe(im, now=10.0)
        self.assertTrue(obs.in_water)
        self.assertFalse(obs.water_floor)
        self.assertEqual(obs.flowers, [])
        self.assertEqual(obs.diamonds, [])

        # Контроллер за 2 кадра воды уходит обратно к поляне (RETURN_HOME) или в UNSTUCK
        c = FlowerController(flower_cfg(water_avoid_enabled=True, water_avoid_confirm_frames=2,
                                        return_home_enabled=True, return_min_distance_seconds=2.5))
        c.pos_x, c.pos_y = 6.0, 0.0
        c.step(obs, 10.0)
        self.assertEqual(c.state, "SEARCH")
        c.step(obs, 10.2)
        self.assertEqual(c.state, "RETURN_HOME")

    def test_vivid_distant_flowers_detected_without_diamonds_and_zero_fp_on_fence(self):
        """Дальние яркие клумбы без белых ромбиков находятся (8VGa/Tc5n), а белые кусты за забором = 0."""
        import cv2
        import vision
        from flower_vision import detect_vivid_distant_flowers

        shots = Path(__file__).resolve().parent / "flower_shots"
        for name, min_hits in (("flower_distant_01.jpg", 2), ("flower_distant_02.jpg", 5)):
            p = shots / name
            if not p.exists():
                self.skipTest(f"{name} not found")
            im = vision.normalize(cv2.imread(str(p)), 1280)
            dets = detect_vivid_distant_flowers(im)
            self.assertGreaterEqual(len(dets), min_hits, f"Expected >= {min_hits} distant flowers on {name}")
        fence = shots / "flower_fence_neg_01.jpg"
        if fence.exists():
            im_f = vision.normalize(cv2.imread(str(fence)), 1280)
            self.assertEqual(detect_vivid_distant_flowers(im_f), [])

    def test_after_harvest_scans_nearby_360_before_chasing_distant_flower(self):
        """После сбора цветка: сперва круговой осмотр 360° для ближайших, потом подъём камеры и дальний цветок."""
        c = FlowerController(flower_cfg(
            local_scan_after_harvest=True,
            near_flower_min_y2=0.44,
            near_flower_min_w=0.075,
            search_scan_360_counts=1000,
            scan_step=500,
            post_gather_turn_x=200,
            camera_dip_enabled=True,
            camera_dip_pixels=160,
            camera_dip_step_pixels=160,
            stable_frames=1,
            search_scan_interval=0.5,
        ))
        c.camera_dip_px = 160
        c.state = "GATHER_CONFIRM"
        c.saw_busy = True
        # Видим ТОЛЬКО дальний цветок (y2 = 225/720 = 0.31, w = 48/1280 = 0.0375)
        far_flower = Detection((620, 190, 48, 35), 0.72, "flower_vivid")
        c.step(obs_world(busy=False, flower=far_flower, target_id=1), 10.0)
        self.assertEqual(c.state, "SEARCH")
        self.assertGreater(c.local_scan_remaining, 0)
        # Пока ближний круг не закончен — дальний цветок НЕ уводит бота с поляны, а бот поворачивает на осмотр!
        act1 = c.step(obs_world(flower=far_flower, target_id=1), 10.1)
        self.assertEqual(c.state, "SEARCH")
        self.assertEqual(act1.kind, "move")
        # Но если при осмотре нашёлся БЛИЗКИЙ цветок (y2 = 430/720 = 0.60) — бот СРАЗУ его забирает!
        near_flower = Detection((580, 340, 100, 90), 0.85, "flower")
        c.step(obs_world(flower=near_flower, target_id=2), 10.8)
        self.assertEqual(c.state, "APPROACH")
        self.assertEqual(c.local_scan_remaining, 0)

        # Завершаем второй сбор — теперь вокруг ближайших нет, докручиваем 360° -> поднимаем камеру -> берём дальний!
        c.camera_dip_px = 160
        c.state = "GATHER_CONFIRM"
        c.saw_busy = True
        c.step(obs_world(busy=False), 20.0)
        self.assertGreater(c.local_scan_remaining, 0)
        c.step(obs_world(), 20.1)   # post_gather_turn_x = 200 -> rem = 800
        c.step(obs_world(), 20.7)   # scan_step = 500 -> rem = 300
        act_lift = c.step(obs_world(), 21.3)  # scan_step = 500 -> rem = 0 -> восстановление наклона камеры!
        self.assertEqual(c.local_scan_remaining, 0)
        self.assertEqual(act_lift.kind, "move")
        self.assertEqual(act_lift.value, (0, -160))
        self.assertEqual(c.camera_dip_px, 0)
        # Теперь дальний цветок берётся МГНОВЕННО!
        c.step(obs_world(flower=far_flower, target_id=3), 21.5)
        self.assertEqual(c.state, "APPROACH")

    def test_is_plausible_flower_box_keeps_real_flowers_and_rejects_water_glare(self):
        """Физический фильтр сохраняет >92% настоящих цветочных боксов и режет блики/воду/щит."""
        import json, cv2
        import vision
        from flower_vision import is_plausible_flower_box

        root = Path(__file__).resolve().parent
        ann_path = root / "annotations_flowers.json"
        if not ann_path.exists():
            self.skipTest("annotations_flowers.json not found")
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        kept = total = 0
        for item in ann["images"]:
            if not item.get("boxes"):
                continue
            p = root / "flower_shots" / item["file"]
            if not p.exists():
                continue
            im = vision.normalize(cv2.imread(str(p)), 1280)
            h, w = im.shape[:2]
            for x1, y1, x2, y2 in item["boxes"]:
                box = (int(x1 * w), int(y1 * h), max(1, int((x2 - x1) * w)), max(1, int((y2 - y1) * h)))
                total += 1
                if is_plausible_flower_box(im, box):
                    kept += 1
        self.assertGreater(total, 100)
        self.assertGreaterEqual(kept / total, 0.92, f"Recall too low: {kept}/{total}")

    def test_rock_wall_zero_vivid_flowers_and_backstep_unstuck(self):
        """Серые скалы (image-4, ZGeeWy4W9W): 0 ложных фиолетовых цветов, rock_wall=True -> отход S + разворот!"""
        import cv2
        import vision
        from flower_vision import FlowerVision

        shots = Path(__file__).resolve().parent / "flower_shots"
        cfg = merge_flower_config({"exit_guard": {"enabled": False}})
        fv = FlowerVision(cfg)
        fv.yolo_active = True

        class _NoDet:
            def detect(self, _im):
                return []

        fv.detector = _NoDet()
        obs_list = []
        for name in ("flower_rock_neg_01.jpg", "flower_rock_neg_02.jpg"):
            p = shots / name
            if not p.exists():
                self.skipTest(f"{name} not found")
            im = vision.normalize(cv2.imread(str(p)), 1280)
            fv.selector.reset()
            obs, _ = fv.observe(im, now=10.0)
            self.assertEqual(obs.flowers, [], f"False flowers on rock wall {name}")
            self.assertEqual(obs.diamonds, [])
            self.assertTrue(obs.rock_wall, f"Expected rock_wall=True on {name}")
            obs_list.append(obs)

        c = FlowerController(flower_cfg(rock_wall_avoid_enabled=True, rock_wall_confirm_frames=2,
                                        unstuck_backstep_seconds=0.45))
        c.transition("PATROL", 10.0)
        c.step(obs_list[0], 10.1)
        self.assertEqual(c.state, "PATROL")
        c.step(obs_list[1], 10.3)
        self.assertEqual(c.state, "UNSTUCK")
        # Первый шаг UNSTUCK при утыкании в скалу — отход назад S, затем разворот!
        act_back = c.step(obs_list[1], 10.4)
        self.assertEqual((act_back.kind, act_back.value), ("hold", "S"))
        act_turn = c.step(obs_list[1], 10.9)
        self.assertEqual(act_turn.kind, "move")
        self.assertNotEqual(act_turn.value[0], 0)

    def test_wall_stuck_low_motion_triggers_backstep_unstuck_and_freezes_odometry(self):
        """Бег W на месте (frame_motion < 2.2 дольше 1.8 с) -> отход S + UNSTUCK, без накрутки одометрии."""
        c = FlowerController(flower_cfg(
            wall_stuck_enabled=True,
            wall_stuck_motion_threshold=2.2,
            wall_stuck_seconds=1.8,
            patrol_run_seconds=6.0,
            patrol_turn_jitter=0,
            unstuck_backstep_seconds=0.45,
        ))
        c.transition("PATROL", 10.0)
        c.patrol_turned = True
        c.last_camera_turn_at = 5.0
        # Первый шаг W — начинаем бежать, мир стоит (frame_motion=0.4)
        o_still = obs_world(frame_motion=0.4)
        a1 = self._exec_step(c, o_still, 10.2)
        self.assertEqual((a1.kind, a1.value), ("hold", "W"))
        pos_before = c.pos_x
        # Через 1.0 с (t=11.2) стартует таймер wall_stuck_since=11.2, одометрия не накручивается при беге в стену
        self._exec_step(c, o_still, 11.2)
        self.assertEqual(c.state, "PATROL")
        self.assertAlmostEqual(c.pos_x, pos_before, places=4)
        # На t=13.1 (прошло 1.9 с >= 1.8 с без движения) срабатывает UNSTUCK с шагом назад S!
        self._exec_step(c, o_still, 13.1)
        self.assertEqual(c.state, "UNSTUCK")
        act_back = self._exec_step(c, o_still, 13.3)
        self.assertEqual((act_back.kind, act_back.value), ("hold", "S"))

    def test_harvest_prompt_taps_f_immediately_and_not_blocked_after_wall_unstuck(self):
        """[F] Собрать приоритетнее других цветов/ромбиков и НЕ банится после UNSTUCK от скалы/стены."""
        # 1) Персонаж стоит/шагает рядом с другим цветком и ромбиками — горит [F] -> СРАЗУ tap("F") в том же кадре!
        c = FlowerController(flower_cfg())
        other_flower = det(880, 360, 1020, 480, score=0.92)
        obs_f = obs_world(
            flower=other_flower,
            diamonds=[(920, 440, 80.0)],
            harvest=True,
        )
        act_now = self._exec_step(c, obs_f, 10.0)
        self.assertEqual((act_now.kind, act_now.value), ("tap", "F"))
        self.assertEqual(c.state, "GATHER_CONFIRM")

        # 2) После UNSTUCK от скалы/стены/воды (ignore_harvest=False) живой [F] НЕ блокируется на 6 с!
        c2 = FlowerController(flower_cfg(rock_wall_confirm_frames=2))
        o_rock = obs_world(rock_wall=True)
        self._exec_step(c2, o_rock, 20.0)
        self._exec_step(c2, o_rock, 20.2)
        self.assertEqual(c2.state, "UNSTUCK")
        # В следующем кадре персонаж отошёл от скалы и прямо перед ним [F] рядом с другим цветком -> сразу tap("F")!
        act_f2 = self._exec_step(c2, obs_f, 20.6)
        self.assertEqual((act_f2.kind, act_f2.value), ("tap", "F"))
        self.assertEqual(c2.state, "GATHER_CONFIRM")

    def test_autumn_trees_six_new_screenshots_zero_false_trees_and_real_f(self):
        """6 новых скринов с осенними деревьями: 0 ложных жёлтых крон, реальные [F] и фиолетовые кусты видны."""
        import cv2
        from flower_vision import detect_vivid_distant_flowers
        uploads = Path("/home/user/uploads")
        if not (uploads / "ArcheAgeChronicles_CVzPUD9HXy.jpg").is_file():
            self.skipTest("uploads not available")
        cfg = flower_cfg(allow_color_fallback=True, exit_guard={"enabled": False})
        fv = FlowerVision(cfg)
        for name, expect_f in (
            ("ArcheAgeChronicles_CVzPUD9HXy.jpg", True),
            ("ArcheAgeChronicles_XJwj6l8zvE.jpg", True),
            ("ArcheAgeChronicles_6nK6kZsp7y.jpg", False),
            ("ArcheAgeChronicles_2WQQ6rYWFO.jpg", False),
            ("ArcheAgeChronicles_pxeV2ufAB5.jpg", False),
            ("ArcheAgeChronicles_n2Rmyog850.jpg", False),
        ):
            p = uploads / name
            if not p.is_file():
                continue
            fv.reset_tracking()
            obs, img = fv.observe(cv2.imread(str(p)), now=1.0)
            self.assertEqual(obs.harvest, expect_f, f"harvest mismatch on {name}")
            self.assertFalse(obs.rock_wall, f"false rock_wall on {name}")
            vivid = detect_vivid_distant_flowers(img)
            # Ни одного ложного жёлтого дерева в левой верхней кроне (x < 420, y < 340) на CVzPUD9HXy/6nK6kZsp7y
            if name in ("ArcheAgeChronicles_CVzPUD9HXy.jpg", "ArcheAgeChronicles_6nK6kZsp7y.jpg"):
                tree_fp = [d for d in vivid if d.box[0] < 420 and d.box[1] < 340]
                self.assertEqual(tree_fp, [], f"False autumn tree vivid box on {name}: {tree_fp}")


if __name__ == "__main__":
    unittest.main()
