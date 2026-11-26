"""Проверки правок 19.11.2026: подъём камеры, тишина в консоли, потеря цели, автоперезапуск."""
import importlib
import json
import time
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from controller import Action, Controller


def config(**overrides):
    base = json.loads(Path("config.example.json").read_text(encoding="utf-8"))
    base.update(overrides)
    return base


class Obs:
    """Минимальный «снимок мира» для контроллера."""

    def __init__(self, **kw):
        self.world_visible = True
        self.health_state = "healthy"
        self.equipment = False
        self.knife_list = False
        self.harvest = False
        self.busy = False
        self.enemy_hp = False
        self.green = False
        self.green_center = None
        self.turtle = None
        self.turtles = ()
        self.health_fraction = 1.0
        self.target_lock = False
        self.locked_marker = None
        self.camera_locked = False
        self.target_id = None
        self.missing_knife = False
        self.__dict__.update(kw)

    def __getattr__(self, name):
        """Неизвестные поля считаем «нулевыми»: контроллер читает их десятками."""
        if name.startswith("_"):
            raise AttributeError(name)
        return 0


class CameraLiftTests(unittest.TestCase):
    def setUp(self):
        self.c = Controller(config())

    def test_lift_is_scheduled_with_delay(self):
        self.c._request_camera_lift(now=100.0)
        self.assertIsNotNone(self.c.camera_lift)
        self.assertEqual(self.c.camera_lift["left"], self.c.c["camera_lift_steps"])
        self.assertGreater(self.c.camera_lift["at"], 100.0)

    def test_lift_does_not_fire_before_delay(self):
        self.c._request_camera_lift(now=100.0)
        self.assertIsNone(self.c._camera_lift_step(Obs(), now=100.0))

    def test_lift_moves_mouse_up_in_small_steps(self):
        self.c._request_camera_lift(now=100.0)
        due = self.c.camera_lift["at"]
        action = self.c._camera_lift_step(Obs(), now=due)
        self.assertIsInstance(action, Action)
        self.assertEqual(action.kind, "move")
        dx, dy = action.value
        self.assertEqual(dx, 0, "камера поднимается строго по Y")
        self.assertLess(dy, 0, "вверх — это отрицательное смещение мыши")
        self.assertLessEqual(abs(dy), 60, "шаг не должен быть большим рывком")
        self.assertGreaterEqual(abs(dy) * self.c.c["camera_lift_steps"],
                                self.c.c["camera_lift_pixels"] - 1,
                                "суммарный подъём должен покрывать camera_lift_pixels")

    def test_lift_uses_all_steps_and_stops(self):
        self.c._request_camera_lift(now=100.0)
        steps = 0
        now = 100.0
        while self.c.camera_lift is not None and steps < 20:
            now += 1.0
            if self.c._camera_lift_step(Obs(), now):
                steps += 1
        self.assertEqual(steps, self.c.c["camera_lift_steps"])
        self.assertIsNone(self.c.camera_lift)

    def test_lift_survives_loot_and_fires_in_search(self):
        """После добычи бот уходит в LOOT — задача подъёма не должна там пропадать."""
        self.c._request_camera_lift(now=100.0)
        self.c.state = "LOOT"
        for step in range(5):                      # собираем лут
            self.assertIsNone(self.c._camera_lift_step(Obs(), now=105.0 + step))
        self.assertIsNotNone(self.c.camera_lift, "подъём отменился во время LOOT")
        self.c.state = "SEARCH"
        action = self.c._camera_lift_step(Obs(), now=110.0)
        self.assertIsNotNone(action, "в SEARCH подъём так и не сработал")
        self.assertLess(action.value[1], 0)

    def test_lift_expires_if_search_never_comes(self):
        c = Controller(config(camera_lift_max_wait_seconds=5.0))
        c._request_camera_lift(now=100.0)
        c.state = "LOOT"
        c._camera_lift_step(Obs(), now=100.0 + 5.0 + 30.0)
        self.assertIsNone(c.camera_lift, "задача должна истечь по таймауту")

    def test_lift_cancelled_when_combat_starts(self):
        self.c._request_camera_lift(now=100.0)
        self.c._camera_lift_step(Obs(enemy_hp=True), now=200.0)
        self.assertIsNone(self.c.camera_lift, "в бою подъём камеры отменяется")

    def test_lift_can_be_disabled_by_config(self):
        c = Controller(config(camera_lift_after_harvest=False))
        c._request_camera_lift(now=100.0)
        self.assertIsNone(c.camera_lift)

    def test_lift_direction_can_be_inverted(self):
        c = Controller(config(camera_lift_up=False))
        c._request_camera_lift(now=100.0)
        action = c._camera_lift_step(Obs(), now=c.camera_lift["at"])
        self.assertGreater(action.value[1], 0)


class LostScreenNudgeTests(unittest.TestCase):
    """Когда экран не распознан, камера часто смотрит в землю — бот должен поднять взгляд."""

    def make(self):
        c = Controller(config())
        c.state = "SEARCH"
        return c

    def test_first_nudge_lifts_camera_up(self):
        c = self.make()
        c.unknown_since = 0.0
        c.last_scan = -100
        obs = Obs(world_visible=False, health_state="unknown", turtle=None)
        action = c.step(obs, now=2.0)
        self.assertEqual(action.kind, "move")
        self.assertLess(action.value[1], 0, "первый рывок — вверх")
        self.assertEqual(action.value[0], 0)

    def test_second_nudge_scans_horizontally(self):
        c = self.make()
        c.unknown_since = 0.0
        obs = Obs(world_visible=False, health_state="unknown")
        first = c.step(obs, now=2.0)
        self.assertLess(first.value[1], 0)
        second = c.step(obs, now=3.5)
        self.assertEqual(second.value[1], 0, "второй рывок — по горизонтали")
        self.assertNotEqual(second.value[0], 0)

    def test_nudge_counter_resets_when_world_returns(self):
        c = self.make()
        obs = Obs(world_visible=False, health_state="unknown")
        c.unknown_since = 0.0
        c.step(obs, now=2.0)
        self.assertEqual(c.lost_nudges, 1)
        c.step(Obs(world_visible=True), now=3.0)
        self.assertEqual(c.lost_nudges, 0)


class AttackLostTests(unittest.TestCase):
    def make(self, **overrides):
        return Controller(config(**overrides))

    def test_first_loss_does_not_count_as_failure(self):
        c = self.make()
        c.state = "ATTACK"
        action = c.fail_attack_target(now=100.0, reason="Target lost during attack")
        self.assertEqual(action.kind, "release")
        self.assertEqual(c.failures, 0)
        self.assertEqual(c.state, "SEARCH")

    def test_retries_are_limited(self):
        c = self.make()
        c.state = "ATTACK"
        for i in range(2):
            c.state = "ATTACK"
            c.fail_attack_target(now=100.0 + i, reason="Target lost")
        self.assertEqual(c.failures, 0, "две мягкие потери не считаются провалом")
        c.state = "ATTACK"
        c.fail_attack_target(now=100.0, reason="Target lost")
        self.assertEqual(c.failures, 1, "третья потеря — уже провал")

    def test_window_resets_retry_budget(self):
        c = self.make(attack_lost_window_seconds=10.0, attack_lost_max_retries=1)
        c.state = "ATTACK"
        c.fail_attack_target(now=100.0, reason="lost")
        c.state = "ATTACK"
        c.fail_attack_target(now=500.0, reason="lost")   # новое окно
        self.assertEqual(c.failures, 0)

    def test_configurable(self):
        c = self.make(attack_lost_max_retries=0)
        c.state = "ATTACK"
        c.fail_attack_target(now=100.0, reason="lost")
        self.assertEqual(c.failures, 1, "0 повторов = старое поведение")

    def test_attack_uses_soft_loss(self):
        source = Path("controller.py").read_text(encoding="utf-8")
        self.assertIn('fail_attack_target(now, "Target lost during attack")', source)


class WarningFilterTests(unittest.TestCase):
    def test_half_deprecation_is_ignored(self):
        for module in ("yolo_detector", "exit_guard"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")   # сбрасываем прошлые фильтры
                importlib.reload(importlib.import_module(module))
                warnings.warn("Warning: 'half' is deprecated and will be removed in the "
                              "future. Use 'quantize' instead.", UserWarning)
                messages = [str(item.message) for item in caught]
            self.assertFalse([m for m in messages if "half" in m],
                             f"{module}: предупреждение про half всё ещё видно")

    def test_logging_record_with_half_is_dropped(self):
        """ultralytics пишет про half через logging — фильтр обязан убрать и это."""
        import logging
        import quiet_warnings
        quiet_warnings.apply()
        logger = logging.getLogger("ultralytics")
        records = []

        class Grab(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = Grab()
        logger.addHandler(handler)
        try:
            logger.warning("'half' is deprecated and will be removed in the future. "
                           "Use 'quantize' instead.")
            logger.warning("Compiling model to FP16")
        finally:
            logger.removeHandler(handler)
        self.assertFalse([r for r in records if "half" in r],
                         "запись про half прошла через фильтр")
        self.assertTrue([r for r in records if "Compiling" in r],
                        "фильтр не должен глушить полезные сообщения")

    def test_bot_filters_are_installed(self):
        source = Path("bot.py").read_text(encoding="utf-8")
        self.assertIn("quiet_warnings.apply()", source)


class AutoRestartTests(unittest.TestCase):
    """Автоперезапуск вынесен в supervisor.py — его можно тестировать без Windows."""

    def test_restart_after_crash(self):
        import supervisor
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("сбой распознавания")
            return 0

        code = supervisor.run_supervised(flaky, sleep=lambda s: None, out=lambda *_: None)
        self.assertEqual(code, 0)
        self.assertEqual(calls["n"], 3, "бот должен был перезапуститься дважды")

    def test_stops_after_max_restarts(self):
        import supervisor

        def always_fail():
            raise RuntimeError("всегда падает")

        code = supervisor.run_supervised(always_fail, max_restarts=2,
                                         sleep=lambda s: None, out=lambda *_: None)
        self.assertEqual(code, 1, "после исчерпания попыток код выхода 1")

    def test_pause_grows_and_is_capped(self):
        import supervisor
        pauses = []

        def fail_once():
            raise RuntimeError("раз")

        supervisor.run_supervised(fail_once, max_restarts=3, delay=5.0,
                                  sleep=pauses.append, out=lambda *_: None)
        self.assertEqual(pauses, [5.0, 10.0, 15.0])

    def test_zero_restarts_returns_error_code(self):
        """max_restarts=0 — «не перезапускать», сразу код 1 (см. флаг --no-auto-restart)."""
        import supervisor

        def always_fail():
            raise RuntimeError("падает")

        code = supervisor.run_supervised(always_fail, max_restarts=0,
                                         sleep=lambda s: None, out=lambda *_: None)
        self.assertEqual(code, 1)

    def test_ctrl_c_exits_quietly(self):
        import supervisor

        def interrupted():
            raise KeyboardInterrupt

        self.assertEqual(supervisor.run_supervised(interrupted), 130)

    def test_system_exit_is_not_retried(self):
        import supervisor

        def quitting():
            raise SystemExit(7)

        with self.assertRaises(SystemExit):
            supervisor.run_supervised(quitting, sleep=lambda s: None)

    def test_bot_uses_supervisor(self):
        source = Path("bot.py").read_text(encoding="utf-8")
        self.assertIn("supervisor.run_supervised(main", source)
        self.assertIn("--no-auto-restart", source)


if __name__ == "__main__":
    unittest.main()
