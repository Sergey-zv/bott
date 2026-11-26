"""Тесты: уверенная детекция черепахи = доказательство игрового экрана (LOOT/SEARCH без компаса).

Сценарий из боя (18.11, 14:10): бот в LOOT смотрел вниз на тушу, компас упал (compass=0.33),
HP=unknown -> world=False -> через 4.5 с «Game screen is not positively recognized»,
хотя YOLO в это время видела черепаху с score=0.89.
"""
import json
import unittest

from controller import Controller
from vision import ROOT, Detection, Observation


def config(**overrides):
    data = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data.update(overrides)
    return data


def blind(**kwargs):
    """Кадр без компаса и полосы HP (камера вниз / HUD перекрыт)."""
    return Observation(world_visible=False, health_state="unknown", **kwargs)


def turtle(score=0.89, x=600.0, y=300.0, w=120.0, h=90.0):
    return Detection(box=(x, y, w, h), score=score, name="turtle")


class WorldEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())

    def test_loot_keeps_running_when_turtle_detected(self):
        self.bot.state = "LOOT"
        self.bot.entered = 0.0
        for moment in (1.0, 3.0, 5.0, 7.0):
            action = self.bot.step(blind(turtles=[turtle()]), moment)
            self.assertNotEqual(action.kind, "stop", f"stop на t={moment}")

    def test_search_keeps_running_when_turtle_detected(self):
        self.bot.state = "SEARCH"
        self.bot.entered = 0.0
        action = self.bot.step(blind(turtles=[turtle(0.72)]), 9.0)
        self.assertNotEqual(action.kind, "stop")

    def test_weak_detection_is_not_evidence(self):
        """score 0.30 — это не доказательство: бот должен вести себя как раньше."""
        self.bot.state = "LOOT"
        self.bot.step(blind(turtles=[turtle(0.30)]), 1.0)
        action = self.bot.step(blind(turtles=[turtle(0.30)]), 8.0)
        self.assertEqual(action.kind, "stop")

    def test_threshold_is_configurable(self):
        bot = Controller(config(world_evidence_min_score=0.9))
        bot.state = "LOOT"
        bot.step(blind(turtles=[turtle(0.7)]), 1.0)
        action = bot.step(blind(turtles=[turtle(0.7)]), 8.0)
        self.assertEqual(action.kind, "stop")

    def test_no_evidence_still_stops(self):
        """Регресс: пустой экран без промптов и без черепах -> stop, как и раньше."""
        self.bot.step(Observation(), 1.0)
        self.assertEqual(self.bot.step(Observation(), 8.0).kind, "stop")

    def test_hard_timeout_protects_against_frozen_frame(self):
        """Если «слепота» длится дольше unknown_hard_timeout — всё равно остановка."""
        bot = Controller(config(unknown_hard_timeout=10.0))
        bot.state = "LOOT"
        bot.step(blind(turtles=[turtle()]), 1.0)
        bot.step(blind(turtles=[turtle()]), 6.0)
        action = bot.step(blind(turtles=[turtle()]), 12.0)
        self.assertEqual(action.kind, "stop")
        self.assertIn("не виден", action.value)

    def test_blind_timer_resets_when_world_returns(self):
        """Компас вернулся — страховочный таймер обнуляется, счёт не продолжается."""
        bot = Controller(config(unknown_hard_timeout=10.0))
        bot.state = "LOOT"
        bot.step(blind(turtles=[turtle()]), 5.0)
        bot.step(Observation(hud=True, alive=True, world_visible=True, health_state="healthy"), 6.0)
        action = bot.step(blind(turtles=[turtle()]), 12.0)
        self.assertNotEqual(action.kind, "stop")

    def test_menu_blocks_evidence_path(self):
        """В открытом инвентаре детекция черепахи не считается доказательством."""
        self.bot.state = "LOOT"
        action = self.bot.step(Observation(equipment=True, world_visible=False, turtles=[turtle()]), 1.0)
        self.assertNotEqual(action.kind, "move")


if __name__ == "__main__":
    unittest.main(verbosity=2)
