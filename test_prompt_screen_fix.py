"""Регресс-тесты: промпт [F] «Разделать тушу» = доказательство игрового экрана.

Сценарий из боя (18.11, 12:24): бот шкурил тушу, компас и полоса HP пропали из кадра
(world=False HP=unknown), но промпт разделки был уверенно виден (harvest=0.57). Через
4.5 с таймера бот останавливал всю сессию с сообщением
«Game screen is not positively recognized», хотя экран был игровым.
"""
import unittest
import json

from controller import Controller
from vision import ROOT, Observation


def config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def world(**kwargs):
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", **kwargs)


def blind(**kwargs):
    """Кадр, где компас и HP не распознаны (блик/перекрытие HUD)."""
    return Observation(world_visible=False, health_state="unknown", **kwargs)


class PromptScreenTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())

    def test_butcher_prompt_finishes_harvest_without_compass(self):
        """Промпт виден -> бот жмёт F, а не «теряет экран»."""
        self.bot.state = "HARVEST_CONFIRM"
        self.bot.entered = 0.0
        action = self.bot.step(blind(harvest=True), 1.0)
        self.assertEqual(action.kind, "tap")
        self.assertEqual(action.value, self.bot.c["harvest_key"])

    def test_no_stop_while_prompt_visible_for_a_long_time(self):
        """12 секунд без компаса, но с промптом — сессия не должна умирать."""
        self.bot.state = "HARVEST_CONFIRM"
        self.bot.entered = 0.0
        for moment in (1.0, 2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0, 12.0):
            action = self.bot.step(blind(harvest=True), moment)
            self.assertNotEqual(action.kind, "stop", f"stop на t={moment}: {action.value}")

    def test_no_stop_while_busy_prompt_visible(self):
        """Анимация разделки (busy) тоже подтверждает игровой экран."""
        self.bot.state = "HARVEST"
        self.bot.entered = 0.0
        self.bot.saw_busy = True
        for moment in (1.0, 4.0, 8.0, 12.0):
            action = self.bot.step(blind(busy=True), moment)
            self.assertNotEqual(action.kind, "stop", f"stop на t={moment}: {action.value}")

    def test_prompt_outside_butcher_states_does_not_stop_either(self):
        """Промпт виден в SEARCH: ждём и не нажимаем ничего вслепую."""
        self.bot.state = "SEARCH"
        action = self.bot.step(blind(harvest=True), 1.0)
        self.assertEqual(action.kind, "release")
        action = self.bot.step(blind(harvest=True), 9.0)
        self.assertNotEqual(action.kind, "stop")

    def test_prompt_resets_unknown_timer(self):
        """После возврата нормального кадра таймер начинается заново, а не «должен»."""
        action = self.bot.step(blind(), 1.0)          # начали копить unknown
        self.assertEqual(action.kind, "release")
        self.bot.step(blind(harvest=True), 4.0)       # промпт сбросил таймер
        action = self.bot.step(blind(), 6.0)          # снова слепой кадр
        self.assertEqual(action.kind, "release")
        action = self.bot.step(blind(), 9.0)          # 5 с от сброса — ещё рано
        self.assertNotEqual(action.kind, "stop")

    def test_blind_screen_without_prompts_still_stops(self):
        """Регресс: если экрана нет вообще (свернули игру), бот обязан остановиться."""
        self.bot.step(Observation(), 1.0)
        self.assertEqual(self.bot.step(Observation(), 8.0).kind, "stop")

    def test_menu_still_blocks_actions(self):
        """Меню (инвентарь) по-прежнему приоритетнее промпта."""
        action = self.bot.step(Observation(equipment=True, harvest=True), 1.0)
        self.assertNotEqual(action.kind, "tap")


if __name__ == "__main__":
    unittest.main(verbosity=2)
