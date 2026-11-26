"""Тесты на тайминги меню ножа (KNIFE_OPEN / KNIFE_SLOT).

Сценарий из боя (18.11, 12:42): на медленном ПК (кадр 678 мс) инвентарь открывался долго,
и через жёсткие 5 с бот падал с «Equipment menu confirmation failed: KNIFE_SLOT»,
хотя ничего страшного не произошло.
"""
import json
import unittest

from controller import Controller
from vision import ROOT, Observation


def config(**overrides):
    data = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data.update(overrides)
    return data


def world(**kwargs):
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", **kwargs)


def menu(**kwargs):
    """Окно инвентаря открыто: мир не виден, equipment=True."""
    return Observation(equipment=True, world_visible=False, health_state="unknown", **kwargs)


class MenuTimingTests(unittest.TestCase):
    def test_slow_slot_menu_does_not_stop_at_five_seconds(self):
        """Жёстких 5 с больше нет: на медленном ПК бот ждёт дольше."""
        bot = Controller(config(menu_timeout=15))
        bot.transition("KNIFE_SLOT", 0.0)
        for moment in (1.0, 3.0, 5.5, 7.0, 9.0, 12.0):
            action = bot.step(menu(knife_list=False), moment)
            self.assertNotEqual(action.kind, "stop", f"stop на t={moment}")

    def test_slot_menu_stops_when_knife_really_missing(self):
        """Ножа нет и меню не поддалось — останавливаемся с понятным текстом."""
        bot = Controller(config(menu_timeout=8))
        bot.transition("KNIFE_SLOT", 0.0)
        action = bot.step(world(missing_knife=True), 12.0)
        self.assertEqual(action.kind, "stop")
        self.assertIn("нож", action.value)

    def test_slot_menu_timeout_without_missing_knife_continues_farming(self):
        """Меню не успело открыться, но нож на месте — сессия продолжается."""
        bot = Controller(config(menu_timeout=8))
        bot.transition("KNIFE_SLOT", 0.0)
        action = bot.step(world(missing_knife=False), 12.0)
        self.assertNotEqual(action.kind, "stop")
        self.assertEqual(bot.state, "SEARCH")

    def test_equipment_key_retry_waits_longer_than_before(self):
        """Ретрай I ждёт дольше анимации инвентаря: на 1.6 с уже не жмём."""
        bot = Controller(config(knife_open_retry_seconds=2.5))
        bot.transition("KNIFE_OPEN", 0.0)
        self.assertNotEqual(bot.step(world(), 1.6).kind, "tap")
        self.assertEqual(bot.step(world(), 2.6).kind, "tap")

    def test_equipment_key_retries_are_limited(self):
        """Повторов не больше knife_open_max_retries — иначе бот будет мигать инвентарём."""
        bot = Controller(config(knife_open_retry_seconds=1.0, knife_open_max_retries=2))
        bot.transition("KNIFE_OPEN", 0.0)
        taps = 0
        for moment in (1.1, 2.1, 3.1, 4.1, 5.1):
            if bot.step(world(), moment).kind == "tap":
                taps += 1
        self.assertEqual(taps, 2)

    def test_equipment_key_is_retried_when_nothing_happened(self):
        """Если окно вообще не появилось — повтор I остаётся (иначе бот зависнет)."""
        bot = Controller(config(knife_open_retry_seconds=1.0))
        bot.transition("KNIFE_OPEN", 0.0)
        action = bot.step(world(), 1.2)
        self.assertEqual(action.kind, "tap")
        self.assertEqual(action.value, bot.c["equipment_key"])

    def test_knife_click_happens_on_equipment_frame(self):
        """Клик по слоту ножа идёт по координате knife_slot из config.json."""
        bot = Controller(config())
        bot.transition("KNIFE_OPEN", 0.0)
        action = bot.step(menu(), 0.4)
        self.assertEqual(action.kind, "click")
        self.assertEqual(action.value, bot.c["knife_slot"])

    def test_settle_seconds_respected_before_equip_key(self):
        """F жмём только после паузы knife_slot_settle_seconds."""
        bot = Controller(config(knife_slot_settle_seconds=3.0))
        bot.transition("KNIFE_SLOT", 0.0)
        early = bot.step(menu(knife_list=True, knife_available=True), 1.0)
        self.assertNotEqual(early.kind, "tap")
        late = bot.step(menu(knife_list=True, knife_available=True), 3.5)
        self.assertEqual(late.kind, "tap")
        self.assertEqual(late.value, bot.c["equip_key"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
