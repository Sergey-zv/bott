"""Регрессия 20.11.2026: «No spare hunting knives detected» на полном списке ножей.

Кадр `fixtures/knife-list-2026-11-20.jpg` — реальный снимок из сессии (raw-001560.jpg,
23:13:31). Окно «Снаряжение > Охотничий нож» открыто, в сетке ~50 ножей. Бот искал
шаблон `knife_available` только в первом слоте (регион [.055,.145,.10,.23]) с порогом
0.72, получал 0.665 и через 2-3 кадра писал «No spare hunting knives detected», после
чего останавливал весь фарм.

Здесь проверяются обе части фикса:
  * vision — поиск иконки по всей сетке и в нескольких масштабах (порог 0.62);
  * controller — «пусто» объявляется только после settle-окна и подтверждений,
    а не в первых кадрах, пока сетка ещё рисуется; плюс повтор клика по слоту,
    если список не открылся.
"""
import json
import unittest

import numpy as np

from controller import Controller
from vision import ROOT, Observation, best_template_score, crop, edges, normalize, read_image

FIXTURE = ROOT / "fixtures" / "knife-list-2026-11-20.jpg"


def config(**overrides):
    data = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data.update(overrides)
    return data


def manifest_item(kind):
    manifest = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))
    return next(item for item in manifest if item["kind"] == kind)


def knife_score(image, item):
    template = edges(read_image(ROOT / "assets" / item["file"]))
    search = crop(edges(image), item["region"])
    return best_template_score(search, template, item.get("scales") or (1.0,))


def menu(**kwargs):
    """Окно списка ножей открыто: equipment + knife_list, мир не виден."""
    return Observation(equipment=True, knife_list=True, world_visible=False,
                       health_state="unknown", **kwargs)


class KnifeAvailableVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = normalize(read_image(FIXTURE))
        cls.item = manifest_item("knife_available")

    def test_full_knife_list_is_detected(self):
        """На реальном кадре с 50 ножами иконка должна находиться."""
        score = knife_score(self.image, self.item)
        threshold = float(self.item.get("threshold", 0.62))
        self.assertGreaterEqual(score, threshold,
                                f"knife_available={score:.3f} < {threshold}")
        self.assertGreaterEqual(score, float(config().get("knife_available_threshold", 0.62)))

    def test_old_narrow_region_reproduces_the_bug(self):
        """Старый регион+порог 0.72 действительно не находили нож (это и был баг)."""
        old = {"file": "knife_available-14.png", "region": [0.055, 0.145, 0.10, 0.23]}
        self.assertLess(knife_score(self.image, old), float(config()["ui_threshold"]))

    def test_empty_grid_is_not_reported_as_available(self):
        """Пустая сетка (иконки затёрты) не должна считаться «нож есть»."""
        image = self.image.copy()
        x1, y1, x2, y2 = self.item["region"]
        height, width = image.shape[:2]
        image[round(y1 * height):round(y2 * height), round(x1 * width):round(x2 * width)] = 0
        self.assertLess(knife_score(image, self.item), float(self.item.get("threshold", 0.62)))


class KnifeAvailableControllerTests(unittest.TestCase):
    def test_no_spare_not_declared_during_settle(self):
        """Сетка ещё рисуется — «ножей нет» на первых кадрах не объявляем."""
        bot = Controller(config(knife_slot_settle_seconds=1.5))
        bot.transition("KNIFE_SLOT", 0.0)
        for moment in (0.4, 0.8, 1.2):
            action = bot.step(menu(knife_available=False), moment)
            self.assertNotEqual(action.kind, "stop", f"stop на t={moment}")

    def test_no_spare_declared_after_settle_and_confirmations(self):
        """Пустота подтверждается только после settle + stable_frames кадров."""
        bot = Controller(config(knife_slot_settle_seconds=1.5, stable_frames=3))
        bot.transition("KNIFE_SLOT", 0.0)
        action = None
        for moment in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
            action = bot.step(menu(knife_available=False), moment)
            if action.kind == "stop":
                break
        self.assertEqual(action.kind, "stop")
        self.assertIn("No spare", bot.reason)

    def test_full_list_equips_after_settle(self):
        """Ножи есть — после settle нажимаем F (Надеть)."""
        bot = Controller(config(knife_slot_settle_seconds=1.5))
        bot.transition("KNIFE_SLOT", 0.0)
        self.assertNotEqual(bot.step(menu(knife_available=True), 0.8).kind, "tap")
        action = bot.step(menu(knife_available=True), 2.0)
        self.assertEqual((action.kind, action.value), ("tap", bot.c["equip_key"]))

    def test_slot_click_retried_when_list_does_not_open(self):
        """Клик не открыл список — повторяем клик, а не сдаёмся молча."""
        bot = Controller(config(knife_slot_retry_seconds=2.5, knife_slot_click_max_retries=1,
                                menu_timeout=30))
        bot.transition("KNIFE_SLOT", 0.0)
        early = bot.step(Observation(equipment=True), 1.0)
        self.assertNotEqual(early.kind, "click")
        retry = bot.step(Observation(equipment=True), 2.6)
        self.assertEqual((retry.kind, retry.value), ("click", bot.c["knife_slot"]))
        again = bot.step(Observation(equipment=True), 5.4)
        self.assertNotEqual(again.kind, "click")


if __name__ == "__main__":
    unittest.main(verbosity=2)
