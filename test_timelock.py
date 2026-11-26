"""Тесты ограничения срока. Сеть и время подменяются, реальный интернет не нужен."""
import importlib
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import timelock


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


class TimelockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(timelock, "STATE_DIRS", [self.root / "license"]),
            patch.object(timelock, "BUILD_DAYS", 7),
            patch.object(timelock, "BUILD_ID", "test-7d"),
            patch.object(timelock, "BUILD_HMAC_KEY", "secret-key"),
            patch.object(timelock, "BUILD_MINUTES", 0),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in self.patches:
            item.stop()

    def test_source_build_has_no_limit(self):
        with patch.object(timelock, "BUILD_DAYS", 0), patch.object(timelock, "BUILD_MINUTES", 0):
            self.assertTrue(timelock.check(net_time=None, local_time=utc(2026, 1, 1)).ok)

    def test_first_run_activates_and_goes_ok(self):
        status = timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        self.assertEqual(status.state, "ok")
        self.assertAlmostEqual(status.days_left, 7, places=1)
        self.assertTrue((self.root / "license" / "timelock.json").exists())

    def test_time_comes_from_network_and_expires(self):
        timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        # через 6 дней ещё работает
        status = timelock.check(net_time=utc(2026, 11, 24, 10), local_time=utc(2026, 11, 24, 10))
        self.assertEqual(status.state, "ok")
        self.assertLess(status.days_left, 1.1)
        # через 8 дней — истёк
        status = timelock.check(net_time=utc(2026, 11, 26, 10), local_time=utc(2026, 11, 26, 10))
        self.assertEqual(status.state, "expired")

    def test_clock_rollback_does_not_extend_term(self):
        timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        timelock.check(net_time=utc(2026, 11, 24, 10), local_time=utc(2026, 11, 24, 10))
        # покупатель перевёл часы на месяц назад и сидит без сети
        status = timelock.check(net_time=None, local_time=utc(2026, 10, 20, 10))
        self.assertEqual(status.state, "ok")  # время берётся из водяного знака, не из часов
        self.assertLessEqual(status.days_left, 1.1)

    def test_no_network_after_first_day_gives_grace_then_asks_for_net(self):
        timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        # 12 часов без сети — работаем
        status = timelock.check(net_time=None, local_time=utc(2026, 11, 18, 22))
        self.assertEqual(status.state, "ok")
        # 60 часов без сети — просим подключиться (срок при этом ещё не вышел)
        status = timelock.check(net_time=None, local_time=utc(2026, 11, 21, 2))
        self.assertEqual(status.state, "needs_net")

    def test_hand_edited_state_is_rejected(self):
        timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        path = self.root / "license" / "timelock.json"
        text = path.read_text(encoding="utf-8").replace("2026-11-18", "2026-12-18")
        path.write_text(text, encoding="utf-8")
        # подпись не сойдётся -> считаем, что активации нет -> новый первый запуск
        status = timelock.check(net_time=utc(2026, 11, 18, 11), local_time=utc(2026, 11, 18, 11))
        self.assertEqual(status.state, "ok")

    def test_state_is_mirrored_and_older_copy_is_ignored(self):
        timelock.check(net_time=utc(2026, 11, 18, 10), local_time=utc(2026, 11, 18, 10))
        second = self.root / "second"
        with patch.object(timelock, "STATE_DIRS", [second]):
            timelock.save_state({"build_id": "x", "days": 7,
                                 "first_seen": utc(2026, 11, 1).isoformat(),
                                 "last_seen": utc(2026, 11, 1).timestamp(),
                                 "last_net": 0.0, "runs": 1})
        status = timelock.check(net_time=utc(2026, 11, 18, 11), local_time=utc(2026, 11, 18, 11))
        self.assertEqual(status.state, "ok")
        self.assertGreater(status.days_left, 6.9)

    def test_wipe_removes_code_and_weights_only(self):
        (self.root / "bot.py").write_text("x", encoding="utf-8")
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        (self.root / "models").mkdir()
        (self.root / "models" / "turtles.pt").write_bytes(b"w")
        with patch.object(timelock, "ROOT", self.root):
            removed = timelock._wipe_build()
        self.assertIn("bot.py", removed)
        self.assertFalse((self.root / "bot.py").exists())
        self.assertFalse((self.root / "models" / "turtles.pt").exists())
        self.assertTrue((self.root / "config.json").exists())  # настройки не трогаем
        self.assertTrue((self.root / "СРОК_ИСТЁК.txt").exists())

    def test_minutes_build_expires_in_minutes(self):
        with patch.object(timelock, "BUILD_DAYS", 0), \
                patch.object(timelock, "BUILD_MINUTES", 5):
            start = datetime(2026, 11, 18, 10, 0, tzinfo=timezone.utc)
            status = timelock.check(net_time=start, local_time=start)
            self.assertEqual(status.state, "ok")
            self.assertIn("5 мин", status.message)
            status = timelock.check(net_time=start + timedelta(minutes=3),
                                    local_time=start + timedelta(minutes=3))
            self.assertEqual(status.state, "ok")
            status = timelock.check(net_time=start + timedelta(minutes=6),
                                    local_time=start + timedelta(minutes=6))
            self.assertEqual(status.state, "expired")

    def test_human_left_formats(self):
        self.assertEqual(timelock.human_left(5), "5 мин")
        self.assertEqual(timelock.human_left(90), "1 ч 30 мин")
        self.assertEqual(timelock.human_left(7 * 1440), "7.0 дн.")

    def test_enforce_does_nothing_for_source_build(self):
        with patch.object(timelock, "BUILD_DAYS", 0), patch.object(timelock, "BUILD_MINUTES", 0):
            self.assertIsNone(timelock.enforce_or_exit())


if __name__ == "__main__":
    unittest.main()
