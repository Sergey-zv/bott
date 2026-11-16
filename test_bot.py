"""No real keyboard/mouse input in tests: all operating-system calls are mocked."""
import ctypes
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from bot import control_gate
from controller import Controller
from vision import ROOT, Detection, Observation, normalize
from windows_io import INPUT, Interrupted, SafeInput


def config():
    return json.loads((ROOT / "config.json").read_text("utf-8"))


def world(**kwargs):
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", **kwargs)


class StateTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())

    def test_no_actions_on_unknown_screen(self):
        self.assertEqual(self.bot.step(Observation(), 1).kind, "release")
        self.assertEqual(self.bot.step(Observation(), 8).kind, "stop")

    def test_low_hp_blocks_actions(self):
        self.assertEqual(self.bot.step(Observation(hud=True), 1).kind, "release")

    def test_green_alone_does_not_harvest(self):
        action = self.bot.step(world(green=True), 1)
        self.assertNotEqual(action.kind, "tap")

    def test_stable_target_required(self):
        obs = world(turtle=Detection((200, 200, 150, 130), .9, "test"))
        for t in (1, 2):
            self.bot.step(obs, t)
            self.assertEqual(self.bot.state, "SEARCH")
        self.bot.step(obs, 3)
        self.assertEqual(self.bot.state, "APPROACH")

    def test_changing_targets_not_stable(self):
        for t in range(1, 8):
            target = Detection((100 if t % 2 else 900, 200, 150, 130), .9, "test")
            self.bot.step(world(turtle=target), t)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_attack_enters_without_lock_when_not_required(self):
        self.bot.transition("APPROACH", 1)
        obs = world(turtle=Detection((570, 200, 160, 130), .9, "test"))
        self.assertEqual(self.bot.step(obs, 2).kind, "release")
        self.assertEqual(self.bot.state, "ATTACK")
        self.assertEqual(self.bot.step(obs, 3).kind, "hold")
        self.assertEqual(self.bot.step(obs, 3).value, "R")

    def test_attack_requires_three_locks(self):
        self.bot.c["attack_requires_target_lock"] = True
        self.bot.transition("APPROACH", 1)
        obs = world(turtle=Detection((570, 200, 160, 130), .9, "test"), target_lock=True)
        for t in (2, 3, 4):
            self.bot.step(obs, t)
        self.assertEqual(self.bot.state, "ATTACK")
        action = self.bot.step(obs, 5)
        self.assertEqual((action.kind, action.value), ("hold", "R"))

    def test_attack_hold_budget_finishes_and_resumes_search(self):
        self.bot.transition("ATTACK", 0)
        obs = world(turtle=Detection((570, 200, 160, 130), .9, "test"))
        held_total = 0.0
        emitted = []
        for t in range(1, 40):
            action = self.bot.step(obs, t)
            if action.kind == "hold":
                held_total += action.duration
                emitted.append(action.duration)
            if self.bot.state != "ATTACK":
                break
        self.assertAlmostEqual(held_total, self.bot.c["kill_hold_seconds"], places=2)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertTrue(emitted)
        self.assertTrue(all(d <= self.bot.c["attack_pulse"] for d in emitted))

    def test_lost_lock_releases_attack_when_lock_required(self):
        self.bot.c["attack_requires_target_lock"] = True
        self.bot.transition("ATTACK", 1)
        action = self.bot.step(world(turtle=Detection((570, 200, 160, 130), .9, "test")), 2)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.bot.state, "ATTACK")
        self.bot.step(world(turtle=Detection((570, 200, 160, 130), .9, "test")), 3)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_brief_target_miss_within_grace_does_not_fail(self):
        self.bot.transition("APPROACH", 0)
        action = self.bot.step(world(), .5)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual(self.bot.failures, 0)

    def test_approach_lost_target_fails_after_grace(self):
        self.bot.transition("APPROACH", 0)
        action = self.bot.step(world(), 2)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(self.bot.failures, 1)

    def test_approach_walks_toward_small_centered_target(self):
        self.bot.transition("APPROACH", 0)
        small = Detection((560, 250, 90, 80), .9, "turtle")
        action = self.bot.step(world(turtle=small), 1)
        self.assertEqual((action.kind, action.value), ("hold", "W"))
        self.assertEqual(self.bot.state, "APPROACH")

    def test_repeated_failures_stop(self):
        for attempt in range(3):
            self.bot.transition("APPROACH", attempt)
            action = self.bot.step(world(), attempt + 2)
        self.assertEqual(action.kind, "stop")

    def test_harvest_only_after_confirmation(self):
        for t in range(4):
            action = self.bot.step(world(harvest=True), t)
        self.assertEqual((action.kind, action.value), ("tap", "F"))
        self.assertEqual(self.bot.state, "HARVEST")

    def test_busy_never_cancelled(self):
        for t in range(5):
            self.assertEqual(self.bot.step(world(busy=True), t).kind, "release")
        self.assertEqual(self.bot.state, "HARVEST")

    def test_harvest_count_needs_animation(self):
        self.bot.transition("HARVEST", 1)
        for t in (2, 3, 4):
            self.bot.step(world(), t)
        self.assertEqual(self.bot.harvests, 0)
        self.bot.step(world(busy=True), 5)
        for t in (6, 7, 8):
            self.bot.step(world(green=False, harvest=False), t)
        self.assertEqual(self.bot.harvests, 1)

    def test_harvest_retries_on_lingering_carcass(self):
        self.bot.transition("HARVEST", 0)
        self.bot.step(world(busy=True), 1)      # busy animation starts
        observed = []
        for t in (2, 3, 4, 5):
            act = self.bot.step(world(green=True, harvest=True, busy=False), t)
            observed.append(act.kind)
        # lingering carcass + prompt triggers a bounded F retry, not a blind stop
        self.assertEqual(observed.count("tap"), 1)
        self.assertLessEqual(self.bot.harvest_attempts, self.bot.c["max_harvest_attempts"])

    def test_full_harvest_flow_from_confirm_to_search(self):
        for t in (1, 2, 3, 4):
            self.bot.step(world(harvest=True), t)
        self.assertEqual(self.bot.state, "HARVEST")
        # busy anim then carcass disappears -> harvest confirmed, back to search
        self.bot.step(world(busy=True), 5)
        self.bot.step(world(), 6)
        for t in (7, 8, 9):
            self.bot.step(world(green=False, harvest=False), t)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(self.bot.harvests, 1)

    def test_post_kill_enters_loot_and_walks_to_carcass(self):
        self.bot.transition("ATTACK", 0)
        self.bot.attack_held = self.bot.c["kill_hold_seconds"]  # force attack to finish
        target = Detection((570, 200, 160, 130), .9, "test")
        act = self.bot.step(world(turtle=target, green=True, green_center=(640, 360)), 1)
        # after remaining<=0 with a carcass visible -> LOOT
        self.assertEqual(self.bot.state, "LOOT")
        # and next frame walks toward the carcass glow
        act = self.bot.step(world(turtle=None, green=True, green_center=(640, 360)), 1.2)
        self.assertEqual(act.kind, "hold")

    def test_one_missing_knife_frame_not_enough(self):
        action = self.bot.step(world(missing_knife=True), 1)
        self.assertEqual(action.kind, "release")
        self.bot.step(world(), 2)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_missing_knife_opens_equipment(self):
        for t in range(4):
            action = self.bot.step(world(missing_knife=True), t)
        self.assertEqual((action.kind, action.value), ("tap", "I"))

    def test_knife_list_without_spares_stops(self):
        self.bot.transition("KNIFE_SLOT", 1)
        for t in (2, 3, 4):
            action = self.bot.step(Observation(equipment=True, knife_list=True), t)
        self.assertEqual(action.kind, "stop")
        self.assertIn("No spare", self.bot.reason)

    def test_menu_timeout(self):
        self.bot.transition("KNIFE_OPEN", 1)
        self.assertEqual(self.bot.step(Observation(), 7).kind, "stop")

    def test_full_knife_flow(self):
        self.bot.transition("KNIFE_OPEN", 0)
        steps = [
            (1, Observation(equipment=True), "click"),
            (2, Observation(equipment=True, knife_list=True, knife_available=True), "release"),
            (3, Observation(equipment=True, knife_list=True, knife_available=True), "tap"),
            (4, Observation(equipment=True, knife_list=True, knife_available=True), "tap"),
            (5, Observation(equipment=True, knife_list=True, knife_available=True), "tap"),
            (6, world(), "release"),
        ]
        for t, obs, kind in steps:
            self.assertEqual(self.bot.step(obs, t).kind, kind)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_second_esc_waits_for_world(self):
        self.bot.transition("KNIFE_ESC2", 0)
        self.assertEqual(self.bot.step(Observation(equipment=True), 1).kind, "tap")
        self.assertEqual(self.bot.state, "KNIFE_ESC2")
        self.assertEqual(self.bot.step(world(), 2).kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.window = Mock()
        self.window.focused.return_value = True
        self.io = SafeInput(self.window)

    def test_input_struct_size(self):
        self.assertEqual(ctypes.sizeof(INPUT), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)

    def test_focus_loss_prevents_key(self):
        self.window.focused.return_value = False
        with patch("windows_io.down", return_value=False), patch.object(self.io, "key") as key:
            with self.assertRaises(Interrupted):
                self.io.hold("R", .01)
            key.assert_not_called()

    def test_exception_releases_held_key(self):
        with patch("windows_io.down", return_value=False), \
                patch.object(self.io, "key") as key, \
                patch.object(self.io, "sleep", side_effect=Interrupted("stop")):
            with self.assertRaises(Interrupted):
                self.io.hold("R", .1)
            self.assertEqual(key.call_args_list[-1].args, (ord("R"), True))
            self.assertEqual(self.io.held, set())

    def test_send_failure_still_attempts_key_release(self):
        with patch("windows_io.down", return_value=False), \
                patch.object(self.io, "key", side_effect=[RuntimeError("blocked"), None]) as key:
            with self.assertRaises(RuntimeError):
                self.io.hold("R", .1)
            self.assertEqual(key.call_args_list[-1].args, (ord("R"), True))

    def test_release_tries_all_keys(self):
        self.io.held = {65, 66}
        with patch.object(self.io, "key", side_effect=[RuntimeError("a"), None]) as key:
            with self.assertRaises(RuntimeError):
                self.io.release()
            self.assertEqual(key.call_count, 2)

    def test_emergency_prevents_mouse(self):
        with patch("windows_io.down", side_effect=lambda vk: vk == 0x79), \
                patch.object(self.io, "send") as send:
            with self.assertRaises(Interrupted):
                self.io.move(10, 0)
            send.assert_not_called()

    def test_watchdog_interrupt_prevents_input(self):
        self.io.interrupted = lambda: True
        with patch.object(self.io, "send") as send:
            with self.assertRaises(Interrupted):
                self.io.move(10, 0)
            send.assert_not_called()

    def test_control_gate_default_closed(self):
        with self.assertRaises(RuntimeError):
            control_gate(config())

    def test_control_gate_rejects_failed_evaluation(self):
        c = config()
        c.update(allow_control=True, calibration_confirmed=True)
        with patch("bot.json.loads", return_value={"passed": False}), self.assertRaises(RuntimeError):
            control_gate(c)

    def test_wrong_aspect_ratio_rejected(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((800, 800, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
