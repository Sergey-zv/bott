"""Regression tests for the MMB lock, approach walking and attack-duration fixes.

Covers three field reports:
  1. "sometimes the bot does not press MMB"  -> lock budget per engagement, tap verification,
     precise aiming for the last attempts.
  2. "does not run up to the turtle"         -> keep W held while steering, walk instead of
     spinning in place, do not cancel a distant approach while it is gaining ground.
  3. "attacks for too long"                  -> hard cap per ATTACK state, contact tracking,
     bounded close-in steps.
"""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np
from controller import Controller
from marker_model import Marker
from screen_state import ScreenState
from vision import ROOT, Detection, Observation, Vision


def config():
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def world(**kwargs):
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", **kwargs)


def det(x1, y1, x2, y2, name="turtle", score=0.9):
    return Detection((x1, y1, x2 - x1, y2 - y1), score, name)


class MmbLockTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())
        # small distant turtle slightly right of center: dx=+310 (inside mmb_aim_tolerance 0.28W)
        self.off_center = det(936, 220, 964, 244, score=0.85)

    def test_first_lock_tap_happens_for_reachable_target(self):
        self.bot.transition("APPROACH", 0.0)
        act = self.bot.step(world(turtle=self.off_center), 0.2)
        self.assertEqual((act.kind, act.value), ("mouse_tap", "middle"))
        self.assertGreater(self.bot.mmb_attempts, 0)

    def test_lock_budget_is_fresh_for_every_new_engagement(self):
        self.bot.transition("APPROACH", 0.0)
        taps = 0
        for i in range(1, 200):
            act = self.bot.step(world(turtle=self.off_center), i * 0.25)
            if (act.kind, act.value) == ("mouse_tap", "middle"):
                taps += 1
        self.assertGreater(taps, 0)
        # A new approach must not inherit an exhausted attempt counter from the previous one.
        self.bot.transition("SEARCH", 59.0, 0.1)
        self.bot.transition("APPROACH", 59.2)
        self.assertEqual(self.bot.mmb_attempts, 0)
        retry_at = max(59.3, self.bot.next_mmb_at + 0.1)
        act = self.bot.step(world(turtle=self.off_center), retry_at)
        self.assertEqual((act.kind, act.value), ("mouse_tap", "middle"))

    def test_failed_tap_is_retried_before_the_full_cooldown(self):
        self.bot.transition("APPROACH", 0.0)
        first = self.bot.step(world(turtle=self.off_center), 0.1)
        self.assertEqual((first.kind, first.value), ("mouse_tap", "middle"))
        verify = float(self.bot.c["mmb_verify_seconds"])
        # No locked reticle appeared: after the verification window the retry must come earlier
        # than the plain cooldown would have allowed (a tap eaten by the game is not a lost turn).
        self.bot.step(world(turtle=self.off_center), 0.1 + verify + 0.05)
        self.assertLessEqual(
            self.bot.next_mmb_at,
            0.1 + verify + 0.05 + float(self.bot.c["mmb_retry_seconds"]) + 1e-9,
        )
        self.assertGreater(self.bot.mmb_failed_taps, 0)

    def test_last_lock_attempts_require_precise_aim(self):
        self.bot.transition("APPROACH", 0.0)
        self.bot.mmb_attempts = int(self.bot.c["mmb_recenter_after_attempts"])
        self.bot.next_mmb_at = -100.0
        act = self.bot.step(world(turtle=self.off_center), 0.2)
        self.assertNotEqual((act.kind, act.value), ("mouse_tap", "middle"))
        # With the reticle on the turtle the remaining attempt is used instead of wasted.
        centered = det(626, 330, 654, 354, score=0.85)
        act2 = self.bot.step(world(turtle=centered), 0.5)
        self.assertEqual((act2.kind, act2.value), ("mouse_tap", "middle"))


class ApproachWalkingTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())
        self.bot.c["mmb_lock_on_turtle"] = False

    def test_walks_and_steers_inside_extended_cone_instead_of_turning_in_place(self):
        self.bot.transition("APPROACH", 0.0)
        # cx=282 -> dx=-358 (0.28W): outside the 0.22W turn cone, inside the 0.30W walk cone.
        side = det(256, 280, 308, 330)
        act = self.bot.step(world(turtle=side), 0.2)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertIsNotNone(act.steer, "walking while steering must keep a camera steer")
        self.assertLess(act.steer[0], 0)

    def test_starts_walking_when_camera_turns_do_not_reduce_the_error(self):
        # Wrong mouse gain / map edge: turns keep the same offset forever. Walking is the only
        # way to reach the turtle, so the bot must stop spinning and run instead.
        self.bot.c["mouse_gain_x"] = 0.0
        self.bot.transition("APPROACH", 0.0)
        far = det(60, 260, 170, 360)
        kinds = [self.bot.step(world(turtle=far), i * 0.25).kind for i in range(1, 9)]
        self.assertIn("move", kinds[:4])
        self.assertIn("hold", kinds[6:])

    def test_distant_approach_is_not_cancelled_while_target_gets_closer(self):
        self.bot.transition("APPROACH", 0.0)
        timeout = float(self.bot.c["approach_timeout"])
        width = 40
        t = 0.4
        while t <= timeout + 4.0:
            width += 3                      # target slowly grows: we are closing the distance
            self.bot.step(world(turtle=det(300, 300, 300 + width, 300 + width)), t)
            t += 0.5
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual(self.bot.failures, 0)

    def test_approach_still_fails_when_there_is_no_progress_at_all(self):
        self.bot.transition("APPROACH", 0.0)
        timeout = float(self.bot.c["approach_timeout"])
        static = det(300, 250, 360, 300)
        for i in range(1, int(timeout / 0.5) + 3):
            self.bot.step(world(turtle=static), i * 0.5)
        self.assertNotEqual(self.bot.state, "APPROACH")


class AttackDurationTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(config())
        self.bot.transition("ATTACK", 0.0)
        self.turtle = det(520, 300, 750, 450)

    def _locked_world(self, **kwargs):
        return world(turtle=self.turtle, camera_locked=True,
                     locked_marker=Marker(600, 350, 8, .8, kind="locked"), **kwargs)

    def test_stops_attacking_far_before_attack_timeout_when_nothing_happens(self):
        clicks = 0
        left_at = None
        for i in range(1, 200):
            t = i * 0.25
            act = self.bot.step(self._locked_world(), t)
            if (act.kind, act.value) == ("mouse_tap", "left"):
                clicks += 1
            if self.bot.state != "ATTACK":
                left_at = t
                break
        self.assertIsNotNone(left_at, "still swinging after the whole attack_timeout")
        self.assertLess(left_at, float(self.bot.c["attack_timeout"]) / 2)
        self.assertGreater(clicks, 0)

    def test_keeps_fighting_while_a_live_enemy_hp_bar_is_visible(self):
        for i in range(1, 33):                      # 8 seconds of a real fight
            self.bot.step(world(turtle=self.turtle, enemy_hp=True, enemy_hp_center=(640, 220)), i * 0.25)
        self.assertEqual(self.bot.state, "ATTACK")

    def test_close_in_steps_are_bounded_so_clicks_are_not_starved(self):
        medium = det(530, 300, 750, 420)
        steps = 0
        for i in range(1, 90):
            act = self.bot.step(world(turtle=medium), i * 0.3)
            if act.kind == "hold" and act.value == "W":
                steps += 1
            if self.bot.state != "ATTACK":
                break
        self.assertGreater(steps, 0)
        self.assertLessEqual(
            steps,
            int(self.bot.c["attack_close_steps_max"]) + int(self.bot.c["attack_reach_steps_max"]),
        )

    def test_swinging_without_any_contact_moves_closer_instead_of_clicking_air(self):
        # Camera stays locked but nothing on screen ever reacts (no HP bar, no green, box frozen):
        # hits are clearly not landing, so the bot must close the gap instead of clicking air.
        reach_act = None
        reach_at = None
        for i in range(1, 41):                      # up to 10 seconds
            t = i * 0.25
            act = self.bot.step(self._locked_world(), t)
            if self.bot.attack_reach_steps:
                reach_act, reach_at = act, t
                break
        self.assertIsNotNone(reach_act, "never tried to close the gap while clicking air")
        self.assertEqual((reach_act.kind, reach_act.value), ("hold", "W"))
        self.assertGreaterEqual(reach_at, float(self.bot.c["attack_no_progress_seconds"]))
        self.assertLessEqual(self.bot.attack_reach_steps, int(self.bot.c["attack_reach_steps_max"]))


class ExitGuardRefreshTests(unittest.TestCase):
    def test_exit_model_runs_once_per_refresh_but_geometry_is_recomputed(self):
        cfg = config()
        cfg["exit_guard"]["refresh_seconds"] = 1.0
        turtle_det = Mock()
        turtle_det.detect.return_value = []
        exit_det = Mock()
        exit_det.available = True
        exit_det.detect.return_value = [
            det(round(0.515 * 1280), round(0.335 * 720), round(0.785 * 1280), round(0.460 * 720),
                "exit_camp"),
            det(round(0.665 * 1280), round(0.380 * 720), 1280, round(0.675 * 720), "exit_log"),
        ]
        vision = Vision(cfg, detector=turtle_det, exit_guard=exit_det)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        with patch.object(vision.screen, "observe", return_value=ScreenState(True, True, "healthy")):
            first, _ = vision.observe(frame, now=10.0)
            second, _ = vision.observe(frame, now=10.5)
            third, _ = vision.observe(frame, now=11.2)
        self.assertEqual(exit_det.detect.call_count, 2)
        self.assertTrue(first.exit_close)
        self.assertEqual(first.exit_close, second.exit_close)
        self.assertEqual(len(second.exit_boxes), 2)
        self.assertTrue(third.exit_close)


if __name__ == "__main__":
    unittest.main()
