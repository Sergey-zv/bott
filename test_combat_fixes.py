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
    example = ROOT / "config.example.json"
    src = example if example.is_file() else (ROOT / "config.json")
    return json.loads(src.read_text(encoding="utf-8"))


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


class RecoveryAndScanPacingTests(unittest.TestCase):
    def test_approach_pending_timeout_does_not_stop_bot_or_drop_closing_target(self):
        # Exact regression from user log (18:37:42 -> 18:37:56): distant turtle closing in
        # with enemy_hp=True flickers to target=None, target_pending=True past approach_timeout.
        bot = Controller(config())
        bot.failures = bot.c["max_failures"] - 1
        bot.transition("APPROACH", 0.0)
        bot.engagement_id = 79
        timeout = float(bot.c["approach_timeout"])
        # Target grows steadily right up to approach_timeout.
        bot.step(world(turtle=det(600, 300, 660, 350), target_id=79), 1.0)
        bot.step(world(turtle=det(590, 290, 710, 380), target_id=79, enemy_hp=True), timeout - 0.5)
        # Brief pending flicker past approach_timeout while closing + enemy_hp=True -> MUST NOT stop!
        act = bot.step(world(turtle=None, target_id=79, target_pending=True, enemy_hp=True), timeout + 1.0)
        self.assertNotEqual(act.kind, "stop")
        self.assertEqual(bot.state, "APPROACH")
        # Even past hard cap -> cleanly returns to SEARCH instead of STOPPED!
        hard_cap = float(bot.c.get("approach_max_seconds", 40.0))
        act_cap = bot.step(world(turtle=None, target_id=79, target_pending=True), hard_cap + 1.0)
        self.assertNotEqual(act_cap.kind, "stop")
        self.assertEqual(bot.state, "SEARCH")

    def test_search_circle_lifts_camera_only_once_until_harvest(self):
        # Even with legacy config search_circle_lift_max=2 and repeated APPROACH -> SEARCH
        # bounces, camera lifts UP after a 360 scan ONLY ONCE, and after 2 extra empty circles
        # safely drops back down once (never repeatedly lifts into the sky).
        cfg = config()
        cfg["search_circle_lift_max"] = 2
        cfg["search_scan_360_counts"] = 1000
        cfg["scan_step"] = 500
        cfg["scan_settle_frames"] = 0
        bot = Controller(cfg)
        lifts_up = []
        drops_down = []
        t = 1.0
        for step_idx in range(12):
            act = bot.step(world(), t)
            if act.kind == "move" and act.value[1] < 0:
                lifts_up.append(act.value)
            elif act.kind == "move" and act.value[1] > 0:
                drops_down.append(act.value)
            # Simulate distracting APPROACH -> SEARCH bounce without harvest.
            if step_idx == 5:
                bot.transition("APPROACH", t + 0.1)
                bot.transition("SEARCH", t + 0.2)
            t += 1.0
        self.assertEqual(len(lifts_up), 1, f"Expected exactly 1 upward lift, got {lifts_up}")
        self.assertEqual(len(drops_down), 1, f"Expected 1 safety drop after empty circles, got {drops_down}")
        # After an actual confirmed harvest, one fresh lift is permitted again.
        bot.transition("HARVEST", t)
        bot.step(world(busy=True), t + 1.0)
        for dt in (2.0, 2.5, 3.0):
            bot.step(world(busy=False, harvest=False, green=False), t + dt)
        self.assertEqual(bot.harvests, 1)
        self.assertFalse(bot.search_circle_lifted)
        self.assertFalse(bot.search_circle_dropped)

    def test_search_scan_has_slower_pause_and_smooth_move_duration(self):
        # Even if user's existing config.json still has legacy scan_interval=0.22 and no new keys,
        # SEARCH waits >= 0.85s between turns and passes a smooth duration > 0 on scan moves.
        cfg = config()
        cfg.pop("search_scan_interval", None)
        cfg.pop("scan_move_duration", None)
        cfg["scan_interval"] = 0.22
        cfg["scan_settle_frames"] = 0
        bot = Controller(cfg)
        act1 = bot.step(world(), 1.0)
        self.assertEqual(act1.kind, "move")
        self.assertGreaterEqual(act1.duration, 0.20)
        # 0.5s later (< 0.85s pause) -> MUST hold still, not spin again!
        act_wait = bot.step(world(), 1.5)
        self.assertEqual(act_wait.kind, "release")
        # 0.9s later (>= 0.85s pause) -> next smooth turn!
        act2 = bot.step(world(), 1.9)
        self.assertEqual(act2.kind, "move")
        self.assertGreaterEqual(act2.duration, 0.20)

    def test_target_lost_failures_expire_over_window_and_reset_after_kill(self):
        # Scattered Target lost events over a long farming session (e.g. 1 every 10s) must
        # expire out of the 30s sliding window instead of accumulating to STOPPED!
        bot = Controller(config())
        grace = float(bot.c.get("approach_grace_seconds", 2.2))
        for i in range(15):
            t0 = i * 10.0
            bot.transition("APPROACH", t0)
            act = bot.step(world(), t0 + grace + 0.5)
            self.assertNotEqual(act.kind, "stop", f"Should not stop on scattered loss #{i}")
            self.assertEqual(bot.state, "SEARCH")
        # Real kill (ATTACK -> LOOT with attack_held > 0) clears accumulated failures immediately.
        bot.transition("ATTACK", 200.0)
        bot.attack_held = 2.16
        bot.transition("LOOT", 203.0)
        self.assertEqual(bot.failures, 0)
        self.assertEqual(bot.failure_times, [])

    def test_detect_sky_high_catches_sky_and_ignores_terrain(self):
        from vision import detect_sky_high
        # Pitched-up blue day sky, overcast sky, warm dawn sky, and dark-blue night sky -> True.
        for bgr in ((225, 190, 140), (218, 212, 205), (195, 195, 225), (48, 32, 22)):
            fr = np.full((720, 1280, 3), bgr, dtype=np.uint8)
            hi, ratio = detect_sky_high(fr)
            self.assertTrue(hi, f"Sky BGR={bgr} should trigger sky_high (ratio={ratio})")
        # Pure black and textured brown/green ground -> False.
        self.assertFalse(detect_sky_high(np.zeros((720, 1280, 3), dtype=np.uint8))[0])
        rng = np.random.default_rng(7)
        ground = np.clip(np.full((720, 1280, 3), (85, 115, 130), dtype=np.int16)
                         + rng.integers(-45, 46, (720, 1280, 3)), 0, 255).astype(np.uint8)
        self.assertFalse(detect_sky_high(ground)[0])

    def test_sky_high_cancels_lift_and_drops_camera_down_in_search(self):
        bot = Controller(config())
        bot._request_camera_lift(now=10.0)
        self.assertIsNotNone(bot.camera_lift)
        # Frame 1 with sky_high=True cancels any pending upward lift.
        bot.step(world(sky_high=True, sky_ratio=0.88), 11.5)
        self.assertIsNone(bot.camera_lift)
        # Frame 2 confirms sky_high -> pitches camera DOWN (dy > 0)!
        act = bot.step(world(sky_high=True, sky_ratio=0.88), 12.0)
        self.assertEqual(act.kind, "move")
        self.assertEqual(act.value[0], 0)
        self.assertGreater(act.value[1], 0)

    def test_lost_nudge_drops_camera_down_when_sky_high(self):
        # Bright sky glare hid the compass: lost_nudges MUST pitch DOWN (dy > 0), never UP!
        bot = Controller(config())
        bot.unknown_since = 0.0
        bot.last_scan = -100.0
        obs = Observation(hud=True, alive=True, world_visible=False, health_state="healthy",
                          sky_high=True, sky_ratio=0.92)
        act = bot.step(obs, now=2.0)
        self.assertEqual(act.kind, "move")
        self.assertEqual(act.value[0], 0)
        self.assertGreater(act.value[1], 0)

    def test_blind_damage_drops_camera_down_to_find_attacker(self):
        # Case A: bitten while camera is pitched into the sky -> immediately drops camera DOWN!
        bot = Controller(config())
        bot.step(world(health_fraction=0.90, sky_high=True, sky_ratio=0.85), 1.0)
        act = bot.step(world(health_fraction=0.82, sky_high=True, sky_ratio=0.85), 1.5)
        self.assertEqual(act.kind, "move")
        self.assertGreater(act.value[1], 0)
        # Case B: bitten twice without seeing any turtle even without sky_high -> turns + drops DOWN!
        bot2 = Controller(config())
        bot2.step(world(health_fraction=0.95), 1.0)
        act1 = bot2.step(world(health_fraction=0.88), 1.5)
        self.assertEqual(act1.kind, "move")
        act2 = bot2.step(world(health_fraction=0.80), 2.5)
        self.assertEqual(act2.kind, "move")
        self.assertGreater(act2.value[1], 0)

    def test_far_turtle_from_search_walks_before_blind_mmb_and_caps_edge_turn(self):
        # Exact regression from user log (22:30:01 & 22:30:16, bright-02.jpg):
        # 1) Far turtle at dx=+217, w=0.047 (no soft reticle) spotted in SEARCH must NOT
        #    immediately fire blind MMB (which resets camera 180 deg behind character when
        #    character faces camera); it enters APPROACH and walks W first!
        bot = Controller(config())
        far_center = det(827, 334, 887, 370, score=0.56)  # cx=857 (dx=+217), w=60/1280=0.047, y2=0.514
        for i in range(3):
            act = bot.step(world(turtle=far_center, target_id=25), 1.0 + i * 0.35)
        self.assertEqual(bot.state, "APPROACH")
        self.assertNotEqual((act.kind, act.value), ("mouse_tap", "middle"))
        act_walk = bot.step(world(turtle=far_center, target_id=25), 2.1)
        self.assertEqual((act_walk.kind, act_walk.value), ("hold", "W"))
        # 2) Far edge turtle at dx=+532, w=0.044 must turn by <= 160 px (not 399 px overshoot
        #    that threw the turtle across the screen to dx=-574!).
        bot2 = Controller(config())
        far_edge = det(1144, 370, 1200, 398, score=0.66)  # cx=1172 (dx=+532), w=56/1280=0.044, y2=0.553
        bot2.transition("APPROACH", 0.0)
        bot2.engagement_id = 23
        bot2.mmb_blind_delay_until = 5.0
        act_turn = bot2.step(world(turtle=far_edge, target_id=23), 0.3)
        self.assertEqual(act_turn.kind, "move")
        self.assertGreater(act_turn.value[0], 0)
        self.assertLessEqual(act_turn.value[0], 160)


if __name__ == "__main__":
    unittest.main()
