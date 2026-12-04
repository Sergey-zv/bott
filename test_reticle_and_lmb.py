"""Tests for two-state reticle detection, MMB camera target-lock, and LMB melee combat."""
import json
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from controller import Controller
from marker_model import Marker, MarkerDetector
from vision import ROOT, Detection, Observation, Vision, read_image


def cfg():
    example = ROOT / "config.example.json"
    src = example if example.is_file() else (ROOT / "config.json")
    c = json.loads(src.read_text("utf-8"))
    c["exit_guard"]["enabled"] = False
    return c


def world(**kwargs):
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", **kwargs)


class ReticleDetectionTests(unittest.TestCase):
    def test_real_soft_reticles_detected_and_harvest_frames_have_no_false_positives(self):
        det = MarkerDetector(cfg()["marker"])
        for rel, expected_xy in (
            ("exit_data/images/train/exit-02.jpg", (353, 229)),
            ("exit_data/images/train/exit-08.jpg", (371, 537)),
        ):
            img = cv2.resize(read_image(ROOT / rel), (1280, 720))
            hits = det.detect(img)
            soft_hits = [h for h in hits if h.kind == "soft"]
            self.assertTrue(soft_hits, f"Expected soft reticle on {rel}")
            self.assertTrue(
                any(abs(h.x - expected_xy[0]) <= 6 and abs(h.y - expected_xy[1]) <= 6 for h in soft_hits),
                f"Missed soft reticle {expected_xy} on {rel}, got {soft_hits}",
            )
            self.assertFalse([h for h in hits if h.kind == "locked"], f"Unexpected lock hit on {rel}")

        # Sunlit and harvest frames without reticles must produce 0 false positives.
        for name in ("sunlit-01.jpg", "sunlit-02.jpg", "sunlit-04.jpg", "harvest-01.jpg", "harvest-10.jpg"):
            img = cv2.resize(read_image(ROOT / "dataset/images/train" / name), (1280, 720))
            self.assertEqual(det.detect(img), [], f"False reticle on {name}")

        # Bright soft reticles (which partially correlate with locked_white) MUST classify as "soft", not "locked".
        for rel, expected_xy in (
            ("dataset/images/val/dusk-09.jpg", (602, 464)),
            ("dataset/images/train/2026-11-15_14-09-24.jpg", (473, 285)),
        ):
            img = cv2.resize(read_image(ROOT / rel), (1280, 720))
            hits = det.detect(img)
            self.assertTrue(
                any(h.kind == "soft" and abs(h.x - expected_xy[0]) <= 6 and abs(h.y - expected_xy[1]) <= 6 for h in hits),
                f"Expected soft reticle on {rel}, got {hits}",
            )
            self.assertFalse([h for h in hits if h.kind == "locked"], f"Soft reticle misclassified as locked on {rel}: {hits}")

    def test_red_cape_texture_rejected_by_saturation_filter(self):
        det = MarkerDetector(cfg()["marker"])
        img = np.full((720, 1280, 3), (80, 90, 100), dtype=np.uint8)
        # Draw a bright red ring+dot resembling the player cape highlight -> must be rejected!
        cv2.circle(img, (640, 420), 9, (25, 25, 220), 2)
        cv2.circle(img, (640, 420), 2, (35, 35, 245), -1)
        self.assertEqual(det.detect(img), [])

    def test_vision_populates_locked_and_soft_markers_and_recovers_turtle(self):
        c = cfg()
        fake_det = Mock()
        # Simulate full-frame YOLO missing turtle on locked frame, then crop recovery finding it.
        fake_det.detect.side_effect = [
            [],
            [Detection((160, 100, 220, 170), 0.88, "turtle")],
        ]
        vis = Vision(c, detector=fake_det)
        img = cv2.resize(read_image(ROOT / "exit_data/images/train/exit-08.jpg"), (1280, 720))
        vis.marker_detector = Mock(detect=Mock(return_value=[Marker(640.0, 340.0, 10.5, 0.82, kind="locked")]))
        obs, _ = vis.observe(img, now=1.0)
        self.assertTrue(obs.camera_locked)
        self.assertIsNotNone(obs.locked_marker)
        self.assertIsNone(obs.soft_marker)
        self.assertTrue(obs.marker_roi_attempted)
        self.assertIsNotNone(obs.turtle)


class MmbLockAndLmbMeleeTests(unittest.TestCase):
    def setUp(self):
        self.bot = Controller(cfg())

    def test_full_mmb_lock_close_approach_lmb_attack_and_auto_unlock_kill_cycle(self):
        t = 0.0
        far = Detection((605, 210, 68, 52), 0.85, "turtle")
        soft = Marker(639, 236, 8.5, 0.68, kind="soft")
        locked = Marker(640, 240, 10.5, 0.78, kind="locked")

        # 1. SEARCH immediately transitions to APPROACH and presses MMB on frame 1 when a clear
        #    centered live turtle is visible (even before soft_marker appears)!
        t += 0.2
        act_mmb = self.bot.step(world(turtle=far, target_id=1), t)
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual((act_mmb.kind, act_mmb.value), ("mouse_tap", "middle"))

        # 2. Cooldown prevents immediate double-MMB toggle even if soft_marker lingers 1 frame.
        t += 0.2
        act_wait = self.bot.step(world(turtle=far, target_id=1, soft_marker=soft), t)
        self.assertNotEqual((act_wait.kind, act_wait.value), ("mouse_tap", "middle"))

        # 4. Camera is now locked -> walks straight W WITHOUT mouse steering!
        t += 0.2
        slightly_off = Detection((570, 210, 80, 60), 0.86, "turtle")
        act_walk = self.bot.step(
            world(turtle=slightly_off, target_id=1, camera_locked=True, locked_marker=locked), t,
        )
        self.assertEqual((act_walk.kind, act_walk.value), ("hold", "W"))
        self.assertIsNone(act_walk.steer)

        # 5. Reaches melee range (вплотную) -> enters ATTACK and clicks LMB repeatedly!
        t += 0.2
        close = Detection((520, 310, 240, 160), 0.92, "turtle")
        self.bot.step(world(turtle=close, target_id=1, camera_locked=True, locked_marker=locked), t)
        self.assertEqual(self.bot.state, "ATTACK")
        for _ in range(6):
            t += 0.25
            act_hit = self.bot.step(
                world(turtle=close, target_id=1, camera_locked=True, locked_marker=locked), t,
            )
            self.assertEqual((act_hit.kind, act_hit.value), ("mouse_tap", "left"))
        self.assertTrue(self.bot.attack_saw_lock)

        # 6. Victory! Camera unlocks automatically (camera_locked=False for 3 frames) -> LOOT!
        for _ in range(3):
            t += 0.25
            self.bot.step(world(turtle=close, target_id=1, camera_locked=False, green=True, green_center=(640, 420)), t)
        self.assertEqual(self.bot.state, "LOOT")

    def test_camera_locked_never_presses_mmb_again_or_turns_mouse_in_approach(self):
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        mid = Detection((420, 250, 130, 100), 0.88, "turtle")
        locked = Marker(485, 300, 10.5, 0.80, kind="locked")
        soft = Marker(485, 300, 8.5, 0.70, kind="soft")
        act = self.bot.step(
            world(turtle=mid, target_id=1, camera_locked=True, locked_marker=locked, soft_marker=soft), 0.2,
        )
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertIsNone(act.steer)

    def test_locked_camera_keeps_attacking_past_blind_kill_hold_until_unlocked(self):
        self.bot.transition("ATTACK", 0.0)
        self.bot.engagement_id = 1
        close = Detection((520, 310, 240, 160), 0.92, "turtle")
        locked = Marker(640, 390, 10.5, 0.84, kind="locked")
        self.bot.attack_held = self.bot.c["kill_hold_seconds"] + 2.0
        act = self.bot.step(world(turtle=close, target_id=1, camera_locked=True, locked_marker=locked), 0.3)
        self.assertEqual(self.bot.state, "ATTACK")
        self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))

    def test_far_locked_approach_keeps_walking_through_brief_yolo_dropout(self):
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        far = Detection((605, 215, 58, 45), 0.80, "turtle")  # w=0.045
        locked = Marker(630, 239, 10.5, 0.90, kind="locked")
        self.bot.step(world(turtle=far, target_id=1, camera_locked=True, locked_marker=locked), 0.2)
        # YOLO drops the dark distant turtle for 1.5s while camera_locked remains visible -> keeps walking W.
        act = self.bot.step(world(turtle=None, camera_locked=True, locked_marker=locked), 1.7)
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual((act.kind, act.value), ("hold", "W"))

    def test_loot_fast_run_far_and_brakes_without_looping(self):
        # 1. On a far green carcass (gy=0.35 < 0.44), LOOT runs briskly with keep_held=True,
        #    then switches to discrete braking steps (keep_held=False) in 0.44..0.59!
        self.bot.transition("LOOT", 0.0)
        act_far = self.bot.step(world(green=True, green_center=(640, 250)), 0.1)
        self.assertEqual((act_far.kind, act_far.value), ("hold", "W"))
        self.assertTrue(act_far.keep_held)
        act_brake = self.bot.step(world(green=True, green_center=(640, 375)), 0.2)
        self.assertEqual((act_brake.kind, act_brake.value), ("hold", "W"))
        self.assertFalse(act_brake.keep_held)

        # 2. If character walked far past carcass (gy >= 0.80), LOOT immediately steps back once with S.
        self.bot.transition("LOOT", 1.0)
        act_back = self.bot.step(world(green=True, green_center=(640, 585)), 1.1)
        self.assertEqual((act_back.kind, act_back.value), ("hold", "S"))
        self.assertFalse(act_back.keep_held)

        # 3. HARVEST <-> LOOT bounce cannot loop back and forth indefinitely:
        #    1st timeout bounces to LOOT once; 2nd timeout ignores unreachable green and returns to SEARCH.
        self.bot.transition("HARVEST", 2.0, 0.5)
        self.bot.step(world(green=True, green_center=(640, 460), harvest=False, busy=False), 7.0)
        self.assertEqual(self.bot.state, "LOOT")
        # Return from HARVEST at gy >= 0.78 nudges S (back toward carcass), not W further past it.
        act_nudge = self.bot.step(world(green=True, green_center=(640, 565)), 7.2)
        self.assertEqual((act_nudge.kind, act_nudge.value), ("hold", "S"))
        self.bot.transition("HARVEST", 8.0, 0.5)
        self.bot.step(world(green=True, green_center=(640, 460), harvest=False, busy=False), 13.0)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertGreater(self.bot.ignore_green_until, 13.0)

    def test_search_immediately_locks_with_mmb_when_soft_reticle_visible(self):
        far = Detection((605, 215, 70, 54), 0.85, "turtle")
        soft = Marker(640, 240, 8.5, 0.72, kind="soft")
        act = self.bot.step(world(turtle=far, target_id=1, soft_marker=soft), 0.2)
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual((act.kind, act.value), ("mouse_tap", "middle"))

    def test_wide_mmb_retries_and_larger_camera_turns(self):
        from trial_mode import TrialBudget
        # 1. Small/off-center live turtle (w=28/1280=0.022, dx=+310/1280=0.242) still locks with MMB,
        #    walks forward during the 1.6s cooldown (never untoggling MMB on the next 750ms frame!),
        #    and retries cleanly if still unlocked after cooldown.
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        small_off = Detection((936, 220, 28, 24), 0.82, "turtle")  # cx=950, dx=+310
        act_first = self.bot.step(world(turtle=small_off, target_id=1), 0.2)
        self.assertEqual((act_first.kind, act_first.value), ("mouse_tap", "middle"))
        # 0.75s later (1 slow frame): MUST walk/steer toward target instead of re-tapping MMB!
        act_mid = self.bot.step(world(turtle=small_off, target_id=1), 0.95)
        self.assertNotEqual((act_mid.kind, act_mid.value), ("mouse_tap", "middle"))
        mmb_hits = 1
        t = 1.9
        for _ in range(4):
            act = self.bot.step(world(turtle=small_off, target_id=1), t)
            if (act.kind, act.value) == ("mouse_tap", "middle"):
                mmb_hits += 1
            t += 1.7
        self.assertEqual(mmb_hits, 5)
        # 2. Wider camera turns in SEARCH (scan_step=580) & APPROACH edge turn (> 280) pass TrialBudget.
        self.bot.transition("SEARCH", 10.0)
        act_scan = self.bot.step(world(), 10.5)
        self.assertEqual(act_scan.kind, "move")
        self.assertGreaterEqual(abs(act_scan.value[0]), 500)
        budget = TrialBudget(10.0)
        budget.arm(10.1)
        approved = budget.approve(act_scan, world(), 10.5)
        self.assertEqual(approved.kind, "move")
        self.assertEqual(approved.value, act_scan.value)

    def test_log_regression_fast_search_lock_and_loot_escapes_to_live_soft_turtle(self):
        # 1. Exact frame from log: state=SEARCH target=0.930 dx=-263 w=0.166 lock=False green=False ->
        #    MUST immediately enter APPROACH and tap MMB on frame 1 (not stall in release)!
        live_left = Detection((377 - 106, 320, 212, 150), 0.930, "turtle")  # cx=377, dx=-263
        act1 = self.bot.step(world(turtle=live_left, target_id=1), 0.1)
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual((act1.kind, act1.value), ("mouse_tap", "middle"))

        # 2. Exact scenario from log: stuck in LOOT with green=True somewhere else while a live
        #    turtle with soft_marker=True is in front -> immediately switches to APPROACH + MMB!
        self.bot.transition("LOOT", 2.0)
        live = Detection((470, 300, 160, 120), 0.925, "turtle")
        soft = Marker(550, 360, 8.5, 0.72, kind="soft")
        act2 = self.bot.step(
            world(turtle=live, target_id=2, soft_marker=soft, green=True, green_center=(950, 420)),
            2.5,
        )
        self.assertEqual(self.bot.state, "APPROACH")
        self.assertEqual((act2.kind, act2.value), ("mouse_tap", "middle"))

        # 3. Close turtle already in melee range (w=0.252) MUST enter ATTACK immediately rather than
        #    standing still pressing MMB in melee!
        self.bot.transition("APPROACH", 3.0)
        self.bot.engagement_id = 3
        melee = Detection((480, 310, 320, 190), 0.91, "turtle")  # w=0.250, y2=500/720=0.694
        act3 = self.bot.step(world(turtle=melee, target_id=3), 3.2)
        self.assertEqual(self.bot.state, "ATTACK")
        self.assertEqual(act3.kind, "release")
        act4 = self.bot.step(world(turtle=melee, target_id=3), 3.4)
        self.assertEqual((act4.kind, act4.value), ("mouse_tap", "left"))


if __name__ == "__main__":
    unittest.main()
