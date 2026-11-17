"""No game input: target association and world/health evidence regressions."""
import json
import unittest

import cv2
import numpy as np
from controller import Controller
from dataset import load_annotations, resolve_source_image
from screen_state import ScreenRecognizer
from targeting import TargetSelector, select_target
from vision import ROOT, Detection, Observation, normalize, read_image


def target(box=(540, 330, 240, 200), score=.6):
    return Detection(box, score, "turtle")


def world(**changes):
    data = {"world_visible": True, "health_state": "hidden"}
    data.update(changes)
    return Observation(**data)


class SelectionTests(unittest.TestCase):
    def test_partial_occlusion_near_player_remains_eligible(self):
        near = target((572, 347, 252, 175), .529)
        far = target((735, 239, 54, 50), .651)
        self.assertIs(select_target([far, near], 1280, 720), near)

    def test_marker_has_priority_over_proximity(self):
        near = target()
        far = target((850, 200, 70, 70), .7)
        self.assertIs(select_target([near, far], 1280, 720, [(880, 220)]), far)

    def test_confidence_alone_does_not_trigger_switch(self):
        tracker = TargetSelector(1280, 720)
        first = tracker.update([target()], 0)
        moved = target((550, 340, 230, 180), .46)
        far = target((950, 150, 80, 80), .99)
        result = tracker.update([far, moved], .1)
        self.assertIs(result.target, moved)
        self.assertEqual(first.target_id, result.target_id)

    def test_missing_target_not_replaced_with_far_one_during_grace(self):
        tracker = TargetSelector(1280, 720)
        initial = tracker.update([target()], 0)
        result = tracker.update([target((950, 150, 70, 70), .99)], .5)
        self.assertIsNone(result.target)
        self.assertTrue(result.pending)
        self.assertEqual(initial.target_id, result.target_id)

    def test_occluded_target_returns_with_same_id(self):
        tracker = TargetSelector(1280, 720)
        initial = tracker.update([target()], 0)
        tracker.update([], .2)
        result = tracker.update([target((590, 350, 150, 170))], .5)
        self.assertEqual(initial.target_id, result.target_id)
        self.assertFalse(result.pending)

    def test_timeout_creates_new_identity(self):
        tracker = TargetSelector(1280, 720)
        initial = tracker.update([target()], 0)
        tracker.update([], .5)
        result = tracker.update([target()], 1.3)
        self.assertNotEqual(initial.target_id, result.target_id)

    def test_tiny_neighbor_is_not_same_object(self):
        tracker = TargetSelector(1280, 720)
        tracker.update([target()], 0)
        result = tracker.update([target((600, 370, 20, 20), .99)], .1)
        self.assertTrue(result.pending)
        self.assertIsNone(result.target)

    def test_marker_switch_produces_new_identity(self):
        tracker = TargetSelector(1280, 720)
        first = tracker.update([target()], 0)
        other = target((950, 200, 100, 100))
        result = tracker.update([target(), other], .1, [(980, 230)])
        self.assertIs(result.target, other)
        self.assertNotEqual(first.target_id, result.target_id)

    def test_reset_discards_memory(self):
        tracker = TargetSelector(1280, 720)
        tracker.update([target()], 0)
        tracker.reset()
        self.assertFalse(tracker.update([], .1).pending)

    def test_backwards_time_resets_memory(self):
        tracker = TargetSelector(1280, 720)
        tracker.update([target()], 10)
        self.assertFalse(tracker.update([], 0).pending)

    def test_camera_turn_left_preserves_target_id(self):
        tracker = TargetSelector(1280, 720)
        left_turtle = target((140, 260, 140, 120), .8)
        first = tracker.update([left_turtle], 0)
        # Bot rotates camera left (dx=-45) -> turtle shifts right on screen by ~240 px.
        tracker.notify_camera_move(-45, 0)
        shifted = target((380, 265, 145, 125), .82)
        second = tracker.update([shifted], .15)
        self.assertIs(second.target, shifted)
        self.assertEqual(second.target_id, first.target_id)
        self.assertFalse(second.pending)

    def test_camera_turn_right_preserves_target_id(self):
        tracker = TargetSelector(1280, 720)
        right_turtle = target((960, 260, 140, 120), .8)
        first = tracker.update([right_turtle], 0)
        # Bot rotates camera right (dx=+45) -> turtle shifts left on screen by ~240 px.
        tracker.notify_camera_move(45, 0)
        shifted = target((720, 255, 145, 125), .82)
        second = tracker.update([shifted], .15)
        self.assertIs(second.target, shifted)
        self.assertEqual(second.target_id, first.target_id)

    def test_camera_turn_preserved_across_blurred_missed_frame(self):
        tracker = TargetSelector(1280, 720)
        left_turtle = target((100, 260, 120, 110), .8)
        first = tracker.update([left_turtle], 0.0)
        tracker.notify_camera_move(-120, 0)
        # Frame 1 after turn: motion blur -> empty detections (must NOT wipe camera_dx!).
        missed = tracker.update([], 0.25)
        self.assertTrue(missed.pending)
        # Frame 2 after turn: sharp frame -> turtle shifted +420 px to screen center.
        centered = target((520, 265, 130, 115), .82)
        recovered = tracker.update([centered], 0.50)
        self.assertIs(recovered.target, centered)
        self.assertEqual(recovered.target_id, first.target_id)
        self.assertFalse(recovered.pending)

    def test_camera_turn_still_rejects_wrong_direction_or_tiny_object(self):
        tracker = TargetSelector(1280, 720)
        tracker.update([target((540, 330, 200, 180), .8)], 0)
        tracker.notify_camera_move(-45, 0)
        # Camera turned left (objects should move right), but candidate jumped far left + shrunk.
        wrong = target((120, 330, 50, 50), .9)
        result = tracker.update([wrong], .15)
        self.assertIsNone(result.target)
        self.assertTrue(result.pending)


class ConfiguredGraceTests(unittest.TestCase):
    """Phase 1: the running config, not class defaults, sets how long a flickering
    turtle keeps its identity between detections."""

    def tracker(self):
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        return TargetSelector(1280, 720, config["targeting"])

    def test_configured_memory_keeps_identity_inside_grace(self):
        tracker = self.tracker()
        initial = tracker.update([target()], 0)
        tracker.update([], 1.5)
        result = tracker.update([target((590, 350, 150, 170))], 1.71)
        self.assertEqual(initial.target_id, result.target_id)
        self.assertFalse(result.pending)

    def test_identity_expires_after_configured_memory(self):
        tracker = self.tracker()
        initial = tracker.update([target()], 0)
        tracker.update([], 1.5)
        result = tracker.update([target((590, 350, 150, 170))], 1.95)
        self.assertNotEqual(initial.target_id, result.target_id)


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = [read_image(path) for path in sorted((ROOT / "assets").glob("compass-center*.png"))]

    def setUp(self):
        self.screen = ScreenRecognizer(self.references)

    def synthetic_world(self, fill=None):
        image = np.full((720, 1280, 3), 170, np.uint8)
        cv2.line(image, (420, 75), (860, 75), (245, 245, 245), 1)
        reference = self.references[-1]
        h, w = reference.shape[:2]
        y, x = round(720*.091), round(1280*.489)
        image[y:y+h, x:x+w] = reference
        if fill is not None:
            cv2.rectangle(image, (276, 643), (540, 651), (35, 35, 35), -1)
            cv2.rectangle(image, (277, 644), (539, 650), (100, 100, 100), -1)
            if fill > 0:
                cv2.rectangle(image, (277, 644), (277+round(261*fill), 650), (50, 70, 150), -1)
        return image

    def test_hidden_health_still_requires_compass(self):
        result = self.screen.observe(self.synthetic_world())
        self.assertTrue(result.world_visible)
        self.assertEqual(result.health_state, "hidden")
        self.assertIsNone(result.health_fraction)

    def test_visible_normal_health(self):
        result = self.screen.observe(self.synthetic_world(1))
        self.assertEqual(result.health_state, "healthy")
        self.assertGreater(result.health_fraction, .9)

    def test_visible_low_and_empty_health(self):
        for fraction in (0, .1):
            result = self.screen.observe(self.synthetic_world(fraction))
            self.assertEqual(result.health_state, "low")
            self.assertLessEqual(result.health_fraction, .2)

    def test_blank_screen_is_not_hidden_health_world(self):
        result = self.screen.observe(np.zeros((720, 1280, 3), np.uint8))
        self.assertFalse(result.world_visible)
        self.assertEqual(result.health_state, "unknown")

    def test_menu_blocks_world_even_if_background_compass_remains(self):
        result = self.screen.observe(self.synthetic_world(1), blocked=True)
        self.assertFalse(result.world_visible)
        self.assertEqual(result.health_state, "unknown")

    def test_health_bar_alone_does_not_authorize_actions(self):
        image = self.synthetic_world(1)
        image[:150] = 170
        self.assertFalse(self.screen.observe(image).world_visible)

    def test_bright_glare_compass_corroborated_when_hp_visible(self):
        image = np.full((720, 1280, 3), 242, np.uint8)
        cv2.line(image, (420, 75), (860, 75), (250, 250, 250), 1)
        reference = self.references[-1]
        h, w = reference.shape[:2]
        y, x = round(720 * .091), round(1280 * .489)
        image[y:y + h, x:x + w] = np.clip(242 + (reference.astype(int) - 180) // 4, 240, 255).astype(np.uint8)
        cv2.rectangle(image, (276, 643), (540, 651), (35, 35, 35), -1)
        cv2.rectangle(image, (277, 644), (539, 650), (100, 100, 100), -1)
        cv2.rectangle(image, (277, 644), (538, 650), (50, 70, 150), -1)
        res = self.screen.observe(image)
        self.assertTrue(res.world_visible)
        self.assertEqual(res.health_state, "healthy")

    def test_real_equipment_screens_not_world(self):
        rows = {row["file"]: row for row in load_annotations()["images"]}
        for stamp in ("14-12-12", "14-12-18", "14-12-35"):
            path = resolve_source_image(rows[f"2026-11-15_{stamp}.png"])
            image = read_image(path)
            self.assertFalse(self.screen.observe(normalize(image)).world_visible)


class ControllerRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.controller = Controller(json.loads((ROOT / "config.json").read_text("utf-8")))

    def test_hidden_hp_does_not_stop_search(self):
        for now in (0, 3, 8, 20):
            self.controller.step(world(), now)
            self.assertEqual(self.controller.state, "SEARCH")

    def test_unknown_screen_releases_then_stops(self):
        self.assertEqual(self.controller.step(Observation(), 0).kind, "release")
        self.assertEqual(self.controller.step(Observation(), 5).kind, "stop")

    def test_visible_low_hp_stops_even_with_world_anchor(self):
        # Default config has stop_on_low_health=False so combat damage never stops the farm.
        self.assertEqual(self.controller.step(world(health_state="low"), 0).kind, "move")
        self.controller.c["stop_on_low_health"] = True
        self.assertEqual(self.controller.step(world(health_state="low"), 1).kind, "stop")

    def test_occlusion_releases_attack_without_immediate_failure(self):
        self.controller.transition("ATTACK", 0)
        self.controller.engagement_id = 1
        action = self.controller.step(world(target_id=1, target_pending=True), .2)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.controller.failures, 0)
        self.assertEqual(self.controller.state, "ATTACK")

    def test_changed_target_cannot_inherit_attack(self):
        self.controller.transition("ATTACK", 0)
        self.controller.engagement_id = 1
        action = self.controller.step(world(turtle=target(), target_id=2, target_lock=True), .1)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.controller.state, "SEARCH")

    def test_return_after_occlusion_requires_fresh_marker_confirmation(self):
        self.controller.transition("ATTACK", 0)
        self.controller.c["attack_requires_target_lock"] = True
        self.controller.engagement_id = 1
        self.controller.step(world(target_id=1, target_pending=True), .1)
        obs = world(turtle=target(), target_id=1, target_lock=True)
        self.assertEqual(self.controller.step(obs, .2).kind, "release")
        self.assertEqual(self.controller.step(obs, .3).kind, "release")
        self.assertEqual(self.controller.step(obs, .4).kind, "mouse_tap")

    def test_pending_search_does_not_blindly_rotate(self):
        action = self.controller.step(world(target_pending=True), 0)
        self.assertEqual(action.kind, "release")

    def test_target_id_change_during_confirmation_resets_stability(self):
        for now, identity in enumerate((1, 2, 1, 2)):
            self.controller.step(world(turtle=target(), target_id=identity), now)
        self.assertEqual(self.controller.state, "SEARCH")

    def test_equipment_remains_blocked(self):
        action = self.controller.step(world(equipment=True), 0)
        self.assertEqual(action.kind, "release")

    def test_unknown_frame_breaks_target_confirmation(self):
        obs = world(turtle=target(), target_id=1)
        self.controller.step(obs, 0)
        self.controller.step(obs, .1)
        self.controller.step(Observation(), .2)
        self.controller.step(obs, .3)
        self.assertEqual(self.controller.state, "SEARCH")

    def test_return_from_unknown_screen_reconfirms_attack_marker(self):
        self.controller.transition("ATTACK", 0)
        self.controller.c["attack_requires_target_lock"] = True
        self.controller.engagement_id = 1
        self.controller.step(Observation(), .1)
        obs = world(turtle=target(), target_id=1, target_lock=True)
        self.assertEqual(self.controller.step(obs, .2).kind, "release")
        self.assertEqual(self.controller.step(obs, .3).kind, "release")
        self.assertEqual(self.controller.step(obs, .4).kind, "mouse_tap")

    def test_knives_flow_can_return_to_world_with_hidden_health(self):
        self.controller.transition("KNIFE_ESC2", 0)
        self.assertEqual(self.controller.step(world(), 1).kind, "release")
        self.assertEqual(self.controller.state, "SEARCH")

    def test_approach_readopts_id_right_after_camera_turn(self):
        self.controller.transition("APPROACH", 0)
        self.controller.engagement_id = 1
        # Far-left target triggers a camera turn.
        far_left = target((100, 260, 120, 110), .8)
        act = self.controller.step(world(turtle=far_left, target_id=1), .1)
        self.assertEqual(act.kind, "move")
        # Next frame TargetSelector re-acquired with id=2 right after turn -> stay in APPROACH.
        centered = target((560, 260, 120, 110), .8)
        act = self.controller.step(world(turtle=centered, target_id=2), .3)
        self.assertEqual(act.kind, "release")
        self.assertEqual(self.controller.state, "APPROACH")
        self.assertEqual(self.controller.engagement_id, 2)

    def test_mid_approach_flicker_after_two_seconds_gets_grace(self):
        self.controller.transition("APPROACH", 0)
        self.controller.engagement_id = 1
        small = target((614, 260, 52, 50), .8)
        # Walk for 3 seconds (well beyond approach_grace_seconds from entry).
        for t in (1.0, 2.0, 3.0):
            self.controller.step(world(turtle=small, target_id=1), t)
        # Target flickers out for 0.5s at t=3.5 -> must release and STAY in APPROACH!
        act = self.controller.step(world(turtle=None), 3.5)
        self.assertEqual(act.kind, "release")
        self.assertEqual(self.controller.state, "APPROACH")
        self.assertEqual(self.controller.failures, 0)
        # Missing for > approach_grace_seconds since last_target_seen (3.0) -> fails at t=5.4.
        self.controller.step(world(turtle=None), 5.4)
        self.assertEqual(self.controller.state, "SEARCH")
        self.assertEqual(self.controller.failures, 1)


if __name__ == "__main__":
    unittest.main()
