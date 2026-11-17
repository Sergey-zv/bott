"""Experimental mode never grants unlimited input or bypasses per-action evidence."""
import unittest

from controller import Action
from trial_mode import TrialBudget
from vision import Detection, Observation


def world(**changes):
    data = {"world_visible": True, "health_state": "hidden",
            "turtle": Detection((500, 250, 200, 170), .9, "turtle")}
    data.update(changes)
    return Observation(**data)


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.budget = TrialBudget(0)
        self.budget.arm(1)

    def test_no_start_without_arming(self):
        result = TrialBudget(0).approve(Action("move", (10, 0)), world(), .1)
        self.assertEqual(result.kind, "stop")

    def test_start_wait_is_bounded(self):
        budget = TrialBudget(0)
        self.assertFalse(budget.expired(119))
        self.assertTrue(budget.expired(120))
        budget.arm(121)
        self.assertIsNone(budget.started)

    def test_resume_cannot_extend_deadline(self):
        self.budget.arm(20)
        self.assertFalse(self.budget.expired(45))
        self.assertTrue(self.budget.expired(46))

    def test_resume_does_not_restore_action_budget(self):
        self.budget.approve(Action("hold", "W", .16), world(), 2)
        self.budget.arm(3)
        self.assertEqual(self.budget.actions, 1)
        self.assertAlmostEqual(self.budget.forward_seconds, .16)

    def test_camera_step_is_clamped(self):
        result = self.budget.approve(Action("move", (900, -100)), world(), 2)
        self.assertEqual(result.value, (720, -60))

    def test_total_camera_movement_is_limited(self):
        for _ in range(20):
            self.assertEqual(self.budget.approve(Action("move", (550, 50)), world(), 2).kind, "move")
        self.assertEqual(self.budget.approve(Action("move", (1, 0)), world(), 2).kind, "stop")

    def test_forward_time_is_limited(self):
        for _ in range(50):
            self.assertEqual(self.budget.approve(Action("hold", "W", .20), world(), 2).kind, "hold")
        self.assertEqual(self.budget.approve(Action("hold", "W", .20), world(), 2).kind, "stop")

    def test_attack_time_is_limited(self):
        observation = world(target_lock=True)
        for _ in range(24):
            self.assertEqual(self.budget.approve(Action("hold", "R", .50), observation, 2).kind, "hold")
        self.assertEqual(self.budget.approve(Action("hold", "R", .50), observation, 2).kind, "stop")

    def test_attack_requires_fresh_target(self):
        self.assertEqual(self.budget.approve(Action("hold", "R", .25), world(turtle=None), 2).kind, "stop")
        self.assertEqual(
            self.budget.approve(Action("hold", "R", .25),
                                world(turtle=None, green=True, green_center=(640, 400)), 2).kind,
            "stop",
        )

    def test_attack_allowed_on_live_enemy_hp_or_brief_vfx_carry(self):
        # Live enemy red HP bar allows R even while spell VFX hides turtle shell.
        obs_hp = world(turtle=None, enemy_hp=True, enemy_hp_center=(640, 220), target_pending=True)
        self.assertEqual(self.budget.approve(Action("hold", "R", .55), obs_hp, 2).kind, "hold")
        # Brief VFX occlusion right after confirmed attack evidence continues R smoothly.
        obs_vfx = world(turtle=None, enemy_hp=False, target_pending=True)
        self.assertEqual(self.budget.approve(Action("hold", "R", .55), obs_vfx, 3.0).kind, "hold")
        # Beyond 1.8s without evidence: pending returns release, fully gone returns stop.
        self.assertEqual(self.budget.approve(Action("hold", "R", .55), obs_vfx, 4.5).kind, "release")
        self.assertEqual(
            self.budget.approve(Action("hold", "R", .55), world(turtle=None, enemy_hp=False), 4.5).kind,
            "stop",
        )

    def test_attack_allowed_briefly_when_bitten_by_enemy(self):
        # Real HP drop (>= 2.5%) during loot/harvest authorizes defensive AoE R even if turtle is behind camera.
        b = TrialBudget(0)
        b.arm(1)
        b.approve(Action("release"), world(turtle=None, health_state="healthy", health_fraction=0.92), 2.0)
        b.approve(Action("release"), world(turtle=None, health_state="healthy", health_fraction=0.86), 2.3)
        self.assertEqual(
            b.approve(Action("hold", "R", .55), world(turtle=None, health_state="healthy", health_fraction=0.86), 2.6).kind,
            "hold",
        )

    def test_key_hold_duration_is_bounded(self):
        for duration in (.61, -1, float("nan")):
            budget = TrialBudget(0)
            budget.arm(1)
            self.assertEqual(budget.approve(Action("hold", "R", duration), world(target_lock=True), 2).kind, "stop")
        for duration in (.31, -1, float("nan")):
            budget = TrialBudget(0)
            budget.arm(1)
            self.assertEqual(budget.approve(Action("hold", "W", duration), world(), 2).kind, "stop")

    def test_fresh_target_or_carcass_required_for_w(self):
        result = self.budget.approve(Action("hold", "W", .16), world(turtle=None), 2)
        self.assertEqual(result.kind, "stop")

    def test_loot_walk_allowed_on_confirmed_green_carcass(self):
        obs = world(turtle=None, green=True, green_center=(640, 420), target_pending=True)
        result = self.budget.approve(Action("hold", "W", .22, steer=(200, -50), keep_held=True), obs, 2)
        self.assertEqual((result.kind, result.value), ("hold", "W"))
        self.assertEqual(result.steer, (160, -35))
        self.assertTrue(result.keep_held)
        self.assertEqual(self.budget.camera_counts, 195)

    def test_steer_on_hold_is_charged_against_camera_budget(self):
        self.budget.camera_counts = self.budget.MAX_CAMERA_COUNTS - 10
        result = self.budget.approve(Action("hold", "W", .2, steer=(20, 0)), world(), 2)
        self.assertEqual(result.kind, "stop")

    def test_hidden_health_without_world_not_allowed(self):
        result = self.budget.approve(Action("move", (10, 0)), world(world_visible=False), 2)
        self.assertEqual(result.kind, "stop")

    def test_visible_low_health_not_allowed(self):
        self.assertEqual(self.budget.approve(Action("move", (10, 0)), world(health_state="low"), 2).kind, "move")
        self.budget.stop_on_low_health = True
        result = self.budget.approve(Action("move", (10, 0)), world(health_state="low"), 3)
        self.assertEqual(result.kind, "stop")

    def test_pending_target_releases_keys(self):
        result = self.budget.approve(Action("hold", "W", .16), world(target_pending=True), 2)
        self.assertEqual(result.kind, "release")
        self.assertEqual(self.budget.actions, 0)

    def test_inventory_and_clicks_are_not_allowed(self):
        for action in (Action("tap", "I"), Action("click", (.2, .5)), Action("hold", "E", .1)):
            budget = TrialBudget(0)
            budget.arm(1)
            self.assertEqual(budget.approve(action, world(), 2).kind, "stop")

    def test_mouse_tap_middle_and_left_approved_with_target_and_bounded(self):
        from marker_model import Marker
        # Middle mouse lock requires a target or soft_marker.
        b_no = TrialBudget(0)
        b_no.arm(1)
        self.assertEqual(b_no.approve(Action("mouse_tap", "middle", 0.05), world(turtle=None), 2).kind, "stop")
        obs_soft = world(turtle=None, soft_marker=Marker(640, 320, 8.5, 0.7, kind="soft"), target_pending=True)
        self.assertEqual(self.budget.approve(Action("mouse_tap", "middle", 0.05), obs_soft, 2).kind, "mouse_tap")
        # Left mouse melee attack allowed with locked camera or fresh turtle, and bounded by attack budget.
        obs_locked = world(turtle=None, camera_locked=True, target_pending=True)
        self.assertEqual(self.budget.approve(Action("mouse_tap", "left", 0.045), obs_locked, 2.2).kind, "mouse_tap")
        for i in range(59):
            res = self.budget.approve(Action("mouse_tap", "left", 0.045), obs_locked, 2.5 + i * 0.25)
            self.assertEqual(res.kind, "mouse_tap")
        self.assertEqual(self.budget.approve(Action("mouse_tap", "left", 0.045), obs_locked, 20.0).kind, "stop")

    def test_f_requires_butchering_prompt(self):
        self.assertEqual(self.budget.approve(Action("tap", "F"), world(), 2).kind, "stop")

    def test_f_not_allowed_during_animation(self):
        result = self.budget.approve(Action("tap", "F"), world(harvest=True, busy=True), 2)
        self.assertEqual(result.kind, "stop")

    def test_harvest_taps_bounded_and_allowed_at_green_carcass_feet(self):
        observation = world(harvest=True)
        for t in (2, 3, 4):
            self.assertEqual(self.budget.approve(Action("tap", "F", .1), observation, t).kind, "tap")
        self.assertEqual(self.budget.approve(Action("tap", "F", .1), observation, 5).kind, "stop")
        # Also allowed at confirmed green carcass at feet even if [F] text is occluded.
        b2 = TrialBudget(0)
        b2.arm(1)
        obs_green_feet = world(turtle=None, harvest=False, green=True, green_center=(640, 540))
        self.assertEqual(b2.approve(Action("tap", "F", .1), obs_green_feet, 2).kind, "tap")

    def test_harvest_completion_ends_trial(self):
        self.assertEqual(self.budget.approve(Action("release"), world(), 2, 1).kind, "stop")

    def test_pack_trial_allows_multiple_harvests_and_still_stops_at_limit(self):
        pack = TrialBudget(0, max_harvests=4, active_seconds=90)
        pack.arm(1)
        self.assertFalse(pack.expired(90))
        self.assertTrue(pack.expired(91))
        pack2 = TrialBudget(0, max_harvests=4, active_seconds=90)
        pack2.arm(1)
        self.assertEqual(pack2.approve(Action("release"), world(), 2, 1).kind, "release")
        self.assertEqual(pack2.approve(Action("release"), world(), 2, 3).kind, "release")
        self.assertEqual(pack2.approve(Action("release"), world(), 2, 4).kind, "stop")

    def test_action_count_is_bounded(self):
        for _ in range(self.budget.MAX_ACTIONS):
            self.assertEqual(self.budget.approve(Action("move", (0, 0)), world(), 2).kind, "move")
        self.assertEqual(self.budget.approve(Action("move", (0, 0)), world(), 2).kind, "stop")


if __name__ == "__main__":
    unittest.main()
