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
        self.assertFalse(self.budget.expired(30))
        self.assertTrue(self.budget.expired(31))

    def test_resume_does_not_restore_action_budget(self):
        self.budget.approve(Action("hold", "W", .16), world(), 2)
        self.budget.arm(3)
        self.assertEqual(self.budget.actions, 1)
        self.assertAlmostEqual(self.budget.forward_seconds, .16)

    def test_camera_step_is_clamped(self):
        result = self.budget.approve(Action("move", (100, -100)), world(), 2)
        self.assertEqual(result.value, (65, -35))

    def test_total_camera_movement_is_limited(self):
        for _ in range(8):
            self.assertEqual(self.budget.approve(Action("move", (65, 35)), world(), 2).kind, "move")
        self.assertEqual(self.budget.approve(Action("move", (1, 0)), world(), 2).kind, "stop")

    def test_forward_time_is_limited(self):
        for _ in range(12):
            self.assertEqual(self.budget.approve(Action("hold", "W", .16), world(), 2).kind, "hold")
        self.assertEqual(self.budget.approve(Action("hold", "W", .16), world(), 2).kind, "stop")

    def test_attack_time_is_limited(self):
        observation = world(target_lock=True)
        for _ in range(20):
            self.assertEqual(self.budget.approve(Action("hold", "R", .25), observation, 2).kind, "hold")
        self.assertEqual(self.budget.approve(Action("hold", "R", .25), observation, 2).kind, "stop")

    def test_attack_requires_fresh_target(self):
        self.assertEqual(self.budget.approve(Action("hold", "R", .25), world(turtle=None), 2).kind, "stop")

    def test_key_hold_duration_is_bounded(self):
        for duration in (.31, -1, float("nan")):
            budget = TrialBudget(0)
            budget.arm(1)
            self.assertEqual(budget.approve(Action("hold", "R", duration), world(target_lock=True), 2).kind, "stop")

    def test_fresh_target_required_for_w(self):
        result = self.budget.approve(Action("hold", "W", .16), world(turtle=None), 2)
        self.assertEqual(result.kind, "stop")

    def test_hidden_health_without_world_not_allowed(self):
        result = self.budget.approve(Action("move", (10, 0)), world(world_visible=False), 2)
        self.assertEqual(result.kind, "stop")

    def test_visible_low_health_not_allowed(self):
        result = self.budget.approve(Action("move", (10, 0)), world(health_state="low"), 2)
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

    def test_f_requires_butchering_prompt(self):
        self.assertEqual(self.budget.approve(Action("tap", "F"), world(), 2).kind, "stop")

    def test_f_not_allowed_during_animation(self):
        result = self.budget.approve(Action("tap", "F"), world(harvest=True, busy=True), 2)
        self.assertEqual(result.kind, "stop")

    def test_only_one_f_attempt(self):
        observation = world(harvest=True)
        self.assertEqual(self.budget.approve(Action("tap", "F"), observation, 2).kind, "tap")
        self.assertEqual(self.budget.approve(Action("tap", "F"), observation, 3).kind, "stop")

    def test_harvest_completion_ends_trial(self):
        self.assertEqual(self.budget.approve(Action("release"), world(), 2, 1).kind, "stop")

    def test_action_count_is_bounded(self):
        for _ in range(30):
            self.assertEqual(self.budget.approve(Action("move", (0, 0)), world(), 2).kind, "move")
        self.assertEqual(self.budget.approve(Action("move", (0, 0)), world(), 2).kind, "stop")


if __name__ == "__main__":
    unittest.main()
