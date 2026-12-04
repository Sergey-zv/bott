"""No real keyboard/mouse input in tests: all operating-system calls are mocked."""
import ctypes
import json
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from controller import Action, Controller
from vision import ROOT, Detection, Observation, normalize

WINDOWS = sys.platform == "win32"
if WINDOWS:
    from bot import control_gate
    from windows_io import INPUT, Interrupted, SafeInput, split_move


def config():
    example = ROOT / "config.example.json"
    src = example if example.is_file() else (ROOT / "config.json")
    return json.loads(src.read_text("utf-8"))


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

    def test_approach_turns_smoothly_when_far_off_center(self):
        self.bot.transition("APPROACH", 0)
        far_left = Detection((60, 260, 110, 100), .9, "turtle")  # cx=115, dx=-525
        act = self.bot.step(world(turtle=far_left), 1)
        self.assertEqual(act.kind, "move")
        self.assertLess(act.value[0], 0)
        self.assertGreaterEqual(act.value[0], -self.bot.c["max_turn_x"])
        # Vertical center 310 is inside aim_tolerance_y -> no erratic pitch movement.
        self.assertEqual(act.value[1], 0)

    def test_approach_walks_and_steers_simultaneously_inside_cone(self):
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.transition("APPROACH", 0)
        # Small far turtle slightly left (w=52 < 64, cx=476, dx=-164 -> inside steer cone, outside deadzone).
        off_center = Detection((450, 280, 52, 50), .9, "turtle")
        act = self.bot.step(world(turtle=off_center), 1)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertTrue(act.keep_held)
        self.assertIsNotNone(act.steer)
        self.assertLess(act.steer[0], 0)
        self.assertGreaterEqual(act.steer[0], -self.bot.c["max_steer_x"])

    def test_approach_stops_walking_and_turns_when_in_range_but_far_side(self):
        self.bot.transition("APPROACH", 0)
        # In attack range (w=180/1280=0.141, y2=480/720=0.667), way off to the edge (cx=200, dx=-440 > 333).
        # Must NOT hold W past the turtle — must stop walking and turn camera onto it!
        edge_side = Detection((110, 340, 180, 140), .9, "turtle")
        act = self.bot.step(world(turtle=edge_side), 1)
        self.assertEqual(act.kind, "move")
        self.assertLess(act.value[0], -40)
        # Broad attack cone (cx=440, dx=-200): already in melee range -> ATTACK directly!
        broad_front = Detection((350, 340, 180, 140), .9, "turtle")
        self.bot.step(world(turtle=broad_front), 1.2)
        self.assertEqual(self.bot.state, "ATTACK")

    def test_search_prioritizes_visible_green_carcass_into_loot(self):
        # Dead turtle with green sparkle seen in SEARCH -> goes straight to LOOT!
        obs = world(green=True, green_center=(780, 420))
        self.assertEqual(self.bot.step(obs, 1).kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")
        self.bot.step(obs, 1.3)
        self.assertEqual(self.bot.state, "LOOT")

    def test_search_holds_still_one_frame_after_scan_turn(self):
        # First frame scans, next frame MUST stay still (release) even if scan_interval elapsed,
        # so UE5 motion blur clears for a clean YOLO detection!
        act1 = self.bot.step(world(), 1.0)
        self.assertEqual(act1.kind, "move")
        act2 = self.bot.step(world(), 2.0)
        self.assertEqual(act2.kind, "release")
        act3 = self.bot.step(world(), 2.8)
        self.assertEqual(act3.kind, "move")

    def test_loot_stops_walking_when_green_sparkle_is_at_feet(self):
        self.bot.transition("LOOT", 0)
        # Green sparkle at feet (y=560 -> 0.778 >= 0.74) and off-center -> turn only, no W!
        act_side = self.bot.step(world(green=True, green_center=(800, 560)), .5)
        self.assertEqual(act_side.kind, "move")
        # Centered at feet -> release and wait for [F] prompt instead of running past!
        act_center = self.bot.step(world(green=True, green_center=(640, 560)), .7)
        self.assertEqual(act_center.kind, "release")

    def test_attack_enters_without_lock_when_not_required(self):
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.transition("APPROACH", 1)
        obs = world(turtle=Detection((510, 340, 260, 160), .9, "test"))
        self.assertEqual(self.bot.step(obs, 2).kind, "release")
        self.assertEqual(self.bot.state, "ATTACK")
        action = self.bot.step(obs, 3)
        self.assertEqual((action.kind, action.value), ("mouse_tap", "left"))

    def test_attack_requires_three_locks(self):
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.c["attack_requires_target_lock"] = True
        self.bot.transition("APPROACH", 1)
        obs = world(turtle=Detection((510, 340, 260, 160), .9, "test"), target_lock=True)
        for t in (2, 3, 4):
            self.bot.step(obs, t)
        self.assertEqual(self.bot.state, "ATTACK")
        action = self.bot.step(obs, 5)
        self.assertEqual((action.kind, action.value), ("mouse_tap", "left"))

    def test_attack_hold_budget_finishes_into_loot_for_medium_target(self):
        self.bot.transition("ATTACK", 0)
        obs = world(turtle=Detection((530, 340, 220, 160), .9, "test"))
        taps = 0
        for t in range(1, 45):
            action = self.bot.step(obs, t * 0.25)
            if action.kind == "mouse_tap" and action.value == "left":
                taps += 1
            if self.bot.state != "ATTACK":
                break
        self.assertGreaterEqual(taps, 5)
        self.assertEqual(self.bot.state, "LOOT")

    def test_attack_hold_budget_returns_search_when_already_at_feet_without_green(self):
        self.bot.transition("ATTACK", 0)
        at_feet = world(turtle=Detection((480, 350, 320, 240), .9, "test"))
        for t in range(1, 45):
            self.bot.step(at_feet, t * 0.25)
            if self.bot.state != "ATTACK":
                break
        self.assertEqual(self.bot.state, "SEARCH")

    def test_attack_and_close_steps_forward_from_medium_range(self):
        self.bot.transition("ATTACK", 0)
        # Close-ish turtle not yet touching boots (w=220/1280 = 0.172 < close_width 0.20, y2=420/720=0.583 < 0.62):
        # clicks LMB and periodically steps W closer!
        medium = world(turtle=Detection((530, 300, 220, 120), .9, "turtle"))
        actions = []
        for step_idx in range(1, 16):
            act = self.bot.step(medium, step_idx * 0.3)
            actions.append((act.kind, act.value))
        self.assertIn(("mouse_tap", "left"), actions)
        self.assertIn(("hold", "W"), actions)

    def test_attack_early_kill_on_target_local_green_glow(self):
        self.bot.transition("ATTACK", 0)
        target = Detection((550, 340, 180, 140), .9, "turtle")
        # Attack for 1.5s first.
        for i in range(1, 7):
            self.bot.step(world(turtle=target), i * 0.3)
        self.assertEqual(self.bot.state, "ATTACK")
        # Far-away unrelated green glow does NOT stop our attack.
        self.bot.step(world(turtle=target, green=True, green_center=(200, 500)), 2.1)
        self.assertEqual(self.bot.state, "ATTACK")
        # Green glow right on our target triggers immediate transition to LOOT!
        self.bot.step(world(turtle=target, green=True, green_center=(640, 410)), 2.4)
        self.assertEqual(self.bot.state, "LOOT")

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
        action = self.bot.step(world(), self.bot.c["approach_grace_seconds"] + 0.2)
        self.assertEqual(action.kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(self.bot.failures, 1)

    def test_approach_walks_toward_small_centered_target(self):
        self.bot.transition("APPROACH", 0)
        small = Detection((614, 250, 52, 50), .9, "turtle")
        # First frame on centered live turtle presses MMB to lock camera, then walks W.
        act_mmb = self.bot.step(world(turtle=small), 1)
        self.assertEqual((act_mmb.kind, act_mmb.value), ("mouse_tap", "middle"))
        action = self.bot.step(world(turtle=small), 1.2)
        self.assertEqual((action.kind, action.value), ("hold", "W"))
        self.assertEqual(self.bot.state, "APPROACH")

    def test_repeated_failures_stop(self):
        for attempt in range(self.bot.c["max_failures"]):
            self.bot.transition("APPROACH", attempt)
            action = self.bot.step(world(), attempt + self.bot.c["approach_grace_seconds"] + 0.5)
        self.assertEqual(action.kind, "stop")

    def test_harvest_only_after_confirmation(self):
        # Single frame enters HARVEST_CONFIRM without immediately tapping F.
        first = self.bot.step(world(harvest=True), 0)
        self.assertEqual(first.kind, "release")
        self.assertEqual(self.bot.state, "HARVEST_CONFIRM")
        # Second consecutive frame taps F promptly (100 ms) and enters HARVEST!
        second = self.bot.step(world(harvest=True), 1)
        self.assertEqual((second.kind, second.value), ("tap", "F"))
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

    def test_harvest_retries_on_lingering_prompt_not_unrelated_green(self):
        self.bot.transition("HARVEST", 0)
        self.bot.step(world(busy=True), 1)
        # Prompt is gone, only stray green elsewhere -> confirm harvest instead of blind F!
        for t in (2, 3, 4):
            act = self.bot.step(world(green=True, harvest=False, busy=False), t)
            self.assertEqual(act.kind, "release")
        self.assertEqual(self.bot.harvests, 1)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_harvest_retries_on_lingering_carcass(self):
        self.bot.transition("HARVEST", 0)
        self.bot.step(world(busy=True), 1)      # busy animation starts
        observed = []
        for t in (2, 3, 4, 5):
            act = self.bot.step(world(green=True, harvest=True, busy=False), t)
            observed.append(act.kind)
        # lingering prompt triggers a bounded F retry, not a blind stop
        self.assertEqual(observed.count("tap"), 1)
        self.assertLessEqual(self.bot.harvest_attempts, self.bot.c["max_harvest_attempts"])

    def test_full_harvest_flow_from_confirm_to_search(self):
        for t in (1, 2, 3, 4):
            self.bot.step(world(harvest=True), t)
        self.assertEqual(self.bot.state, "HARVEST")
        # busy anim then prompt disappears -> harvest confirmed, back to search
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
        self.assertEqual(self.bot.state, "LOOT")
        act = self.bot.step(world(turtle=None, green=True, green_center=(640, 360)), 1.2)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertFalse(act.keep_held)

    def test_loot_ignores_green_center_when_green_flag_is_false(self):
        self.bot.transition("LOOT", 0)
        # Even if green_center were populated, green=False and turtle=None must NOT walk!
        act = self.bot.step(world(turtle=None, green=False, green_center=(640, 360)), .5)
        self.assertEqual(act.kind, "release")

    def test_loot_stops_walking_once_at_carcass_feet_and_settles(self):
        self.bot.transition("LOOT", 0)
        at_feet = Detection((480, 420, 310, 240), .9, "turtle")
        self.assertEqual(self.bot.step(world(turtle=at_feet), .5).kind, "release")
        self.assertEqual(self.bot.state, "LOOT")
        # After settle timeout with no prompt/green, returns cleanly to SEARCH.
        self.bot.step(world(turtle=at_feet), 3.0)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_complete_end_to_end_cycle_search_approach_attack_loot_harvest_repeat(self):
        t = 0.0
        far_left = Detection((120, 270, 90, 80), .85, "turtle")
        # 1. SEARCH confirms target in 3 frames -> APPROACH.
        for _ in range(3):
            t += 0.2
            self.bot.step(world(turtle=far_left, target_id=1), t)
        self.assertEqual(self.bot.state, "APPROACH")
        # 2. Far left -> smooth camera turn.
        t += 0.2
        act = self.bot.step(world(turtle=far_left, target_id=1), t)
        self.assertEqual(act.kind, "move")
        # 3. Far and inside steer cone -> hold W + gentle steer (with mmb_lock_on_turtle disabled).
        self.bot.c["mmb_lock_on_turtle"] = False
        t += 0.2
        approaching = Detection((460, 280, 52, 50), .88, "turtle")
        act = self.bot.step(world(turtle=approaching, target_id=1), t)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertIsNotNone(act.steer)
        # 4. Centered in close melee range (w=220, y2=480/720=0.667) -> transition to ATTACK.
        t += 0.2
        in_range = Detection((530, 340, 220, 140), .9, "turtle")
        self.bot.step(world(turtle=in_range, target_id=1), t)
        self.assertEqual(self.bot.state, "ATTACK")
        # 5. Click LMB repeatedly until green carcass glow appears -> LOOT.
        for _ in range(5):
            t += 0.25
            act = self.bot.step(world(turtle=in_range, target_id=1), t)
            self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))
        t += 0.25
        self.bot.step(world(turtle=in_range, target_id=1, green=True, green_center=(640, 410)), t)
        self.assertEqual(self.bot.state, "LOOT")
        # 6. Walk to carcass -> [F] Разделать тушу appears -> HARVEST_CONFIRM -> tap F -> busy -> done -> SEARCH!
        t += 0.25
        act = self.bot.step(world(green=True, green_center=(630, 420)), t)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        for _ in range(2):
            t += 0.2
            act = self.bot.step(world(harvest=True, green=True, green_center=(640, 500)), t)
        self.assertEqual((act.kind, act.value), ("tap", "F"))
        self.assertEqual(self.bot.state, "HARVEST")
        t += 0.6
        self.bot.step(world(busy=True), t)
        for _ in range(3):
            t += 0.25
            self.bot.step(world(), t)
        self.assertEqual(self.bot.harvests, 1)
        self.assertEqual(self.bot.state, "SEARCH")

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
        # Сначала settle-окно (сетка ножей ещё рисуется), потом stable_frames
        # подтверждений пустоты — поэтому смотрим несколько кадров.
        action = None
        for t in (2, 3, 4, 5, 6):
            action = self.bot.step(Observation(equipment=True, knife_list=True), t)
            if action.kind == "stop":
                break
        self.assertEqual(action.kind, "stop")
        self.assertIn("No spare", self.bot.reason)

    def test_menu_timeout_returns_to_farming(self):
        # Меню не открылось, но нож на месте: сессию не убиваем, возвращаемся к поиску.
        # menu_timeout задаём явно: в config.json пользователя он может быть больше.
        self.bot = Controller({**config(), "menu_timeout": 8.0})
        self.bot.transition("KNIFE_OPEN", 1, 1.0)
        self.bot.step(world(), 12.0)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_menu_timeout_stops_when_knife_missing(self):
        # Ножа реально нет, а меню не поддалось -> остановка с понятной причиной.
        self.bot = Controller({**config(), "menu_timeout": 8.0})
        self.bot.transition("KNIFE_OPEN", 1, 1.0)
        action = self.bot.step(world(missing_knife=True), 12.0)
        self.assertEqual(action.kind, "stop")
        self.assertIn("нож", action.value)

    def test_knife_open_retries_equipment_key_and_recovers(self):
        self.bot = Controller({**config(), "knife_open_retry_seconds": 2.5,
                               "knife_open_max_retries": 2})
        self.bot.transition("KNIFE_OPEN", 0.0, 1.0)
        # Интервал ретрая поднят с 1.6 до 2.5 с: на медленном ПК второй I закрывал окно.
        self.assertEqual(self.bot.step(world(missing_knife=True), 1.2).kind, "release")
        self.assertEqual(self.bot.step(world(missing_knife=True), 2.0).kind, "release")
        retry = self.bot.step(world(missing_knife=True), 2.6)
        self.assertEqual((retry.kind, retry.value), ("tap", "I"))
        # Equipment opens -> clicks knife slot cleanly.
        click = self.bot.step(Observation(equipment=True), 3.5)
        self.assertEqual(click.kind, "click")
        self.assertEqual(self.bot.state, "KNIFE_SLOT")

    def test_full_knife_flow(self):
        # knife_slot_settle_seconds задаём явно: в config.json его можно поднять до 2.5+
        self.bot = Controller({**config(), "knife_slot_settle_seconds": 1.5})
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

    def test_knife_single_esc_does_not_open_pause_menu(self):
        # Real ArcheAge Chronicles flow: pressing F returns to Equipment (knife_equipped=True),
        # then ONE ESC closes Equipment straight back into the world -> KNIFE_ESC1 must NOT send a 2nd ESC!
        self.bot.transition("KNIFE_SELECT", 0)
        act1 = self.bot.step(Observation(equipment=True, knife_equipped=True), 1)
        self.assertEqual((act1.kind, act1.value), ("tap", "ESC"))
        self.assertEqual(self.bot.state, "KNIFE_ESC1")
        act2 = self.bot.step(world(), 2)
        self.assertEqual(act2.kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")

    def test_second_esc_waits_for_world(self):
        self.bot.transition("KNIFE_ESC2", 0)
        self.assertEqual(self.bot.step(Observation(equipment=True), 1).kind, "tap")
        self.assertEqual(self.bot.state, "KNIFE_ESC2")
        self.assertEqual(self.bot.step(world(), 2).kind, "release")
        self.assertEqual(self.bot.state, "SEARCH")

    def test_wrong_aspect_ratio_rejected(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((800, 800, 3), dtype=np.uint8))

    def test_loot_at_feet_proactively_taps_f_and_enters_harvest_without_cancelling(self):
        self.bot.transition("LOOT", 0)
        obs = world(green=True, green_center=(640, 560))
        # First arrival frame settles briefly.
        self.assertEqual(self.bot.step(obs, 1.0).kind, "release")
        # Even if [F] text was occluded by cape, standing centered on the green sparkle
        # proactively taps F after 0.5s AND enters HARVEST so no W nudge or 2nd F cancels
        # the running ~3.8s butchering animation!
        act_f1 = self.bot.step(obs, 1.6)
        self.assertEqual((act_f1.kind, act_f1.value), ("tap", "F"))
        self.assertEqual(self.bot.state, "HARVEST")
        # Stays completely still through the ~3.8s animation window (never sends W or F!).
        for t in (2.2, 3.0, 4.0, 5.5):
            act_wait = self.bot.step(obs, t)
            self.assertEqual(act_wait.kind, "release")
            self.assertEqual(self.bot.state, "HARVEST")
        # Only after the full 4.6s animation timeout with green still glowing does it return
        # to LOOT, take one small 0.14s W nudge, and try F again!
        self.bot.step(obs, 6.5)
        self.assertEqual(self.bot.state, "LOOT")
        act_w = self.bot.step(obs, 6.8)
        self.assertEqual((act_w.kind, act_w.value), ("hold", "W"))
        self.assertLessEqual(act_w.duration, 0.15)
        act_f2 = self.bot.step(obs, 7.5)
        self.assertEqual((act_f2.kind, act_f2.value), ("tap", "F"))
        self.assertEqual(self.bot.state, "HARVEST")

    def test_search_scans_around_even_after_walking_past_target(self):
        # Walking past a turtle leaves target_pending=True; after 0.45s SEARCH must
        # start rotating briskly (scan_step >= 200) instead of freezing for 1.8s.
        self.assertEqual(
            self.bot.step(world(target_pending=True, target_missing_for=0.2), 1.0).kind,
            "release",
        )
        act = self.bot.step(world(target_pending=True, target_missing_for=0.6), 1.6)
        self.assertEqual(act.kind, "move")
        self.assertGreaterEqual(abs(act.value[0]), 200)

    def test_harvest_and_busy_prompts_match_across_backgrounds(self):
        from vision import Vision, read_image
        vis = Vision(self.bot.c, detector=Mock(detect=Mock(return_value=[])))
        for rel, field in (
            ("dataset/images/train/2026-11-15_14-08-39.jpg", "harvest"),
            ("dataset/images/train/2026-11-15_14-09-31.jpg", "harvest"),
            ("dataset/images/val/2026-11-15_14-11-24.jpg", "harvest"),
            ("dataset/images/train/2026-11-15_14-09-08.jpg", "busy"),
            ("dataset/images/train/2026-11-15_14-10-48.jpg", "busy"),
        ):
            obs, _ = vis.observe(read_image(ROOT / rel))
            self.assertTrue(getattr(obs, field), f"{rel} should detect {field}")
        neg, _ = vis.observe(read_image(ROOT / "dataset/images/test/2026-11-15_14-21-28.jpg"))
        self.assertFalse(neg.harvest)
        self.assertFalse(neg.busy)

    def test_green_glow_ignores_bushes_and_weeds(self):
        from vision import Vision, read_image
        vis = Vision(self.bot.c, detector=Mock(detect=Mock(return_value=[])))
        # 14-08-46 has a beach bush at (228, 228) AND a real dead carcass sparkle at (549, 580).
        obs1, _ = vis.observe(read_image(ROOT / "dataset/images/train/2026-11-15_14-08-46.jpg"))
        self.assertTrue(obs1.green)
        self.assertGreater(obs1.green_center[0], 450)
        self.assertGreater(obs1.green_center[1], 500)
        # 14-09-01 is live combat with green weeds near HP bar -> must NOT falsely trigger green.
        obs2, _ = vis.observe(read_image(ROOT / "dataset/images/train/2026-11-15_14-09-01.jpg"))
        self.assertFalse(obs2.green)
        # Live combat enemy HP bar detected on 14-09-01 & 14-09-31, absent on dead carcass / idle screens.
        self.assertTrue(obs2.enemy_hp)
        obs3, _ = vis.observe(read_image(ROOT / "dataset/images/train/2026-11-15_14-09-31.jpg"))
        self.assertTrue(obs3.enemy_hp)
        obs4, _ = vis.observe(read_image(ROOT / "dataset/images/train/2026-11-15_14-09-24.jpg"))
        self.assertFalse(obs4.enemy_hp)

    def test_attack_holds_r_through_spell_vfx_and_live_enemy_hp(self):
        self.bot.transition("ATTACK", 0)
        self.bot.engagement_id = 1
        turtle = Detection((530, 340, 220, 140), .85, "turtle")
        # Frame 1: start attacking with LMB.
        act1 = self.bot.step(world(turtle=turtle, target_id=1), 0.2)
        self.assertEqual((act1.kind, act1.value), ("mouse_tap", "left"))
        # Frame 2: brief occlusion obscures turtle shell (pending=True) -> keeps attacking LMB!
        act2 = self.bot.step(world(turtle=None, target_id=1, target_pending=True), 0.5)
        self.assertEqual((act2.kind, act2.value), ("mouse_tap", "left"))
        # Past kill_hold_seconds while live enemy_hp bar is STILL visible -> keep attacking!
        self.bot.attack_held = self.bot.c["kill_hold_seconds"] + 0.5
        act3 = self.bot.step(world(turtle=None, enemy_hp=True, enemy_hp_center=(640, 220)), 1.0)
        self.assertEqual((act3.kind, act3.value), ("mouse_tap", "left"))
        # Enemy HP bar vanishes + green carcass glow appears -> immediately switch to LOOT!
        act4 = self.bot.step(world(turtle=None, enemy_hp=False, green=True, green_center=(640, 420)), 1.4)
        self.assertEqual(self.bot.state, "LOOT")

    def test_harvest_records_busy_during_cooldown_and_never_interrupts_mid_animation(self):
        # 1. Busy appearing during the 0.5s post-tap cooldown still marks saw_busy=True.
        self.bot.transition("HARVEST", 0.0, 0.5)
        self.assertEqual(self.bot.step(world(busy=True), 0.25).kind, "release")
        self.assertTrue(self.bot.saw_busy)
        for t in (0.6, 0.9, 1.2):
            self.bot.step(world(green=True, green_center=(320, 460), harvest=False, busy=False), t)
        self.assertEqual(self.bot.harvests, 1)
        self.assertEqual(self.bot.state, "SEARCH")
        # 2. If busy was missed, HARVEST MUST NOT exit at 2.5s (would cancel the ~3.8s animation!);
        #    it waits past harvest_no_busy_timeout (4.6s) before returning to LOOT.
        bot2 = Controller(config())
        bot2.transition("HARVEST", 0.0, 0.5)
        self.assertEqual(
            bot2.step(world(green=True, green_center=(320, 460), harvest=False, busy=False), 2.6).kind,
            "release",
        )
        self.assertEqual(bot2.state, "HARVEST")
        bot2.step(world(green=True, green_center=(320, 460), harvest=False, busy=False), 4.8)
        self.assertEqual(bot2.state, "LOOT")

    def test_damaged_live_turtle_interrupts_loot_and_harvest_to_fight_with_r(self):
        # Scenario A: standing on dead carcass with [F] prompt & green, while a damaged
        # live turtle (enemy_hp=True) approaches -> MUST NOT harvest, engages combat!
        self.bot.transition("LOOT", 0.0)
        obs_threat = world(
            green=True, green_center=(620, 560), harvest=True,
            enemy_hp=True, enemy_hp_center=(510, 120),
        )
        self.bot.step(obs_threat, 0.3)
        self.bot.step(obs_threat, 0.6)
        self.assertEqual(self.bot.state, "ATTACK")
        act = self.bot.step(obs_threat, 0.9)
        self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))
        # Scenario B: bitten from behind during HARVEST (health_fraction drops 0.90 -> 0.84) ->
        # turns around to locate the attacker (instead of swinging LMB into empty air)!
        bot2 = Controller(config())
        bot2.transition("HARVEST", 0.0)
        bot2.step(world(busy=True, health_fraction=0.90), 0.5)
        act2 = bot2.step(world(busy=True, health_fraction=0.84), 0.8)
        self.assertEqual(bot2.state, "SEARCH")
        self.assertEqual(act2.kind, "move")

    def test_approach_switches_to_loot_if_target_is_already_green_carcass(self):
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 4
        corpse = Detection((560, 320, 180, 150), 0.6, "turtle")
        obs = world(turtle=corpse, target_id=4, green=True, green_center=(640, 400), enemy_hp=False)
        self.bot.step(obs, 0.3)
        self.bot.step(obs, 0.6)
        self.assertEqual(self.bot.state, "LOOT")

    def test_distant_turtle_walks_closer_before_casting_magic(self):
        # Far (w=72, y2=0.41), medium (w=140, y2=0.51), AND wide sideways far turtles
        # (w=240/1280=0.188, y2=340/720=0.472 — tail stretched sideways 4m away!) are ALL
        # outside melee range -> APPROACH locks MMB once then keeps walking closer with W!
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        far_turtle = Detection((604, 240, 72, 58), 0.85, "turtle")
        act_mmb = self.bot.step(world(turtle=far_turtle, target_id=1), 0.1)
        self.assertEqual((act_mmb.kind, act_mmb.value), ("mouse_tap", "middle"))
        act = self.bot.step(world(turtle=far_turtle, target_id=1), 0.3)
        self.assertEqual((act.kind, act.value), ("hold", "W"))
        self.assertEqual(self.bot.state, "APPROACH")
        wide_far_sideways = Detection((520, 220, 240, 120), 0.90, "turtle")
        act_side = self.bot.step(world(turtle=wide_far_sideways, target_id=1, camera_locked=True), 0.6)
        self.assertEqual((act_side.kind, act_side.value), ("hold", "W"))
        self.assertEqual(self.bot.state, "APPROACH")
        # Even if ATTACK is entered while a sideways turtle is still far up the beach (y2=0.472),
        # ATTACK walks closer into AoE magic range before casting R!
        bot2 = Controller(config())
        bot2.transition("ATTACK", 0.0)
        bot2.engagement_id = 1
        act2 = bot2.step(world(turtle=wide_far_sideways, target_id=1, enemy_hp=True), 0.3)
        self.assertEqual((act2.kind, act2.value), ("hold", "W"))
        # Once truly close up (w = 220/1280 = 0.172, y2 = 480/720 = 0.667),
        # APPROACH enters ATTACK and attacks with LMB!
        close_turtle = Detection((530, 340, 220, 140), 0.9, "turtle")
        self.bot.step(world(turtle=close_turtle, target_id=1, camera_locked=True), 0.9)
        self.assertEqual(self.bot.state, "ATTACK")
        act3 = self.bot.step(world(turtle=close_turtle, target_id=1, camera_locked=True), 1.2)
        self.assertEqual((act3.kind, act3.value), ("mouse_tap", "left"))

    def test_white_interact_diamond_detects_sunlit_carcass_without_green_glow(self):
        import cv2
        from vision import Vision, read_image
        base = cv2.resize(read_image(ROOT / "dataset/images/test/2026-11-15_14-21-28.jpg"), (1280, 720))
        # Paint a sunlit tan turtle shell (no green glow!) at (560, 240, 140, 90).
        shell_box = Detection((560, 240, 140, 90), 0.9, "turtle")
        cv2.rectangle(base, (565, 245), (695, 325), (145, 182, 215), -1)
        vis = Vision(self.bot.c, detector=Mock(detect=Mock(return_value=[shell_box])))
        obs_live, _ = vis.observe(base.copy(), now=1.0)
        self.assertFalse(obs_live.green)
        # Now draw the crisp 7x7 white interact diamond (◆) at (615, 285) -> MUST trigger obs.green!
        carcass_img = base.copy()
        for dy in range(-3, 4):
            span = 3 - abs(dy)
            carcass_img[285 + dy, 615 - span:615 + span + 1] = (238, 242, 245)
        obs_dead, _ = vis.observe(carcass_img, now=2.0)
        self.assertTrue(obs_dead.green)
        self.assertIsNotNone(obs_dead.green_center)
        self.assertLess(abs(obs_dead.green_center[0] - 615), 5)
        self.assertLess(abs(obs_dead.green_center[1] - 285), 5)

    def test_search_rotates_consistently_in_one_fast_direction(self):
        # Even after spotting a turtle on the left side (dx < 0), SEARCH always scans in one
        # consistent clockwise direction (+scan_step >= 300, dy == 0) instead of oscillating.
        left_turtle = Detection((120, 280, 100, 90), 0.9, "turtle")
        self.bot.step(world(turtle=left_turtle, target_id=1), 0.2)
        self.assertEqual(self.bot.last_seen_side, -1)
        moves = []
        t = 1.0
        for _ in range(6):
            act = self.bot.step(world(), t)
            if act.kind == "move":
                moves.append(act.value)
            t += 0.3
        self.assertGreaterEqual(len(moves), 2)
        for dx, dy in moves:
            self.assertGreaterEqual(dx, 300)
            self.assertEqual(dy, 0)

    def test_attack_stops_promptly_after_kill_when_enemy_hp_vanishes_or_harvest_appears(self):
        # Scenario A: live enemy_hp seen during fight -> vanishes for 3 frames -> stops LMB and goes to LOOT!
        self.bot.transition("ATTACK", 0.0)
        self.bot.engagement_id = 1
        close = Detection((530, 320, 220, 160), 0.9, "turtle")
        for i in range(5):
            act = self.bot.step(world(turtle=close, target_id=1, enemy_hp=True, enemy_hp_center=(640, 200)), 0.25 * (i + 1))
            self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))
        self.assertTrue(self.bot.attack_saw_enemy_hp)
        # Now turtle dies: enemy_hp disappears for 3 frames while corpse box is still visible!
        for j in range(3):
            self.bot.step(world(turtle=close, target_id=1, enemy_hp=False), 1.55 + 0.25 * j)
        self.assertEqual(self.bot.state, "LOOT")
        # Scenario B: [F] Разделать тушу pops up during ATTACK with no live enemy -> HARVEST_CONFIRM!
        bot2 = Controller(config())
        bot2.transition("ATTACK", 0.0)
        bot2.engagement_id = 1
        bot2.attack_held = 1.2
        bot2.step(world(turtle=close, target_id=1, harvest=True, enemy_hp=False), 1.5)
        self.assertEqual(bot2.state, "HARVEST_CONFIRM")

    def test_post_kill_loot_sweeps_360_for_green_sparkle_then_resumes_hunting(self):
        # Subtest A: After kill (ATTACK -> LOOT), no green sparkle in front (even if a distant
        # living turtle sits ahead) -> waits 0.65s, then rotates in one direction until green
        # sparkle appears behind the player -> immediately stops sweeping and walks to loot!
        self.bot.transition("ATTACK", 0.0)
        self.bot.transition("LOOT", 1.0)
        self.assertTrue(self.bot.loot_from_kill)
        far_live = Detection((600, 240, 80, 70), 0.9, "turtle")
        # Before search delay (1.4s - 1.0s = 0.4s < 0.65s): waits briefly without walking blindly.
        self.assertEqual(self.bot.step(world(turtle=far_live), 1.4).kind, "release")
        # Past search delay (1.8s): sweeps clockwise (+scan_step, 0).
        moves = []
        t = 1.8
        for _ in range(4):
            act = self.bot.step(world(turtle=far_live), t)
            if act.kind == "move":
                moves.append(act.value)
            t += 0.25
        self.assertGreaterEqual(len(moves), 2)
        for dx, dy in moves:
            self.assertGreaterEqual(dx, 300)
            self.assertEqual(dy, 0)
        # Green sparkle spotted behind player -> immediately stops sweeping and walks to loot!
        act_loot = self.bot.step(world(green=True, green_center=(640, 400)), t + 0.25)
        self.assertEqual((act_loot.kind, act_loot.value), ("hold", "W"))
        self.assertEqual(self.bot.loot_scan_counts, 0)
        self.assertEqual(self.bot.state, "LOOT")

        # Subtest B: Full 360-degree sweep finds NO green sparkle anywhere -> cleanly exits to
        # SEARCH with zero failures so the bot immediately keeps hunting and killing!
        bot2 = Controller(config())
        bot2.transition("ATTACK", 0.0)
        bot2.transition("LOOT", 1.0)
        total_rotated = 0
        t = 1.7
        for _ in range(30):
            act = bot2.step(world(), t)
            if act.kind == "move":
                self.assertGreaterEqual(act.value[0], 300)
                self.assertEqual(act.value[1], 0)
                total_rotated += act.value[0]
            if bot2.state == "SEARCH":
                break
            t += 0.25
        self.assertEqual(bot2.state, "SEARCH")
        self.assertGreaterEqual(total_rotated, bot2.c["loot_scan_360_counts"])
        self.assertEqual(bot2.failures, 0)

    def test_harvest_resumes_search_without_failure_when_carcass_vanishes_between_frames(self):
        self.bot.transition("HARVEST", 0.0, 0.5)
        self.bot.step(world(green=False, harvest=False, busy=False), 2.5)
        self.assertEqual(self.bot.state, "HARVEST")
        # Carcass finished/disappeared while busy fell between slow frames -> return to SEARCH with 0 failures.
        self.bot.step(world(green=False, harvest=False, busy=False), 4.7)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(self.bot.failures, 0)

    def test_green_carcass_selector_prefers_closest_and_holds_hysteresis(self):
        import cv2
        from vision import Vision, read_image
        vis = Vision(self.bot.c, detector=Mock(detect=Mock(return_value=[])))
        base = cv2.resize(read_image(ROOT / "dataset/images/test/2026-11-15_14-21-28.jpg"), (1280, 720))
        # Paint two synthetic lime-green carcass sparkles (BGR ~(40, 230, 140) -> HSV ~(40, 210, 230)):
        # Carcass A (close, left-center) at (520, 560) and Carcass B (far, right) at (980, 380).
        frame1 = base.copy()
        cv2.circle(frame1, (520, 560), 7, (40, 230, 140), -1)
        cv2.circle(frame1, (980, 380), 9, (40, 230, 140), -1)
        obs1, _ = vis.observe(frame1, now=1.0)
        self.assertTrue(obs1.green)
        self.assertLess(abs(obs1.green_center[0] - 520), 25)
        self.assertLess(abs(obs1.green_center[1] - 560), 25)
        # Even if Carcass A dims slightly and Carcass B flares larger, hysteresis holds lock on A.
        frame2 = base.copy()
        cv2.circle(frame2, (530, 565), 5, (40, 230, 140), -1)
        cv2.circle(frame2, (980, 450), 11, (40, 230, 140), -1)
        obs2, _ = vis.observe(frame2, now=1.3)
        self.assertTrue(obs2.green)
        self.assertLess(abs(obs2.green_center[0] - 530), 25)
        # Once Carcass A is butchered and gone, selector immediately switches to Carcass B on the side!
        frame3 = base.copy()
        cv2.circle(frame3, (980, 450), 8, (40, 230, 140), -1)
        obs3, _ = vis.observe(frame3, now=1.6)
        self.assertTrue(obs3.green)
        self.assertLess(abs(obs3.green_center[0] - 980), 25)
        # Green [Мир] chat text extending up to x=370 (29% width), y=495 (69% height) MUST be ignored!
        frame_chat = base.copy()
        cv2.rectangle(frame_chat, (260, 480), (420, 510), (40, 230, 140), -1)
        obs_chat, _ = vis.observe(frame_chat, now=2.0)
        self.assertFalse(obs_chat.green)

    def test_camera_stays_horizontal_and_loot_bails_on_static_hud_green(self):
        self.bot.transition("LOOT", 0.0)
        # Low-left green spot: camera MUST turn horizontally only (dy == 0, never pitch into sand!).
        obs_static = world(green=True, green_center=(920, 490))
        for i in range(3):
            act = self.bot.step(obs_static, 0.3 * (i + 1))
            self.assertEqual(act.kind, "move")
            self.assertEqual(act.value[1], 0)
        # On the 4th turn where green_center never moved (<15 px), LOOT recognizes static UI and exits to SEARCH!
        self.bot.step(obs_static, 1.5)
        self.assertEqual(self.bot.state, "SEARCH")
        # SEARCH ignores the stuck green UI spot briefly instead of immediately re-entering LOOT.
        self.bot.step(obs_static, 2.0)
        self.bot.step(obs_static, 2.3)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_attack_stops_immediately_after_kill_even_if_recently_bitten(self):
        # Player gets bitten at t=0.2 during combat, finishes turtle by t=1.3 -> must NOT
        # keep attacking empty air for 3.5s after the turtle vanishes!
        self.bot.transition("ATTACK", 0.0)
        self.bot.engagement_id = 1
        turtle = Detection((530, 350, 220, 140), .85, "turtle")
        self.bot.step(world(turtle=turtle, target_id=1, health_fraction=0.90, enemy_hp=True, enemy_hp_center=(640, 220)), 0.1)
        act_bite = self.bot.step(
            world(turtle=turtle, target_id=1, health_fraction=0.80, enemy_hp=True, enemy_hp_center=(640, 220)), 0.35,
        )
        self.assertEqual((act_bite.kind, act_bite.value), ("mouse_tap", "left"))
        self.bot.attack_held = 1.2
        # By t=1.35 (>0.95s after bite), enemy HP vanishes for 3 frames with no turtle -> exits ATTACK to LOOT!
        self.bot.step(world(turtle=None, health_fraction=0.80, enemy_hp=False), 1.35)
        self.bot.step(world(turtle=None, health_fraction=0.80, enemy_hp=False), 1.60)
        act_done = self.bot.step(world(turtle=None, health_fraction=0.80, enemy_hp=False), 1.85)
        self.assertEqual(self.bot.state, "LOOT")
        self.assertNotEqual((act_done.kind, act_done.value), ("mouse_tap", "left"))

    def test_loot_brakes_before_carcass_and_backs_up_on_overshoot(self):
        self.bot.transition("LOOT", 0.0)
        # In controlled braking zone (gy = 0.58 * 720 = 418): short non-held W step, never sprint!
        act_brake = self.bot.step(world(green=True, green_center=(640, 418)), 0.2)
        self.assertEqual((act_brake.kind, act_brake.value), ("hold", "W"))
        self.assertFalse(act_brake.keep_held)
        self.assertLessEqual(act_brake.duration, 0.15)
        # If the character overshoots and the green sparkle vanishes under/behind the player:
        # 1) probe F once in case we are right on top of the shell;
        act_probe = self.bot.step(world(green=False), 0.65)
        self.assertEqual((act_probe.kind, act_probe.value), ("tap", "F"))
        # 2) if still not harvesting/missing knife, step back ONCE with S to re-reveal carcass!
        act_back = self.bot.step(world(green=False), 1.2)
        self.assertEqual((act_back.kind, act_back.value), ("hold", "S"))
        self.assertFalse(act_back.keep_held)

    def test_butchered_husk_is_skipped_and_never_rechased(self):
        husk = Detection((520, 300, 260, 180), .9, "turtle")
        husk.looted = True
        # SEARCH must never lock onto an already-butchered husk: it keeps sweeping instead.
        for t in (1.0, 1.3, 1.6):
            act = self.bot.step(world(turtle=husk), t)
            self.assertEqual(self.bot.state, "SEARCH")
            self.assertNotEqual(act.kind, "hold")
        # LOOT next to a husk without any [F] prompt gives up quickly instead of waiting.
        self.bot.transition("LOOT", 2.0)
        self.bot.step(world(turtle=husk), 2.2)
        self.bot.step(world(turtle=husk), 2.5)
        self.bot.step(world(turtle=husk), 4.0)
        self.assertEqual(self.bot.state, "SEARCH")

    def test_live_turtle_next_to_husk_still_engaged(self):
        husk = Detection((180, 300, 200, 150), .9, "turtle")
        husk.looted = True
        live = Detection((760, 320, 230, 170), .9, "turtle")
        live.looted = False
        for t in (1.0, 1.3, 1.6, 1.9):
            self.bot.step(world(turtle=live, turtles=[husk, live]), t)
        self.assertNotEqual(self.bot.state, "SEARCH")

    def test_enemy_hp_turtle_is_attacked_even_if_looted_flagged(self):
        # Even if looted=True is ever flagged on a turtle in cool shadow lighting,
        # a visible enemy HP bar must keep the bot attacking instead of bouncing back to SEARCH!
        turtle = Detection((500, 320, 220, 160), .9, "turtle")
        turtle.looted = True
        self.bot.step(world(turtle=turtle, target_id=1, enemy_hp=True), 1.0)
        self.bot.step(world(turtle=turtle, target_id=1, enemy_hp=True), 1.3)
        self.assertEqual(self.bot.state, "ATTACK")
        act = self.bot.step(world(turtle=turtle, target_id=1, enemy_hp=True), 1.6)
        self.assertEqual(self.bot.state, "ATTACK")
        self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))

    def test_noon_shadow_live_turtle_not_marked_looted_by_vision(self):
        from vision import Vision, read_image
        cfg = config()
        vis = Vision(cfg, detector=Mock(detect=Mock(return_value=[
            Detection((988, 344, 137, 118), 0.9, "turtle"),
        ])))
        obs, _ = vis.observe(read_image(ROOT / "dataset/images/train/sample-noon-000096.jpg"), now=1.0)
        self.assertFalse(obs.turtle.looted)

    def test_missing_knife_detected_via_toast_and_red_prohibit_icon(self):
        from vision import Vision, read_image
        cfg = config()
        vis = Vision(cfg, detector=Mock(detect=Mock(return_value=[])))
        # Real dataset frames with broken knife (red 🚫 prompt on carcass, top-right toast, or both)
        for rel in (
            "dataset/images/val/2026-11-15_14-12-07.jpg",
            "dataset/images/train/beach-01.jpg",
            "dataset/images/val/beach-06.jpg",
            "dataset/images/train/beach-07.jpg",
            "dataset/images/train/beach-08.jpg",
        ):
            obs, _ = vis.observe(read_image(ROOT / rel), now=1.0)
            self.assertTrue(obs.missing_knife, f"Missed broken knife on {rel}: {obs.scores}")
        # Normal bright daylight frames without broken knife must stay False!
        for rel in (
            "dataset/images/train/beach-02.jpg",
            "dataset/images/val/beach-03.jpg",
            "dataset/images/train/beach-05.jpg",
        ):
            obs, _ = vis.observe(read_image(ROOT / rel), now=1.0)
            self.assertFalse(obs.missing_knife, f"False broken knife on {rel}: {obs.scores}")
        # Low-HP live turtle on sunlit shell (beach-05.jpg) + left water carcass must both be detected!
        vis_b5 = Vision(cfg, detector=Mock(detect=Mock(return_value=[
            Detection((51, 189, 154, 108), 0.9, "turtle"),
        ])))
        obs_low, _ = vis_b5.observe(read_image(ROOT / "dataset/images/train/beach-05.jpg"), now=2.0)
        self.assertTrue(obs_low.enemy_hp)
        self.assertTrue(obs_low.green)

    def test_recently_killed_carcass_is_never_reattacked_even_without_green(self):
        # Wide turtle right at our feet (w/width >= 0.20) killed without green glow:
        # ATTACK completes and records it in recent_kills so SEARCH skips it instead of re-attacking.
        dead_shell = Detection((460, 290, 360, 230), .9, "turtle")
        self.bot.transition("ATTACK", 1.0)
        self.bot.engagement_id = 1
        t = 1.0
        for _ in range(20):
            act = self.bot.step(world(turtle=dead_shell, target_id=1), t)
            t += 0.30
            if self.bot.state != "ATTACK":
                break
        self.assertEqual(self.bot.state, "SEARCH")
        # Now SEARCH sees the same stationary dead shell for several frames: it must NOT re-enter APPROACH/ATTACK.
        for _ in range(5):
            act = self.bot.step(world(turtle=dead_shell, target_id=2), t)
            t += 0.35
            self.assertEqual(self.bot.state, "SEARCH")
            self.assertNotEqual(act.kind, "hold")

    def test_attack_exits_immediately_on_harvest_prompt_even_under_one_second(self):
        turtle = Detection((520, 340, 220, 160), .9, "turtle")
        self.bot.transition("ATTACK", 0.0)
        self.bot.engagement_id = 1
        act1 = self.bot.step(world(turtle=turtle, target_id=1), 0.1)
        self.assertEqual((act1.kind, act1.value), ("mouse_tap", "left"))
        # Even at t=0.45 (< min_attack_before_loot_seconds) and with target_pending=True,
        # an active [F] prompt with no live enemy HP exits ATTACK immediately into HARVEST_CONFIRM.
        act2 = self.bot.step(world(turtle=None, target_pending=True, harvest=True, enemy_hp=False), 0.45)
        self.assertEqual(self.bot.state, "HARVEST_CONFIRM")
        self.assertEqual(act2.kind, "release")

    def test_search_and_approach_prioritize_flickering_green_carcass_over_live_turtle(self):
        live = Detection((820, 320, 200, 160), .9, "turtle")
        # SEARCH: green frame 1 -> 1-frame flicker off -> green frame 3 enters LOOT instead of APPROACHING live.
        self.bot.step(world(turtle=live, target_id=1, green=True, green_center=(320, 420)), 0.1)
        self.assertEqual(self.bot.state, "SEARCH")
        self.bot.step(world(turtle=live, target_id=1, green=False), 0.2)
        self.assertEqual(self.bot.state, "SEARCH")
        self.bot.step(world(turtle=live, target_id=1, green=True, green_center=(320, 420)), 0.3)
        self.assertEqual(self.bot.state, "LOOT")
        # APPROACH: spotting an unassociated foreground green carcass switches to LOOT after 2 frames.
        self.bot.transition("APPROACH", 1.0)
        self.bot.engagement_id = 1
        self.bot.step(world(turtle=live, target_id=1, green=True, green_center=(250, 390)), 1.1)
        self.assertEqual(self.bot.state, "APPROACH")
        self.bot.step(world(turtle=live, target_id=1, green=True, green_center=(250, 390)), 1.2)
        self.assertEqual(self.bot.state, "LOOT")

    def test_loot_bridges_green_flicker_without_chasing_unrelated_live_turtle(self):
        unrelated_live = Detection((980, 300, 170, 130), .9, "turtle")
        self.bot.transition("LOOT", 0.0)
        # Frame 1: carcass glow at left-center (360, 350), gy < 0.56 * 720.
        act1 = self.bot.step(world(turtle=unrelated_live, green=True, green_center=(360, 350)), 0.1)
        self.assertEqual(self.bot.state, "LOOT")
        # Frame 2: sparkle flickers off; must continue steering toward (360, 350) (left), NEVER toward (980, 300) (right)!
        act2 = self.bot.step(world(turtle=unrelated_live, green=False), 0.25)
        self.assertEqual(self.bot.state, "LOOT")
        if act2.kind == "move":
            self.assertLess(act2.value[0], 0)
        elif act2.kind == "hold" and act2.steer is not None:
            self.assertLess(act2.steer[0], 0)

    def test_hp_bar_single_frame_flicker_does_not_interrupt_loot(self):
        self.bot.transition("LOOT", 0.0)
        self.bot.step(world(green=True, green_center=(640, 350), health_fraction=0.90), 0.1)
        # 1-frame 0.03 flicker (grass over HP bar, no enemy_hp) must NOT trigger ATTACK.
        self.bot.step(world(green=True, green_center=(640, 360), health_fraction=0.87), 0.2)
        self.assertEqual(self.bot.state, "LOOT")
        # Recovers cleanly next frame.
        self.bot.step(world(green=True, green_center=(640, 370), health_fraction=0.90), 0.3)
        self.assertEqual(self.bot.state, "LOOT")
        # Two consecutive frames of >= 0.025 drop (or >= 0.05 hit) DOES trigger defensive turn/combat.
        act_hit = self.bot.step(world(green=True, green_center=(640, 375), health_fraction=0.84), 0.4)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(act_hit.kind, "move")

    def test_search_360_turns_onto_side_green_carcass_and_survives_slow_fps_flicker(self):
        # During 360 search at ~4 FPS (0.25s/frame), spotting a green carcass on the right side
        # immediately steers toward it instead of spinning away, holds through a 2-frame
        # sparkle flicker (0.50s > old 0.45s limit), and enters LOOT once confirmed!
        live_left = Detection((180, 320, 180, 140), 0.9, "turtle")
        act1 = self.bot.step(world(turtle=live_left, green=True, green_center=(1060, 320)), 0.10)
        self.assertEqual(self.bot.state, "SEARCH")
        self.assertEqual(act1.kind, "move")
        self.assertGreater(act1.value[0], 0)
        # 2 frames of sparkle pulse-off at 0.25s intervals (0.50s total gap): must hold, never scan away or lock live_left!
        for t in (0.35, 0.60):
            act_wait = self.bot.step(world(turtle=live_left, green=False), t)
            self.assertEqual(self.bot.state, "SEARCH")
            self.assertEqual(act_wait.kind, "release")
        # Sparkle returns -> immediately transitions to LOOT!
        self.bot.step(world(turtle=live_left, green=True, green_center=(700, 340)), 0.85)
        self.assertEqual(self.bot.state, "LOOT")

    def test_loot_stops_early_and_brakes_before_running_past_carcass(self):
        self.bot.transition("LOOT", 0.0)
        # At gy = 0.53 * 720 = 382 (>= 0.51): short non-held step, never continuous W sprint!
        act_brake = self.bot.step(world(green=True, green_center=(640, 382)), 0.2)
        self.assertEqual((act_brake.kind, act_brake.value), ("hold", "W"))
        self.assertFalse(act_brake.keep_held)
        self.assertLessEqual(act_brake.duration, 0.12)
        # At gy = 0.62 * 720 = 446 (>= 0.61): stops immediately before running over the carcass!
        act_stop = self.bot.step(world(green=True, green_center=(640, 446)), 0.4)
        self.assertEqual(act_stop.kind, "release")

    def test_approach_brakes_near_turtle_and_recovers_with_s_if_overshot(self):
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        # Medium-distance turtle (w=140/1280=0.109 >= 0.095, y2=370/720=0.514 < 0.55):
        # MUST use discrete non-held W steps (keep_held=False) so slow ~400ms frames never overshoot!
        mid = Detection((570, 260, 140, 110), 0.85, "turtle")
        act_step = self.bot.step(world(turtle=mid, target_id=1), 0.2)
        self.assertEqual((act_step.kind, act_step.value), ("hold", "W"))
        self.assertFalse(act_step.keep_held)
        self.assertLessEqual(act_step.duration, 0.16)
        # If the turtle somehow slips under/behind player (pending=True for >=0.45s), steps back ONCE with S!
        self.assertEqual(self.bot.step(world(turtle=None, target_pending=True), 0.4).kind, "release")
        act_back = self.bot.step(world(turtle=None, target_pending=True), 0.75)
        self.assertEqual((act_back.kind, act_back.value), ("hold", "S"))
        self.assertFalse(act_back.keep_held)
        # Close-up turtle right in front (w=0.172 >= 0.165, y2=0.611 >= 0.50) enters ATTACK instead of running past!
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.transition("APPROACH", 1.0)
        self.bot.engagement_id = 2
        wide_close = Detection((530, 300, 220, 140), 0.85, "turtle")  # w=0.172, y2=440/720=0.611 >= 0.50
        self.bot.step(world(turtle=wide_close, target_id=2), 1.2)
        self.assertEqual(self.bot.state, "ATTACK")

    def test_low_hp_continues_farming_and_attack_starts_at_melee_range(self):
        # 1. Low HP (e.g. from turtle bites) never stops the bot when stop_on_low_health=False.
        self.bot.c["mmb_lock_on_turtle"] = False
        self.bot.transition("APPROACH", 0.0)
        self.bot.engagement_id = 1
        # Close melee turtle (w=0.172 >= 0.165, y2=0.61 >= 0.50) enters ATTACK and clicks LMB!
        close_turtle = Detection((530, 300, 220, 140), 0.90, "turtle")
        self.bot.step(Observation(hud=True, alive=True, world_visible=True, health_state="low",
                                  health_fraction=0.10, turtle=close_turtle, target_id=1), 0.2)
        self.assertEqual(self.bot.state, "ATTACK")
        act = self.bot.step(Observation(hud=True, alive=True, world_visible=True, health_state="low",
                                        health_fraction=0.08, turtle=close_turtle, target_id=1), 0.4)
        self.assertEqual((act.kind, act.value), ("mouse_tap", "left"))

    def test_glare_missing_compass_with_visible_hp_nudges_camera_instead_of_stopping_early(self):
        glare = Observation(hud=True, alive=True, world_visible=False, health_state="healthy")
        self.assertEqual(self.bot.step(glare, 1.0).kind, "release")
        # After 1.5s with HP still healthy (not a menu!), gently turns camera off the white glare
        # instead of stopping at unknown_timeout=4.5s.
        nudge = self.bot.step(glare, 3.0)
        self.assertEqual(nudge.kind, "move")
        self.assertNotEqual(self.bot.state, "STOPPED")
        # Compass returns -> resumes hunting cleanly!
        self.assertEqual(self.bot.step(world(), 3.4).kind, "move")
        self.assertEqual(self.bot.state, "SEARCH")


@unittest.skipUnless(WINDOWS, "Windows user32 tests run on Windows")
class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.window = Mock()
        self.window.focused.return_value = True
        self.io = SafeInput(self.window)

    def test_input_struct_size(self):
        self.assertEqual(ctypes.sizeof(INPUT), 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)

    def test_split_move_exact_sum_and_bound(self):
        steps = split_move(-45, 17, max_step=8)
        self.assertEqual(sum(x for x, _ in steps), -45)
        self.assertEqual(sum(y for _, y in steps), 17)
        self.assertTrue(all(abs(x) <= 8 and abs(y) <= 8 for x, y in steps))
        self.assertEqual(split_move(0, 0), [])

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

    def test_sustained_hold_keeps_key_pressed_and_switches_cleanly(self):
        with patch("windows_io.down", return_value=False), \
                patch.object(self.io, "key") as key, \
                patch.object(self.io, "sleep"):
            self.io.execute(Action("hold", "W", .1, keep_held=True))
            self.io.execute(Action("hold", "W", .1, keep_held=True))
            # W pressed once, still held (no stutter release/re-press!).
            self.assertEqual(key.call_args_list, [((ord("W"),), {})])
            self.assertEqual(self.io.held, {ord("W")})
            # Switching to R releases W first, then presses R.
            self.io.execute(Action("hold", "R", .1, keep_held=True))
            self.assertEqual(self.io.held, {ord("R")})
            self.assertEqual(key.call_args_list[1].args, (ord("W"), True))
            self.assertEqual(key.call_args_list[2].args, (ord("R"),))
            # Release drops R cleanly.
            self.io.execute(Action("release"))
            self.assertEqual(self.io.held, set())

    def test_enforce_deadline_releases_sustained_key(self):
        with patch("windows_io.down", return_value=False), \
                patch.object(self.io, "key") as key, \
                patch.object(self.io, "sleep"):
            self.io.execute(Action("hold", "W", .05, keep_held=True))
            self.assertEqual(self.io.held, {ord("W")})
            self.io.enforce_deadline(self.io.hold_deadline + 0.1)
            self.assertEqual(self.io.held, set())
            self.assertEqual(key.call_args_list[-1].args, (ord("W"), True))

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

    def test_mouse_tap_left_and_middle_send_down_up_without_cursor_move(self):
        with patch("windows_io.down", return_value=False), \
                patch.object(self.io, "send") as send, \
                patch.object(self.io, "sleep"):
            self.io.execute(Action("mouse_tap", "middle", 0.05))
            flags = [call.args[0].mi.dwFlags for call in send.call_args_list]
            self.assertEqual(flags, [0x0020, 0x0040])
            self.assertFalse(self.io.mouse_held)
            send.reset_mock()
            self.io.execute(Action("mouse_tap", "left", 0.045))
            flags = [call.args[0].mi.dwFlags for call in send.call_args_list]
            self.assertEqual(flags, [0x0002, 0x0004])
            self.assertFalse(self.io.mouse_held)

    def test_control_gate_default_closed(self):
        c = config()
        c.update(allow_control=False, calibration_confirmed=False)
        with self.assertRaises(RuntimeError):
            control_gate(c)
        c.update(allow_control=True, calibration_confirmed=False)
        with self.assertRaises(RuntimeError):
            control_gate(c)

    def test_control_gate_rejects_failed_evaluation(self):
        c = config()
        c.update(allow_control=True, calibration_confirmed=True)
        with patch("bot.json.loads", return_value={"passed": False, "ui_passed": True,
                                                   "negative_screen_false_positives": 0,
                                                   "fingerprint": "match"}), \
                patch("bot.fingerprint", return_value="match"), \
                patch("pathlib.Path.exists", return_value=True), \
                patch("pathlib.Path.read_text", return_value="{}"):
            with self.assertRaises(RuntimeError):
                control_gate(c)
            # Explicit --allow-bootstrap permits running when UI checks pass with 0 menu FP and matching fingerprint.
            control_gate(c, allow_bootstrap=True)
        # Bootstrap still blocks if UI checks failed or menu FP > 0.
        with patch("bot.json.loads", return_value={"passed": False, "ui_passed": False,
                                                   "negative_screen_false_positives": 0,
                                                   "fingerprint": "match"}), \
                patch("bot.fingerprint", return_value="match"), \
                patch("pathlib.Path.exists", return_value=True), \
                patch("pathlib.Path.read_text", return_value="{}"), \
                self.assertRaises(RuntimeError):
            control_gate(c, allow_bootstrap=True)


if __name__ == "__main__":
    unittest.main()
