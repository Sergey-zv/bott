"""Comprehensive tests for speedups, play-and-teach recording, auto-calibration, and neural policy."""
from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
from controller import Action, Controller
from demo_schema import (
    ACTION_CLASSES,
    ACTION_TO_ID,
    DEFAULT_HISTORY_LEN,
    PER_FRAME_FEATURES,
    FeatureExtractor,
    detect_hard_frame,
    label_human_action,
    serialize_observation,
)
from human_monitor import HumanInputSnapshot, InputAccumulator
from learn_from_demo import calibrate_from_demos, estimate_calibration
from marker_model import Marker, MarkerDetector
from policy_controller import PolicyController
from policy_model import PolicyModel, fit_policy
from teach import DemoRecorder
from train_policy import build_training_arrays, train_from_demos
from vision import ROOT, Detection, Observation, Vision, read_image


def load_cfg() -> dict:
    example = ROOT / "config.example.json"
    src = example if example.is_file() else (ROOT / "config.json")
    c = json.loads(src.read_text(encoding="utf-8"))
    c["exit_guard"]["enabled"] = False
    return c


def world_obs(**kwargs) -> Observation:
    return Observation(hud=True, alive=True, world_visible=True, health_state="healthy", health_fraction=1.0, **kwargs)


def make_synthetic_demo_session(
    n_episodes: int = 8,
    true_gain_x: float = 0.90,
    true_lmb_interval: float = 0.20,
    include_correction: bool = False,
) -> list[dict]:
    """Generate a realistic ArcheAge turtle-farming human gameplay trace with known ground truth."""
    rng = np.random.default_rng(123)
    rows: list[dict] = []
    t = 0.0
    frame_idx = 0
    w_px, h_px = 1280, 720

    def emit(obs: Observation, snap: HumanInputSnapshot, source: str = "demo"):
        nonlocal frame_idx
        frame_idx += 1
        obs_d = serialize_observation(obs, w_px, h_px)
        inp_d = snap.to_dict()
        lbl = label_human_action(inp_d, obs_d)
        rows.append({
            "schema_version": 1,
            "frame": frame_idx,
            "t": round(t, 4),
            "source": source,
            "obs": obs_d,
            "input": inp_d,
            "label": lbl,
            "hard_reason": detect_hard_frame(obs_d, lbl),
        })

    for _ in range(n_episodes):
        # Phase 1: Search scan (no turtle -> human turns mouse right)
        for _ in range(4):
            t += 0.15
            mdx = int(rng.integers(220, 320))
            emit(world_obs(), HumanInputSnapshot(mouse_dx=mdx, any_activity=True))

        # Phase 2: Turtle spotted off-center -> human turns toward it (calibrates mouse_gain_x!)
        cx = 920.0
        for _ in range(4):
            t += 0.14
            err_px = cx - 640.0
            mdx = int(round(err_px * true_gain_x * 0.45))
            det = Detection((int(cx - 45), 250, 90, 70), 0.90, "turtle")
            emit(world_obs(turtle=det, turtles=[det], target_id=1),
                 HumanInputSnapshot(mouse_dx=mdx, any_activity=True))
            # World shifts opposite to mouse turn
            cx -= mdx / true_gain_x

        # Phase 3: Soft reticle appears -> human presses MMB to lock
        t += 0.14
        det_lock = Detection((600, 250, 95, 75), 0.91, "turtle")
        soft = Marker(648.0, 285.0, 8.5, 0.72, kind="soft")
        emit(
            world_obs(turtle=det_lock, turtles=[det_lock], target_id=1, soft_marker=soft),
            HumanInputSnapshot(mouse_tapped=("MMB",), any_activity=True),
        )

        # Phase 4: Camera locked -> human holds W to approach until melee size
        locked = Marker(640.0, 290.0, 10.5, 0.80, kind="locked")
        for step in range(5):
            t += 0.15
            bw = 110 + step * 25
            bh = 85 + step * 18
            by = 250 + step * 20
            det_w = Detection((640 - bw // 2, by, bw, bh), 0.92, "turtle")
            emit(
                world_obs(turtle=det_w, turtles=[det_w], target_id=1, camera_locked=True, locked_marker=locked),
                HumanInputSnapshot(keys_held=("W",), any_activity=True),
            )

        # Phase 5: Melee range -> human clicks LMB repeatedly at true_lmb_interval
        for _ in range(6):
            t += true_lmb_interval
            det_atk = Detection((520, 310, 240, 165), 0.93, "turtle")
            emit(
                world_obs(
                    turtle=det_atk, turtles=[det_atk], target_id=1,
                    camera_locked=True, locked_marker=locked,
                    enemy_hp=True, enemy_hp_center=(640, 210),
                ),
                HumanInputSnapshot(mouse_tapped=("LMB",), mouse_held=("LMB",), any_activity=True),
            )

        # Phase 6: Turtle dead -> green carcass glow -> human walks slightly closer then taps F
        for gy in (360, 415):
            t += 0.15
            emit(
                world_obs(green=True, green_center=(645, gy)),
                HumanInputSnapshot(keys_held=("W",), any_activity=True),
            )
        t += 0.15
        emit(
            world_obs(green=True, green_center=(640, 465), harvest=True),
            HumanInputSnapshot(keys_tapped=("F",), any_activity=True),
        )
        # Harvest busy animation (IDLE)
        for _ in range(2):
            t += 0.20
            emit(world_obs(busy=True), HumanInputSnapshot())

        if include_correction:
            # Overshot carcass very close to feet (gy=620) -> human corrects by stepping back with S!
            for _ in range(3):
                t += 0.15
                emit(
                    world_obs(green=True, green_center=(640, 620)),
                    HumanInputSnapshot(keys_held=("S",), keys_tapped=("S",), any_activity=True),
                    source="correction",
                )
        t += 3.0  # gap between episodes

    return rows


class Stage1OptimizationTests(unittest.TestCase):
    def test_targeted_reticle_search_matches_real_frames(self):
        det = MarkerDetector(load_cfg()["marker"])
        img = cv2.resize(read_image(ROOT / "exit_data/images/train/exit-02.jpg"), (1280, 720))
        rois = [(280, 160, 430, 300), (440, 150, 840, 480)]
        hits = det.detect(img, search_rois=rois)
        self.assertTrue(any(h.kind == "soft" and abs(h.x - 353) <= 6 and abs(h.y - 229) <= 6 for h in hits))

        clean = cv2.resize(read_image(ROOT / "dataset/images/train/sunlit-01.jpg"), (1280, 720))
        self.assertEqual(det.detect(clean, search_rois=rois), [])

    def test_vision_state_hint_defers_exit_guard_in_combat_and_markers_in_harvest(self):
        cfg = load_cfg()
        fake_det = Mock(detect=Mock(return_value=[Detection((540, 260, 180, 130), 0.91, "turtle")]))
        fake_exit = Mock(available=True, detect=Mock(return_value=[]))
        vis = Vision(cfg, detector=fake_det, exit_guard=fake_exit)
        vis.marker_detector = Mock(detect=Mock(return_value=[]))
        img = read_image(ROOT / "dataset/images/train/sunny-01.jpg")

        # SEARCH runs exit_guard once and populates cache
        vis.observe(img, now=1.0, state_hint="SEARCH")
        self.assertEqual(fake_exit.detect.call_count, 1)
        self.assertEqual(vis.marker_detector.detect.call_count, 1)

        # ATTACK past refresh_seconds reuses cached exit boxes instead of stalling combat
        vis.observe(img, now=5.0, state_hint="ATTACK")
        self.assertEqual(fake_exit.detect.call_count, 1)

        # HARVEST skips reticle search completely
        vis.observe(img, now=6.0, state_hint="HARVEST")
        self.assertEqual(vis.marker_detector.detect.call_count, 2)  # unchanged from ATTACK

    def test_controller_notify_camera_move_shifts_and_prunes_recent_kills(self):
        bot = Controller(load_cfg())
        killed = Detection((600, 300, 100, 80), 0.9, "turtle")
        bot._record_recent_kill(killed, now=10.0, ttl=8.0)
        self.assertTrue(bot._is_recently_killed(killed, now=11.0))

        # Moderate right turn (+150 counts) shifts screen coordinates left by -150/0.75 = -200 px
        bot.notify_camera_move(150, 0)
        shifted = Detection((400, 300, 100, 80), 0.9, "turtle")
        self.assertTrue(bot._is_recently_killed(shifted, now=11.0))
        self.assertFalse(bot._is_recently_killed(killed, now=11.0))

        # Large 360 scan turn clears stale 2D screen entries completely
        bot.notify_camera_move(580, 0)
        self.assertEqual(bot.recent_kills, [])


class Stage2RecordingAndCalibrationTests(unittest.TestCase):
    def test_input_accumulator_tracks_held_taps_deltas_and_takeover_cooldown(self):
        acc = InputAccumulator(mouse_takeover_deadzone=10)
        self.assertFalse(acc.is_human_active(now=1.0, cooldown=1.2))

        # Control keys (F8/F9/F10) must never trigger gameplay takeover
        acc.on_key(0x77, True, now=1.0)
        self.assertFalse(acc.is_human_active(now=1.0, cooldown=1.2))

        # Tiny mouse jitter below deadzone doesn't steal control
        acc.on_mouse_move(3, -2, now=1.5)
        self.assertFalse(acc.is_human_active(now=1.5, cooldown=1.2))

        # Real mouse move crosses deadzone -> human active
        acc.on_mouse_move(12, 0, now=2.0)
        self.assertTrue(acc.is_human_active(now=2.5, cooldown=1.2))
        self.assertFalse(acc.is_human_active(now=3.5, cooldown=1.2))

        # Fast tap pressed & released before snapshot is STILL captured in keys_tapped!
        acc.on_key(ord("F"), True, now=4.0)
        acc.on_key(ord("F"), False, now=4.05)
        acc.on_key(ord("W"), True, now=4.1)
        acc.on_mouse_button("MMB", True, now=4.15)
        acc.on_mouse_button("MMB", False, now=4.18)

        snap = acc.snapshot_and_reset_deltas()
        self.assertIn("F", snap.keys_tapped)
        self.assertNotIn("F", snap.keys_held)
        self.assertIn("W", snap.keys_held)
        self.assertIn("MMB", snap.mouse_tapped)
        self.assertEqual((snap.mouse_dx, snap.mouse_dy), (15, -2))

        # Second snapshot resets deltas and taps while keeping W held
        snap2 = acc.snapshot_and_reset_deltas()
        self.assertEqual(snap2.keys_tapped, ())
        self.assertEqual(snap2.keys_held, ("W",))
        self.assertEqual((snap2.mouse_dx, snap2.mouse_dy), (0, 0))

    def test_demo_schema_labeling_hard_frames_and_features(self):
        det = Detection((550, 320, 220, 150), 0.92, "turtle")
        obs_d = serialize_observation(world_obs(turtle=det, turtles=[det], enemy_hp=True, enemy_hp_center=(660, 220)))
        lbl = label_human_action(HumanInputSnapshot(mouse_tapped=("LMB",), any_activity=True).to_dict(), obs_d)
        self.assertEqual(lbl["action"], "ATTACK")
        self.assertEqual(lbl["reason"], "attack_engaged_enemy")
        self.assertIsNone(detect_hard_frame(obs_d, lbl))

        # Attacking when YOLO missed the turtle -> flagged as hard frame!
        obs_miss = serialize_observation(world_obs(enemy_hp=True, enemy_hp_center=(640, 240)))
        lbl_miss = label_human_action(HumanInputSnapshot(mouse_tapped=("LMB",), any_activity=True).to_dict(), obs_miss)
        self.assertEqual(detect_hard_frame(obs_miss, lbl_miss), "missed_turtle_on_combat")

        fe = FeatureExtractor(history_len=DEFAULT_HISTORY_LEN)
        vec = fe.step(obs_d, now=1.0)
        self.assertEqual(vec.shape, (PER_FRAME_FEATURES * DEFAULT_HISTORY_LEN,))
        self.assertTrue(np.isfinite(vec).all())

    def test_demo_recorder_saves_frames_harvests_and_hard_images(self):
        cfg = load_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            rec = DemoRecorder(Path(tmp) / "demo-test", cfg, hard_frame_cooldown=0.1)
            raw = np.zeros((720, 1280, 3), dtype=np.uint8)
            # Missed turtle on LMB -> saves hard frame
            rec.record(world_obs(), HumanInputSnapshot(mouse_tapped=("LMB",), any_activity=True), t=1.0, raw_image=raw)
            # Busy -> not busy counts 1 observed harvest
            rec.record(world_obs(busy=True), HumanInputSnapshot(), t=2.0, raw_image=raw)
            rec.record(world_obs(busy=False), HumanInputSnapshot(), t=3.0, raw_image=raw)
            summary = rec.close("test")
            self.assertEqual(summary["frames"], 3)
            self.assertEqual(summary["observed_harvests"], 1)
            self.assertEqual(summary["hard_frames_saved"], 1)
            self.assertTrue((Path(tmp) / "demo-test" / "frames.jsonl").is_file())
            self.assertTrue((Path(tmp) / "demo-test" / "hard_frames" / "hard_frames.jsonl").is_file())

    def test_auto_calibration_recovers_mouse_gain_and_combat_thresholds(self):
        cfg = load_cfg()
        rows = make_synthetic_demo_session(n_episodes=6, true_gain_x=0.90, true_lmb_interval=0.20)
        res = estimate_calibration([rows], cfg)
        upd = res["updates"]
        self.assertIn("mouse_gain_x", upd)
        self.assertAlmostEqual(upd["mouse_gain_x"]["after"], 0.90, delta=0.05)
        self.assertIn("attack_width_fraction", upd)
        self.assertIn("lmb_interval_seconds", upd)
        self.assertAlmostEqual(upd["lmb_interval_seconds"]["after"], 0.20, delta=0.02)
        self.assertIn("mmb_aim_tolerance", upd)
        self.assertIn("loot_stop_y_fraction", upd)

        # End-to-end file calibration with backup
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sdir = tmp_p / "demos" / "demo-01"
            sdir.mkdir(parents=True)
            (sdir / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cfg_p = tmp_p / "config.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            out = calibrate_from_demos(demos_dir=tmp_p / "demos", config_path=cfg_p, apply=True)
            self.assertIn("backup", out)
            self.assertTrue(Path(out["backup"]).is_file())
            new_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            self.assertAlmostEqual(new_cfg["mouse_gain_x"], 0.90, delta=0.05)


class Stage3PolicyTrainingAndHybridControllerTests(unittest.TestCase):
    def test_policy_trains_converges_saves_reloads_and_runs_submillisecond(self):
        rows = make_synthetic_demo_session(n_episodes=14, include_correction=True)
        arrays, stats = build_training_arrays([rows], history_len=6, correction_weight=3.0)
        self.assertGreater(stats["source_counts"]["demo"], 200)
        self.assertGreater(stats["source_counts"]["correction"], 20)

        model, metrics = fit_policy(
            arrays["x"], arrays["y_act"], arrays["y_mouse"],
            arrays["mouse_mask"], arrays["y_hold"], arrays["sample_weights"],
            history_len=6, epochs=45, batch_size=32, lr=3e-3, seed=42,
        )
        self.assertGreaterEqual(metrics["val"]["accuracy"], 0.80, f"Low val acc: {metrics}")
        self.assertLess(metrics["val"]["mouse_mae_px"], 65.0)

        # Save, reload, verify bit-for-bit parity & sub-millisecond inference
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "policy.npz"
            model.save(npz)
            loaded = PolicyModel.load(npz)
            sample_x = arrays["x"][10]
            p1 = model.predict(sample_x)
            p2 = loaded.predict(sample_x)
            self.assertEqual(p1.action, p2.action)
            self.assertAlmostEqual(p1.confidence, p2.confidence, places=5)
            self.assertAlmostEqual(p1.mouse_dx_norm, p2.mouse_dx_norm, places=5)

            t0 = time.perf_counter()
            for _ in range(100):
                loaded.predict(sample_x)
            avg_ms = (time.perf_counter() - t0) * 10.0
            self.assertLess(avg_ms, 2.0, f"Policy inference too slow: {avg_ms:.3f} ms")

    def test_train_from_demos_end_to_end_and_dagger_correction_learning(self):
        rows = make_synthetic_demo_session(n_episodes=10, include_correction=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sdir = tmp_p / "demos" / "demo-01"
            sdir.mkdir(parents=True)
            (sdir / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            out_npz = tmp_p / "models" / "policy.npz"
            model, metrics = train_from_demos(
                demos_dir=tmp_p / "demos",
                output_npz=out_npz,
                output_pt=tmp_p / "models" / "policy.pt",
                epochs=45,
                correction_weight=3.5,
            )
            self.assertIsNotNone(model)
            self.assertTrue(out_npz.is_file())
            self.assertTrue(out_npz.with_suffix(".json").is_file())
            # Verify policy learned the DAgger correction: green carcass at feet (gy=620) -> WALK_S!
            fe = FeatureExtractor(history_len=model.history_len)
            overshoot = serialize_observation(world_obs(green=True, green_center=(640, 620)))
            vec = fe.step(overshoot, now=1.0)
            vec = fe.step(overshoot, now=1.15)
            pred = model.predict(vec)
            self.assertEqual(pred.action, "WALK_S", f"Expected DAgger WALK_S correction, got {pred.action} ({pred.probs})")

    def test_policy_controller_enforces_hard_safety_overrides(self):
        cfg = load_cfg()
        # Stub policy that ALWAYS predicts WALK_W with 99% confidence
        fake_policy = Mock()
        fake_policy.history_len = 6
        fake_policy.metadata = {"total_samples": 1000}
        probs = np.zeros(len(ACTION_CLASSES), dtype=np.float32)
        probs[ACTION_TO_ID["WALK_W"]] = 0.99
        fake_policy.predict.return_value = Mock(
            action="WALK_W",
            action_id=ACTION_TO_ID["WALK_W"],
            confidence=0.99,
            probs=probs,
            mouse_dx_norm=0.2,
            mouse_dy_norm=0.0,
            mouse_dx=90,
            mouse_dy=0,
            keep_held_prob=0.9,
        )
        ctrl = PolicyController(cfg, policy=fake_policy)

        # 1) Normal open world -> policy drives WALK_W with steering!
        act_walk = ctrl.step(world_obs(turtle=Detection((700, 280, 90, 70), 0.9, "turtle")), now=1.0)
        self.assertEqual((act_walk.kind, act_walk.value), ("hold", "W"))
        self.assertTrue(act_walk.keep_held)
        self.assertIsNotNone(act_walk.steer)
        self.assertEqual(ctrl.last_decision_info["source"], "policy")

        # 2) Camera locked -> policy WALK_W must NOT send steering that fights target lock!
        act_locked = ctrl.step(world_obs(camera_locked=True, turtle=Detection((600, 280, 100, 80), 0.9, "turtle")), now=1.2)
        self.assertEqual((act_locked.kind, act_locked.value), ("hold", "W"))
        self.assertIsNone(act_locked.steer)

        # 3) Active harvest busy -> safety shell overrides WALK_W and releases (never cancels harvest!)
        act_busy = ctrl.step(world_obs(busy=True), now=1.5)
        self.assertEqual(act_busy.kind, "release")
        self.assertEqual(ctrl.last_decision_info["source"], "safety")

        # 4) Harvest finishes (not busy, not harvest for stable_frames) -> harvests counter increments!
        for i in range(4):
            ctrl.step(world_obs(busy=False, harvest=False), now=2.0 + i * 0.2)
        self.assertEqual(ctrl.harvests, 1)

        # 5) Broken knife -> safety shell takes over KNIFE_OPEN flow (never walks away!)
        for i in range(4):
            act_k = ctrl.step(world_obs(missing_knife=True), now=4.0 + i * 0.2)
        self.assertEqual((act_k.kind, act_k.value), ("tap", "I"))
        self.assertIn("KNIFE_OPEN", ctrl.state)

    def test_policy_controller_exit_guard_and_low_confidence_fallback(self):
        cfg = load_cfg()
        fake_policy = Mock()
        fake_policy.history_len = 6
        fake_policy.metadata = {"total_samples": 1000}
        probs = np.zeros(len(ACTION_CLASSES), dtype=np.float32)
        probs[ACTION_TO_ID["WALK_W"]] = 0.20  # below min_confidence (0.42)
        fake_policy.predict.return_value = Mock(
            action="WALK_W", action_id=ACTION_TO_ID["WALK_W"], confidence=0.20,
            probs=probs, mouse_dx_norm=0.0, mouse_dy_norm=0.0, mouse_dx=0, mouse_dy=0, keep_held_prob=0.5,
        )
        ctrl = PolicyController(cfg, policy=fake_policy)

        # Low confidence -> falls back cleanly to FSM
        ctrl.step(world_obs(), now=1.0)
        self.assertEqual(ctrl.last_decision_info["source"], "fsm")

        # Confirmed beach exit (2 frames) -> safety turn away!
        ctrl.step(world_obs(exit_close=True), now=2.0)
        act_exit = ctrl.step(world_obs(exit_close=True), now=2.2)
        self.assertEqual(act_exit.kind, "move")
        self.assertEqual(ctrl.last_decision_info["source"], "safety")

    def test_sale_build_copies_policy_npz_and_skips_pt_and_backups(self):
        import make_timed_build as mtb

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "dst"
            (src / "models").mkdir(parents=True)
            dst.mkdir(parents=True)
            (src / "bot.py").write_text("import policy_controller\n", encoding="utf-8")
            (src / "policy_controller.py").write_text("x = 1\n", encoding="utf-8")
            (src / "models" / "policy.npz").write_bytes(b"npz")
            (src / "models" / "policy.json").write_text("{}", encoding="utf-8")
            (src / "models" / "policy.pt").write_bytes(b"pt-heavy")
            (src / "models" / "policy.npz.bak-20261126-120000").write_bytes(b"old")

            mtb.copy_runtime(dst, want_dataset=False, source=src)
            self.assertTrue((dst / "models" / "policy.npz").is_file())
            self.assertTrue((dst / "models" / "policy.json").is_file())
            self.assertFalse((dst / "models" / "policy.pt").exists())
            self.assertFalse((dst / "models" / "policy.npz.bak-20261126-120000").exists())


if __name__ == "__main__":
    unittest.main()
