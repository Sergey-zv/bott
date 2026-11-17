"""Tests for standalone beach-exit boundary guard (without altering turtles.pt)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from controller import Controller
from exit_dataset import build_exit_dataset, load_exit_annotations
from exit_guard import ExitGuardDetector, evaluate_exit_guard
from screen_state import ScreenState
from vision import ROOT, Detection, Observation, Vision


class _Tensor:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def _boxes_result(coords=(), scores=(), classes=()):
    boxes = SimpleNamespace(xyxy=_Tensor(coords), conf=_Tensor(scores), cls=_Tensor(classes))
    return [SimpleNamespace(boxes=boxes)]


def _det(x1, y1, x2, y2, name, score=0.9, w=1280, h=720):
    return Detection((round(x1 * w), round(y1 * h), round((x2 - x1) * w), round((y2 - y1) * h)), score, name)


class ExitGuardDetectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.weights = Path(self.temp.name) / "exit_guard.pt"
        self.weights.write_bytes(b"fake")
        self.config = {
            "yolo": {"device": "cpu"},
            "exit_guard": {
                "enabled": True,
                "weights": str(self.weights),
                "confidence": 0.35,
                "iou": 0.45,
                "imgsz": 640,
                "max_det": 8,
                "optional_weights": True,
            },
        }
        self.model = Mock()
        self.model.task = "detect"
        self.model.names = {0: "exit_camp", 1: "exit_log"}
        self.model.predict.return_value = _boxes_result()
        self.factory = Mock(return_value=self.model)

    def test_missing_optional_weights_degrades_gracefully(self):
        self.config["exit_guard"]["weights"] = str(Path(self.temp.name) / "missing.pt")
        det = ExitGuardDetector(self.config)
        self.assertFalse(det.available)
        self.assertEqual(det.detect(np.zeros((720, 1280, 3), dtype=np.uint8)), [])

    def test_missing_required_weights_raises(self):
        self.config["exit_guard"]["weights"] = str(Path(self.temp.name) / "missing.pt")
        self.config["exit_guard"]["optional_weights"] = False
        with self.assertRaises(FileNotFoundError):
            ExitGuardDetector(self.config)

    def test_detect_returns_exit_camp_and_exit_log_only(self):
        self.model.predict.return_value = _boxes_result(
            [[300, 20, 720, 165], [680, 150, 1275, 425], [100, 100, 200, 200]],
            [0.88, 0.77, 0.25],
            [0, 1, 0],
        )
        det = ExitGuardDetector(self.config, model_factory=self.factory)
        self.assertTrue(det.available)
        hits = det.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertEqual([h.name for h in hits], ["exit_camp", "exit_log"])


class ExitDatasetTests(unittest.TestCase):
    def test_exit_annotations_and_export(self):
        data = load_exit_annotations()
        pos_rows = [r for r in data["images"] if r["boxes"]]
        self.assertEqual(len(pos_rows), 11)
        self.assertEqual(sum(1 for r in pos_rows if r["split"] == "val"), 2)
        with tempfile.TemporaryDirectory() as temp:
            yaml_path, counts = build_exit_dataset(destination=temp, augment=True)
            self.assertTrue(yaml_path.is_file())
            self.assertEqual(counts["val"]["images"], 12)
            self.assertGreater(counts["train"]["images"], 120)
            for lbl in (Path(temp) / "labels" / "train_aug").glob("*.txt"):
                for line in lbl.read_text("utf-8").splitlines():
                    if not line.strip():
                        continue
                    parts = line.split()
                    self.assertIn(parts[0], ("0", "1"))
                    vals = [float(v) for v in parts[1:]]
                    self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))

    def test_invalid_box_rejected(self):
        data = copy.deepcopy(load_exit_annotations())
        data["images"][0]["boxes"][0]["box"] = [0.6, 0.1, 0.2, 0.4]
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "bad_exit.json"
            p.write_text(json.dumps(data), "utf-8")
            with self.assertRaises(ValueError):
                load_exit_annotations(p)


class ExitGuardGeometryAndControllerTests(unittest.TestCase):
    def test_mid_beach_views_keep_beach_turtles_and_filter_meadow_turtles(self):
        # image-27 (exit-01): mid-beach looking at log & distant shack; outside meadow turtle filtered, beach turtle kept.
        exit_27 = [_det(0.000, 0.000, 0.245, 0.175, "exit_camp"), _det(0.220, 0.090, 0.890, 0.455, "exit_log")]
        turtles_27 = [
            _det(0.250, 0.130, 0.345, 0.235, "turtle"),  # beyond exit on meadow
            _det(0.820, 0.460, 1.000, 0.760, "turtle"),  # foreground beach turtle
        ]
        close_27, oob_27 = evaluate_exit_guard(exit_27, turtles_27, 1280, 720)
        self.assertFalse(close_27)
        self.assertEqual(oob_27, {0})

        # image-28 (exit-02): valid beach turtle in front of log kept; two tiny meadow turtles filtered.
        exit_28 = [_det(0.175, 0.000, 0.515, 0.155, "exit_camp"), _det(0.245, 0.130, 0.820, 0.415, "exit_log")]
        turtles_28 = [
            _det(0.250, 0.240, 0.325, 0.380, "turtle"),  # valid beach turtle in front of log
            _det(0.370, 0.160, 0.440, 0.230, "turtle"),  # beyond exit #1
            _det(0.530, 0.140, 0.570, 0.185, "turtle"),  # beyond exit #2
        ]
        close_28, oob_28 = evaluate_exit_guard(exit_28, turtles_28, 1280, 720)
        self.assertFalse(close_28)
        self.assertEqual(oob_28, {1, 2})

    def test_at_exit_line_views_trigger_exit_close_without_blocking_beach_turtles(self):
        # image-30 (exit-04): at bottleneck with large beach turtle -> exit_close=True, beach turtle kept.
        exit_30 = [_det(0.515, 0.335, 0.785, 0.460, "exit_camp"), _det(0.665, 0.380, 1.000, 0.675, "exit_log")]
        turtles_30 = [_det(0.700, 0.460, 0.880, 0.670, "turtle")]
        close_30, oob_30 = evaluate_exit_guard(exit_30, turtles_30, 1280, 720)
        self.assertTrue(close_30)
        self.assertEqual(oob_30, set())

        # image-32 (exit-06): right at exit road; distant meadow turtle filtered, exit_close=True.
        exit_32 = [_det(0.245, 0.025, 0.575, 0.230, "exit_camp"), _det(0.530, 0.210, 1.000, 0.595, "exit_log")]
        turtles_32 = [_det(0.605, 0.170, 0.645, 0.210, "turtle")]
        close_32, oob_32 = evaluate_exit_guard(exit_32, turtles_32, 1280, 720)
        self.assertTrue(close_32)
        self.assertEqual(oob_32, {0})

        # Far exit_log alone (e.g. from across the beach) never triggers exit_close or filters turtles.
        close_log_only, oob_log_only = evaluate_exit_guard(
            [_det(0.450, 0.020, 0.680, 0.140, "exit_log")],
            [_det(0.480, 0.160, 0.540, 0.220, "turtle")],
            1280, 720,
        )
        self.assertFalse(close_log_only)
        self.assertEqual(oob_log_only, set())

    def test_vision_observe_skips_oob_meadow_turtle_and_keeps_beach_turtle(self):
        cfg = json.loads((ROOT / "config.json").read_text("utf-8"))
        turtle_det = Mock()
        meadow = _det(0.605, 0.170, 0.645, 0.210, "turtle", score=0.95)
        beach = _det(0.180, 0.460, 0.310, 0.620, "turtle", score=0.80)
        turtle_det.detect.return_value = [meadow, beach]
        exit_det = Mock()
        exit_det.available = True
        exit_det.detect.return_value = [
            _det(0.245, 0.025, 0.575, 0.230, "exit_camp"),
            _det(0.530, 0.210, 1.000, 0.595, "exit_log"),
        ]
        vision = Vision(cfg, detector=turtle_det, exit_guard=exit_det)
        with patch.object(vision.screen, "observe", return_value=ScreenState(True, True, "healthy")):
            obs, _ = vision.observe(np.zeros((720, 1280, 3), dtype=np.uint8), now=1.0)
        self.assertTrue(obs.exit_close)
        self.assertTrue(obs.turtles[0].out_of_bounds)
        self.assertFalse(obs.turtles[1].out_of_bounds)
        self.assertEqual(obs.turtle.box, beach.box)

    def test_controller_turns_away_from_exit_in_search_only_when_no_beach_target(self):
        cfg = json.loads((ROOT / "config.json").read_text("utf-8"))
        bot = Controller(cfg)
        obs_exit = Observation(hud=True, alive=True, world_visible=True, health_state="healthy", exit_close=True)
        # Frame 1 confirms stillness, frame 2 turns briskly back onto the beach.
        act1 = bot.step(obs_exit, 1.0)
        self.assertEqual(act1.kind, "release")
        act2 = bot.step(obs_exit, 1.2)
        self.assertEqual(act2.kind, "move")
        self.assertEqual(abs(act2.value[0]), cfg["exit_guard"]["turn_step"])

        # When a valid beach turtle IS visible, never turn away from it!
        bot2 = Controller(cfg)
        obs_beach_turtle = Observation(
            hud=True, alive=True, world_visible=True, health_state="healthy",
            exit_close=True, turtle=_det(0.70, 0.46, 0.88, 0.67, "turtle"),
        )
        for t in (1.0, 1.2, 1.4):
            act = bot2.step(obs_beach_turtle, t)
            self.assertNotEqual(act.kind, "move")
        self.assertEqual(bot2.state, "APPROACH")


if __name__ == "__main__":
    unittest.main()
