"""Model-boundary tests use synthetic outputs, never real inference or input."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from dataset import build_dataset, load_annotations, yolo_label
from detection_metrics import iou, match_detections, summarize
from evaluate import fingerprint
from vision import ROOT, Detection, Vision, read_image
from yolo_detector import YoloDetector, normalize_daylight, select_target


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data


def boxes_result(coords=(), scores=(), classes=()):
    boxes = SimpleNamespace(xyxy=Tensor(coords), conf=Tensor(scores), cls=Tensor(classes))
    return [SimpleNamespace(boxes=boxes)]


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        weights = Path(self.temp.name) / "fake.pt"
        weights.write_bytes(b"not loaded by mocked factory")
        self.config = {"yolo": {"weights": str(weights), "confidence": .45,
                                "device": "cpu", "imgsz": 640, "iou": .5}}
        self.model = Mock()
        self.model.task = "detect"
        self.model.names = {0: "turtle", 1: "rock"}
        self.model.predict.return_value = boxes_result()
        self.factory = Mock(return_value=self.model)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)

    def detector(self):
        return YoloDetector(self.config, self.factory)

    def test_local_weights_required(self):
        self.config["yolo"]["weights"] = str(Path(self.temp.name) / "missing.pt")
        with self.assertRaises(FileNotFoundError):
            self.detector()
        self.factory.assert_not_called()

    def test_no_generic_coco_substitution(self):
        self.model.names = {0: "person", 1: "cat", 2: "dog"}
        with self.assertRaises(ValueError):
            self.detector()

    def test_wrong_task_rejected(self):
        self.model.task = "classify"
        with self.assertRaises(ValueError):
            self.detector()

    def test_list_class_names_supported(self):
        self.model.names = ["turtle", "rock"]
        self.assertEqual(self.detector().class_ids, [0])

    def test_duplicate_turtle_classes_rejected(self):
        self.model.names = {0: "turtle", 1: " Turtle "}
        with self.assertRaises(ValueError):
            self.detector()

    def test_invalid_threshold_rejected(self):
        for value in (0, 1.1, float("nan")):
            self.config["yolo"]["confidence"] = value
            with self.assertRaises(ValueError):
                self.detector()

    def test_invalid_image_size_rejected(self):
        self.config["yolo"]["imgsz"] = 641
        with self.assertRaises(ValueError):
            self.detector()

    def test_multi_object_xyxy_conversion_and_sorting(self):
        self.model.predict.return_value = boxes_result(
            [[200, 100, 300, 200], [10, 20, 110, 220]], [.7, .9], [0, 0])
        result = self.detector().detect(self.image)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].box, (10, 20, 100, 200))
        self.assertAlmostEqual(result[0].score, .9)
        self.assertEqual(self.model.predict.call_args.kwargs["classes"], [0])
        self.assertEqual(self.model.predict.call_args.kwargs["imgsz"], 640)

    def test_wrong_class_and_low_confidence_filtered(self):
        self.model.predict.return_value = boxes_result(
            [[10, 20, 110, 220]]*3, [.9, .2, .8], [1, 0, 0])
        result = self.detector().detect(self.image)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result[0].score, .8)

    def test_clipping_to_frame(self):
        self.model.predict.return_value = boxes_result(
            [[-20, -10, 1500, 900]], [.8], [0])
        self.assertEqual(self.detector().detect(self.image)[0].box, (0, 0, 1280, 720))

    def test_nan_and_invalid_boxes_filtered(self):
        self.model.predict.return_value = boxes_result(
            [[float("nan"), 1, 30, 40], [80, 50, 20, 10], [1, 1, 1, 1]],
            [.8, .8, .8], [0, 0, 0])
        self.assertEqual(self.detector().detect(self.image), [])

    def test_empty_predictions(self):
        self.assertEqual(self.detector().detect(self.image), [])
        self.model.predict.return_value = [SimpleNamespace(boxes=None)]
        self.assertEqual(self.detector().detect(self.image), [])

    def test_wrong_result_count_rejected(self):
        self.model.predict.return_value = []
        with self.assertRaises(RuntimeError):
            self.detector().detect(self.image)

    def test_invalid_input_dtype_rejected(self):
        with self.assertRaises(ValueError):
            self.detector().detect(self.image.astype(float))

    def test_model_errors_propagate_no_fallback(self):
        self.model.predict.side_effect = RuntimeError("CUDA error")
        with self.assertRaisesRegex(RuntimeError, "CUDA error"):
            self.detector().detect(self.image)

    def test_normalize_daylight_lifts_dusk_and_preserves_day_and_menus(self):
        day = np.full((720, 1280, 3), (180, 195, 208), dtype=np.uint8)
        self.assertIs(normalize_daylight(day), day)
        menu = np.full((720, 1280, 3), (26, 28, 31), dtype=np.uint8)
        self.assertIs(normalize_daylight(menu), menu)
        dusk = np.full((720, 1280, 3), (130, 102, 92), dtype=np.uint8)
        lifted = normalize_daylight(dusk)
        self.assertIsNot(lifted, dusk)
        mean_bgr = lifted.mean(axis=(0, 1))
        self.assertGreater(mean_bgr[2], mean_bgr[1])
        self.assertGreater(mean_bgr[1], mean_bgr[0])
        self.assertGreater(mean_bgr[2], 185.0)
        # YoloDetector applies normalize_daylight by default and skips it when disabled.
        self.detector().detect(dusk)
        passed = self.model.predict.call_args.kwargs["source"]
        self.assertGreater(passed[:, :, 2].mean(), 185.0)
        self.config["yolo"]["normalize_lighting"] = False
        self.detector().detect(dusk)
        raw_passed = self.model.predict.call_args.kwargs["source"]
        self.assertLess(raw_passed[:, :, 2].mean(), 100.0)


class MatchingTests(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1)
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 10, 10)), 0)

    def test_duplicate_prediction_counts_as_false_positive(self):
        predictions = [Detection((0, 0, 10, 10), .9, "turtle"),
                       Detection((0, 0, 10, 10), .8, "turtle")]
        result = match_detections(predictions, [(0, 0, 10, 10)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_false_positive_and_missed_ground_truth_counted(self):
        result = match_detections([Detection((0, 0, 10, 10), .9, "turtle")],
                                  [(100, 100, 10, 10)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_negative_screen_counts_predictions(self):
        result = match_detections([Detection((0, 0, 10, 10), .9, "turtle")], [])
        self.assertEqual(result["fp"], 1)

    def test_summary(self):
        result = summarize([{"tp": 3, "fp": 1, "fn": 2}])
        self.assertAlmostEqual(result["precision"], .75)
        self.assertAlmostEqual(result["recall"], .6)


class DatasetAndIntegrationTests(unittest.TestCase):
    def test_capture_session_is_test_only(self):
        rows = load_annotations()["images"]
        later = [row for row in rows if "_14-21-" in row["file"]]
        self.assertEqual(len(later), 9)
        self.assertTrue(all(row["split"] == "test" for row in later))
        self.assertEqual(len(rows), len({row["file"] for row in rows}))

    def test_bad_label_rejected(self):
        data = copy.deepcopy(load_annotations())
        data["images"][0]["boxes"] = [[.5, .1, .2, .4]]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps(data), "utf-8")
            with self.assertRaises(ValueError):
                load_annotations(path)

    def test_yolo_label_normalized_center_format(self):
        self.assertEqual(yolo_label([.1, .2, .5, .8]),
                         "0 0.300000 0.500000 0.400000 0.600000")

    def test_dataset_export_split_lists(self):
        with tempfile.TemporaryDirectory() as temp:
            path = build_dataset(destination=temp)
            self.assertTrue(path.is_file())
            train = (Path(temp) / "train.txt").read_text("utf-8")
            self.assertNotIn("14-21-", train)
            self.assertTrue((Path(temp) / "labels/train/2026-11-15_14-12-12.txt").exists())

    def test_dataset_augmentation_is_train_only_and_valid_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            build_dataset(destination=temp, augment=True)
            train_lines = (Path(temp) / "train.txt").read_text("utf-8").splitlines()
            val_lines = (Path(temp) / "val.txt").read_text("utf-8").splitlines()
            test_lines = (Path(temp) / "test.txt").read_text("utf-8").splitlines()
            self.assertGreater(len(train_lines), 280)
            self.assertEqual(len(val_lines), 13)
            self.assertEqual(len(test_lines), 11)
            for forbidden in (
                "14-21-", "dusk-08", "dusk-09", "sunny-02", "sunny-05", "sunny-12",
                "beach-03", "beach-06", "snow-03", "snow-06", "14-11-24", "14-12-07",
            ):
                self.assertTrue(all(forbidden not in line for line in train_lines), forbidden)
            for lbl in (Path(temp) / "labels" / "train_aug").glob("*.txt"):
                for row in lbl.read_text("utf-8").splitlines():
                    if not row.strip():
                        continue
                    parts = row.split()
                    self.assertEqual(parts[0], "0")
                    vals = [float(v) for v in parts[1:]]
                    self.assertEqual(len(vals), 4)
                    self.assertTrue(all(0.0 <= v <= 1.0 for v in vals))

    def test_looted_husk_classifier_hits_only_butchered_carcasses(self):
        """Butchered grey husks must be flagged, live/glowing carcasses must not."""
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        settings = config["looted_carcass"]
        from vision import packed_carcass
        cases = [
            # (file, box_xywh, expected_looted)
            ("dataset/images/train/snow-01.jpg", (666, 205, 307, 205), True),
            ("dataset/images/train/snow-02.jpg", (474, 216, 249, 151), True),
            ("dataset/images/train/snow-04.jpg", (755, 518, 245, 202), True),
            ("dataset/images/train/snow-05.jpg", (333, 245, 269, 191), True),
            ("dataset/images/train/snow-07.jpg", (371, 176, 243, 144), True),
            # Live animals and unbutchered glowing carcasses stay False.
            ("dataset/images/train/beach-05.jpg", (480, 196, 154, 166), False),
            ("dataset/images/train/beach-05.jpg", (51, 189, 154, 108), False),
            ("dataset/images/train/beach-01.jpg", (429, 371, 329, 310), False),
            ("dataset/images/train/sunny-01.jpg", (0, 0, 1, 1), False),  # too small to judge
        ]
        for rel, box, expected in cases:
            image = read_image(ROOT / rel)
            self.assertEqual(packed_carcass(image, box, settings), expected, f"{rel} {box}")

    def test_target_selection_accepts_near_player_and_rejects_edges(self):
        body = Detection((560, 450, 160, 200), .99, "turtle")
        edge = Detection((100, 700, 120, 100), .98, "turtle")
        valid = Detection((820, 200, 160, 180), .8, "turtle")
        self.assertIs(select_target([body, edge, valid], 1280, 720), body)

    def test_turtle_templates_not_used(self):
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        fake_detector = Mock()
        fake_detector.detect.return_value = [Detection((800, 200, 150, 120), .9, "turtle")]
        vision = Vision(config, detector=fake_detector)
        self.assertTrue(all(item["kind"] != "turtle" for item, _ in vision.templates))
        from screen_state import ScreenState
        with patch.object(vision.screen, "observe", return_value=ScreenState(True, True, "hidden")):
            obs, _ = vision.observe(np.zeros((1080, 1920, 3), dtype=np.uint8))
        self.assertEqual(len(obs.turtles), 1)
        self.assertEqual(obs.turtle.box, (800, 200, 150, 120))

    def test_model_change_invalidates_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(
                json.dumps({"yolo": {"weights": "weights.pt"}, "source_dir": "source"}), "utf-8")
            weights = root / "weights.pt"
            weights.write_bytes(b"model-a")
            with patch("evaluate.ROOT", root), patch("evaluate.load_annotations", return_value={"images": []}):
                before = fingerprint()
                weights.write_bytes(b"model-b")
                self.assertNotEqual(before, fingerprint())

    def test_warmup_does_not_capture_or_preserve_old_target(self):
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        fake_detector = Mock()
        fake_detector.detect.return_value = []
        vision = Vision(config, detector=fake_detector)
        vision.selector.update([Detection((500, 300, 200, 200), .9, "turtle")], 0)
        vision.warmup()
        image = fake_detector.detect.call_args.args[0]
        self.assertEqual(image.shape, (720, 1280, 3))
        self.assertEqual(image.max(), 0)
        self.assertIsNone(vision.selector.last_target)

    def test_green_detection_ignores_noise_and_picks_largest_cluster(self):
        config = json.loads((ROOT / "config.json").read_text("utf-8"))
        fake_detector = Mock()
        fake_detector.detect.return_value = []
        vision = Vision(config, detector=fake_detector)
        from screen_state import ScreenState
        with patch.object(vision.screen, "observe", return_value=ScreenState(True, True, "hidden")):
            # Scattered 4 noise pixels -> must not trigger green or green_center.
            noisy = np.zeros((720, 1280, 3), dtype=np.uint8)
            for px, py in ((300, 300), (500, 350), (700, 400), (900, 450)):
                noisy[py, px] = (0, 255, 0)
            obs, _ = vision.observe(noisy)
            self.assertFalse(obs.green)
            self.assertIsNone(obs.green_center)

            # Two clusters: small 20-px cluster at left (x=350) and large 120-px carcass glow at right (x=820).
            # Must center on the large cluster (~820), not the empty midpoint (~585).
            two = np.zeros((720, 1280, 3), dtype=np.uint8)
            two[350:355, 348:352] = (0, 255, 0)
            two[400:412, 815:825] = (0, 255, 0)
            obs2, _ = vision.observe(two)
            self.assertTrue(obs2.green)
            self.assertIsNotNone(obs2.green_center)
            self.assertGreater(obs2.green_center[0], 790)


if __name__ == "__main__":
    unittest.main()
