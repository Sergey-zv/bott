"""Тесты фикса видеопамяти (FP16 / half): бот не должен раздувать VRAM.

Проблема, которую закрывает фикс: игра падала с «Out of video memory», потому что
torch на видеокарте держит свои буферы в fp32. При half=True инференс идёт в fp16 —
активации вдвое меньше, скорость выше. На CPU half не поддерживается, там всегда False.
"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from yolo_detector import YoloDetector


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


class HalfTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.weights = Path(self.temp.name) / "fake.pt"
        self.weights.write_bytes(b"placeholder")
        self.model = Mock()
        self.model.task = "detect"
        self.model.names = {0: "turtle"}
        self.model.predict.return_value = boxes_result()
        self.factory = Mock(return_value=self.model)
        self.image = np.zeros((720, 1280, 3), dtype=np.uint8)

    def config(self, **extra):
        yolo = {"weights": str(self.weights), "confidence": .45, "iou": .5, "imgsz": 640}
        yolo.update(extra)
        return {"yolo": yolo}

    def test_cpu_never_uses_half(self):
        detector = YoloDetector(self.config(device="cpu"), self.factory)
        self.assertFalse(detector.half)
        detector.detect(self.image)
        self.assertFalse(self.model.predict.call_args.kwargs["half"])

    def test_gpu_uses_half_by_default(self):
        detector = YoloDetector(self.config(device="0"), self.factory)
        self.assertTrue(detector.half)
        detector.detect(self.image)
        self.assertTrue(self.model.predict.call_args.kwargs["half"])

    def test_half_can_be_disabled_explicitly(self):
        detector = YoloDetector(self.config(device="0", half=False), self.factory)
        self.assertFalse(detector.half)
        detector.detect(self.image)
        self.assertFalse(self.model.predict.call_args.kwargs["half"])

    def test_cpu_with_half_true_in_config_stays_false(self):
        detector = YoloDetector(self.config(device="cpu", half=True), self.factory)
        self.assertFalse(detector.half)
        detector.detect(self.image)
        self.assertFalse(self.model.predict.call_args.kwargs["half"])

    def test_lower_imgsz_and_max_det_reach_predict(self):
        detector = YoloDetector(self.config(device="0", imgsz=640, max_det=16), self.factory)
        detector.detect(self.image)
        kwargs = self.model.predict.call_args.kwargs
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertEqual(kwargs["max_det"], 16)

    def test_exit_guard_has_half_flag_too(self):
        from exit_guard import ExitGuardDetector  # noqa: F401  (наличие класса)
        source = Path("exit_guard.py").read_text(encoding="utf-8")
        self.assertIn("half=self.half", source)


if __name__ == "__main__":
    unittest.main()
