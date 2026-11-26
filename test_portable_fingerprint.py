"""Отпечаток не должен зависеть от пути к папке.

Зачем: сборка калибруется у продавца (C:\\ArchBot), а работает у покупателя в другой папке
(C:\\Users\\Vasya\\ArchBot). Если в отпечаток попадает абсолютный путь, у покупателя
`ArchBot.cmd` ругается «Config/assets changed since last evaluate.py», и боевой режим
не стартует без личной калибровки.
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dataset
import evaluate
import vision


def make_tree(root: Path, marker: bytes) -> Path:
    (root / "assets").mkdir(parents=True)
    (root / "models").mkdir()
    for split in ("train", "val", "test"):
        (root / "dataset" / "images" / split).mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({
        "yolo": {"weights": "models/turtles.pt"},
        "exit_guard": {"weights": "models/exit_guard.pt"},
        "marker": {"model": "models/marker_contrast.npz",
                   "reticle_model": "models/reticle_templates.npz"},
        "source_dir": "../fotoarc",
    }), encoding="utf-8")
    for name in ("vision.py", "yolo_detector.py", "evaluate.py", "detection_metrics.py",
                 "dataset.py", "controller.py", "windows_io.py", "bot.py", "train_yolo.py",
                 "targeting.py", "screen_state.py", "replay_recording.py", "trial_mode.py",
                 "exit_guard.py", "exit_dataset.py", "train_exit_guard.py",
                 "marker_model.py", "marker_detector.py", "marker_association.py",
                 "train_marker.py", "evaluate_marker.py"):
        (root / name).write_text(f"# {name}\n{marker}\n", encoding="utf-8")
    (root / "annotations.json").write_text(json.dumps({
        "class_names": ["turtle"], "box_format": "normalized_xyxy", "images": [
            {"file": "shot-01.png", "split": "train", "boxes": [[0.1, 0.1, 0.2, 0.2]]},
            {"file": "shot-02.png", "split": "val", "boxes": [[0.1, 0.1, 0.3, 0.3]]},
            {"file": "shot-03.png", "split": "test", "boxes": [[0.2, 0.2, 0.4, 0.4]]},
        ]}), encoding="utf-8")
    (root / "exit_annotations.json").write_text("{}", encoding="utf-8")
    (root / "marker_annotations.json").write_text("{}", encoding="utf-8")
    (root / "models" / "turtles.pt").write_bytes(b"weights" + marker)
    (root / "models" / "exit_guard.pt").write_bytes(b"exit" + marker)
    for name in ("marker_contrast.npz", "marker_contrast.json",
                 "reticle_templates.npz", "reticle_templates.json"):
        (root / "models" / name).write_bytes(b"x" + marker)
    (root / "assets" / "compass.png").write_bytes(b"asset" + marker)
    for index, split in enumerate(("train", "val", "test"), start=1):
        (root / "dataset" / "images" / split / f"shot-0{index}.jpg").write_bytes(b"img" + marker)
    return root


class PortableFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.seller = make_tree(base / "seller" / "ArchBot", b"seller")
        self.buyer = make_tree(base / "buyer" / "ArchBot", b"seller")  # тот же контент

    def fingerprint_at(self, root: Path) -> str:
        with patch.object(evaluate, "ROOT", root), patch.object(dataset, "ROOT", root), \
                patch.object(vision, "ROOT", root):
            return evaluate.fingerprint()

    def test_same_content_same_folder_independent_fingerprint(self):
        self.assertEqual(self.fingerprint_at(self.seller), self.fingerprint_at(self.buyer))

    def test_changed_file_changes_fingerprint(self):
        before = self.fingerprint_at(self.seller)
        (self.buyer / "controller.py").write_text("# изменено\nseller\n", encoding="utf-8")
        self.assertNotEqual(before, self.fingerprint_at(self.buyer))

    def test_changed_weights_change_fingerprint(self):
        before = self.fingerprint_at(self.seller)
        (self.buyer / "models" / "turtles.pt").write_bytes(b"other weights")
        self.assertNotEqual(before, self.fingerprint_at(self.buyer))

    def test_missing_dataset_image_changes_fingerprint(self):
        before = self.fingerprint_at(self.seller)
        (self.buyer / "dataset" / "images" / "train" / "shot-01.jpg").unlink()
        self.assertNotEqual(before, self.fingerprint_at(self.buyer))

    def test_fingerprint_is_stable_between_calls(self):
        self.assertEqual(self.fingerprint_at(self.seller), self.fingerprint_at(self.seller))

    def test_pyc_only_build_has_same_fingerprint_in_any_folder(self):
        """Сборка без .py (только .pyc) должна давать одинаковый отпечаток в любой папке."""
        base = Path(self.temp.name)
        left = make_tree(base / "left" / "ArchBot", b"same")
        right = make_tree(base / "right" / "ArchBot", b"same")
        for root in (left, right):
            for name in ("controller.py", "vision.py", "yolo_detector.py"):
                source = (root / name).read_bytes()
                (root / name).with_suffix(".pyc").write_bytes(b"PYC" + source)
                (root / name).unlink()
        self.assertEqual(self.fingerprint_at(left), self.fingerprint_at(right))

    def test_pyc_fallback_changes_when_compiled_module_changes(self):
        base = Path(self.temp.name)
        root = make_tree(base / "pyc" / "ArchBot", b"same")
        (root / "controller.pyc").write_bytes(b"PYC v1")
        (root / "controller.py").unlink()
        before = self.fingerprint_at(root)
        (root / "controller.pyc").write_bytes(b"PYC v2")
        self.assertNotEqual(before, self.fingerprint_at(root))

    def test_key_is_relative(self):
        with patch.object(evaluate, "ROOT", self.seller):
            key = evaluate._fingerprint_key(self.seller / "controller.py")
        self.assertEqual(key, "controller.py")


if __name__ == "__main__":
    unittest.main()
