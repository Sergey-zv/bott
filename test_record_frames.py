"""Recorder checks use synthetic frames and never capture the desktop."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from record_frames import CaptureSchedule, FrameWriter
from vision import read_image


class ScheduleTests(unittest.TestCase):
    def test_default_paused(self):
        self.assertEqual(CaptureSchedule().update(0, True), "wait")

    def test_half_second_interval(self):
        schedule = CaptureSchedule()
        self.assertEqual(schedule.update(0, True, start=True), "capture")
        self.assertEqual(schedule.update(.49, True), "wait")
        self.assertEqual(schedule.update(.5, True), "capture")

    def test_no_catchup_queue(self):
        schedule = CaptureSchedule()
        schedule.update(0, True, start=True)
        self.assertEqual(schedule.update(10, True), "capture")
        self.assertEqual(schedule.update(10.01, True), "wait")

    def test_lost_focus_requires_manual_resume(self):
        schedule = CaptureSchedule()
        schedule.update(0, True, start=True)
        self.assertEqual(schedule.update(.5, False), "wait")
        self.assertEqual(schedule.update(1, True), "wait")
        self.assertEqual(schedule.update(1.1, True, start=True), "capture")

    def test_pause_wins_over_start(self):
        schedule = CaptureSchedule()
        self.assertEqual(schedule.update(0, True, start=True, pause=True), "wait")

    def test_stop_wins_over_start(self):
        self.assertEqual(CaptureSchedule().update(0, True, start=True, stop=True), "stop")

    def test_invalid_interval(self):
        for value in (0, .01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                CaptureSchedule(value)


class WriterTests(unittest.TestCase):
    def test_original_dimensions_and_unlabeled_metadata_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = FrameWriter(Path(temp) / "session", 1024**2)
            image = np.zeros((1080, 1920, 3), dtype=np.uint8)
            bounds = {"left": 0, "top": 0, "width": 1920, "height": 1080}
            self.assertTrue(writer.save(image, bounds))
            saved = read_image(writer.directory / "frame-000001.jpg")
            self.assertEqual(saved.shape, image.shape)
            row = json.loads((writer.directory / "frames.jsonl").read_text("utf-8"))
            self.assertFalse(row["reviewed"])
            self.assertEqual(row["labels"], [])
            self.assertEqual(row["width"], 1920)

    def test_limit_prevents_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = FrameWriter(Path(temp) / "session", 1)
            self.assertFalse(writer.save(np.zeros((100, 100, 3), dtype=np.uint8), {}))
            self.assertEqual(list(writer.directory.iterdir()), [])

    def test_low_disk_space_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = FrameWriter(Path(temp) / "session", 1024**2)
            with patch("record_frames.shutil.disk_usage") as disk:
                disk.return_value.free = 100
                with self.assertRaises(RuntimeError):
                    writer.save(np.zeros((100, 100, 3), dtype=np.uint8), {})
            self.assertEqual(writer.frames, 0)

    def test_existing_session_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp, self.assertRaises(FileExistsError):
            FrameWriter(temp, 1024**2)


if __name__ == "__main__":
    unittest.main()
