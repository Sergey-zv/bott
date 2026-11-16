"""Record original game frames for labeling. Never sends keyboard or mouse input."""
import argparse
import json
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import mss
import numpy as np
from vision import ROOT
from windows_io import GameWindow, down, dpi_aware


class CaptureSchedule:
    def __init__(self, interval=.5):
        if not math.isfinite(interval) or interval < .1:
            raise ValueError("Capture interval must be finite and at least 0.1 seconds")
        self.interval = interval
        self.active = False
        self.next_at = 0

    def update(self, now, focused, start=False, pause=False, stop=False):
        if stop:
            self.active = False
            return "stop"
        if pause or not focused:
            self.active = False
        elif start:
            self.active = True
            self.next_at = now
        if self.active and now >= self.next_at:
            # Drop missed intervals instead of queuing old frames.
            self.next_at = now + self.interval
            return "capture"
        return "wait"


class FrameWriter:
    def __init__(self, directory, max_bytes):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.max_bytes = max_bytes
        self.bytes_written = 0
        self.frames = 0

    def save(self, image, bounds):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Could not encode frame")
        number = self.frames + 1
        filename = f"frame-{number:06d}.jpg"
        metadata = {
            "file": filename,
            "captured_at": datetime.now(UTC).isoformat(),
            "width": image.shape[1], "height": image.shape[0],
            "bounds": bounds, "labels": [], "reviewed": False,
        }
        line = (json.dumps(metadata, ensure_ascii=False) + "\n").encode("utf-8")
        size = len(encoded) + len(line)
        if self.bytes_written + size > self.max_bytes:
            return False
        if shutil.disk_usage(self.directory).free < size + 512 * 1024**2:
            raise RuntimeError("Less than 512 MiB free disk space; recording stopped")
        encoded.tofile(str(self.directory / filename))
        with (self.directory / "frames.jsonl").open("ab") as stream:
            stream.write(line)
        self.frames += 1
        self.bytes_written += size
        return True


def main():
    parser = argparse.ArgumentParser(description="Game screenshots only: no keyboard/mouse injection")
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--seconds", type=float, default=180, help="Total session duration after first F8")
    parser.add_argument("--max-mb", type=int, default=256)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 1800:
        raise ValueError("Session duration must be in 1..1800 seconds")
    if not 1 <= args.max_mb <= 2048:
        raise ValueError("Recording size must be in 1..2048 MiB")
    schedule = CaptureSchedule(args.interval)
    dpi_aware()
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    window = GameWindow(config["window_title"])
    directory = ROOT / "recordings" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    writer = FrameWriter(directory, args.max_mb * 1024**2)
    session = {"interval": args.interval, "seconds_limit": args.seconds,
               "max_mb": args.max_mb, "input_enabled": False}
    (directory / "session.json").write_text(json.dumps(session, indent=2), "utf-8")
    print("Запись кадров: F8 — старт/продолжить; F9 — пауза; F10 — выход.", flush=True)
    print("Только снимки игры, без управления персонажем.", flush=True)
    print(f"Папка: {directory}", flush=True)
    print(f"Интервал: {args.interval} с. Лимит: {args.seconds} с / {args.max_mb} МиБ.", flush=True)
    started_at = None
    previous_f8 = False
    reason = "F10"
    try:
        with mss.MSS() as capture:
            while True:
                now = time.monotonic()
                if started_at is not None and now - started_at >= args.seconds:
                    reason = "Time limit"
                    break
                f8 = down(0x77)
                start = f8 and not previous_f8
                previous_f8 = f8
                focused = window.focused()
                was_active = schedule.active
                action = schedule.update(now, focused, start, down(0x78), down(0x79))
                if schedule.active and started_at is None:
                    started_at = now
                if was_active != schedule.active:
                    print("Идёт запись." if schedule.active else "Пауза. В игре нажми F8.", flush=True)
                if action == "stop":
                    break
                if action == "capture":
                    bounds = window.bounds()
                    frame = np.array(capture.grab(bounds))[:, :, :3]
                    # Discard if focus changed during capture: don't save another application.
                    if not window.focused():
                        schedule.active = False
                        continue
                    if not writer.save(frame, bounds):
                        reason = "Size limit"
                        break
                    if writer.frames == 1 or writer.frames % 20 == 0:
                        print(f"Кадров: {writer.frames}; {writer.bytes_written/1024**2:.1f} МиБ", flush=True)
                time.sleep(.01)
    except KeyboardInterrupt:
        reason = "Ctrl+C"
    except Exception:
        reason = "Error"
        raise
    finally:
        session.update(frames=writer.frames, bytes_written=writer.bytes_written, stop_reason=reason)
        (directory / "session.json").write_text(json.dumps(session, indent=2), "utf-8")
        print(f"Запись завершена: {writer.frames} кадров. {directory}", flush=True)


if __name__ == "__main__":
    main()
