"""Passive play-and-teach recorder: YOU play the game, the bot watches, understands & saves demos.

Never sends any keyboard or mouse input.
Controls in game:
  F8  - start / resume recording
  F9  - pause recording
  F10 - stop, save session (and optionally calibrate + train policy automatically)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import quiet_warnings

quiet_warnings.apply()

from demo_schema import (
    SCHEMA_VERSION,
    detect_hard_frame,
    label_human_action,
    serialize_observation,
)
from vision import ROOT, Vision, annotate, write_image

logger = logging.getLogger(__name__)


class DemoRecorder:
    """Writes synchronized (Observation -> HumanInput -> CausalLabel) records & hard frames."""

    def __init__(
        self,
        directory: Path,
        config: dict,
        source: str = "demo",
        max_hard_frames: int = 300,
        hard_frame_cooldown: float = 0.8,
        save_hard_frames: bool = True,
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.source = str(source)
        self.max_hard_frames = max(0, int(max_hard_frames))
        self.hard_frame_cooldown = max(0.0, float(hard_frame_cooldown))
        self.save_hard_frames = bool(save_hard_frames)
        self.frames = 0
        self.hard_frames_saved = 0
        self._last_hard_at = -1e9
        self.action_counts: Counter[str] = Counter()
        self.reason_counts: Counter[str] = Counter()
        self.hard_counts: Counter[str] = Counter()
        self._prev_busy = False
        self.observed_harvests = 0
        self._frames_path = self.directory / "frames.jsonl"
        self._hard_dir = self.directory / "hard_frames"
        self._hard_index = self._hard_dir / "hard_frames.jsonl"
        self._stream = self._frames_path.open("a", encoding="utf-8")

    def close(self, stop_reason: str = "F10") -> dict:
        if not self._stream.closed:
            self._stream.flush()
            self._stream.close()
        summary = {
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "created_at": datetime.now(UTC).isoformat(),
            "frames": self.frames,
            "observed_harvests": self.observed_harvests,
            "hard_frames_saved": self.hard_frames_saved,
            "action_counts": dict(self.action_counts),
            "reason_counts": dict(self.reason_counts),
            "hard_counts": dict(self.hard_counts),
            "stop_reason": stop_reason,
        }
        (self.directory / "session.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return summary

    def record(
        self,
        obs,
        input_snap,
        t: float,
        processing_ms: float = 0.0,
        raw_image: np.ndarray | None = None,
        source_override: str | None = None,
    ) -> dict:
        width = int(self.config.get("analysis_width", 1280))
        height = round(width * 9 / 16)
        obs_dict = obs if isinstance(obs, dict) else serialize_observation(obs, width, height)
        input_dict = input_snap.to_dict() if hasattr(input_snap, "to_dict") else dict(input_snap)
        label = label_human_action(input_dict, obs_dict, self.config)
        hard_reason = detect_hard_frame(obs_dict, label)

        busy_now = bool(obs_dict.get("busy"))
        if self._prev_busy and not busy_now:
            self.observed_harvests += 1
        self._prev_busy = busy_now

        self.frames += 1
        self.action_counts[label["action"]] += 1
        self.reason_counts[label["reason"]] += 1

        hard_image_rel = None
        if hard_reason is not None:
            self.hard_counts[hard_reason] += 1
            if (
                self.save_hard_frames
                and raw_image is not None
                and self.hard_frames_saved < self.max_hard_frames
                and (t - self._last_hard_at) >= self.hard_frame_cooldown
            ):
                if shutil.disk_usage(self.directory).free >= 512 * 1024**2:
                    self._hard_dir.mkdir(parents=True, exist_ok=True)
                    fname = f"hard-{self.frames:06d}-{hard_reason}.jpg"
                    ok, encoded = cv2.imencode(".jpg", raw_image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if ok:
                        encoded.tofile(str(self._hard_dir / fname))
                        hard_image_rel = f"hard_frames/{fname}"
                        self.hard_frames_saved += 1
                        self._last_hard_at = t
                        hard_meta = {
                            "frame": self.frames,
                            "t": round(float(t), 4),
                            "file": fname,
                            "reason": hard_reason,
                            "human_action": label["action"],
                            "human_reason": label["reason"],
                            "scores": obs_dict.get("scores", {}),
                        }
                        with self._hard_index.open("a", encoding="utf-8") as hs:
                            hs.write(json.dumps(hard_meta, ensure_ascii=False) + "\n")

        row = {
            "schema_version": SCHEMA_VERSION,
            "frame": self.frames,
            "t": round(float(t), 4),
            "captured_at": datetime.now(UTC).isoformat(),
            "processing_ms": round(float(processing_ms), 1),
            "source": source_override or self.source,
            "obs": obs_dict,
            "input": input_dict,
            "label": label,
            "hard_reason": hard_reason,
            "hard_image": hard_image_rel,
        }
        self._stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if self.frames % 25 == 0:
            self._stream.flush()
        return row


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Режим обучения по вашей игре: вы играете сами, бот наблюдает и учится (без ввода).",
    )
    parser.add_argument("--seconds", type=float, default=1800, help="Макс. длительность записи в секундах (по умолчанию 30 мин)")
    parser.add_argument("--preview", action="store_true", help="Показывать окно предпросмотра распознавания")
    parser.add_argument("--no-hard-frames", action="store_true", help="Не сохранять трудные кадры для дообучения YOLO")
    parser.add_argument("--auto-learn", action="store_true",
                        help="После нажатия F10 сразу откалибровать config.json и переобучить models/policy.npz")
    parser.add_argument("--name", default="", help="Необязательный суффикс имени папки сессии")
    args = parser.parse_args()

    import mss
    from human_monitor import HumanInputMonitor
    from windows_io import GameWindow, HighResTimer, down, dpi_aware

    dpi_aware()
    cv2.setNumThreads(min(4, os.cpu_count() or 2))
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    teaching_cfg = config.get("teaching") or {}

    stamp = time.strftime("%Y%m%d-%H%M%S")
    suffix = f"-{args.name.strip()}" if args.name.strip() else ""
    out_dir = ROOT / "demos" / f"demo-{stamp}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / "teach.log", encoding="utf-8"),
        ],
    )

    window = GameWindow(config["window_title"])
    detector = Vision(config)
    logger.info("Прогрев модели зрения (ввод отключён — бот только смотрит)...")
    detector.warmup()
    logger.info("Зрение готово: device=%s imgsz=%s", getattr(detector.detector, "device", "?"), config["yolo"]["imgsz"])

    monitor = HumanInputMonitor(
        ignore_injected=False,
        mouse_takeover_deadzone=4,
        focus_check=window.focused,
    )
    if not monitor.start():
        logger.error("Не удалось запустить монитор клавиатуры/мыши Raw Input: %s", monitor.error)
        return 1

    recorder = DemoRecorder(
        out_dir,
        config,
        source="demo",
        max_hard_frames=int(teaching_cfg.get("max_hard_frames_per_session", 300)),
        hard_frame_cooldown=float(teaching_cfg.get("hard_frame_cooldown_seconds", 0.8)),
        save_hard_frames=not args.no_hard_frames,
    )

    logger.info("=" * 64)
    logger.info("РЕЖИМ ОБУЧЕНИЯ: ИГРАЙ САМ, БОТ ЗАПОМИНАЕТ ВСЁ!")
    logger.info("  F8  — начать / продолжить запись (нажми в окне игры)")
    logger.info("  F9  — пауза")
    logger.info("  F10 — остановить и сохранить обучение")
    logger.info("Папка сессии: %s", out_dir)
    logger.info("=" * 64)

    recording = False
    started_at = None
    prev_f8 = False
    stop_reason = "F10"
    last_log = 0.0
    pending = None

    try:
        with HighResTimer(1), mss.MSS() as capture:
            while True:
                now = time.monotonic()
                if down(0x79):  # F10
                    stop_reason = "F10"
                    break
                if started_at is not None and args.seconds > 0 and (now - started_at) >= args.seconds:
                    stop_reason = "Time limit"
                    break
                focused = window.focused()
                f8 = down(0x77)
                if down(0x78) or not focused:
                    if recording:
                        recording = False
                        pending = None
                        logger.info("Пауза записи. Вернись в игру и нажми F8 для продолжения.")
                elif f8 and not prev_f8 and focused:
                    recording = True
                    pending = None
                    if started_at is None:
                        started_at = now
                    monitor.reset()
                    detector.reset_tracking()
                    logger.info("ЗАПИСЬ ИДЁТ: играй как обычно (ищи черепах, лочь СКМ, бей, разделывай F).")
                prev_f8 = f8

                if not recording:
                    time.sleep(0.03)
                    continue

                t0 = time.monotonic()
                try:
                    bounds = window.bounds()
                    raw = np.array(capture.grab(bounds))[:, :, :3]
                    if not window.focused():
                        recording = False
                        pending = None
                        continue
                    obs, image = detector.observe(raw, now=t0, state_hint="TEACH")
                    snap = monitor.snapshot_and_reset_deltas()
                except Exception as exc:
                    pending = None
                    logger.warning("Пропуск кадра: %s", exc)
                    time.sleep(0.1)
                    continue

                proc_ms = (time.monotonic() - t0) * 1000.0
                if snap.mouse_dx or snap.mouse_dy:
                    detector.notify_camera_move(snap.mouse_dx, snap.mouse_dy)

                # Zero-lag causal pairing: `snap` contains the human input executed WHILE
                # viewing `pending` (frame t-1) that produced the current screen `obs` (frame t).
                if pending is None:
                    pending = (obs, raw, t0 - started_at, proc_ms)
                    continue
                prev_obs, prev_raw, prev_t, prev_ms = pending
                pending = (obs, raw, t0 - started_at, proc_ms)

                row = recorder.record(
                    prev_obs, snap, t=prev_t, processing_ms=prev_ms, raw_image=prev_raw,
                )

                if t0 - last_log >= 3.0:
                    lbl = row["label"]
                    logger.info(
                        "Кадр=%d | действие=%s (%s) mouse=(%+d,%+d) | черепаха=%.2f lock=%s hp=%s green=%s | %.0fms | трудных=%d",
                        recorder.frames,
                        lbl["action"], lbl["reason"], lbl["mouse_dx"], lbl["mouse_dy"],
                        prev_obs.scores.get("turtle", 0.0), prev_obs.camera_locked, prev_obs.enemy_hp, prev_obs.green,
                        proc_ms, recorder.hard_frames_saved,
                    )
                    last_log = t0

                if args.preview:
                    ov = annotate(image, obs)
                    lbl = row["label"]
                    cv2.putText(
                        ov,
                        f"TEACH: {lbl['action']} ({lbl['reason']}) dx={lbl['mouse_dx']:+d}",
                        (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2,
                    )
                    cv2.imshow("ArchBot - TEACH MODE", ov)
                    cv2.waitKey(1)
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
    finally:
        monitor.stop()
        summary = recorder.close(stop_reason=stop_reason)
        cv2.destroyAllWindows()
        logger.info("Запись завершена: %s", json.dumps(summary, ensure_ascii=False))

    if args.auto_learn and summary["frames"] >= 30:
        logger.info("Запускаю автоматическую калибровку и обучение политики...")
        from learn_from_demo import calibrate_from_demos
        from train_policy import train_from_demos

        calibrate_from_demos(apply=True)
        train_from_demos()
    elif args.auto_learn:
        logger.warning("Слишком мало кадров (%d < 30) — обучение пропущено.", summary["frames"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
