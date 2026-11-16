"""Observe by default; normal control is gated, supervised trials have fixed limits."""
import argparse
import json
import logging
import threading
import time

import cv2
import mss
import numpy as np
from controller import Controller
from evaluate import fingerprint
from trial_mode import TrialBudget
from vision import ROOT, Vision, annotate, write_image
from windows_io import GameWindow, Interrupted, SafeInput, down, dpi_aware

logger = logging.getLogger(__name__)


def control_gate(config):
    if not config["allow_control"] or not config["calibration_confirmed"]:
        raise RuntimeError("Control disabled: visual checks and camera calibration are required")
    path = ROOT / "diagnostics" / "report.json"
    if not path.exists():
        raise RuntimeError("Run evaluate.py first")
    report = json.loads(path.read_text("utf-8"))
    if not report.get("passed") or report.get("fingerprint") != fingerprint():
        raise RuntimeError("Recognition checks did not pass or config/assets changed; control blocked")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--control", action="store_true", help="Opt-in, gated input mode")
    modes.add_argument("--trial", action="store_true", help="Supervised 30-second, one-harvest experimental input")
    parser.add_argument("--seconds", type=float, default=0, help="0 = until F10 or Ctrl+C")
    parser.add_argument("--preview", action="store_true", help="Show an OpenCV preview window")
    args = parser.parse_args()
    dpi_aware()
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    if config["analysis_width"] != 1280:
        raise ValueError("Prepared templates require analysis_width=1280")
    if args.control:
        control_gate(config)
    if args.trial:
        # Explicit experiment, not a passed full-control gate or permanent calibration.
        # Keep the running GPU if available so recognition keeps up with gameplay;
        # a local CPU-only fallback still works on machines without CUDA.
        import torch
        if not torch.cuda.is_available():
            config["yolo"]["device"] = "cpu"
            torch.set_num_threads(2)
        cv2.setNumThreads(2)
    input_enabled = args.control or args.trial
    prefix = "trial" if args.trial else "session"
    out = ROOT / "diagnostics" / time.strftime(prefix+"-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "session.log", encoding="utf-8")])
    window = GameWindow(config["window_title"])
    controls = SafeInput(window)
    detector = Vision(config)
    logger.info("Прогрев модели без игрового ввода; дождись сообщения о готовности.")
    detector.warmup()
    controller = Controller(config)
    trial = TrialBudget(time.monotonic()) if args.trial else None
    shutdown = threading.Event()
    started = threading.Event()
    paused = threading.Event()
    paused.set()
    tracking_reset = threading.Event()
    tracking_reset.set()
    frame_deadline = None
    controls.interrupted = lambda: (
        shutdown.is_set() or paused.is_set() or tracking_reset.is_set()
        or (trial is not None and trial.expired(time.monotonic()))
        or (frame_deadline is not None and time.monotonic() >= frame_deadline))
    # Dedicated key/focus monitor stays responsive while OpenCV processes a frame.
    def watchdog():
        f8_previous = False
        try:
            while not shutdown.wait(.01):
                if down(0x79):
                    shutdown.set()
                if down(0x78) or not window.focused():
                    paused.set()
                    tracking_reset.set()
                f8 = down(0x77)
                if f8 and not f8_previous and window.focused():
                    paused.clear()
                    started.set()
                    tracking_reset.set()
                f8_previous = f8
        except Exception:
            logger.exception("Input monitor failed")
            shutdown.set()

    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    mode = "SUPERVISED TRIAL" if args.trial else "CONTROL" if args.control else "OBSERVE ONLY (no input)"
    logger.info("%s | F8 start/resume, F9 pause, F10 stop | Switch to game", mode)
    logger.info("Diagnostic frames: %s", out)
    if args.trial:
        logger.warning("ПРОБНЫЙ ВВОД: до 30 секунд и одной разделки. F8 в игре — начать, F10 — остановить.")
        logger.warning("Калибровка и общий допуск не подтверждены. Инвентарь в пробном режиме запрещён.")
    begin = time.monotonic()
    last_save = 0
    last_log = 0
    last_state = None
    active_before = False
    active_started = None
    last_harvest = begin
    previous_harvests = 0
    frames = 0
    total_harvests = 0
    executed_actions = 0
    stop_reason = "F10 or shutdown"
    try:
        with mss.MSS() as capture:
            while not shutdown.is_set():
                now = time.monotonic()
                if trial is not None and trial.expired(now):
                    stop_reason = trial.reason or (
                        "Trial time limit" if trial.started is not None else "Trial start timed out")
                    break
                if args.seconds and now - begin >= args.seconds:
                    stop_reason = "Command time limit"
                    break
                if not window.focused() or not started.is_set():
                    controls.release()
                    detector.reset_tracking()
                    active_before = False
                    time.sleep(.05)
                    continue
                is_active = not paused.is_set()
                if is_active and (not active_before or tracking_reset.is_set()):
                    controller = Controller(config)
                    detector.reset_tracking()
                    tracking_reset.clear()
                    if trial is not None:
                        trial.arm(now)
                    active_started = now
                    last_harvest = now
                    previous_harvests = 0
                active_before = is_active
                if not is_active:
                    controls.release()
                    detector.reset_tracking()
                    time.sleep(.05)
                    continue
                captured_at = time.monotonic()
                raw = np.array(capture.grab(window.bounds()))[:, :, :3]
                obs, image = detector.observe(raw)
                processing_ms = (time.monotonic()-captured_at)*1000
                frames += 1
                # Recheck after expensive recognition, never act on a stale focus.
                if (shutdown.is_set() or paused.is_set() or not window.focused()
                        or tracking_reset.is_set()):
                    controls.release()
                    continue
                action = controller.step(obs, time.monotonic())
                if controller.harvests != previous_harvests:
                    total_harvests += controller.harvests-previous_harvests
                    previous_harvests = controller.harvests
                    last_harvest = time.monotonic()
                completed = False
                execution_error = None
                if input_enabled:
                    if time.monotonic() - captured_at > config["max_frame_age_seconds"]:
                        action = controller.stop("Inference frame too old to act safely")
                    if now - active_started > config["max_session_minutes"] * 60:
                        action = controller.stop("Session time limit")
                    if now - last_harvest > config["max_without_harvest_seconds"]:
                        action = controller.stop("No confirmed harvest within time limit")
                    if trial is not None:
                        action = trial.approve(action, obs, time.monotonic(), total_harvests)
                        if action.kind == "stop":
                            controller.stop(action.value)
                    if args.trial and (now-last_save >= .5 or action.kind != "release"):
                        write_image(out / f"raw-{frames:06d}.jpg", raw)
                        write_image(out / f"frame-{frames:06d}.jpg", annotate(image, obs))
                        last_save = now
                    try:
                        frame_deadline = captured_at+config["max_frame_age_seconds"]
                        controls.execute(action)
                        completed = True
                        if action.kind not in ("release", "stop"):
                            executed_actions += 1
                    except Interrupted as exc:
                        paused.set()
                        execution_error = str(exc)
                        logger.info("%s", exc)
                    except Exception as exc:
                        execution_error = str(exc)
                        controller.stop(f"Input failed: {exc}")
                        stop_reason = controller.reason
                        logger.exception("Input execution failed; stopping without retry")
                    finally:
                        frame_deadline = None
                    if args.trial:
                        event = {
                            "frame": frames, "seconds": time.monotonic()-begin,
                            "processing_ms": processing_ms,
                            "state": controller.state, "action": action.kind,
                            "value": action.value, "duration": action.duration,
                            "executed": completed, "error": execution_error,
                            "world_visible": obs.world_visible, "HP": obs.health_state,
                            "target_id": obs.target_id, "pending": obs.target_pending,
                            "target_lock": obs.target_lock, "harvest_prompt": obs.harvest,
                            "marker_reason": obs.marker_reason, "marker_streak": obs.marker_streak,
                            "marker_roi_attempted": obs.marker_roi_attempted,
                            "markers": [{"center": marker.center, "score": marker.score}
                                        for marker in obs.markers],
                            "busy": obs.busy, "confirmed_harvests": total_harvests,
                        }
                        with (out / "actions.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(event, ensure_ascii=False)+"\n")
                    if controller.state == "STOPPED":
                        logger.warning("Stopped: %s", controller.reason)
                        paused.set()
                        if args.trial:
                            stop_reason = controller.reason
                            break
                if controller.state != last_state or now - last_log > 3:
                    logger.info("state=%s target=%.3f harvest=%s busy=%s knife_missing=%s "
                                 "world=%s HP=%s target_id=%s pending=%s action=%s completed=%d marker=%s",
                                 controller.state, obs.scores.get("turtle", 0),
                                 obs.harvest, obs.busy, obs.missing_knife, obs.world_visible,
                                 obs.health_state, obs.target_id, obs.target_pending,
                                 action.kind, controller.harvests, obs.marker_reason)
                    last_state, last_log = controller.state, now
                if now - last_save > 2:
                    overlay = annotate(image, obs)
                    write_image(out / f"frame-{frames:06d}.jpg", overlay)
                    last_save = now
                    if args.preview:
                        cv2.imshow("Turtle detector - OBSERVE" if not args.control else "Turtle detector", overlay)
                        cv2.waitKey(1)
                time.sleep(.03)
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
        logger.info("Stopped by Ctrl+C")
    except Exception as exc:
        stop_reason = f"Error: {exc}"
        raise
    finally:
        shutdown.set()
        watcher.join(timeout=1)
        released = False
        try:
            controls.release()
            released = True
        finally:
            result = {
                "mode": mode, "frames": frames, "executed_actions": executed_actions,
                "confirmed_harvests": total_harvests, "inventory_bones_verified": False,
                "stop_reason": stop_reason, "input_released": released,
                "trial": trial.summary() if trial is not None else None,
            }
            (out / "result.json").write_text(json.dumps(result, indent=2), "utf-8")
            cv2.destroyAllWindows()
            logger.info("Finished: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
