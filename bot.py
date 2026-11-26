"""Observe by default; normal control is gated, supervised trials have fixed limits."""
import argparse
import json
import logging
import os
import sys
import threading
import time
import warnings

import cv2
import mss
import numpy as np
from controller import Action, Controller
from evaluate import fingerprint
import supervisor
from trial_mode import TrialBudget
from vision import ROOT, Vision, annotate, write_image
from windows_io import GameWindow, Interrupted, SafeInput, down, dpi_aware

try:
    from mss.exception import ScreenShotError
except ImportError:
    ScreenShotError = OSError

# Тишина в консоли: ultralytics пишет «half is deprecated» через logging, а не через
# warnings, поэтому фильтры живут в quiet_warnings.py и закрывают оба канала.
import quiet_warnings

quiet_warnings.apply()

logger = logging.getLogger(__name__)


def _safe_write_image(path, image):
    try:
        write_image(path, image)
        return True
    except (OSError, cv2.error, ValueError) as exc:
        logger.warning("Diagnostic image write skipped (%s): %s", path.name, exc)
        return False


def _prune_old_frames(out_dir, max_pairs=400):
    try:
        frames = sorted(out_dir.glob("frame-*.jpg"))
        excess = len(frames) - max_pairs
        for old in frames[:max(0, excess)]:
            raw_pair = old.with_name(old.name.replace("frame-", "raw-", 1))
            old.unlink(missing_ok=True)
            raw_pair.unlink(missing_ok=True)
    except OSError:
        pass


def control_gate(config, allow_bootstrap=False):
    if not config["allow_control"] or not config["calibration_confirmed"]:
        raise RuntimeError("Control disabled: visual checks and camera calibration are required")
    path = ROOT / "diagnostics" / "report.json"
    if not path.exists():
        raise RuntimeError("Run evaluate.py first")
    report = json.loads(path.read_text("utf-8"))
    if report.get("fingerprint") != fingerprint():
        raise RuntimeError("Config/assets changed since last evaluate.py; run check.cmd after editing config.json")
    if report.get("passed"):
        return
    if (allow_bootstrap and report.get("ui_passed")
            and report.get("negative_screen_false_positives") == 0):
        logger.warning("Bootstrap mode (--allow-bootstrap): UI checks passed (11/11, 0 menu FP), "
                       "skipping strict YOLO val/test threshold. Keep F9/F10 ready.")
        return
    raise RuntimeError("Recognition checks did not pass or config/assets changed; control blocked")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--control", action="store_true", help="Opt-in, gated input mode")
    modes.add_argument("--trial", action="store_true", help="Supervised experimental input (default 45s, 1 harvest)")
    parser.add_argument("--allow-bootstrap", action="store_true",
                        help="With --control, allow running when UI checks pass (0 menu FP) on the small bootstrap YOLO dataset")
    parser.add_argument("--trial-harvests", type=int, default=1, help="Max confirmed harvests in --trial (1-5)")
    parser.add_argument("--trial-seconds", type=int, default=None, help="Active seconds in --trial (15-120)")
    parser.add_argument("--seconds", type=float, default=0, help="0 = until F10 or Ctrl+C")
    parser.add_argument("--preview", action="store_true", help="Show an OpenCV preview window")
    parser.add_argument("--save-frames", action="store_true", help="Save diagnostic frames every 2s instead of 8s")
    parser.add_argument("--no-auto-restart", action="store_true",
                        help="Не перезапускать бота после критической ошибки")
    args = parser.parse_args()
    dpi_aware()
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    if config["analysis_width"] != 1280:
        raise ValueError("Prepared templates require analysis_width=1280")
    if args.control:
        control_gate(config, allow_bootstrap=args.allow_bootstrap)
    if args.trial:
        # Explicit experiment, not a passed full-control gate or permanent calibration.
        # Keep the running GPU if available so recognition keeps up with gameplay;
        # a local CPU-only fallback still works on machines without CUDA.
        import torch
        if not torch.cuda.is_available():
            config["yolo"]["device"] = "cpu"
            torch.set_num_threads(min(4, os.cpu_count() or 2))
        cv2.setNumThreads(min(4, os.cpu_count() or 2))
    input_enabled = args.control or args.trial
    prefix = "trial" if args.trial else "session"
    out = ROOT / "diagnostics" / time.strftime(prefix+"-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "session.log", encoding="utf-8")])
    window = GameWindow(config["window_title"])
    controls = SafeInput(
        window,
        micro_step=config.get("mouse_micro_step", 8),
        max_hold_gap=config.get("max_frame_age_seconds", 1.0),
    )
    detector = Vision(config)
    logger.info("Прогрев модели без игрового ввода; дождись сообщения о готовности.")
    detector.warmup()
    logger.info("Vision ready: yolo_device=%s imgsz=%s conf=%.2f marker_enabled=%s",
                getattr(detector.detector, "device", "unknown"),
                config["yolo"]["imgsz"], config["yolo"]["confidence"],
                detector.marker_enabled)
    controller = Controller(config)
    trial = (TrialBudget(time.monotonic(), max_harvests=args.trial_harvests, active_seconds=args.trial_seconds,
                         stop_on_low_health=config.get("stop_on_low_health", False))
             if args.trial else None)
    shutdown = threading.Event()
    started = threading.Event()
    paused = threading.Event()
    paused.set()
    tracking_reset = threading.Event()
    tracking_reset.set()
    action_deadline = None
    controls.interrupted = lambda: (
        shutdown.is_set() or paused.is_set() or tracking_reset.is_set()
        or (trial is not None and trial.expired(time.monotonic()))
        or (action_deadline is not None and time.monotonic() >= action_deadline))

    # Dedicated key/focus monitor stays responsive while YOLO/OpenCV processes a frame
    # and immediately releases any sustained held key on pause/stop/focus-loss/timeout.
    def watchdog():
        f8_previous = False
        monitor_errors = 0
        while not shutdown.wait(.01):
            try:
                if down(0x79):
                    shutdown.set()
                    controls.release_best_effort()
                if down(0x78) or not window.focused():
                    paused.set()
                    tracking_reset.set()
                    controls.release_best_effort()
                controls.enforce_deadline(time.monotonic())
                f8 = down(0x77)
                if f8 and not f8_previous and window.focused():
                    paused.clear()
                    started.set()
                    tracking_reset.set()
                f8_previous = f8
                monitor_errors = 0
            except Exception:
                monitor_errors += 1
                controls.release_best_effort()
                paused.set()
                tracking_reset.set()
                if monitor_errors == 1 or monitor_errors >= 5:
                    logger.exception("Input monitor error (%d/5)", monitor_errors)
                if monitor_errors >= 5:
                    shutdown.set()
                    break
                time.sleep(.05)

    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()
    mode = "SUPERVISED TRIAL" if args.trial else "CONTROL" if args.control else "OBSERVE ONLY (no input)"
    logger.info("%s | F8 start/resume, F9 pause, F10 stop | Switch to game", mode)
    logger.info("Diagnostic frames: %s", out)
    if args.control:
        logger.info("ПОЛНЫЙ РЕЖИМ ФАРМА (--control): F8 в игре — старт/продолжить, F9 — пауза, F10 — стоп (лимит %d мин).",
                    config.get("max_session_minutes", 30))
    if args.trial:
        logger.warning("ПРОБНЫЙ ВВОД: до %d секунд и %d разделок. F8 в игре — начать, F10 — остановить.",
                       trial.active_seconds, trial.max_harvests)
        if config.get("allow_control") and config.get("calibration_confirmed"):
            logger.info("Пробный режим готов (инвентарь/смена ножа в trial отключены). Нажми F8 в окне игры.")
        else:
            logger.warning("Калибровка и общий допуск не подтверждены (для --trial это не мешает; инвентарь запрещён).")
    begin = time.monotonic()
    last_save = 0
    last_log = 0
    last_state = None
    active_before = False
    active_started = None
    last_harvest = begin
    previous_harvests = 0
    stale_frames = 0
    input_errors = 0
    frames = 0
    total_harvests = 0
    executed_actions = 0
    stop_reason = "F10 or shutdown"
    save_interval = 2.0 if args.save_frames else 8.0
    try:
        with mss.MSS() as capture:
            while not shutdown.is_set():
                now = time.monotonic()
                if trial is not None and trial.expired(now):
                    controls.release_best_effort()
                    stop_reason = trial.reason or (
                        "Trial time limit" if trial.started is not None else "Trial start timed out")
                    break
                if args.seconds and now - begin >= args.seconds:
                    stop_reason = "Command time limit"
                    break
                if not window.focused() or not started.is_set():
                    controls.release_best_effort()
                    detector.reset_tracking()
                    active_before = False
                    time.sleep(.05)
                    continue
                is_active = not paused.is_set()
                if is_active and (not active_before or tracking_reset.is_set()):
                    controller = Controller(config)
                    detector.reset_tracking()
                    tracking_reset.clear()
                    stale_frames = 0
                    input_errors = 0
                    if trial is not None:
                        trial.arm(now)
                    logger.info("АКТИВЕН (F8): начинаю наблюдение и управление в окне игры.")
                    active_started = now
                    last_harvest = now
                    previous_harvests = 0
                active_before = is_active
                if not is_active:
                    controls.release_best_effort()
                    detector.reset_tracking()
                    time.sleep(.05)
                    continue
                captured_at = time.monotonic()
                try:
                    bounds = window.bounds()
                    raw = np.array(capture.grab(bounds))[:, :, :3]
                    obs, image = detector.observe(raw)
                except (RuntimeError, ValueError, OSError, cv2.error, ScreenShotError) as exc:
                    controls.release_best_effort()
                    paused.set()
                    tracking_reset.set()
                    if "out of memory" in str(exc).lower() or "cuda" in str(exc).lower():
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        except Exception:
                            pass
                    logger.warning("Capture/frame paused cleanly: %s", exc)
                    time.sleep(.15)
                    continue
                processing_ms = (time.monotonic()-captured_at)*1000
                frames += 1
                # Recheck after expensive recognition, never act on a stale focus.
                if (shutdown.is_set() or paused.is_set() or not window.focused()
                        or tracking_reset.is_set()):
                    controls.release_best_effort()
                    continue
                frame_age = time.monotonic() - captured_at
                if input_enabled and frame_age > config["max_frame_age_seconds"]:
                    stale_frames += 1
                    controls.release_best_effort()
                    if stale_frames >= 5:
                        action = controller.stop("Inference frames consistently too old to act safely")
                    else:
                        logger.warning("Skipping stale frame (%.0f ms, %d/5); keys released",
                                       frame_age * 1000, stale_frames)
                        action = Action("release")
                else:
                    stale_frames = 0
                    action = controller.step(obs, time.monotonic())
                now = time.monotonic()
                if controller.harvests != previous_harvests:
                    total_harvests += controller.harvests-previous_harvests
                    previous_harvests = controller.harvests
                    last_harvest = time.monotonic()
                completed = False
                execution_error = None
                if input_enabled:
                    if now - active_started > config["max_session_minutes"] * 60:
                        action = controller.stop("Session time limit")
                    if now - last_harvest > config["max_without_harvest_seconds"]:
                        action = controller.stop("No confirmed harvest within time limit")
                    if trial is not None:
                        action = trial.approve(action, obs, time.monotonic(), total_harvests)
                        if action.kind == "stop":
                            controller.stop(action.value)
                    if args.trial and (now-last_save >= .5 or action.kind != "release"):
                        _safe_write_image(out / f"raw-{frames:06d}.jpg", raw)
                        _safe_write_image(out / f"frame-{frames:06d}.jpg", annotate(image, obs))
                        last_save = now
                    try:
                        # Action deadline guards against stuck execution without falsely
                        # aborting a valid hold or multi-step camera turn on Windows 64Hz timer.
                        action_deadline = time.monotonic() + max(1.2, float(action.duration or 0) + 0.65)
                        controls.execute(action)
                        input_errors = 0
                        completed = True
                        if action.kind == "move":
                            detector.notify_camera_move(*action.value)
                        elif action.kind == "hold" and action.steer is not None:
                            detector.notify_camera_move(*action.steer)
                        if action.kind not in ("release", "stop"):
                            executed_actions += 1
                    except Interrupted as exc:
                        controls.release_best_effort()
                        paused.set()
                        execution_error = str(exc)
                        if trial is not None and trial.expired(time.monotonic()):
                            logger.info("Пробный лимит времени завершён штатно (это не ошибка). "
                                        "Для постоянной работы запускайте farm.cmd.")
                        else:
                            logger.info("%s", exc)
                    except Exception as exc:
                        controls.release_best_effort()
                        execution_error = str(exc)
                        input_errors += 1
                        if input_errors < 3:
                            paused.set()
                            tracking_reset.set()
                            logger.warning("Input paused cleanly (%d/3): %s", input_errors, exc)
                        else:
                            controller.stop(f"Input failed: {exc}")
                            stop_reason = controller.reason
                            logger.exception("Input execution failed %d times; stopping", input_errors)
                    finally:
                        action_deadline = None
                    if args.trial:
                        target_dx = (round(obs.turtle.center[0] - config["analysis_width"] * 0.5, 1)
                                     if obs.turtle is not None else None)
                        target_w = (round(obs.turtle.box[2] / config["analysis_width"], 4)
                                    if obs.turtle is not None else None)
                        event = {
                            "frame": frames, "seconds": round(time.monotonic()-begin, 3),
                            "processing_ms": round(processing_ms, 1),
                            "state": controller.state, "action": action.kind,
                            "value": action.value, "duration": action.duration,
                            "steer": action.steer, "keep_held": action.keep_held,
                            "executed": completed, "error": execution_error,
                            "world_visible": obs.world_visible, "HP": obs.health_state,
                            "target_id": obs.target_id, "pending": obs.target_pending,
                            "target_dx": target_dx, "target_w": target_w,
                            "target_lock": obs.target_lock, "camera_locked": obs.camera_locked,
                            "soft_marker": obs.soft_marker is not None,
                            "harvest_prompt": obs.harvest,
                            "harvest_score": round(obs.scores.get("harvest", 0.0), 3),
                            "busy_score": round(obs.scores.get("busy", 0.0), 3),
                            "green": obs.green, "green_center": obs.green_center,
                            "enemy_hp": obs.enemy_hp, "enemy_hp_center": obs.enemy_hp_center,
                            "attack_held": round(controller.attack_held, 2),
                            "marker_reason": obs.marker_reason, "marker_streak": obs.marker_streak,
                            "marker_roi_attempted": obs.marker_roi_attempted,
                            "markers": [{"center": marker.center, "score": marker.score}
                                        for marker in obs.markers],
                            "busy": obs.busy, "confirmed_harvests": total_harvests,
                        }
                        try:
                            with (out / "actions.jsonl").open("a", encoding="utf-8") as stream:
                                stream.write(json.dumps(event, ensure_ascii=False)+"\n")
                        except OSError as exc:
                            logger.warning("Failed to append actions.jsonl: %s", exc)
                    if controller.state == "STOPPED":
                        controls.release_best_effort()
                        logger.warning("Stopped: %s", controller.reason)
                        stop_reason = controller.reason
                        paused.set()
                        if args.trial:
                            break
                if controller.state != last_state or now - last_log > 2:
                    dx_str = (f"{obs.turtle.center[0] - config['analysis_width'] * 0.5:+.0f}"
                              if obs.turtle is not None else "-")
                    tw_str = (f"{obs.turtle.box[2] / config['analysis_width']:.3f}"
                              if obs.turtle is not None else "-")
                    logger.info("state=%s target=%.3f dx=%s w=%s lock=%s soft=%s enemy_hp=%s green=%s harvest=%s(%.2f) busy=%s(%.2f) "
                                "knife_missing=%s world=%s HP=%s compass=%.2f id=%s pending=%s "
                                "action=%s(%s) steer=%s held=%s atk=%.2f completed=%d %.0fms",
                                controller.state, obs.scores.get("turtle", 0),
                                dx_str, tw_str, obs.camera_locked, obs.soft_marker is not None,
                                obs.enemy_hp, obs.green, obs.harvest,
                                obs.scores.get("harvest", 0.0), obs.busy, obs.scores.get("busy", 0.0),
                                obs.missing_knife, obs.world_visible, obs.health_state,
                                obs.scores.get("compass", 0.0),
                                obs.target_id, obs.target_pending,
                                action.kind, action.value, action.steer, action.keep_held,
                                controller.attack_held, controller.harvests, processing_ms)
                    last_state, last_log = controller.state, now
                overlay = None
                if not args.trial and (now - last_save >= save_interval or controller.state == "STOPPED"):
                    overlay = annotate(image, obs)
                    _safe_write_image(out / f"raw-{frames:06d}.jpg", raw)
                    _safe_write_image(out / f"frame-{frames:06d}.jpg", overlay)
                    _prune_old_frames(out, max_pairs=400)
                    last_save = now
                if args.preview:
                    if overlay is None:
                        overlay = annotate(image, obs)
                    cv2.imshow("Turtle detector - OBSERVE" if not input_enabled else "Turtle detector", overlay)
                    cv2.waitKey(1)
                time.sleep(.02)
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
        except Exception:
            controls.release_best_effort()
        finally:
            result = {
                "mode": mode, "frames": frames, "executed_actions": executed_actions,
                "confirmed_harvests": total_harvests, "inventory_bones_verified": False,
                "stop_reason": stop_reason, "input_released": released,
                "trial": trial.summary() if trial is not None else None,
            }
            try:
                (out / "result.json").write_text(json.dumps(result, indent=2), "utf-8")
            except OSError as exc:
                logger.warning("Failed to write result.json: %s", exc)
            cv2.destroyAllWindows()
            logger.info("Finished: %s", result)
    return 0


if __name__ == "__main__":
    # Автоперезапуск отключается флагом --no-auto-restart или ключом config.json
    # "auto_restart": false (например, при отладке под точкой останова).
    _no_restart = "--no-auto-restart" in sys.argv
    if not _no_restart:
        try:
            _cfg = json.loads((ROOT / "config.json").read_text("utf-8"))
            _no_restart = not bool(_cfg.get("auto_restart", True))
        except Exception:  # noqa: BLE001 — конфиг проверит main()
            pass
    raise SystemExit(main() if _no_restart
                     else supervisor.run_supervised(main, logger=logger))
