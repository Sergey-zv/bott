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
from bot_profiles import (
    HotkeyController,
    choose_bot_profile,
    get_profile,
    merge_flower_config,
    normalize_bot_profile,
)
from controller import Action, Controller
from evaluate import fingerprint
from flower_controller import FlowerController
from flower_vision import FlowerModelNotReadyError, FlowerVision, annotate_flower
from human_monitor import HumanInputMonitor
from policy_controller import PolicyController
import supervisor
from teach import DemoRecorder
from trial_mode import TrialBudget
from vision import ROOT, Vision, annotate, write_image
from windows_io import GameWindow, HighResTimer, Interrupted, SafeInput, down, dpi_aware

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


def control_gate(config, allow_bootstrap=False, bot_profile="bones"):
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
    if bot_profile == "flowers" and report.get("ui_passed") and report.get("negative_screen_false_positives") == 0:
        logger.info("Flower mode: UI checks passed (0 menu FP), using flowers YOLO model.")
        return
    if (allow_bootstrap and report.get("ui_passed")
            and report.get("negative_screen_false_positives") == 0):
        logger.warning("Bootstrap mode (--allow-bootstrap): UI checks passed (11/11, 0 menu FP), "
                       "skipping strict YOLO val/test threshold. Keep F9/F10 ready.")
        return
    raise RuntimeError(
        "Recognition checks did not pass or config/assets changed; control blocked "
        f"(passed={report.get('passed')}, ui_passed={report.get('ui_passed')}, "
        f"ui_false={report.get('ui_false_flags')}, "
        f"menu_fp={report.get('negative_screen_false_positives')})"
    )


def _base_state_hint(state: str) -> str | None:
    if not state:
        return None
    if state.startswith(("SAFE:", "FSM:")):
        return state.split(":", 1)[1]
    if state.startswith("POLICY:"):
        act = state.split(":", 1)[1]
        return {
            "ATTACK": "ATTACK",
            "HARVEST": "HARVEST",
            "WALK_W": "APPROACH",
            "LOCK": "APPROACH",
        }.get(act, "SEARCH")
    return state


def _make_controller(config, use_policy: bool, loaded_policy=None, bot_profile: str = "bones"):
    if bot_profile == "flowers":
        return FlowerController(config)
    if use_policy:
        return PolicyController(config, policy=loaded_policy)
    return Controller(config)


def _should_auto_restart(no_restart_flag: bool) -> bool:
    if no_restart_flag:
        return False
    try:
        cfg = json.loads((ROOT / "config.json").read_text("utf-8"))
        return bool(cfg.get("auto_restart", True))
    except Exception:  # noqa: BLE001 — конфиг проверит сессия
        return True


def _wait_hotkeys_released(max_seconds: float = 0.6) -> None:
    """Дождаться отпускания F9/F10 после выхода в меню, чтобы не сработали повторно."""
    deadline = time.monotonic() + max_seconds
    try:
        while time.monotonic() < deadline and (down(0x78) or down(0x79)):
            time.sleep(0.02)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bot", default="bones",
                        help="Режим бота: bones (Кости), lumberjack (Лесоруб — заглушка), flowers (Сборщик цветов)")
    parser.add_argument("--menu", action="store_true",
                        help="Интерактивное циклическое меню выбора бота (1. Кости / 2. Лесоруб / 3. Сборщик цветов)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--control", action="store_true", help="Opt-in, gated input mode")
    modes.add_argument("--trial", action="store_true", help="Supervised experimental input (default 45s, 1 harvest)")
    parser.add_argument("--allow-bootstrap", action="store_true",
                        help="With --control, allow running when UI checks pass (0 menu FP) on the small bootstrap YOLO dataset")
    parser.add_argument("--policy", action="store_true",
                        help="Использовать обученную политику (models/policy.npz) внутри защитной оболочки")
    parser.add_argument("--no-policy", action="store_true",
                        help="Отключить обученную политику и работать на классическом конечном автомате")
    parser.add_argument("--learn-live", action="store_true",
                        help="DAgger: если ты сам двигаешь мышь/жмёшь клавиши, бот уступает управление и запоминает правки")
    parser.add_argument("--trial-harvests", type=int, default=1, help="Max confirmed harvests in --trial (1-5)")
    parser.add_argument("--trial-seconds", type=int, default=None, help="Active seconds in --trial (15-120)")
    parser.add_argument("--seconds", type=float, default=0, help="0 = until F10 or Ctrl+C")
    parser.add_argument("--preview", action="store_true", help="Show an OpenCV preview window")
    parser.add_argument("--save-frames", action="store_true", help="Save diagnostic frames every 2s instead of 8s")
    parser.add_argument("--no-auto-restart", action="store_true",
                        help="Не перезапускать бота после критической ошибки")
    args = parser.parse_args()
    use_supervisor = _should_auto_restart(args.no_auto_restart)

    if args.menu:
        # Интерактивное меню целиком в Python (без кириллицы и goto в .cmd — 100% надёжно на любой Windows!):
        # выход по F10 или F9 x2 из любого бота всегда возвращает сюда, 0 — чистый выход.
        while True:
            chosen = choose_bot_profile()
            if chosen is None:
                print("\n[i] Выход из программы.", flush=True)
                return 0
            # В сборке для покупателя повторно проверяем срок перед запуском выбранного бота
            _tl = globals().get("_timelock")
            if _tl is not None and hasattr(_tl, "enforce_or_exit"):
                _tl.enforce_or_exit()
            profile_info = get_profile(chosen)
            print(f"\n[{profile_info.title}] Запуск режима «{profile_info.title}»...", flush=True)
            try:
                if use_supervisor:
                    rc = supervisor.run_supervised(
                        lambda p=chosen: _run_bot_session(args, p),
                        logger=logger,
                    )
                else:
                    rc = _run_bot_session(args, chosen)
            except KeyboardInterrupt:
                rc = 0
            except Exception as exc:  # noqa: BLE001
                print(f"\n[!] Ошибка в режиме «{profile_info.title}»: {exc}", flush=True)
                rc = 1
            _wait_hotkeys_released()
            if rc not in (0, 130):
                print(f"\n[!] Режим «{profile_info.title}» завершился с кодом {rc}. Проверьте сообщение выше.",
                      flush=True)
                try:
                    input("Нажмите Enter для возврата в меню выбора бота...")
                except (EOFError, KeyboardInterrupt):
                    return 0
            else:
                print(f"\n[i] Выход из режима «{profile_info.title}» выполнен. Возврат в меню выбора бота...",
                      flush=True)
        return 0

    bot_profile = normalize_bot_profile(args.bot)
    profile_info = get_profile(bot_profile)
    if not profile_info.implemented:
        print(f"\n[i] {profile_info.stub_message}\n", flush=True)
        return 0
    if use_supervisor:
        return supervisor.run_supervised(lambda: _run_bot_session(args, bot_profile), logger=logger)
    return _run_bot_session(args, bot_profile)


def _run_bot_session(args, bot_profile: str) -> int:
    profile_info = get_profile(bot_profile)
    if not profile_info.implemented:
        print(f"\n[i] {profile_info.stub_message}\n", flush=True)
        return 0
    is_flowers = bot_profile == "flowers"

    dpi_aware()
    cv2.setNumThreads(min(4, os.cpu_count() or 2))
    root_config = json.loads((ROOT / "config.json").read_text("utf-8"))
    config = merge_flower_config(root_config) if is_flowers else root_config
    if config["analysis_width"] != 1280:
        raise ValueError("Prepared templates require analysis_width=1280")
    if args.control:
        control_gate(config, allow_bootstrap=args.allow_bootstrap, bot_profile=bot_profile)
    if args.trial:
        # Explicit experiment, not a passed full-control gate or permanent calibration.
        # Keep the running GPU if available so recognition keeps up with gameplay;
        # a local CPU-only fallback still works on machines without CUDA.
        import torch
        if not torch.cuda.is_available():
            config["yolo"]["device"] = "cpu"
            torch.set_num_threads(min(4, os.cpu_count() or 2))
    input_enabled = args.control or args.trial
    policy_cfg = config.get("policy") or {}
    teaching_cfg = config.get("teaching") or {}
    use_policy = (not is_flowers) and (not args.no_policy) and (args.policy or bool(policy_cfg.get("enabled", False)))
    learn_live = (not is_flowers) and bool(args.learn_live or teaching_cfg.get("learn_live_default", False))
    takeover_cooldown = float(teaching_cfg.get("takeover_cooldown_seconds", 1.2))

    prefix = "flowers-trial" if (is_flowers and args.trial) else "flowers" if is_flowers else ("trial" if args.trial else "session")
    out = ROOT / "diagnostics" / time.strftime(prefix+"-%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(out / "session.log", encoding="utf-8")],
                        force=True)
    logger.info("Режим бота: %s (%s)", profile_info.title, profile_info.key)
    window = GameWindow(config["window_title"])
    controls = SafeInput(
        window,
        micro_step=config.get("mouse_micro_step", 8),
        max_hold_gap=config.get("max_frame_age_seconds", 1.0),
        move_step_delay=config.get("mouse_step_delay", 0.002),
    )
    try:
        detector = FlowerVision(config) if is_flowers else Vision(config)
    except FlowerModelNotReadyError as exc:
        logger.error("%s", exc)
        print(f"\n[!] {exc}\n", flush=True)
        return 2
    render_overlay = annotate_flower if is_flowers else annotate
    logger.info("Прогрев модели без игрового ввода; дождись сообщения о готовности.")
    detector.warmup()
    if is_flowers and not getattr(detector, "yolo_active", False):
        logger.info("Сборщик цветов: models/flowers.pt ещё не обучена — работаю в ГИБРИДНОМ режиме "
                    "(клумбы + ромбики ◆ + [F] + авто-серп). Для YOLO можно запустить train_flowers.cmd.")
    logger.info("Vision ready (%s): yolo_device=%s imgsz=%s conf=%.2f marker_enabled=%s",
                profile_info.key,
                getattr(detector.detector, "device", "unknown"),
                config["yolo"]["imgsz"], config["yolo"]["confidence"],
                detector.marker_enabled)
    controller = _make_controller(config, use_policy=use_policy, bot_profile=bot_profile)
    loaded_policy = getattr(controller, "policy", None) if use_policy else None
    if use_policy and loaded_policy is not None:
        logger.info("Обученная политика ЗАГРУЖЕНА: model=%s (min_conf=%.2f, samples=%s)",
                    policy_cfg.get("model", "models/policy.npz"),
                    policy_cfg.get("min_confidence", 0.42),
                    loaded_policy.metadata.get("total_samples", "?"))
    elif use_policy:
        logger.warning("Запрошен режим --policy, но models/policy.npz ещё не обучена (запусти teach.cmd -> train_policy.cmd). Работаю на FSM.")

    human_monitor = None
    live_recorder = None
    live_demo_dir = ROOT / "demos" / time.strftime("live-%Y%m%d-%H%M%S")
    live_correction_frames = 0
    if learn_live:
        human_monitor = HumanInputMonitor(
            ignore_injected=True,
            mouse_takeover_deadzone=int(teaching_cfg.get("takeover_mouse_deadzone", 10)),
            focus_check=window.focused,
        )
        if human_monitor.start():
            logger.info("ЖИВОЕ ДООБУЧЕНИЕ (DAgger) ВКЛЮЧЕНО: поправь бота мышью/клавишами — он уступит и запомнит (пауза %.1fс).",
                        takeover_cooldown)
        else:
            logger.warning("Не удалось запустить HumanInputMonitor (%s) — живое дообучение отключено.", human_monitor.error)
            human_monitor = None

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
        or (human_monitor is not None and human_monitor.is_human_active(time.monotonic(), cooldown=takeover_cooldown))
        or (trial is not None and trial.expired(time.monotonic()))
        or (action_deadline is not None and time.monotonic() >= action_deadline))

    # Dedicated key/focus monitor stays responsive while YOLO/OpenCV processes a frame
    # and immediately releases any sustained held key on pause/stop/focus-loss/timeout.
    exit_hotkey_reason = []

    def watchdog():
        hotkeys = HotkeyController(
            f9_double_min_gap=0.25,
            initial_f9=bool(down(0x78)),
            initial_f10=bool(down(0x79)),
        )
        monitor_errors = 0
        while not shutdown.wait(.01):
            try:
                now_wd = time.monotonic()
                focused = bool(window.focused())
                event = hotkeys.update(
                    f8=bool(down(0x77)),
                    f9=bool(down(0x78)),
                    f10=bool(down(0x79)),
                    focused=focused,
                    started=started.is_set(),
                    paused=paused.is_set(),
                    now=now_wd,
                )
                if event in ("exit_f10", "exit_f9"):
                    key_label = "F10" if event == "exit_f10" else "F9"
                    exit_hotkey_reason.append(f"{key_label} (выход в меню)")
                    logger.info("Выход из режима «%s» по %s — возврат в меню выбора бота...",
                                profile_info.title, key_label)
                    controls.release_best_effort()
                    shutdown.set()
                    break
                if event == "pause":
                    paused.set()
                    tracking_reset.set()
                    controls.release_best_effort()
                    logger.info("ПАУЗА (F9): F8 в игре — продолжить; F9 ещё раз или F10 — выйти в меню выбора бота.")
                elif event == "pause_unfocused":
                    paused.set()
                    tracking_reset.set()
                    controls.release_best_effort()
                elif event == "resume":
                    paused.clear()
                    started.set()
                    tracking_reset.set()
                controls.enforce_deadline(now_wd)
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
    logger.info("%s | F8 start/resume, F9 pause (x2 menu), F10 menu/exit | Switch to game", mode)
    logger.info("Diagnostic frames: %s", out)
    if args.control:
        logger.info("ПОЛНЫЙ РЕЖИМ ФАРМА (--control): F8 в игре — старт/продолжить, F9 — пауза (повторно — выход в меню), F10 — выход в меню выбора бота.")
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
    in_human_takeover = False
    try:
        with HighResTimer(1), mss.MSS() as capture:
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
                    in_human_takeover = False
                    time.sleep(.05)
                    continue
                is_active = not paused.is_set()
                if is_active and (not active_before or tracking_reset.is_set()):
                    controller = _make_controller(config, use_policy=use_policy, loaded_policy=loaded_policy,
                                                  bot_profile=bot_profile)
                    detector.reset_tracking()
                    if human_monitor is not None:
                        human_monitor.reset()
                    tracking_reset.clear()
                    stale_frames = 0
                    input_errors = 0
                    in_human_takeover = False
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
                    in_human_takeover = False
                    time.sleep(.05)
                    continue
                captured_at = time.monotonic()
                try:
                    bounds = window.bounds()
                    raw = np.array(capture.grab(bounds))[:, :, :3]
                    obs, image = detector.observe(
                        raw,
                        state_hint=None if in_human_takeover else _base_state_hint(controller.state),
                    )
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

                # Live DAgger human takeover: when the player physically touches mouse/keys,
                # yield control immediately and record their correction with 3x training weight!
                if human_monitor is not None and human_monitor.is_human_active(time.monotonic(), cooldown=takeover_cooldown):
                    controls.release_best_effort()
                    snap = human_monitor.snapshot_and_reset_deltas()
                    if not in_human_takeover:
                        in_human_takeover = True
                        logger.info("ПЕРЕХВАТ ИГРОКОМ: уступаю управление и записываю твою правку (DAgger)...")
                    if live_recorder is None:
                        live_recorder = DemoRecorder(
                            live_demo_dir,
                            config,
                            source="correction",
                            max_hard_frames=int(teaching_cfg.get("max_hard_frames_per_session", 300)),
                            hard_frame_cooldown=float(teaching_cfg.get("hard_frame_cooldown_seconds", 0.8)),
                        )
                    rec_row = live_recorder.record(
                        obs, snap, t=time.monotonic() - begin,
                        processing_ms=processing_ms, raw_image=raw, source_override="correction",
                    )
                    live_correction_frames += 1
                    if hasattr(controller, "notify_human_action"):
                        controller.notify_human_action(obs, time.monotonic(), rec_row["label"]["action_id"])
                    if snap.mouse_dx or snap.mouse_dy:
                        detector.notify_camera_move(snap.mouse_dx, snap.mouse_dy)
                        if hasattr(controller, "notify_camera_move"):
                            controller.notify_camera_move(snap.mouse_dx, snap.mouse_dy)
                    continue
                if in_human_takeover:
                    in_human_takeover = False
                    if human_monitor is not None:
                        human_monitor.snapshot_and_reset_deltas()
                    logger.info("Возвращаю управление боту (записано кадров-правок: %d).", live_correction_frames)

                frame_age = time.monotonic() - captured_at
                if input_enabled and frame_age > config["max_frame_age_seconds"]:
                    stale_frames += 1
                    controls.release_best_effort()
                    if hasattr(controller, "notify_released"):
                        controller.notify_released(time.monotonic())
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
                    max_sess_min = float(config.get("max_session_minutes") or 0)
                    if max_sess_min > 0 and now - active_started > max_sess_min * 60:
                        action = controller.stop("Session time limit")
                    if now - last_harvest > config["max_without_harvest_seconds"]:
                        action = controller.stop("No confirmed harvest within time limit")
                    if trial is not None:
                        action = trial.approve(action, obs, time.monotonic(), total_harvests)
                        if action.kind == "stop":
                            controller.stop(action.value)
                    if args.trial and (now-last_save >= .5 or action.kind != "release"):
                        _safe_write_image(out / f"raw-{frames:06d}.jpg", raw)
                        _safe_write_image(out / f"frame-{frames:06d}.jpg", render_overlay(image, obs))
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
                            if hasattr(controller, "notify_camera_move"):
                                controller.notify_camera_move(*action.value)
                        elif action.kind == "hold" and action.steer is not None:
                            detector.notify_camera_move(*action.steer)
                            if hasattr(controller, "notify_camera_move"):
                                controller.notify_camera_move(*action.steer)
                        if hasattr(controller, "notify_executed_action"):
                            controller.notify_executed_action(action, time.monotonic())
                        if action.kind not in ("release", "stop"):
                            executed_actions += 1
                    except Interrupted as exc:
                        controls.release_best_effort()
                        if hasattr(controller, "notify_released"):
                            controller.notify_released(time.monotonic())
                        execution_error = str(exc)
                        human_override = (
                            human_monitor is not None
                            and human_monitor.is_human_active(time.monotonic(), cooldown=takeover_cooldown)
                        )
                        if human_override:
                            in_human_takeover = True
                            logger.info("ПЕРЕХВАТ ИГРОКОМ во время действия: уступаю управление...")
                        else:
                            paused.set()
                            if trial is not None and trial.expired(time.monotonic()):
                                logger.info("Пробный лимит времени завершён штатно (это не ошибка). "
                                            "Для постоянной работы запускайте farm.cmd.")
                            else:
                                logger.info("%s", exc)
                    except Exception as exc:
                        controls.release_best_effort()
                        if hasattr(controller, "notify_released"):
                            controller.notify_released(time.monotonic())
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
                    if is_flowers:
                        dx_str = (f"{obs.flower.center[0] - config['analysis_width'] * 0.5:+.0f}"
                                  if obs.flower is not None else "-")
                        tw_str = (f"{obs.flower.box[2] / config['analysis_width']:.3f}"
                                  if obs.flower is not None else "-")
                        hp_str = (f"{obs.health_fraction * 100:.0f}%"
                                  if obs.health_fraction is not None else "?")
                        mot_v = getattr(obs, "frame_motion", None)
                        mot_str = f"{mot_v:.1f}" if mot_v is not None else "-"
                        logger.info("[flowers] state=%s flower=%.3f dx=%s w=%s D=%d harvest=%s(%.2f) busy=%s(%.2f) "
                                    "miss=%s eq=%s slist=%s savail=%s world=%s HP=%s(%s) compass=%.2f sky=%s(%.2f) "
                                    "water=%s(%.2f) wflr=%s rock=%s(%.2f) mot=%s loc=%d pos=(%+.1f,%+.1f) d=%.1f hdg=%.0f id=%s "
                                    "action=%s(%s) steer=%s held=%s completed=%d %.0fms",
                                    controller.state, obs.scores.get("flower", 0.0),
                                    dx_str, tw_str, len(getattr(obs, "diamonds", ())),
                                    obs.harvest, obs.scores.get("harvest", 0.0),
                                    obs.busy, obs.scores.get("busy", 0.0),
                                    obs.missing_tool, obs.equipment,
                                    getattr(obs, "sickle_list", False), getattr(obs, "sickle_available", False),
                                    obs.world_visible, obs.health_state, hp_str,
                                    obs.scores.get("compass", 0.0),
                                    getattr(obs, "sky_high", False), getattr(obs, "sky_ratio", 0.0),
                                    getattr(obs, "in_water", False), getattr(obs, "water_ratio", 0.0),
                                    getattr(obs, "water_floor", False),
                                    getattr(obs, "rock_wall", False), getattr(obs, "rock_ratio", 0.0),
                                    mot_str,
                                    getattr(controller, "local_scan_remaining", 0),
                                    getattr(controller, "pos_x", 0.0), getattr(controller, "pos_y", 0.0),
                                    controller.distance_from_home() if hasattr(controller, "distance_from_home") else 0.0,
                                    controller.heading_degrees() if hasattr(controller, "heading_degrees") else 0.0,
                                    obs.target_id, action.kind, action.value, action.steer, action.keep_held,
                                    controller.harvests, processing_ms)
                    else:
                        dx_str = (f"{obs.turtle.center[0] - config['analysis_width'] * 0.5:+.0f}"
                                  if obs.turtle is not None else "-")
                        tw_str = (f"{obs.turtle.box[2] / config['analysis_width']:.3f}"
                                  if obs.turtle is not None else "-")
                        logger.info("state=%s target=%.3f dx=%s w=%s lock=%s soft=%s enemy_hp=%s green=%s harvest=%s(%.2f) busy=%s(%.2f) "
                                    "knife_missing=%s world=%s HP=%s compass=%.2f sky=%s(%.2f) id=%s pending=%s "
                                    "action=%s(%s) steer=%s held=%s atk=%.2f completed=%d %.0fms",
                                    controller.state, obs.scores.get("turtle", 0),
                                    dx_str, tw_str, obs.camera_locked, obs.soft_marker is not None,
                                    obs.enemy_hp, obs.green, obs.harvest,
                                    obs.scores.get("harvest", 0.0), obs.busy, obs.scores.get("busy", 0.0),
                                    obs.missing_knife, obs.world_visible, obs.health_state,
                                    obs.scores.get("compass", 0.0),
                                    getattr(obs, "sky_high", False), getattr(obs, "sky_ratio", 0.0),
                                    obs.target_id, obs.target_pending,
                                    action.kind, action.value, action.steer, action.keep_held,
                                    controller.attack_held, controller.harvests, processing_ms)
                    last_state, last_log = controller.state, now
                overlay = None
                if not args.trial and (now - last_save >= save_interval or controller.state == "STOPPED"):
                    overlay = render_overlay(image, obs)
                    _safe_write_image(out / f"raw-{frames:06d}.jpg", raw)
                    _safe_write_image(out / f"frame-{frames:06d}.jpg", overlay)
                    _prune_old_frames(out, max_pairs=400)
                    last_save = now
                if args.preview:
                    if overlay is None:
                        overlay = render_overlay(image, obs)
                    preview_title = ("Flower gatherer" if is_flowers else "Turtle detector") + (
                        " - OBSERVE" if not input_enabled else ""
                    )
                    cv2.imshow(preview_title, overlay)
                    cv2.waitKey(1)
                if processing_ms < 12.0:
                    time.sleep(.004)
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
        logger.info("Stopped by Ctrl+C")
    except Exception as exc:
        stop_reason = f"Error: {exc}"
        raise
    finally:
        if exit_hotkey_reason:
            stop_reason = exit_hotkey_reason[0]
        shutdown.set()
        if human_monitor is not None:
            human_monitor.stop()
        if live_recorder is not None:
            live_summary = live_recorder.close(stop_reason=stop_reason)
            logger.info("Живые поправки сохранены в %s (%d кадров). Запусти train_policy.cmd для дообучения.",
                        live_demo_dir, live_summary["frames"])
        watcher.join(timeout=1)
        released = False
        try:
            controls.release()
            released = True
        except Exception:
            controls.release_best_effort()
        finally:
            result = {
                "bot": bot_profile,
                "mode": mode, "frames": frames, "executed_actions": executed_actions,
                "confirmed_harvests": total_harvests, "inventory_bones_verified": False,
                "stop_reason": stop_reason, "input_released": released,
                "policy_enabled": bool(use_policy and loaded_policy is not None),
                "policy_steps": getattr(controller, "policy_steps", 0),
                "fsm_steps": getattr(controller, "fsm_steps", 0),
                "live_correction_frames": live_correction_frames,
                "trial": trial.summary() if trial is not None else None,
            }
            try:
                (out / "result.json").write_text(json.dumps(result, indent=2), "utf-8")
            except OSError as exc:
                logger.warning("Failed to write result.json: %s", exc)
            cv2.destroyAllWindows()
            logger.info("Finished: %s", result)
            for hdlr in list(logging.getLogger().handlers):
                if isinstance(hdlr, logging.FileHandler):
                    logging.getLogger().removeHandler(hdlr)
                    try:
                        hdlr.close()
                    except Exception:
                        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
