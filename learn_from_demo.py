"""Automatic config.json calibration & hard-frame mining from recorded human gameplay demos.

Reads sessions from demos/*/frames.jsonl (both teach.py demos and live DAgger corrections),
derives your actual camera mouse gain, combat distances, MMB lock cone, harvest stop distance,
and LMB rhythm, safely backs up config.json, and summarizes missed-vision hard frames for YOLO.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from vision import ROOT


def discover_demo_sessions(demos_dir: Path | None = None, sessions: list[Path] | None = None) -> list[Path]:
    """Return sorted list of session directories containing a non-empty frames.jsonl."""
    if sessions:
        found = []
        for item in sessions:
            p = Path(item)
            if p.is_file() and p.name == "frames.jsonl":
                p = p.parent
            if (p / "frames.jsonl").is_file():
                found.append(p)
        return sorted(found)
    base = Path(demos_dir) if demos_dir is not None else (ROOT / "demos")
    if not base.is_dir():
        return []
    return sorted(
        p for p in base.iterdir()
        if p.is_dir() and (p / "frames.jsonl").is_file() and (p / "frames.jsonl").stat().st_size > 0
    )


def load_session_records(session_dir: Path) -> list[dict]:
    path = Path(session_dir) / "frames.jsonl"
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def estimate_calibration(session_records_list: list[list[dict]], base_config: dict) -> dict:
    """Estimate robust calibrated parameters from one or more demo sessions."""
    mouse_gains_x: list[float] = []
    attack_widths: list[float] = []
    attack_y2s: list[float] = []
    lmb_intervals: list[float] = []
    mmb_dxs: list[float] = []
    mmb_dys: list[float] = []
    mmb_widths: list[float] = []
    harvest_green_ys: list[float] = []
    scan_steps: list[float] = []
    action_counts: Counter[str] = Counter()
    hard_counts: Counter[str] = Counter()
    total_frames = 0

    for records in session_records_list:
        prev = None
        last_lmb_t = None
        for row in records:
            total_frames += 1
            obs = row.get("obs") or {}
            inp = row.get("input") or {}
            lbl = row.get("label") or {}
            t = float(row.get("t", 0.0))
            width = float(obs.get("width", base_config.get("analysis_width", 1280)))
            action = str(lbl.get("action", "IDLE"))
            action_counts[action] += 1
            if row.get("hard_reason"):
                hard_counts[str(row["hard_reason"])] += 1

            turtle = obs.get("turtle")
            green_c = obs.get("green_center")

            # 1) Camera mouse_gain_x calibration from opposite screen shift of a visible turtle.
            # Causal schema: prev["input"]["mouse_dx"] happened right after prev["obs"] and caused curr["obs"].
            if prev is not None:
                dt = t - float(prev.get("t", 0.0))
                p_obs = prev.get("obs") or {}
                p_inp = prev.get("input") or {}
                p_turtle = p_obs.get("turtle")
                mdx = int(p_inp.get("mouse_dx", 0))
                p_held = set(p_inp.get("keys_held") or ())
                if (
                    0.025 <= dt <= 0.45
                    and turtle is not None
                    and p_turtle is not None
                    and not obs.get("camera_locked")
                    and not p_obs.get("camera_locked")
                    and not (p_held & {"W", "S", "A", "D"})
                    and abs(mdx) >= 25
                ):
                    w_ratio = float(turtle["w"]) / max(1e-4, float(p_turtle["w"]))
                    dy_diff = abs(float(turtle["dy"]) - float(p_turtle["dy"]))
                    if 0.75 <= w_ratio <= 1.33 and dy_diff <= 0.12:
                        screen_shift_px = (float(turtle["dx"]) - float(p_turtle["dx"])) * width
                        # Turning camera right (+mdx) shifts world objects left (-screen_shift_px).
                        if screen_shift_px * mdx < 0 and abs(screen_shift_px) >= 15.0:
                            gain = abs(mdx) / abs(screen_shift_px)
                            if 0.15 <= gain <= 3.0:
                                mouse_gains_x.append(gain)

            # 2) Combat engagement distance & LMB cadence.
            if action == "ATTACK":
                if turtle is not None and not turtle.get("looted"):
                    # Ignore stray far-away misclicks unless enemy HP bar is already active.
                    if float(turtle["w"]) >= 0.085 or obs.get("enemy_hp"):
                        attack_widths.append(float(turtle["w"]))
                        attack_y2s.append(float(turtle["y2"]))
                if "LMB" in (inp.get("mouse_tapped") or ()):
                    if last_lmb_t is not None:
                        gap = t - last_lmb_t
                        if 0.08 <= gap <= 0.55:
                            lmb_intervals.append(gap)
                    last_lmb_t = t

            # 3) MMB target-lock cone & minimum distance.
            if action == "LOCK" and turtle is not None and not turtle.get("looted"):
                mmb_dxs.append(abs(float(turtle["dx"])))
                mmb_dys.append(abs(float(turtle["dy"])))
                mmb_widths.append(float(turtle["w"]))

            # 4) Harvest stop distance on green glowing carcass.
            if action == "HARVEST" and obs.get("green") and green_c is not None:
                harvest_green_ys.append(float(green_c.get("y_frac", 0.5)))

            # 5) Human scanning turn speed when searching with no target.
            if action == "TURN" and lbl.get("reason") == "scan_for_turtles":
                mdx_abs = abs(int(inp.get("mouse_dx", 0)))
                if mdx_abs >= 40:
                    scan_steps.append(float(mdx_abs))

            prev = row

    updates: dict[str, dict] = {}

    def propose(key: str, value: float, samples: int, note: str, decimals: int = 3) -> None:
        rounded = round(float(value), decimals)
        updates[key] = {
            "before": base_config.get(key),
            "after": rounded,
            "samples": int(samples),
            "note": note,
        }

    if len(mouse_gains_x) >= 6:
        gain = _clamp(float(np.median(mouse_gains_x)), 0.25, 2.20)
        propose("mouse_gain_x", gain, len(mouse_gains_x), "медиана сдвига черепахи на сдвиг мыши", 3)

    if len(attack_widths) >= 8:
        w_val = _clamp(float(np.percentile(attack_widths, 25)), 0.11, 0.24)
        y2_val = _clamp(float(np.percentile(attack_y2s, 25)), 0.46, 0.72)
        propose("attack_width_fraction", w_val, len(attack_widths), "25-й перцентиль ширины черепахи при атаке", 3)
        propose("attack_min_y2", y2_val, len(attack_y2s), "25-й перцентиль нижней границы черепахи при атаке", 3)

    if len(lmb_intervals) >= 6:
        interval = _clamp(float(np.median(lmb_intervals)), 0.14, 0.36)
        propose("lmb_interval_seconds", interval, len(lmb_intervals), "медиана интервала между кликами ЛКМ", 3)

    if len(mmb_dxs) >= 4:
        tol_x = _clamp(float(np.percentile(mmb_dxs, 85)) + 0.03, 0.14, 0.40)
        tol_y = _clamp(float(np.percentile(mmb_dys, 85)) + 0.04, 0.16, 0.45)
        min_w = _clamp(float(np.percentile(mmb_widths, 15)), 0.015, 0.038)
        propose("mmb_aim_tolerance", tol_x, len(mmb_dxs), "85-й перцентиль смещения X при нажатии СКМ", 3)
        propose("mmb_lock_tolerance_y", tol_y, len(mmb_dys), "85-й перцентиль смещения Y при нажатии СКМ", 3)
        propose("mmb_min_width_fraction", min_w, len(mmb_widths), "15-й перцентиль размера цели при локе СКМ", 4)

    if len(harvest_green_ys) >= 4:
        stop_y = _clamp(float(np.percentile(harvest_green_ys, 25)), 0.50, 0.72)
        slow_y = _clamp(stop_y - 0.14, 0.36, stop_y - 0.08)
        propose("loot_stop_y_fraction", stop_y, len(harvest_green_ys), "дистанция остановки у туши перед нажатием F", 3)
        propose("loot_slow_y_fraction", slow_y, len(harvest_green_ys), "зона плавного торможения перед тушей", 3)

    if len(scan_steps) >= 6:
        step = int(round(_clamp(float(np.percentile(scan_steps, 75)) * 1.4, 260, 720)))
        updates["scan_step"] = {
            "before": base_config.get("scan_step"),
            "after": step,
            "samples": len(scan_steps),
            "note": "скорость обзора камеры при поиске черепах",
        }

    return {
        "sessions": len(session_records_list),
        "total_frames": total_frames,
        "action_counts": dict(action_counts),
        "hard_counts": dict(hard_counts),
        "updates": updates,
    }


def collect_hard_frames(session_dirs: list[Path], out_dir: Path | None = None) -> dict:
    """Gather all saved hard frames across sessions into training/hard_frames/ for YOLO labeling."""
    target = Path(out_dir) if out_dir is not None else (ROOT / "training" / "hard_frames")
    copied = 0
    by_reason: Counter[str] = Counter()
    manifest_rows: list[dict] = []
    for session in session_dirs:
        hdir = session / "hard_frames"
        hidx = hdir / "hard_frames.jsonl"
        if not hdir.is_dir() or not hidx.is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        for line in hidx.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                meta = json.loads(line)
            except json.JSONDecodeError:
                continue
            src = hdir / str(meta.get("file", ""))
            if not src.is_file():
                continue
            dest_name = f"{session.name}__{src.name}"
            dest = target / dest_name
            if not dest.exists():
                shutil.copy2(src, dest)
                copied += 1
            reason = str(meta.get("reason", "unknown"))
            by_reason[reason] += 1
            manifest_rows.append({**meta, "session": session.name, "copied_file": dest_name})
    summary = {
        "total_hard_frames": len(manifest_rows),
        "newly_copied": copied,
        "by_reason": dict(by_reason),
        "directory": str(target),
    }
    if manifest_rows:
        target.mkdir(parents=True, exist_ok=True)
        (target / "summary.json").write_text(
            json.dumps({**summary, "frames": manifest_rows}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return summary


def calibrate_from_demos(
    demos_dir: Path | None = None,
    sessions: list[Path] | None = None,
    config_path: Path | None = None,
    apply: bool = True,
) -> dict:
    cfg_path = Path(config_path) if config_path is not None else (ROOT / "config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    found = discover_demo_sessions(demos_dir=demos_dir, sessions=sessions)
    if not found:
        print("[!] Не найдено записанных сессий в demos/. Сначала запусти teach.cmd и поиграй 5-15 минут.")
        return {"sessions": 0, "total_frames": 0, "updates": {}}

    records_list = [load_session_records(s) for s in found]
    result = estimate_calibration(records_list, cfg)
    hard_summary = collect_hard_frames(found)
    result["hard_frames"] = hard_summary

    print("=" * 64)
    print(f"  АВТОКАЛИБРОВКА ПО ИГРЕ ({result['sessions']} сессий, {result['total_frames']} кадров)")
    print("=" * 64)
    if result["updates"]:
        for key, info in result["updates"].items():
            print(f"  {key:26s}: {info['before']} -> {info['after']}  (примеров: {info['samples']}, {info['note']})")
    else:
        print("  [i] Пока недостаточно примеров для автокалибровки параметров — поиграй ещё немного в teach.cmd.")

    if hard_summary["total_hard_frames"] > 0:
        print()
        print(f"  [i] Собрано трудных кадров для дообучения YOLO: {hard_summary['total_hard_frames']} "
              f"({hard_summary['by_reason']})")
        print(f"      Папка: {hard_summary['directory']}")

    if apply and result["updates"]:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = cfg_path.with_name(f"{cfg_path.name}.bak-demo-{stamp}")
        shutil.copy2(cfg_path, backup)
        for key, info in result["updates"].items():
            cfg[key] = info["after"]
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        result["backup"] = str(backup)
        print()
        print(f"  [+] Настройки сохранены в {cfg_path.name} (резервная копия: {backup.name}).")
        print("  [i] Перед --control запусти check.cmd, чтобы обновить отпечаток config.json.")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Калибровка config.json по записанным демонстрациям игры.")
    parser.add_argument("sessions", nargs="*", type=Path, help="Конкретные папки сессий (по умолчанию все в demos/)")
    parser.add_argument("--demos-dir", type=Path, default=None, help="Корневая папка демонстраций (по умолчанию demos/)")
    parser.add_argument("--dry-run", action="store_true", help="Только показать расчёт, не менять config.json")
    args = parser.parse_args()
    calibrate_from_demos(demos_dir=args.demos_dir, sessions=args.sessions or None, apply=not args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
