"""Train & permanently save the behavioral policy (models/policy.npz + models/policy.pt) from your demos.

Combines:
  - passive teaching demos recorded via teach.cmd (demos/demo-*/)
  - live human corrections recorded via farm_learned.cmd / --learn-live (demos/live-*/)
    with 3x DAgger sample upweighting so your manual fixes stick immediately!
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from demo_schema import ACTION_TO_ID, DEFAULT_HISTORY_LEN, FeatureExtractor
from learn_from_demo import calibrate_from_demos, discover_demo_sessions, load_session_records
from policy_model import PolicyModel, fit_policy
from vision import ROOT


def build_training_arrays(
    session_records_list: list[list[dict]],
    *,
    history_len: int = DEFAULT_HISTORY_LEN,
    correction_weight: float = 3.0,
    max_consecutive_idle: int = 6,
) -> tuple[dict[str, np.ndarray], dict]:
    """Convert raw session JSONL rows into aligned temporal feature & target arrays."""
    xs: list[np.ndarray] = []
    y_acts: list[int] = []
    y_mice: list[tuple[float, float]] = []
    m_masks: list[float] = []
    y_holds: list[float] = []
    s_weights: list[float] = []
    source_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    skipped_menu = 0
    skipped_afk_idle = 0

    for records in session_records_list:
        fe = FeatureExtractor(history_len=history_len)
        idle_streak = 0
        for row in records:
            obs = row.get("obs") or {}
            lbl = row.get("label") or {}
            t = float(row.get("t", 0.0))

            # Menus are handled deterministically by Controller.menu_step -> exclude from NN.
            if obs.get("equipment") or obs.get("knife_list"):
                fe.reset()
                idle_streak = 0
                skipped_menu += 1
                continue

            action_name = str(lbl.get("action", "IDLE"))
            action_id = ACTION_TO_ID.get(action_name, ACTION_TO_ID["IDLE"])

            # Always advance temporal history so velocities stay accurate,
            # then decide whether to keep this sample in training.
            feat = fe.step(obs, t)
            fe.notify_action(action_id)

            if action_name == "IDLE" and not obs.get("busy"):
                idle_streak += 1
                if idle_streak > max_consecutive_idle:
                    skipped_afk_idle += 1
                    continue
            else:
                idle_streak = 0

            source = str(row.get("source", "demo"))
            weight = float(correction_weight) if source == "correction" else 1.0
            dx_n = float(lbl.get("mouse_dx_norm", 0.0))
            dy_n = float(lbl.get("mouse_dy_norm", 0.0))
            has_mouse = bool(lbl.get("has_mouse_move", False)) or action_name == "TURN"
            keep_held = 1.0 if lbl.get("keep_held") else 0.0

            xs.append(feat)
            y_acts.append(action_id)
            y_mice.append((dx_n, dy_n))
            m_masks.append(1.0 if has_mouse else 0.0)
            y_holds.append(keep_held)
            s_weights.append(weight)
            source_counts[source] += 1
            action_counts[action_name] += 1

    if not xs:
        empty = np.zeros((0, FeatureExtractor(history_len).feature_dim), dtype=np.float32)
        return (
            {
                "x": empty,
                "y_act": np.zeros((0,), dtype=np.int64),
                "y_mouse": np.zeros((0, 2), dtype=np.float32),
                "mouse_mask": np.zeros((0,), dtype=np.float32),
                "y_hold": np.zeros((0,), dtype=np.float32),
                "sample_weights": np.zeros((0,), dtype=np.float32),
            },
            {
                "source_counts": dict(source_counts),
                "action_counts": dict(action_counts),
                "skipped_menu": skipped_menu,
                "skipped_afk_idle": skipped_afk_idle,
            },
        )

    arrays = {
        "x": np.stack(xs, axis=0).astype(np.float32),
        "y_act": np.asarray(y_acts, dtype=np.int64),
        "y_mouse": np.asarray(y_mice, dtype=np.float32),
        "mouse_mask": np.asarray(m_masks, dtype=np.float32),
        "y_hold": np.asarray(y_holds, dtype=np.float32),
        "sample_weights": np.asarray(s_weights, dtype=np.float32),
    }
    stats = {
        "source_counts": dict(source_counts),
        "action_counts": dict(action_counts),
        "skipped_menu": skipped_menu,
        "skipped_afk_idle": skipped_afk_idle,
    }
    return arrays, stats


def train_from_demos(
    demos_dir: Path | None = None,
    sessions: list[Path] | None = None,
    output_npz: Path | None = None,
    output_pt: Path | None = None,
    *,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2e-3,
    history_len: int = DEFAULT_HISTORY_LEN,
    correction_weight: float = 3.0,
    prefer_torch: bool = True,
) -> tuple[PolicyModel | None, dict]:
    found = discover_demo_sessions(demos_dir=demos_dir, sessions=sessions)
    if not found:
        print("[!] Нет записанных демонстраций в demos/. Сначала запусти teach.cmd и поиграй 10-20 минут.")
        return None, {"error": "no_demos"}

    records_list = [load_session_records(s) for s in found]
    arrays, prep_stats = build_training_arrays(
        records_list,
        history_len=history_len,
        correction_weight=correction_weight,
    )
    n_samples = len(arrays["x"])
    if n_samples < 20:
        print(f"[!] Слишком мало обучающих кадров ({n_samples} < 20). Поиграй чуть дольше в teach.cmd.")
        return None, {"error": "too_few_samples", "samples": n_samples}

    extra_meta = {
        "sessions_used": [s.name for s in found],
        "session_count": len(found),
        "source_counts": prep_stats["source_counts"],
        "action_counts": prep_stats["action_counts"],
        "correction_weight": float(correction_weight),
    }
    model, metrics = fit_policy(
        arrays["x"],
        arrays["y_act"],
        arrays["y_mouse"],
        arrays["mouse_mask"],
        arrays["y_hold"],
        arrays["sample_weights"],
        history_len=history_len,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        prefer_torch=prefer_torch,
        extra_meta=extra_meta,
    )

    npz_path = Path(output_npz) if output_npz is not None else (ROOT / "models" / "policy.npz")
    pt_path = Path(output_pt) if output_pt is not None else (ROOT / "models" / "policy.pt")
    if npz_path.is_file():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = npz_path.with_name(f"policy-{stamp}.npz")
        shutil.copy2(npz_path, backup)
    model.save(npz_path, pt_path=pt_path)

    tr = metrics["train"]
    va = metrics["val"]
    print("=" * 64)
    print(f"  ОБУЧЕНИЕ ПОЛИТИКИ ЗАВЕРШЕНО ({metrics['backend']})")
    print("=" * 64)
    print(f"  Сессий использовано : {len(found)}")
    print(f"  Кадров (источники)  : {prep_stats['source_counts']}")
    print(f"  Train точность      : {tr['accuracy']*100:.1f}%  | macro-F1: {tr['macro_f1']:.3f}  | мышь MAE: {tr['mouse_mae_px']:.1f} px")
    print(f"  Val   точность      : {va['accuracy']*100:.1f}%  | macro-F1: {va['macro_f1']:.3f}  | мышь MAE: {va['mouse_mae_px']:.1f} px")
    if va.get("per_action"):
        print("  Качество по действиям (val):")
        for name, st in va["per_action"].items():
            print(f"    {name:10s}: F1={st['f1']:.2f} (prec={st['precision']:.2f}, rec={st['recall']:.2f}, n={st['support']})")
    print(f"  [+] Модель сохранена: {npz_path} (+ {npz_path.with_suffix('.json')})")
    if pt_path.is_file():
        print(f"  [+] PyTorch чекпоинт: {pt_path}")
    print("  [i] Теперь запускай farm_learned.cmd — бот будет играть так, как ты его научил!")
    return model, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Обучить нейронную политику бота по вашим записям из demos/.")
    parser.add_argument("sessions", nargs="*", type=Path, help="Конкретные сессии (по умолчанию все в demos/)")
    parser.add_argument("--demos-dir", type=Path, default=None, help="Корневая папка демо (по умолчанию demos/)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--correction-weight", type=float, default=3.0,
                        help="Вес живых исправлений (DAgger) относительно обычных записей")
    parser.add_argument("--calibrate", action="store_true",
                        help="Также откалибровать config.json перед обучением политики")
    args = parser.parse_args()

    if args.calibrate:
        calibrate_from_demos(demos_dir=args.demos_dir, sessions=args.sessions or None, apply=True)

    model, _ = train_from_demos(
        demos_dir=args.demos_dir,
        sessions=args.sessions or None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        correction_weight=args.correction_weight,
    )
    return 0 if model is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
