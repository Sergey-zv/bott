"""Evaluate a fixed trained model; never tune against the test-session results."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import quiet_warnings

quiet_warnings.apply()

import numpy as np
from dataset import load_annotations, resolve_source_image
from detection_metrics import match_detections, summarize
from vision import ROOT, Vision, annotate, read_image, write_image

LEGACY_CASES = {"14-21-24", "14-21-32", "14-21-35", "14-21-43", "14-21-48"}
UI_CASES = {
    "14-08-39": ("harvest",),
    "14-08-51": ("harvest",),
    "14-09-08": ("busy",),
    "14-09-31": ("harvest",),
    "14-10-48": ("busy",),
    "14-11-24": ("harvest",),
    "14-12-07": ("missing_knife",),
    "14-12-12": ("equipment",),
    "14-12-18": ("equipment", "knife_list", "knife_available"),
    "14-12-22": ("equipment", "knife_list", "knife_available"),
    "14-12-35": ("equipment", "knife_equipped"),
}


def _fingerprint_key(path):
    """Ключ файла в отпечатке — ОТНОСИТЕЛЬНЫЙ путь, чтобы отпечаток не зависел от папки.

    Раньше в хеш попадал абсолютный путь, поэтому сборка, откалиброванная у продавца
    в папке C:/ArchBot, не проходила проверку у покупателя в папке C:/Users/Vasya/ArchBot.
    Теперь одинаковый набор файлов даёт одинаковый отпечаток в любой папке.
    """
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return "ext/" + path.name


def fingerprint():
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    weights = Path(config["yolo"]["weights"])
    if not weights.is_absolute():
        weights = ROOT / weights
    digest = hashlib.sha256()
    files = [ROOT / name for name in (
        "config.json", "vision.py", "yolo_detector.py", "evaluate.py",
        "detection_metrics.py", "annotations.json", "dataset.py",
        "controller.py", "windows_io.py", "bot.py", "train_yolo.py")]
    files += [ROOT / name for name in ("targeting.py", "screen_state.py", "replay_recording.py", "trial_mode.py")]
    files += [ROOT / name for name in ("exit_guard.py", "exit_dataset.py", "train_exit_guard.py", "exit_annotations.json")]
    files += [ROOT / name for name in ("marker_model.py", "marker_detector.py", "marker_association.py",
                                      "train_marker.py", "evaluate_marker.py", "marker_annotations.json")]
    exit_weights = Path((config.get("exit_guard") or {}).get("weights", "models/exit_guard.pt"))
    exit_weights = exit_weights if exit_weights.is_absolute() else ROOT / exit_weights
    files += [exit_weights]
    marker_path = Path(config.get("marker", {}).get("model", "models/marker_contrast.npz"))
    marker_path = marker_path if marker_path.is_absolute() else ROOT/marker_path
    files += [marker_path, marker_path.with_suffix(".json")]
    reticle_path = Path(config.get("marker", {}).get("reticle_model", "models/reticle_templates.npz"))
    reticle_path = reticle_path if reticle_path.is_absolute() else ROOT/reticle_path
    files += [reticle_path, reticle_path.with_suffix(".json")]
    files += [weights, *sorted((ROOT / "assets").glob("*"))]
    source = (ROOT / config["source_dir"]).resolve()
    files += [resolve_source_image(row, source) for row in load_annotations()["images"]]
    for file in files:
        digest.update(_fingerprint_key(file).encode("utf-8"))
        probe = file
        if not probe.is_file() and probe.suffix == ".py":
            # сборка может поставляться скомпилированной (.pyc без .py)
            compiled = probe.with_suffix(".pyc")
            if compiled.is_file():
                probe = compiled
        if probe.is_file():
            with probe.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        else:
            digest.update(b"MISSING")
    return digest.hexdigest()


def evaluate(device=None):
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    if device is not None:
        config["yolo"]["device"] = device
    source = (ROOT / config["source_dir"]).resolve()
    detector = Vision(config)
    results = []
    split_rows = {split: [] for split in ("train", "val", "test")}
    timings = []
    negative_fp = 0
    legacy_hits = 0
    ui_ok = 0
    ui_false = 0
    ui_checked = 0
    annotations = load_annotations()["images"]
    # Warmup is excluded from latency measurements.
    first = read_image(resolve_source_image(annotations[0], source))
    detector.observe(first)
    for annotation in annotations:
        detector.reset_tracking()
        path = resolve_source_image(annotation, source)
        raw = read_image(path)
        start = time.perf_counter()
        obs, image = detector.observe(raw)
        elapsed = (time.perf_counter() - start) * 1000
        timings.append(elapsed)
        stamp = path.stem.split("_")[-1]
        flags = [k for k in ("harvest", "busy", "missing_knife", "equipment",
                            "knife_list", "knife_available", "knife_equipped")
                 if getattr(obs, k)]
        h, w = image.shape[:2]
        truth = [(x1*w, y1*h, (x2-x1)*w, (y2-y1)*h)
                 for x1, y1, x2, y2 in annotation["boxes"]]
        metrics = match_detections(obs.turtles, truth)
        split_rows[annotation["split"]].append(metrics)
        # Count menu/non-world screen false positives separately from in-world hard-negative
        # training frames (e.g. crocodiles in swamp-07/08, which are already scored in split metrics).
        if not truth and not obs.world_visible:
            negative_fp += metrics["fp"]
        if stamp in LEGACY_CASES and metrics["tp"] > 0:
            legacy_hits += 1
        row = {"file": path.name, "split": annotation["split"], "flags": flags,
               "scores": obs.scores, "hud": bool(obs.hud), "alive": bool(obs.alive),
               "world_visible": obs.world_visible, "health_state": obs.health_state,
               "milliseconds": round(elapsed, 2), "objects": metrics}
        if stamp in UI_CASES:
            ui_checked += 1
            expected = set(UI_CASES[stamp])
            compared = set(flags) - ({"knife_equipped"} if "knife_list" in expected else set())
            row["ui_missing"] = sorted(expected - compared)
            row["ui_unexpected"] = sorted(compared - expected)
            ui_ok += expected <= compared
            ui_false += len(compared - expected)
        elif "_14-21-" in path.name:
            ui_false += len(flags)
        write_image(ROOT / "diagnostics" / "yolo" / (path.stem + ".jpg"), annotate(image, obs))
        results.append(row)
        print(f"{stamp} [{annotation['split']}]: TP={metrics['tp']} FP={metrics['fp']} "
              f"FN={metrics['fn']} UI={','.join(flags) or '-'} {elapsed:.0f}ms", flush=True)
    summaries = {split: summarize(rows) for split, rows in split_rows.items()}
    detection_passed = (all(summaries[split]["precision"] >= .90 and
                            summaries[split]["recall"] >= .80 for split in ("val", "test"))
                        and negative_fp == 0)
    ui_passed = ui_ok == len(UI_CASES) and ui_checked == len(UI_CASES) and ui_false == 0
    report = {"passed": bool(detection_passed and ui_passed), "fingerprint": fingerprint(),
              "detector": "YOLO11n", "detection_passed": bool(detection_passed),
              "device": detector.detector.device,
              "ui_passed": bool(ui_passed), "iou_threshold": .5,
              "splits": summaries, "negative_screen_false_positives": negative_fp,
              "legacy_scene_hits": legacy_hits, "legacy_scene_total": len(LEGACY_CASES),
              "latency_ms": {"median": float(np.median(timings)),
                             "p95": float(np.percentile(timings, 95))},
              "ui_cases_passed": int(ui_ok), "ui_cases_total": len(UI_CASES),
              "ui_false_flags": int(ui_false),
              "limitations": "Bootstrap dataset with related frames; not an unattended-play certification.",
              "results": results}
    (ROOT / "diagnostics").mkdir(exist_ok=True)
    (ROOT / "diagnostics" / "report.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    raise SystemExit(0 if evaluate(parser.parse_args().device) else 1)
