"""Fixed labelled marker benchmark. Never adjusts weights or thresholds."""
import argparse
import hashlib
import json
import math
import time
from collections import defaultdict

import cv2
import numpy as np
from marker_model import MarkerDetector
from screen_state import ScreenRecognizer
from vision import ROOT, crop, edges, normalize, read_image, write_image


def match_points(predicted, expected, tolerance=7):
    unmatched = set(range(len(expected)))
    tp = 0
    for point in predicted:
        closest = min(unmatched, key=lambda index: math.dist(point, expected[index]), default=None)
        if closest is not None and math.dist(point, expected[closest]) <= tolerance:
            unmatched.remove(closest)
            tp += 1
    return {"tp": tp, "fp": len(predicted)-tp, "fn": len(unmatched)}


def evaluate(split="all"):
    cv2.setNumThreads(2)
    labels = json.loads((ROOT/"marker_annotations.json").read_text("utf-8"))
    detector = MarkerDetector()
    screen = ScreenRecognizer([read_image(path) for path in sorted((ROOT/"assets").glob("compass-center*.png"))])
    legacy = edges(read_image(ROOT/"assets/target_lock-16.png"))
    rows = []
    totals = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "old_tp": 0, "old_fp": 0, "old_fn": 0})
    elapsed = []
    out = ROOT/"diagnostics/marker-evaluation"
    out.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(labels["images"]):
        if split != "all" and row["split"] != split:
            continue
        image = normalize(read_image(ROOT/row["file"]))
        world = screen.observe(image).world_visible
        start = time.perf_counter()
        hits = detector.detect(image) if world else []
        elapsed.append((time.perf_counter()-start)*1000)
        search = crop(edges(image), [.10, .12, .90, .75])
        match = cv2.matchTemplate(search, legacy, cv2.TM_CCOEFF_NORMED)
        _, score, _, point = cv2.minMaxLoc(match)
        old = [(point[0]+round(.1*1280)+legacy.shape[1]/2,
                point[1]+round(.12*720)+legacy.shape[0]/2)] if score >= .72 and world else []
        metrics = match_points([hit.center for hit in hits], row["centers"])
        baseline = match_points(old, row["centers"])
        for name in ("tp", "fp", "fn"):
            totals[row["split"]][name] += metrics[name]
            totals[row["split"]]["old_"+name] += baseline[name]
        for center in row["centers"]:
            cv2.circle(image, tuple(center), 12, (0, 255, 0), 1)
        for hit in hits:
            cv2.circle(image, tuple(round(value) for value in hit.center), 9, (255, 0, 255), 1)
        write_image(out/f"sample-{index:02d}.jpg", image)
        rows.append({"file": row["file"], "split": row["split"], "expected": row["centers"],
                     "predicted": [{"center": hit.center, "score": hit.score} for hit in hits],
                     "metrics": metrics, "baseline": baseline, "world_visible": world})
        print(row["split"], row["file"], metrics, "old", baseline, flush=True)
    for values in totals.values():
        values["precision"] = values["tp"]/(values["tp"]+values["fp"]) if values["tp"]+values["fp"] else 0
        values["recall"] = values["tp"]/(values["tp"]+values["fn"]) if values["tp"]+values["fn"] else 1
    report = {
        "splits": dict(totals), "latency_ms_median": float(np.median(elapsed)),
        "model_sha256": hashlib.sha256(detector.path.read_bytes()).hexdigest(),
        "limits": "Small related-source bootstrap benchmark, not a guarantee of live farming.",
        "input_enabled": False, "results": rows,
    }
    (out/"report.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    evaluate(parser.parse_args().split)
