"""Replay saved images and propose actions without ever importing an input executor."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
from controller import Controller
from targeting import eligible, select_target
from vision import ROOT, Vision, annotate, read_image, write_image


def replay(session, device="cpu", sample_every=10):
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    config = json.loads((ROOT / "config.json").read_text("utf-8"))
    config["yolo"]["device"] = device
    session = Path(session).resolve()
    records = [json.loads(line) for line in (session / "frames.jsonl").read_text("utf-8").splitlines()]
    if not records:
        raise ValueError("Recording is empty")
    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    detector = Vision(config)
    controller = Controller(config)
    out = ROOT / "diagnostics" / f"replay-{session.name}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = Counter()
    health = Counter()
    stops = []
    previous_time = None
    origin = datetime.fromisoformat(records[0]["captured_at"]).timestamp()
    for index, record in enumerate(records, 1):
        name = record["file"]
        if Path(name).name != name:
            raise ValueError("Unsafe recording image path")
        now = datetime.fromisoformat(record["captured_at"]).timestamp() - origin
        if previous_time is not None:
            if now < previous_time:
                raise ValueError("Recording timestamps went backwards")
            if now-previous_time > config["targeting"]["memory_seconds"]:
                detector.reset_tracking()
                controller = Controller(config)
                counts["gap_resets"] += 1
        previous_time = now
        observation, image = detector.observe(read_image(session / name), now=now)
        health[observation.health_state] += 1
        counts["frames"] += 1
        counts["world_visible"] += observation.world_visible
        counts["frames_with_detections"] += bool(observation.turtles)
        counts["frames_with_target"] += observation.turtle is not None
        counts["pending_frames"] += observation.target_pending
        counts["marker_candidate_frames"] += bool(observation.markers)
        counts["confirmed_marker_frames"] += observation.marker_confirmed
        counts["target_lock_frames"] += observation.target_lock
        counts["roi_recovery_frames"] += observation.marker_roi_attempted
        counts["hidden_health_world_frames"] += (
            observation.world_visible and observation.health_state == "hidden")
        candidates = [candidate for candidate in observation.turtles if eligible(candidate, 1280, 720)]
        counts["detections_all_filtered_by_geometry"] += bool(observation.turtles) and not candidates
        previous_state = controller.state
        action = controller.step(observation, now)
        if controller.state == "STOPPED" and previous_state != "STOPPED":
            stops.append({"frame": index, "reason": controller.reason})
        # These are proposals only; deliberately no SafeInput dependency or execute() call.
        motion = action.kind in ("hold", "move")
        safe_world = (observation.world_visible and observation.health_state in ("healthy", "hidden")
                      and not observation.equipment and not observation.knife_list)
        has_carcass_glow = bool(observation.green and observation.green_center is not None)
        unsafe = motion and (not safe_world or (observation.target_pending and not has_carcass_glow))
        counts["unsafe_motion_proposals"] += bool(unsafe)
        if unsafe:
            raise AssertionError(f"Unsafe action proposal at frame {index}: {action}")
        ranked = select_target(observation.turtles, 1280, 720)
        row = {
            "frame": index, "file": name, "seconds": round(now, 3),
            "detections": [{"box": candidate.box, "confidence": candidate.score}
                           for candidate in observation.turtles],
            "selected_box": observation.turtle.box if observation.turtle else None,
            "ranked_without_history_box": ranked.box if ranked else None,
            "target_id": observation.target_id, "pending": observation.target_pending,
            "missing_for": observation.target_missing_for,
            "world_visible": observation.world_visible,
            "health_state": observation.health_state,
            "health_fraction": observation.health_fraction,
            "compass_score": observation.scores.get("compass"),
            "target_lock": observation.target_lock,
            "markers": [{"center": marker.center, "score": marker.score}
                        for marker in observation.markers],
            "marker_reason": observation.marker_reason,
            "marker_streak": observation.marker_streak,
            "proposed_action": action.kind, "proposed_value": action.value,
            "proposed_steer": action.steer, "proposed_keep_held": action.keep_held,
            "controller_state": controller.state,
        }
        rows.append(row)
        if index % sample_every == 1 or index == len(records):
            write_image(out / "samples" / name, annotate(image, observation))
        if index % 50 == 0:
            print(f"Replay {index}/{len(records)}", flush=True)
    weights = Path(config["yolo"]["weights"])
    if not weights.is_absolute():
        weights = ROOT / weights
    summary = {
        "session": session.name, "counts": dict(counts), "health_states": dict(health),
        "simulation_stops": stops, "input_enabled": False,
        "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "limitations": "Unlabelled recording; no detection accuracy claimed. Controller motion was not executed.",
    }
    report = {"summary": summary, "frames": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2), "utf-8")
    print(json.dumps(summary, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-every", type=int, default=10)
    args = parser.parse_args()
    replay(args.session, args.device, args.sample_every)
