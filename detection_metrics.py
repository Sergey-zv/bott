"""One-to-one detection matching, independent of controller target exclusions."""


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax+aw, bx+bw) - max(ax, bx)) * max(0, min(ay+ah, by+bh) - max(ay, by))
    union = aw*ah + bw*bh - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(predictions, truth, threshold=.5):
    if not 0 < threshold <= 1:
        raise ValueError("Matching IoU threshold must be in (0, 1]")
    unmatched = set(range(len(truth)))
    matches = []
    false_positives = []
    for prediction in sorted(predictions, key=lambda detection: detection.score, reverse=True):
        best = max(unmatched, key=lambda index: iou(prediction.box, truth[index]), default=None)
        if best is not None and iou(prediction.box, truth[best]) >= threshold:
            matches.append({"truth": best, "box": prediction.box,
                            "iou": iou(prediction.box, truth[best]), "confidence": prediction.score})
            unmatched.remove(best)
        else:
            false_positives.append(prediction.box)
    return {"tp": len(matches), "fp": len(false_positives), "fn": len(unmatched),
            "matches": matches, "false_positives": false_positives,
            "missed_truth": sorted(unmatched)}


def summarize(rows):
    tp = sum(row["tp"] for row in rows)
    fp = sum(row["fp"] for row in rows)
    fn = sum(row["fn"] for row in rows)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp/(tp+fp) if tp+fp else (0.0 if fn else 1.0),
            "recall": tp/(tp+fn) if tp+fn else 1.0}
