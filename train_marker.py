"""Learn a background-suppressed marker prototype; never use validation/test pixels."""
import hashlib
import json

import cv2
import numpy as np
from marker_model import ROOT, highpass
from vision import normalize, read_image


def train():
    annotations = json.loads((ROOT/"marker_annotations.json").read_text("utf-8"))
    patches = []
    sources = []
    for row in annotations["images"]:
        if row["split"] != "train" or not row["centers"]:
            continue
        image = normalize(read_image(ROOT/row["file"]))
        contrast = highpass(image)
        for x, y in row["centers"]:
            patch = cv2.getRectSubPix(contrast, (23, 23), (float(x), float(y)))
            patches.append(patch/max(1, float(patch.std())))
        sources.append(row["file"])
    if len(patches) < 3:
        raise ValueError("At least three reviewed training markers are required")
    # Shared UI strokes reinforce each other; unrelated shell patterns average out.
    template = np.mean(patches, axis=0).astype(np.float32)
    path = ROOT/"models/marker_contrast.npz"
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, template=template)
    info = {
        "type": "masked-highpass-UI-consensus", "correlation_threshold": .4,
        "training_markers": len(patches), "training_sources": sources,
        "test_images_used_for_training": False,
        "annotations_sha256": hashlib.sha256((ROOT/"marker_annotations.json").read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "limitations": "Small bootstrap set; correlation is not a probability. Requires temporal and turtle checks."
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=2), "utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    train()
