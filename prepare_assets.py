"""Reproducible manual crops from the user's screenshots, never modifies them."""
import argparse
import json
from pathlib import Path

from vision import ROOT, crop, normalize, read_image, write_image

# Coordinates are fractions of the original 16:9 image.
SPECS = [
    ("turtle", "14-21-21", [.485, .24, .615, .43]),
    ("turtle", "14-21-28", [.357, .271, .466, .475]),
    ("turtle", "14-21-52", [.642, .378, .764, .587]),
    ("turtle", "14-21-52", [.588, .191, .651, .308]),
    ("turtle", "14-08-51", [.236, .258, .347, .438]),
    ("turtle", "14-09-31", [.387, .176, .446, .278]),
    ("turtle", "14-08-46", [.671, .381, .763, .556]),
    ("turtle", "14-12-07", [.626, .139, .690, .238]),
    ("harvest", "14-08-39", [.501, .65, .597, .675]),
    ("harvest", "14-08-51", [.338, .706, .432, .732]),
    ("busy", "14-09-08", [.546, .767, .590, .791]),
    ("missing_knife", "14-12-07", [.540, .761, .698, .782]),
    ("equipment", "14-12-12", [.083, .055, .154, .083]),
    ("knife_list", "14-12-18", [.054, .12, .194, .144]),
    ("knife_available", "14-12-18", [.064, .16, .089, .215]),
    ("knife_equipped", "14-12-35", [.212, .458, .235, .506]),
    ("target_lock", "14-21-28", [.409, .342, .426, .369])
]


def prepare(source):
    assets = ROOT / "assets"
    manifest = []
    for index, (kind, stamp, box) in enumerate(SPECS):
        path = source / f"2026-11-15_{stamp}.png"
        frame = normalize(read_image(path))
        name = f"{kind}-{index}.png"
        write_image(assets / name, crop(frame, box))
        item = {"kind": kind, "file": name, "source": path.name, "box": box}
        if kind == "knife_equipped":
            item["region"] = [.202, .44, .245, .52]
        elif kind == "knife_available":
            # Не только ПЕРВЫЙ слот: список ножей рисуется сеткой, и выбранный предмет
            # подсвечивается рамкой (его иконка даёт более низкий балл). Раньше регион
            # был узким [.055, .145, .10, .23] — при малейшем сдвиге/масштабе UI нож
            # переставал находиться, и бот ошибочно писал «No spare hunting knives».
            item["region"] = [.045, .12, .30, .62]
            item["scales"] = [0.95, 1.0, 1.05]
            item["threshold"] = 0.62
        elif kind in ("equipment", "knife_list"):
            item["region"] = [0.03, 0.03, 0.40, 0.62]
        elif kind == "target_lock":
            item["region"] = [.10, .12, .90, .75]
        elif kind == "missing_knife":
            item["region"] = [0.25, 0.45, 0.88, 0.87]
        elif kind != "turtle":
            item["region"] = [0.25, 0.30, 0.85, 0.85]
        manifest.append(item)
    (assets / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    reference = normalize(read_image(source / "2026-11-15_14-08-39.png"))
    write_image(assets / "compass-center.png", crop(reference, [.489, .091, .511, .118]))
    for index, stamp in enumerate(("14-09-01", "14-11-24", "14-10-48"), 1):
        reference = normalize(read_image(source / f"2026-11-15_{stamp}.png"))
        write_image(assets / f"compass-center-{index}.png", crop(reference, [.489, .091, .511, .118]))
    print(f"Prepared {len(manifest)} templates in {assets}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT.parent / "fotoarc")
    prepare(parser.parse_args().source)
