"""Evidence: the effect of float32 (upstream) against float64 (skellytracker) in the unprojection alone.

Usage: python decisions/scripts/<this file> <root of the ONNX files> <work>
<work>/parity-detect and <work>/parity-pose hold the files of `host.py`: `images.npz`, `raw-<size>.npz` and `decoded-<size>.npz`.
The two sides get the same rows of the ONNX files, so the export error is not in the numbers. One side is the final value of
the upstream postprocessing. The other side is the unprojection and the clamp of skellytracker. It runs no model.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
from skellytracker.core.detectors.processing.post.object_decode import clamp
from skellytracker.core.detectors.processing.post.unprojection import unproject_points
from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
from skellytracker.core.model_spec.loader import load_sidecar

sys.path.insert(0, str(Path(__file__).parents[2]))
MIN_SCORE = np.float32(0.25)
root, work = Path(sys.argv[1]), Path(sys.argv[2])


def upstream_formula(xy: np.ndarray, values: dict, width: int, height: int) -> np.ndarray:
    """`scale_boxes` and `scale_coords` of the upstream library, in float32."""
    moved = xy - np.float32([values["left"], values["top"]])
    return (moved / np.float32([values["n_w"] / width, values["n_h"] / height])).clip(0, np.float32([width, height]))


for name in ("detect", "pose"):
    family = importlib.import_module(f"ultralytics_exporter.families.yolo26_{name}")
    sidecar = load_sidecar(root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml", root)
    folder = work / f"parity-{name}"
    with np.load(folder / "images.npz") as file:
        shapes = {key: file[key].shape[:2] for key in file.files}
    found = {}
    for size in "nsmlx":
        with np.load(folder / f"raw-{size}.npz") as raw, np.load(folder / f"decoded-{size}.npz") as decoded:
            for precision in ("fp32", "fp16"):
                for key, (height, width) in shapes.items():
                    rows = raw[f"{key}__raw_{precision}"]
                    rows, final = rows[rows[:, 4] > MIN_SCORE], decoded[f"{key}__onnx_final_{precision}"]
                    assert np.array_equal(rows[:, 4], final[:, 4])
                    geometry = resize_geometry(sidecar.input.resize, sidecar.sizes[size].input.resize.target_size, width, height)
                    parts = {"boxes": (rows[:, :4].reshape(-1, 2), final[:, :4].reshape(-1, 2))}
                    if name == "pose":
                        parts["keypoints"] = tuple(side[:, 6:].reshape(-1, 3)[:, :2] for side in (rows, final))
                    for kind, (model, source) in parts.items():
                        here = clamp(unproject_points(model, "pixel", geometry), width, height)
                        off = np.abs(here - source.astype(np.float64))
                        scale = np.array([geometry.values["n_w"] / width, geometry.values["n_h"] / height])
                        item = found.setdefault(kind, {"inputs": set(), "source": (0.0,), "model": 0.0, "differ": 0, "control": 0, "all": 0})
                        if off.any():
                            item["inputs"].add(key)
                        item["source"] = max(item["source"], (float(off.max(initial=0)), size, precision, key, f"{width} x {height}"))
                        item["model"] = max(item["model"], float((off * scale).max(initial=0)))
                        item["differ"] += int((off > 0).sum())
                        item["control"] += int((upstream_formula(model, geometry.values, width, height) == source).sum())
                        item["all"] += off.size
    for kind, item in found.items():
        print(f"{family.MODEL_ID} {kind}: {len(item['inputs'])} of {len(shapes)} inputs {sorted(item['inputs'])}")
        print(f"  largest: {item['source'][0]:.7f} source px {item['source'][1:]}, {item['model']:.7f} model-input px")
        print(f"  coordinates that differ: {item['differ']} of {item['all']}; the float32 formula gives the upstream bits for {item['control']}")
