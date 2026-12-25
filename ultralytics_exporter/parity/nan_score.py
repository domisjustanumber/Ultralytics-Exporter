"""The score filter of the detect family on rows that no real image gives: a score that is NaN.

Both sides take the same crafted output of the graph: the upstream predictor, and the decode of skellytracker
with the sidecar of the exporter. The source image has the size of the model input, so the boxes do not change,
and the results must be equal bit for bit. Run it from the root of the repo:

    uv run --project export-env --no-sync python -m ultralytics_exporter.parity.nan_score upstream --work temp/parity
    uv run python -m ultralytics_exporter.parity.nan_score host --work temp/parity --root exports
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SIDE = 640
MIN_SCORE = 0.25
NAN = float("nan")
ROWS = np.array(
    [
        [0, 0, 8, 8, NAN, 0],
        [10, 0, 18, 8, 0.875, 0],
        [20, 0, 28, 8, NAN, 1],
        [30, 0, 38, 8, np.nextafter(np.float32(MIN_SCORE), np.float32(1)), 1],
        [40, 0, 48, 8, MIN_SCORE, 1],
        [50, 0, 58, 8, NAN, 79],
    ],
    np.float32,
)


def upstream(work: Path) -> np.ndarray:
    config = (work / "ultralytics-config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config))
    import torch
    from ultralytics.models.yolo.detect import DetectionPredictor

    predictor = DetectionPredictor(overrides={"task": "detect", "conf": MIN_SCORE, "max_det": 300, "device": "cpu"})
    # `postprocess` reads only these values of the model and of the batch.
    predictor.model = SimpleNamespace(end2end=True, names={i: str(i) for i in range(80)})
    predictor.batch = (["crafted"],)
    image = np.zeros((SIDE, SIDE, 3), np.uint8)
    result = predictor.postprocess(torch.from_numpy(ROWS[None].copy()), torch.zeros(1, 3, SIDE, SIDE), [image])[0]
    return result.boxes.data.numpy()


def host(root: Path) -> np.ndarray:
    from skellytracker.core.detectors.generic.object_detector import decode_objects
    from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
    from skellytracker.core.model_spec.loader import load_sidecar

    from ultralytics_exporter.families import yolo26_detect as family

    sidecar = load_sidecar(root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml", root)
    geometry = resize_geometry(sidecar.input.resize, [SIDE, SIDE], SIDE, SIDE)
    found = decode_objects({sidecar.outputs[0].name: ROWS[None]}, sidecar, sidecar.object.decode, [geometry])[0]
    return np.column_stack([found.boxes, found.scores, found.class_indices]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["upstream", "host"])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("exports"))
    args = parser.parse_args()
    path = args.work / "nan-score.npz"
    if args.side == "upstream":
        rows = upstream(args.work)
        np.savez(path, input=ROWS, rows=rows)
        print(f"upstream keeps {rows.tolist()}")
        return
    with np.load(path) as file:
        if file["input"].tobytes() != ROWS.tobytes():
            sys.exit("the upstream file is of other rows: run the upstream step again")
        expected = file["rows"]
    rows = host(args.root)
    print(f"host keeps {rows.tolist()}")
    if rows.shape != expected.shape or rows.tobytes() != expected.tobytes():
        sys.exit(f"FAIL: upstream keeps {expected.tolist()}")
    print("pass: equal bit for bit")


if __name__ == "__main__":
    main()
