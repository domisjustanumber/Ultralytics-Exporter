"""The parity check on rows that no real image gives: a NaN score, and keypoints that are missing or outside the image.

Both sides take the same crafted output of the graph: the upstream predictor, and the decode of skellytracker with
the sidecar of the family. The source image has the size of the model input, so the resize changes no coordinate, and
the results must be equal bit for bit. The upstream has no rule for a missing keypoint. Thus this script applies the rule
of `post.keypoint.schema` to the upstream keypoints before it compares them. Run it from the root of the repo:

    uv run --project export-env --no-sync python -m ultralytics_exporter.parity.nan_score upstream --family yolo26_detect --work temp/parity
    uv run python -m ultralytics_exporter.parity.nan_score host --family yolo26_detect --work temp/parity --root exports
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from ultralytics_exporter.export.raw_export import configure_upstream
from ultralytics_exporter.families import IMAGE_SIZE, MIN_SCORE, load_family, sidecar_path
from ultralytics_exporter.parity.upstream import POINTS, decode_rows

NAN, INF = float("nan"), float("inf")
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
# The first keypoints of each row, `x, y, score`. The other keypoints are normal.
KEYPOINTS = [
    [INF, -INF, 0.5],
    [-3, 700, 0.01],
    [NAN, 5, 0.75],
    [5, NAN, 0.75],
    [6, 7, NAN],
    [4, 5, 0],
    [8, 9, -0.25],
]


def crafted_rows(task: str) -> np.ndarray:
    if task == "detect":
        return ROWS
    boxes = ROWS.copy()
    boxes[:, 5] = 0  # The pose model has one class.
    points = np.array(KEYPOINTS + [[100 + k, 200 + k, 0.5] for k in range(len(KEYPOINTS), POINTS)], np.float32)
    return np.column_stack([boxes, np.tile(points.ravel(), (len(boxes), 1))])


def mark_missing(rows: np.ndarray) -> np.ndarray:
    """A keypoint with a coordinate that is not finite, or with a score that is not above 0, becomes NaN, NaN, 0."""
    rows = rows.copy()
    points = rows[:, 6:].reshape(len(rows), -1, 3)
    points[~(np.isfinite(points[..., :2]).all(-1) & (points[..., 2] > 0))] = [NAN, NAN, 0]
    rows[:, 6:] = points.reshape(len(rows), -1)
    return rows


def upstream(work: Path, task: str) -> np.ndarray:
    configure_upstream(work)
    return decode_rows(crafted_rows(task), np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), MIN_SCORE, task)


def host(family, root: Path) -> np.ndarray:
    from skellytracker.core.detectors.generic.object_detector import decode_objects
    from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
    from skellytracker.core.model_spec.loader import load_sidecar

    from ultralytics_exporter.parity.host import rows_of

    sidecar = load_sidecar(sidecar_path(family, root), root)
    geometry = resize_geometry(sidecar.input.resize, [IMAGE_SIZE, IMAGE_SIZE], IMAGE_SIZE, IMAGE_SIZE)
    rows = crafted_rows(family.TASK)[None]
    return rows_of(decode_objects({sidecar.outputs[0].name: rows}, sidecar, sidecar.object.decode, [geometry])[0]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("side", choices=["upstream", "host"])
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=Path("exports"))
    args = parser.parse_args()
    family = args.family
    crafted = crafted_rows(family.TASK)
    path = args.work / f"nan-score-{family.MODEL_ID}.npz"
    if args.side == "upstream":
        rows = upstream(args.work, family.TASK)
        np.savez(path, input=crafted, rows=rows)
        print(f"upstream keeps {rows.tolist()}")
        return
    with np.load(path) as file:
        if file["input"].tobytes() != crafted.tobytes():
            sys.exit("the upstream file is of other rows: run the upstream step again")
        expected = mark_missing(file["rows"])
    rows = host(family, args.root)
    print(f"host keeps {rows.tolist()}")
    for found in (rows, expected):
        found[np.isnan(found)] = np.nan  # One bit pattern for each NaN.
    if rows.shape != expected.shape or rows.tobytes() != expected.tobytes():
        sys.exit(f"FAIL: the upstream result is {expected.tolist()}")
    print("pass: equal bit for bit")


if __name__ == "__main__":
    main()
