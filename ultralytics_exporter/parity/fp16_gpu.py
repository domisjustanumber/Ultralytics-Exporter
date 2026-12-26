"""Compare the fp16 files with the fp32 files on each deciding EP, with real images. It uses the GPU:

    uv run python -m ultralytics_exporter.parity.fp16_gpu --family yolo26_detect --root exports --work temp/parity

The rule is "Opset and GPU placement" of `validation-and-publishing.md` of skellyspecs (its ADR-V59Y and ADR-A1C0). The inputs are the
images of `host.py prepare`. The rows of the graph are the decode of the two sidecars before the unprojection: the
selection is `none`, so the decode keeps each row above MIN_SCORE, in model-input pixels. The clamp and the class map come
later. All inputs of one file on one EP count together. The reference of the lost inputs is the fp32 file on the CPU EP.

The exit code is 1 when a file fails on an EP. `fp16_overflow.py` finds a fault that changes few values.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
from skellytracker.core.eps.session import build_session

from ultralytics_exporter.parity.pairs import iou

BATCH = 3
MIN_SCORE = 0.25
SCORE_MEAN, SHARE = 0.05, 0.1
MIN_IOU, MOVE, DIAGONAL = 0.9, 1.0, 0.01  # a box; px, for a box and a keypoint; a part of the diagonal of the fp32 box


def run(path: Path, key: str, tensors: np.ndarray) -> np.ndarray:
    session, report = build_session(path, execution_provider=key)
    if report.used_ep != key or (key != "cpu" and report.cpu_nodes):
        raise RuntimeError(f"{path.name}: asked for {key}, got {report.used_ep} with {report.cpu_nodes} nodes on the CPU EP")
    source = session.get_inputs()[0].name
    padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
    outputs = [session.run(None, {source: padded[i : i + BATCH]}) for i in range(0, len(padded), BATCH)]
    return np.concatenate([output[0] for output in outputs])[: len(tensors)]


def pair(first: np.ndarray, second: np.ndarray) -> list[tuple[int, int, float]]:
    """The pairs `index, index, IoU` of the rows of one input: one class, the largest IoU first, an IoU above 0."""
    overlap = np.array([np.where(second[:, 5] == row[5], iou(row[:4], second[:, :4]), 0.0) for row in first])
    pairs = []
    while overlap.size and overlap.max() > 0:
        a, b = np.unravel_index(overlap.argmax(), overlap.shape)
        pairs.append((int(a), int(b), float(overlap[a, b])))
        overlap[a], overlap[:, b] = 0.0, 0.0
    return pairs


def lost_inputs(reference: np.ndarray, other: np.ndarray) -> int:
    """The count of the inputs with only finite values in `reference` and a value in `other` that is not finite."""
    finite = [np.isfinite(rows).all(axis=(1, 2)) for rows in (reference, other)]
    return int((finite[0] & ~finite[1]).sum())


def compare(reference: np.ndarray, other: np.ndarray) -> dict:
    """Compare the rows of the fp32 file with the rows of the fp16 file, both `(inputs, rows, values)`."""
    scores, point_scores, boxes, points, alone = [], [], [], [], 0
    for a, b in zip(reference.astype(np.float64), other.astype(np.float64), strict=True):
        a, b = a[a[:, 4] > MIN_SCORE], b[b[:, 4] > MIN_SCORE]
        pairs = pair(a, b)
        alone += len(a) + len(b) - 2 * len(pairs)
        for i, j, overlap in pairs:
            scores.append(abs(b[j, 4] - a[i, 4]))
            boxes.append(overlap < MIN_IOU and np.abs(a[i, :4] - b[j, :4]).max() > MOVE)
            first, second = a[i, 6:].reshape(-1, 3), b[j, 6:].reshape(-1, 3)
            point_scores += list(np.abs(second[:, 2] - first[:, 2]))
            # A keypoint is missing when its score is not above 0 or a coordinate is not finite ("Decoded keypoints").
            here = [(side[:, 2] > 0) & np.isfinite(side).all(axis=1) for side in (first, second)]
            with np.errstate(invalid="ignore"):
                near = np.linalg.norm(first[:, :2] - second[:, :2], axis=1) <= max(MOVE, DIAGONAL * np.hypot(*(a[i, 2:4] - a[i, :2])))
            points += list(~(here[0] & here[1] & near)[here[0] | here[1]])
    found = {
        "pairs": len(boxes),
        "row score": float(np.mean(scores)) if scores else 0.0,
        "keypoint score": float(np.mean(point_scores)) if point_scores else None,
        "one side": alone,
        "detections": (int(sum(boxes)) + alone, len(boxes) + alone),
        "keypoints": (int(sum(points)), len(points)),
    }
    means = [found[k] for k in ("row score", "keypoint score") if found[k] is not None]
    # `<=` and not `>`: a mean that is NaN fails.
    found["passes"] = bool(boxes) and all(m <= SCORE_MEAN for m in means) and all(n <= SHARE * of for n, of in (found["detections"], found["keypoints"]))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=list("nsmlx"), choices=list("nsmlx"))
    parser.add_argument("--eps", nargs="+", default=["cuda", "trt-rtx"])
    args = parser.parse_args()
    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    # The input tensor is the same for each size and for both families: letterbox to 640 x 640.
    with np.load(args.work / "upstream-n.npz") as file:
        tensors = np.stack([file[key] for key in file.files if key.endswith("__tensor")])
    print(f"{family.MODEL_ID}: {len(tensors)} inputs", flush=True)
    bad = 0
    for size in args.sizes:
        paths = {p: args.root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}-{size}_b{BATCH}_{p}.onnx" for p in ("fp32", "fp16")}
        rows = {(p, key): run(paths[p], key, tensors) for key in args.eps for p in paths}
        rows["fp32", "cpu"] = run(paths["fp32"], "cpu", tensors)
        np.savez(args.work / f"fp16-gpu-{family.MODEL_ID}-{size}.npz", **{f"{p}_{key}": value for (p, key), value in rows.items()})
        for key in args.eps:
            found = compare(rows["fp32", key], rows["fp16", key])
            found["lost inputs"] = lost_inputs(rows["fp32", "cpu"], rows["fp16", key])
            found["passes"] &= not found["lost inputs"]
            bad += not found["passes"]
            print(f"{size} {key}: {found}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
