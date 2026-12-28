"""Compare the fp16 files with the fp32 files on each deciding EP, with real images. It uses the GPU:

    uv run python -m ultralytics_exporter.parity.fp16_gpu --family yolo26_detect --root exports --work temp/parity

The rule is "Opset and GPU placement" of `validation-and-publishing.md` of skellyspecs (its ADR-V59Y and ADR-A1C0). The inputs are the
images of `host.py prepare`. The rows of the graph are the decode of the two sidecars before the unprojection: the
selection is `none`, so the decode keeps each row above MIN_SCORE, in model-input pixels. The clamp and the class map come
later. All inputs of one file on one EP count together. The reference of the lost inputs is the fp32 file on the CPU EP.

The run also prints the count of the nodes of each file on each EP. A node on the CPU EP is a fault of the file.

The exit code is 1 when a file fails on an EP. `fp16_overflow.py` finds a fault that changes few values.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from skellytracker.core.eps.session import build_session

from ultralytics_exporter.families import BATCH as BATCH  # The evidence script of ADR-GPY0 reads it here.
from ultralytics_exporter.families import MIN_SCORE, PRECISIONS, SIZES, load_family, published_onnx
from ultralytics_exporter.parity.batches import run_rows, upstream_tensors
from ultralytics_exporter.parity.pairs import iou

SCORE_MEAN, SHARE = 0.05, 0.1
MIN_IOU, MOVE, DIAGONAL = 0.9, 1.0, 0.01  # a box; px, for a box and a keypoint; a part of the diagonal of the fp32 box


def run(path: Path, key: str, tensors: np.ndarray) -> tuple[np.ndarray, int]:
    """The rows of one file on one EP, and the count of its nodes on the CPU EP."""
    session, report = build_session(path, execution_provider=key)
    print(
        f"{path.name} {key} {report.pack_version}: nodes {dict(report.nodes_by_ep)}, CPU {report.cpu_nodes} {list(report.cpu_op_types)}, "
        f"build {report.build_ns / 1e9:.1f} s",
        flush=True,
    )
    return run_rows(session, tensors), report.cpu_nodes


def judge(family, root: Path, work: Path, size: str, eps: list[str], tensors: np.ndarray) -> bool:
    """Compare the two files of one size on each EP, and save the rows. It is true when the fp16 file passes on each EP."""
    paths = {precision: published_onnx(family, root, size, precision) for precision in PRECISIONS}
    rows = {"fp32_cpu": run(paths["fp32"], "cpu", tensors)[0]}
    passes = True
    for key in eps:
        cpu_nodes = 0
        try:
            for precision, path in paths.items():
                rows[f"{precision}_{key}"], count = run(path, key, tensors)
                cpu_nodes += count
        except Exception as error:  # Report each file and each EP, also after a failure.
            print(f"{size} {key}: FAILED {type(error).__name__}: {error}", flush=True)
            passes = False
            continue
        found = compare(rows[f"fp32_{key}"], rows[f"fp16_{key}"])
        found["lost inputs"] = lost_inputs(rows["fp32_cpu"], rows[f"fp16_{key}"])
        found["passes"] &= not (found["lost inputs"] or cpu_nodes)
        passes &= found["passes"]
        print(f"{size} {key}: {found}", flush=True)
    np.savez(work / f"fp16-gpu-{family.MODEL_ID}-{size}.npz", **rows)
    return passes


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
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--eps", nargs="+", default=["cuda", "trt-rtx"])
    args = parser.parse_args()
    # The input tensor is the same for each size and for both families: letterbox to 640 x 640.
    tensors = np.stack(list(upstream_tensors(args.work, "n").values()))
    print(f"{args.family.MODEL_ID}: {len(tensors)} inputs", flush=True)
    results = [judge(args.family, args.root, args.work, size, args.eps, tensors) for size in SIZES]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
