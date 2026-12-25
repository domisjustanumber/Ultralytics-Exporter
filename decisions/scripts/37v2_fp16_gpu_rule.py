"""Test a proposed rule for fp16 files on a GPU EP, on the raw outputs that `parity/fp16_gpu.py` saves. It uses no GPU:

    uv run python decisions/scripts/37v2_fp16_gpu_rule.py --root exports --work temp/parity

skellytracker decodes the outputs of the fp16 file and of the fp32 file of the same size and EP. Each kept object of
fp32 pairs with the free fp16 object of the same class that has the largest IoU. The rule passes when:

- each pair has an IoU of 0.9 or more;
- each keypoint that the two sides give moves by at most 0.01 of the box diagonal;
- an object that only one side keeps has an fp32 score within 0.1 of `min_score`.

An IoU below 0.5 is not a pair: it is an object of each side alone. The rule also has a limit for the largest value
between two nodes of the fp32 file. `parity/fp16_gpu.py` prints that value.

The last column is a control: the same test after each fp16 object score is multiplied by 0.5. A `pass` there is a fault
that the rule does not see.
"""

import argparse
from pathlib import Path

import numpy as np
from skellytracker.core.detectors.generic.object_detector import decode_objects
from skellytracker.core.detectors.processing.pre.preprocess import resize_geometry
from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.families import yolo26_detect, yolo26_pose
from ultralytics_exporter.parity.pairs import iou

MIN_IOU, MAX_KEYPOINT, MAX_DECISION = 0.9, 0.01, 0.1


def raw_score(box: np.ndarray, label: int, rows, min_score: float) -> float:
    """The fp32 score of an object that only fp16 keeps: the best fp32 row at its place that fp32 drops, or 0."""
    here = (rows.class_indices == label) & (rows.scores <= min_score) & (iou(box, rows.boxes) >= 0.5)
    return float(np.where(here, rows.scores, 0.0).max(initial=0.0))


def judge(reference: np.ndarray, other: np.ndarray, images: list[np.ndarray], sidecar) -> dict:
    size = next(iter(sidecar.sizes.values())).input.resize.target_size
    geometries = [resize_geometry(sidecar.input.resize, size, i.shape[1], i.shape[0]) for i in images]
    decode, name = sidecar.object.decode, sidecar.outputs[0].name
    first, second = (decode_objects({name: rows}, sidecar, decode, geometries) for rows in (reference, other))
    # The same decode with no score threshold gives the fp32 score of an object that fp32 drops.
    every = decode_objects({name: reference}, sidecar, decode.model_copy(update={"min_score": 0.0}), geometries)
    overlaps, moves, decisions = [], [0.0], []
    for a, b, rows in zip(first, second, every, strict=True):
        free = np.ones(len(b.boxes), bool)
        for index, box in enumerate(a.boxes):
            overlap = np.where(free & (b.class_indices == a.class_indices[index]), iou(box, b.boxes), 0.0)
            if not overlap.size or overlap.max() < 0.5:
                decisions.append(float(a.scores[index]))
                continue
            match = int(overlap.argmax())
            free[match] = False
            overlaps.append(float(overlap[match]))
            if a.keypoints is not None:
                distance = np.linalg.norm(a.keypoints.keypoints[index] - b.keypoints.keypoints[match], axis=1)
                moves.append(float(np.nanmax(distance)) / float(np.hypot(*(box[2:] - box[:2]))))
        decisions += [raw_score(b.boxes[i], b.class_indices[i], rows, decode.min_score) for i in np.flatnonzero(free)]
    far = max((abs(score - decode.min_score) for score in decisions), default=0.0)
    passes = min(overlaps) >= MIN_IOU and max(moves) <= MAX_KEYPOINT and far <= MAX_DECISION
    return {"passes": passes, "pairs": len(overlaps), "iou": min(overlaps), "keypoint": max(moves), "decisions": decisions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.work / "images.npz") as file:
        images = [file[key] for key in file.files]
    for family in (yolo26_detect, yolo26_pose):
        sidecar = load_sidecar(args.root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml", args.root)
        for size in family.CHECKPOINTS:
            with np.load(args.work / f"fp16-gpu-{family.MODEL_ID}-{size}.npz") as file:
                for ep in ("cuda", "trt-rtx"):
                    reference, other = file[f"fp32_{ep}"], file[f"fp16_{ep}"]
                    found = judge(reference, other, images, sidecar)
                    fault = other.copy()
                    fault[..., 4] *= 0.5
                    control = judge(reference, fault, images, sidecar)
                    print(
                        f"| `{family.MODEL_ID}` {size} | `{ep}` | {found['pairs']} | {found['iou']:.4f} | "
                        f"{found['keypoint']:.4f} | {', '.join(f'{s:.4f}' for s in found['decisions']) or 'none'} | "
                        f"{'pass' if found['passes'] else 'FAIL'} | {'pass' if control['passes'] else 'FAIL'} |"
                    )


if __name__ == "__main__":
    main()
