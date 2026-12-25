"""Test the designed comparison rule for fp16 files on a GPU EP, on the raw outputs of `parity/fp16_gpu.py`. No GPU:

    uv run python decisions/scripts/2fs6_fp16_comparison_rule.py --work temp/parity

Each fp16 file is compared with the fp32 file of the same size on the same EP. The items are the rows with a score above
0.25, in model-input pixels, of all images together. Rows of one class pair one to one, the largest IoU first. A row with
no partner counts, unless its own score is within 0.1 of 0.25. The file passes when both are true:

1. For the row score and for the keypoint score, the absolute value of the mean of fp16 - fp32 over the pairs is 0.01 or
   less. Each keypoint counts.
2. At most 5 % of the positions fail. A keypoint with an fp32 score of 0.25 or more fails when it moves more than the
   larger of 1 px and 0.01 of the diagonal of the fp32 box. A box fails when its IoU is below 0.9 and a coordinate moves
   more than 1 px. A counted row with no partner fails.

The text of the rule leaves choices open. This script makes these, and `--min-iou` and `--point-score` change two of them:
two rows with any overlap are a pair; the threshold of a keypoint is `min_score`, because the sidecar has no threshold
for keypoints; the share has the boxes, the keypoints and the counted rows in one sum. The columns `boxes only` and
`points only` give the shares apart. The controls multiply the fp16 row scores, then the fp16 keypoint scores, by 0.5.
"""

import argparse
from pathlib import Path

import numpy as np

from ultralytics_exporter.parity.pairs import iou

MIN_SCORE = 0.25
MEAN, SHARE, IOU, MOVE, DIAGONAL, NEAR = 0.01, 0.05, 0.9, 1.0, 0.01, 0.1


def pair(first: np.ndarray, second: np.ndarray, min_iou: float) -> tuple[list[tuple[int, int, float]], np.ndarray]:
    """The pairs `index, index, IoU`, and the scores of the rows with no partner."""
    overlap = np.array([np.where(second[:, 5] == row[5], iou(row[:4], second[:, :4]), 0.0) for row in first]).reshape(len(first), len(second))
    pairs = []
    while overlap.size and overlap.max() > min_iou:
        a, b = np.unravel_index(overlap.argmax(), overlap.shape)
        pairs.append((int(a), int(b), float(overlap[a, b])))
        overlap[a], overlap[:, b] = 0.0, 0.0
    alone = [np.delete(rows[:, 4], [p[side] for p in pairs]) for side, rows in enumerate((first, second))]
    return pairs, np.concatenate(alone)


def judge(reference: np.ndarray, other: np.ndarray, min_iou: float, point_score: float) -> dict:
    scores, point_scores, boxes, points, counted, near = [], [], [], [], 0, 0
    for a, b in zip(reference.astype(np.float64), other.astype(np.float64), strict=True):
        a, b = a[a[:, 4] > MIN_SCORE], b[b[:, 4] > MIN_SCORE]
        pairs, alone = pair(a, b, min_iou)
        counted += int((alone > MIN_SCORE + NEAR).sum())
        near += int((alone <= MIN_SCORE + NEAR).sum())
        for i, j, overlap in pairs:
            scores.append(b[j, 4] - a[i, 4])
            boxes.append(overlap < IOU and np.abs(a[i, :4] - b[j, :4]).max() > MOVE)
            first, second = a[i, 6:].reshape(-1, 3), b[j, 6:].reshape(-1, 3)
            point_scores += list(second[:, 2] - first[:, 2])
            limit = max(MOVE, DIAGONAL * np.hypot(a[i, 2] - a[i, 0], a[i, 3] - a[i, 1]))
            points += list((np.linalg.norm(first[:, :2] - second[:, :2], axis=1) > limit)[first[:, 2] >= point_score])
    share = (sum(boxes) + sum(points) + counted) / (len(boxes) + len(points) + counted)
    means = [float(np.mean(values)) if values else 0.0 for values in (scores, point_scores)]
    return {
        "pairs": len(boxes), "counted": counted, "near": near, "row mean": means[0], "point mean": means[1], "share": share,
        "boxes only": (sum(boxes) + counted) / (len(boxes) + counted), "points only": float(np.mean(points)) if points else 0.0,
        "passes": all(abs(mean) <= MEAN for mean in means) and share <= SHARE,
    }  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--min-iou", type=float, default=0.0)
    parser.add_argument("--point-score", type=float, default=MIN_SCORE)
    args = parser.parse_args()
    for model in ("yolo26", "yolo26-coco17"):
        for size in "nsmlx":
            with np.load(args.work / f"fp16-gpu-{model}-{size}.npz") as file:
                for ep in ("cuda", "trt-rtx"):
                    reference, other = file[f"fp32_{ep}"], file[f"fp16_{ep}"]
                    found = judge(reference, other, args.min_iou, args.point_score)
                    controls = []
                    for columns in (slice(4, 5), slice(8, None, 3)):
                        fault = other.copy()
                        fault[..., columns] *= 0.5
                        control = judge(reference, fault, args.min_iou, args.point_score)
                        controls.append("-" if columns.start == 8 and other.shape[2] == 6 else f"{'pass' if control['passes'] else 'fail'} ({control['row mean']:+.3f}, {control['point mean']:+.3f})")
                    cells = [
                        f"`{model}` {size}", f"`{ep}`", found["pairs"], f"{found['near']}, {found['counted']}", f"{found['row mean']:+.4f}",
                        f"{found['point mean']:+.5f}" if other.shape[2] > 6 else "-", f"{found['share']:.2%}", f"{found['boxes only']:.2%}",
                        f"{found['points only']:.2%}", "pass" if found["passes"] else "FAIL", *controls,
                    ]  # fmt: skip
                    print("| " + " | ".join(str(cell) for cell in cells) + " |")


if __name__ == "__main__":
    main()
