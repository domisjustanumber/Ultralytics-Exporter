"""Pair the detections of two decodes of one image. This file uses no code of skellytracker: it checks skellytracker."""

import numpy as np


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    sides = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    shared = sides.clip(0).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def gaps(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """The largest difference of two rows `x1, y1, x2, y2, score, class`, with `x, y, score` of each keypoint after them.

    A keypoint is missing when its score is not above 0 or a coordinate is not finite. A missing keypoint has the
    score 0, and its coordinates are not compared.
    """
    found = {"box": float(np.abs(a[:4] - b[:4]).max()), "score": float(abs(a[4] - b[4]))}
    if len(a) > 6:
        points = np.stack([a[6:].reshape(-1, 3), b[6:].reshape(-1, 3)])
        given = (points[..., 2] > 0) & np.isfinite(points[..., :2]).all(axis=-1)
        both = given.all(axis=0)
        scores = np.where(given, points[..., 2], 0.0)
        found["keypoint"] = float(np.abs(points[0, both, :2] - points[1, both, :2]).max(initial=0.0))
        found["keypoint_score"] = float(np.abs(scores[0] - scores[1]).max())
    return found


def largest(found: list[dict[str, float]]) -> dict[str, float]:
    """The largest value of each name. A NaN stays: `max` of Python can drop it, and a gate then passes."""
    return {name: float(np.max([item[name] for item in found])) for name in found[0]}


def compare(first: np.ndarray, second: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compare two arrays of rows (see `gaps`).

    Give the largest differences of the pairs, the rows that only `first` has and the rows that only `second` has.
    A row pairs with the free row of the same class that has the largest IoU, and the IoU must be above 0.
    """
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    free = np.ones(len(second), bool)
    found = [gaps(np.zeros(first.shape[1]), np.zeros(first.shape[1]))]
    alone = np.zeros(len(first), bool)
    for index, row in enumerate(first):
        overlap = np.where(free & (second[:, 5] == row[5]), iou(row[:4], second[:, :4]), 0.0)
        if not overlap.size or overlap.max() <= 0:
            alone[index] = True
            continue
        other = int(overlap.argmax())
        free[other] = False
        found.append(gaps(row, second[other]))
    return largest(found), first[alone], second[free]


def export_error(upstream: np.ndarray, exported: np.ndarray, all_upstream: np.ndarray, all_exported: np.ndarray) -> dict[str, float]:
    """The largest differences between two final results of one image.

    The export error can move a score across the threshold, and then only one result has the row. The `all_`
    arrays hold the rows with no threshold, so they give the other value of such a row.
    """
    pairs, lost, gained = compare(upstream, exported)
    found = [pairs]
    for rows, others in ((lost, all_exported), (gained, all_upstream)):
        others = np.asarray(others, np.float64)
        for row in rows:
            overlap = np.where(others[:, 5] == row[5], iou(row[:4], others[:, :4]), 0.0)
            if not overlap.size or overlap.max() < 0.5:
                raise ValueError(f"no row of the other side matches the row {row}")
            found.append(gaps(row, others[overlap.argmax()]))
    return largest(found)
