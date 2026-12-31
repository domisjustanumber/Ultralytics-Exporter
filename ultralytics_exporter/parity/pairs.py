"""Pair the detections of two decodes of one image. This file uses no code of skellytracker: it checks skellytracker."""

import numpy as np


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    sides = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    shared = sides.clip(0).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def pair(first: np.ndarray, second: np.ndarray) -> list[tuple[int, int, float]]:
    """The pairs `index, index, IoU` of the rows of one image: one class, the largest IoU first, an IoU above 0."""
    overlap = np.array([np.where(second[:, 5] == row[5], iou(row[:4], second[:, :4]), 0.0) for row in first])
    pairs = []
    while overlap.size and overlap.max() > 0:
        a, b = np.unravel_index(overlap.argmax(), overlap.shape)
        pairs.append((int(a), int(b), float(overlap[a, b])))
        overlap[a], overlap[:, b] = 0.0, 0.0
    return pairs


def given(points: np.ndarray) -> np.ndarray:
    """True for each keypoint `x, y, score` that is not missing: its score is above 0 and its coordinates are finite."""
    return (points[..., 2] > 0) & np.isfinite(points[..., :2]).all(axis=-1)


def gaps(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """The largest difference of two rows `x1, y1, x2, y2, score, class`, with `x, y, score` of each keypoint after them.

    A missing keypoint (see `given`) has the score 0, and its coordinates are not compared.
    """
    found = {"box": float(np.abs(a[:4] - b[:4]).max()), "score": float(abs(a[4] - b[4]))}
    if len(a) > 6:
        points = np.stack([a[6:].reshape(-1, 3), b[6:].reshape(-1, 3)])
        here = given(points)
        both = here.all(axis=0)
        scores = np.where(here, points[..., 2], 0.0)
        found["keypoint"] = float(np.abs(points[0, both, :2] - points[1, both, :2]).max(initial=0.0))
        found["keypoint_score"] = float(np.abs(scores[0] - scores[1]).max())
    return found


def largest(found: list[dict[str, float]]) -> dict[str, float]:
    """The largest value of each name. A NaN stays: `max` of Python can drop it, and a gate then passes."""
    return {name: float(np.max([item[name] for item in found])) for name in found[0]}


def compare(first: np.ndarray, second: np.ndarray) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compare two arrays of rows (see `gaps`).

    Give the largest differences of the pairs, the rows that only `first` has and the rows that only `second` has.
    """
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    pairs = pair(first, second)
    none = np.zeros(first.shape[1])  # So that no pair gives the difference 0.
    found = [gaps(none, none)] + [gaps(first[a], second[b]) for a, b, _ in pairs]
    return largest(found), np.delete(first, [a for a, _, _ in pairs], axis=0), np.delete(second, [b for _, b, _ in pairs], axis=0)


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
