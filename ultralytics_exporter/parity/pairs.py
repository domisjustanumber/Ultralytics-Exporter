"""Pair the detections of two decodes of one image. Both environments use this file: import only numpy."""

import numpy as np


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    sides = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    shared = sides.clip(0).prod(axis=1)
    union = (box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def compare(first: np.ndarray, second: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compare two arrays of rows `x1, y1, x2, y2, score, class`.

    Give the largest difference of a box coordinate, the largest difference of a score, the rows that only
    `first` has and the rows that only `second` has. A row pairs with the free row of the same class that
    has the largest IoU, and the IoU must be above 0.
    """
    first, second = np.asarray(first, np.float64), np.asarray(second, np.float64)
    free = np.ones(len(second), bool)
    box = score = 0.0
    alone = np.zeros(len(first), bool)
    for index, row in enumerate(first):
        overlap = np.where(free & (second[:, 5] == row[5]), iou(row[:4], second[:, :4]), 0.0)
        if not overlap.size or overlap.max() <= 0:
            alone[index] = True
            continue
        other = int(overlap.argmax())
        free[other] = False
        box = max(box, float(np.abs(row[:4] - second[other, :4]).max()))
        score = max(score, float(abs(row[4] - second[other, 4])))
    return box, score, first[alone], second[free]


def export_error(upstream: np.ndarray, exported: np.ndarray, all_upstream: np.ndarray, all_exported: np.ndarray) -> tuple[float, float]:
    """The largest difference of a box coordinate and of a score between two final results of one image.

    The export error can move a score across the threshold, and then only one result has the row. The `all_`
    arrays hold the rows with no threshold, so they give the other value of such a row.
    """
    box, score, lost, gained = compare(upstream, exported)
    for rows, others in ((lost, all_exported), (gained, all_upstream)):
        others = np.asarray(others, np.float64)
        for row in rows:
            overlap = np.where(others[:, 5] == row[5], iou(row[:4], others[:, :4]), 0.0)
            if not overlap.size or overlap.max() < 0.5:
                raise ValueError(f"no row of the other side matches the row {row}")
            other = others[overlap.argmax()]
            box, score = max(box, float(np.abs(row[:4] - other[:4]).max())), max(score, float(abs(row[4] - other[4])))
    return box, score
