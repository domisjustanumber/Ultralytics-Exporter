"""Compare one picture in ultralytics and in the ONNX files of the convert step, for a model that has no parity run.

It runs in the environment of export-env/, after `configure_upstream`. The predictor of ultralytics runs both, so a
difference comes from the ONNX file. ONNX Runtime runs on the CPU here.
"""

from pathlib import Path

import numpy as np

from ultralytics_exporter.families import MAX_DETECTIONS, MIN_SCORE

STRONGEST = 10  # At most this number of detections of ultralytics must be in the result of the ONNX file.
# In pixels of the model input. A file above its limit is damaged. The parity run has the exact limits.
LIMITS = {"fp32": {"pixels": 0.05, "score": 0.001}, "fp16": {"pixels": 2.0, "score": 0.01}}


class NoResultError(ValueError):
    """The original model gives nothing for the picture, so there is nothing to compare."""


def _rows(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The positions (box and keypoints), the scores and the classes of one result."""
    boxes = result.boxes
    positions = boxes.xyxy.numpy()
    if result.keypoints is not None:
        positions = np.column_stack([positions, result.keypoints.xy.numpy().reshape(len(positions), -1)])
    return positions, boxes.conf.numpy(), boxes.cls.numpy()


def compared(scores: np.ndarray) -> np.ndarray:
    """The rows to compare: the strongest detections that a pipeline can use, or with none of these the strongest guesses."""
    strongest = np.argsort(-scores)[:STRONGEST]
    usable = strongest[scores[strongest] >= MIN_SCORE]
    return usable if len(usable) else strongest


def compare(model, file: Path, picture: np.ndarray, image_size: int, batch: int) -> tuple[dict[str, float], int, np.ndarray]:
    """The largest differences for the rows of `compared`, the count of detections of ultralytics at the normal score
    limit, and a picture with the detections of ultralytics at the left and of the ONNX file at the right.

    `model` is the result of `load`, and `picture` is BGR.
    """
    from ultralytics import YOLO

    # A low limit: a picture with no known object also gives weak detections to compare.
    settings = {"imgsz": image_size, "rect": False, "nms": False, "max_det": MAX_DETECTIONS, "device": "cpu", "verbose": False}
    theirs = model.predict(picture, conf=1e-9, **settings)[0]
    # The other places hold the mirrored picture, so a file that mixes the pictures of a batch does not agree.
    others = [np.ascontiguousarray(picture[:, ::-1])] * (batch - 1)
    ours = YOLO(file, task=model.task).predict([*others, picture], conf=1e-9, **settings)[-1]
    positions, scores, classes = _rows(theirs)
    found, found_scores, found_classes = _rows(ours)
    scale = image_size / max(picture.shape[:2])
    worst = {"pixels": 0.0, "score": 0.0}
    if not len(scores):
        raise NoResultError
    damaged = {"pixels": np.inf, "score": np.inf}, 0, picture
    values = [part.data.numpy() for result in (theirs, ours) for part in (result.boxes, result.keypoints) if part is not None]
    if not all(np.isfinite(part).all() for part in values):  # NaN is not above a limit, and `max` drops it.
        return damaged
    for i in compared(scores):
        same = found_classes == classes[i]
        if not same.any():
            return damaged
        distance = np.abs(found[same] - positions[i]).max(axis=1) * scale
        nearest = distance.argmin()
        worst["pixels"] = max(worst["pixels"], float(distance[nearest]))
        worst["score"] = max(worst["score"], float(abs(found_scores[same][nearest] - scores[i])))
    if not all(str(name).isascii() for name in model.names.values()):
        # Ultralytics downloads a font for other letters.
        theirs.names = ours.names = {i: str(i) for i in model.names}
    shown = [result[result.boxes.conf >= MIN_SCORE].plot() for result in (theirs, ours)]
    return worst, len(theirs.boxes[theirs.boxes.conf >= MIN_SCORE]), np.hstack(shown)
