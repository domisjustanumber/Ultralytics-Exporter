"""Run tensors through a session of a published file, which takes BATCH images. This file uses no code of skellytracker:
its results are the reference of the parity run."""

from pathlib import Path

import numpy as np

from ultralytics_exporter.families import BATCH


def upstream_tensors(work: Path, size: str) -> dict[str, np.ndarray]:
    """The input tensor of each image, from the upstream preprocessing (`upstream.py reference`)."""
    with np.load(work / f"upstream-{size}.npz") as file:
        return {name.removesuffix("__tensor"): file[name] for name in file.files if name.endswith("__tensor")}


def batches(tensors: np.ndarray) -> list[np.ndarray]:
    """The tensors in groups of BATCH. Zero tensors fill the last group."""
    padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
    return [padded[start : start + BATCH] for start in range(0, len(padded), BATCH)]


def run_rows(session, tensors: np.ndarray) -> np.ndarray:
    """The one output of the session for each tensor."""
    source = session.get_inputs()[0].name
    return np.concatenate([session.run(None, {source: group})[0] for group in batches(tensors)])[: len(tensors)]
