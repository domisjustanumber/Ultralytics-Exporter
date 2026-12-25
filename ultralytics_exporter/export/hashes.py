"""The determinism check of two exports of one model."""

import hashlib
from pathlib import Path

import onnx


def sha256_without_date(path: Path) -> str:
    """The SHA-256 of a model without its metadata key `date`, the time when the upstream exporter ran."""
    model = onnx.load(path)
    kept = [(p.key, p.value) for p in model.metadata_props if p.key != "date"]
    del model.metadata_props[:]
    for key, value in kept:
        model.metadata_props.add(key=key, value=value)
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()
