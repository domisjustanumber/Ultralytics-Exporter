"""What the families share: the upstream release, the export settings and the file names.

The two environments import this file. Use only the standard library.
"""

import argparse
import importlib
from pathlib import Path
from types import ModuleType

UPSTREAM = {"library": "ultralytics", "version": "8.4.234", "commit": "f6f72e65c430e546eda64f0ba02f9ebfeca89905"}

FAMILIES = ("yolo26_detect", "yolo26_pose")
SIZES = tuple("nsmlx")
PRECISIONS = ("fp32", "fp16")
BATCH = 3  # The published batch.
BATCHES = (1, 2, BATCH, 6)  # The other batches only verify the batch conversion.
IMAGE_SIZE = 640
MAX_DETECTIONS = 300
MIN_SCORE = 0.25  # `conf` of the upstream predictor (cfg/default.yaml)


def load_family(name: str) -> ModuleType:
    """The module of a family. It is the `type` of the option `--family`."""
    if name not in FAMILIES:
        raise argparse.ArgumentTypeError(f"{name!r} is not one of {', '.join(FAMILIES)}")
    return importlib.import_module(f"{__name__}.{name}")


def file_name(stem: str, precision: str, batch: int = BATCH) -> str:
    return f"{stem}_b{batch}_{precision}.onnx"


def model_stem(family, size: str) -> str:
    return f"{family.MODEL_ID}-{size}"


def onnx_name(family, size: str, precision: str, batch: int = BATCH) -> str:
    return file_name(model_stem(family, size), precision, batch)


def published_onnx(family, root: Path, size: str, precision: str) -> Path:
    return root / family.SIDECAR_FOLDER / onnx_name(family, size, precision)


def sidecar_path(family, root: Path) -> Path:
    return root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml"
