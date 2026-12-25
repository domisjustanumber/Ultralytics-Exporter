"""The upstream steps of the parity run. Run them in the environment of export-env/:

    uv run --project export-env --no-sync python -m ultralytics_exporter.parity.upstream reference \\
        --family yolo26_detect --checkpoints <folder> --work temp/parity --size n
    uv run --project export-env --no-sync python -m ultralytics_exporter.parity.upstream decode --work temp/parity --size n

`reference` runs the upstream model on the images. It writes <work>/upstream-<size>.npz. `decode` runs the upstream
decode on the raw values of `host.py raw`. It writes <work>/decoded-<size>.npz. This environment runs no ONNX file.
The docstring of `host.py` gives the other steps.
"""

import argparse
import importlib
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ultralytics_exporter.export.raw_export import IMAGE_SIZE, MAX_DETECTIONS, load_strict

MIN_SCORE = 0.25
NO_THRESHOLD = 1e-9
CLASSES = 80


def configure(work: Path) -> None:
    config = (work / "ultralytics-config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config))


def decode_rows(rows: np.ndarray, image: np.ndarray, min_score: float) -> np.ndarray:
    """The `postprocess` of the upstream predictor for the rows of one image. It needs no checkpoint."""
    import torch
    from ultralytics.models.yolo.detect import DetectionPredictor

    predictor = DetectionPredictor(overrides={"task": "detect", "conf": min_score, "max_det": MAX_DETECTIONS, "device": "cpu"})
    # `postprocess` reads only these values of the model and of the batch.
    predictor.model = SimpleNamespace(end2end=True, names={i: str(i) for i in range(CLASSES)})
    predictor.batch = (["image"],)
    tensor = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    return predictor.postprocess(torch.from_numpy(rows[None].copy()), tensor, [image])[0].boxes.data.numpy()


def reference(family, checkpoints: Path, work: Path, size: str, images: dict) -> None:
    import torch

    torch.set_num_threads(1)
    name, sha256 = family.CHECKPOINTS[size]
    found = {}
    with tempfile.TemporaryDirectory(dir=work) as folder:
        model = load_strict(Path(shutil.copy(checkpoints / name, folder)), sha256, family.TASK)

        def predict(image: np.ndarray, min_score: float):
            return model.predict(
                image, imgsz=IMAGE_SIZE, rect=False, nms=False, conf=min_score, max_det=MAX_DETECTIONS, device="cpu", verbose=False
            )[0]

        for key, image in images.items():
            found[f"{key}__all"] = predict(image, NO_THRESHOLD).boxes.data.numpy()
            found[f"{key}__final"] = predict(image, MIN_SCORE).boxes.data.numpy()
            if model.predictor.model.end2end is not True:
                raise RuntimeError("the upstream predictor did not use the one-to-one head")
            found[f"{key}__tensor"] = model.predictor.preprocess([image]).numpy()[0]
    np.savez(work / f"upstream-{size}.npz", torch=np.array(torch.__version__), **found)
    print(f"upstream {size}: {len(images)} images, {sum(len(found[f'{key}__final']) for key in images)} detections")


def decode(work: Path, size: str, images: dict) -> None:
    with np.load(work / f"raw-{size}.npz") as file:
        raw = dict(file)
    found = {
        f"{key}__onnx_{name}_{precision}": decode_rows(raw[f"{key}__raw_{precision}"], image, min_score)
        for precision in ("fp32", "fp16")
        for key, image in images.items()
        for name, min_score in (("all", NO_THRESHOLD), ("final", MIN_SCORE))
    }
    np.savez(work / f"decoded-{size}.npz", **found)
    print(f"decoded {size}: {len(found)} results")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    first, second = steps.add_parser("reference"), steps.add_parser("decode")
    for step in (first, second):
        step.add_argument("--work", required=True, type=Path)
        step.add_argument("--size", required=True, choices=list("nsmlx"))
    first.add_argument("--family", required=True, choices=["yolo26_detect"])
    first.add_argument("--checkpoints", required=True, type=Path)
    args = parser.parse_args()
    configure(args.work)
    with np.load(args.work / "images.npz") as file:
        images = dict(file)
    if args.step == "decode":
        decode(args.work, args.size, images)
        return
    reference(importlib.import_module(f"ultralytics_exporter.families.{args.family}"), args.checkpoints, args.work, args.size, images)


if __name__ == "__main__":
    main()
