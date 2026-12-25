"""Export checkpoints with the exporter of ultralytics. Run it in the environment of export-env/:

    uv run --project export-env --no-sync python -m ultralytics_exporter.export.raw_export \\
        --family yolo26_detect --checkpoints <folder> --out temp/raw --sizes n --precisions fp32 --batches 3
"""

import argparse
import hashlib
import importlib
import os
import shutil
import tempfile
from pathlib import Path

from ultralytics_exporter.export.node_order import sort_nodes

IMAGE_SIZE = 640
MAX_DETECTIONS = 300
QUANTIZE = {"fp32": 32, "fp16": 16}


def load_strict(checkpoint: Path, sha256: str, task: str):
    """Load a checkpoint of known bytes, and check that each key of it matches a parameter of the model."""
    # A checkpoint is a pickle: check its bytes before the load.
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{checkpoint.name}: the SHA-256 is not the value of the family")
    from ultralytics import YOLO

    model = YOLO(checkpoint, task=task)
    if model.task != task or not hasattr(model.model.model[-1], "one2one_cv2"):
        raise ValueError(f"{checkpoint.name}: not a {task} model with a one-to-one head")
    type(model.model)(model.model.yaml, verbose=False).load_state_dict(model.model.state_dict(), strict=True)
    return model


def export_one(family, size: str, precision: str, batch: int, checkpoints: Path, out: Path) -> Path:
    name, sha256 = family.CHECKPOINTS[size]
    out.mkdir(parents=True, exist_ok=True)
    # The upstream exporter writes beside the checkpoint, so it works on a copy in a clean folder.
    with tempfile.TemporaryDirectory(dir=out) as work:
        checkpoint = Path(shutil.copy(checkpoints / name, work))
        made = load_strict(checkpoint, sha256, family.TASK).export(
            format="onnx",
            imgsz=IMAGE_SIZE,
            batch=batch,
            quantize=QUANTIZE[precision],
            nms=False,
            max_det=MAX_DETECTIONS,
            device="cpu",
        )
        if precision == "fp16":
            sort_nodes(Path(made))
        target = out / f"{family.MODEL_ID}-{size}_b{batch}_{precision}.onnx"
        os.replace(made, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=["yolo26_detect", "yolo26_pose"])
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=list("nsmlx"), choices=list("nsmlx"))
    parser.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 2, 3, 6])
    args = parser.parse_args()
    # Before the first import of ultralytics: no usage data, no automatic install, no settings in the user folder.
    config = (args.out / "ultralytics-config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config))

    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    for size in args.sizes:
        for precision in args.precisions:
            for batch in args.batches:
                path = export_one(family, size, precision, batch, args.checkpoints, args.out)
                print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
