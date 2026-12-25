"""Step 2 of the parity run: the values of the upstream library. Run it in the environment of export-env/:

    uv run --project export-env --no-sync python -m ultralytics_exporter.parity.upstream \\
        --family yolo26_detect --checkpoints <folder> --onnx <folder> --work temp/parity --size n

It writes <work>/upstream-<size>.npz. The docstring of `host.py` gives the other steps.
"""

import argparse
import importlib
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from ultralytics_exporter.export.raw_export import IMAGE_SIZE, MAX_DETECTIONS, load_strict

BATCH = 3
NO_THRESHOLD = 1e-9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=["yolo26_detect"])
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--size", required=True, choices=list("nsmlx"))
    parser.add_argument("--min-score", type=float, default=0.25)
    args = parser.parse_args()
    config = (args.work / "ultralytics-config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config))
    import onnxruntime
    import torch

    torch.set_num_threads(1)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    name, sha256 = family.CHECKPOINTS[args.size]
    with np.load(args.work / "images.npz") as file:
        images = dict(file)
    found = {}
    with tempfile.TemporaryDirectory(dir=args.work) as folder:
        model = load_strict(Path(shutil.copy(args.checkpoints / name, folder)), sha256, family.TASK)

        def predict(image: np.ndarray, min_score: float):
            return model.predict(
                image, imgsz=IMAGE_SIZE, rect=False, nms=False, conf=min_score, max_det=MAX_DETECTIONS, device="cpu", verbose=False
            )[0]

        for key, image in images.items():
            found[f"{key}__all"] = predict(image, NO_THRESHOLD).boxes.data.numpy()
            found[f"{key}__final"] = predict(image, args.min_score).boxes.data.numpy()
            if model.predictor.model.end2end is not True:
                raise RuntimeError("the upstream predictor did not use the one-to-one head")
            found[f"{key}__tensor"] = model.predictor.preprocess([image]).numpy()[0]
        # The export error in the final quantity: the upstream decode on the ONNX output of the upstream tensor.
        tensors = np.stack([found[f"{key}__tensor"] for key in images])
        padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
        for precision in ("fp32", "fp16"):
            path = args.onnx / f"{family.MODEL_ID}-{args.size}_b{BATCH}_{precision}.onnx"
            session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            source = session.get_inputs()[0].name
            raw = np.concatenate([session.run(None, {source: padded[i : i + BATCH]})[0] for i in range(0, len(padded), BATCH)])
            for index, (key, image) in enumerate(images.items()):
                found[f"{key}__raw_{precision}"] = raw[index]
                for name, min_score in (("all", NO_THRESHOLD), ("final", args.min_score)):
                    model.predictor.args.conf = min_score
                    rows = torch.from_numpy(raw[index : index + 1].copy())
                    result = model.predictor.postprocess(rows, torch.from_numpy(tensors[index : index + 1]), [image])[0]
                    found[f"{key}__onnx_{name}_{precision}"] = result.boxes.data.numpy()
    np.savez(args.work / f"upstream-{args.size}.npz", versions=np.array([torch.__version__, onnxruntime.__version__]), **found)
    print(f"upstream {args.size}: {len(images)} images, {sum(len(found[f'{key}__final']) for key in images)} detections")


if __name__ == "__main__":
    main()
