"""Convert one checkpoint of ultralytics to ONNX files: a published checkpoint, or a checkpoint that a user trained.

It runs in the environment of export-env/. Call `configure_upstream` before the first import of ultralytics. After a
change here, also run `tests/check_convert.py`: it trains models with ultralytics and converts them.
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from ultralytics_exporter.export.checkpoint import UnsupportedError, read_checkpoint
from ultralytics_exporter.export.graph import keypoint_names, read_graph, remove_description
from ultralytics_exporter.export.node_order import sort_nodes
from ultralytics_exporter.families import BATCH, IMAGE_SIZE, MAX_DETECTIONS, PRECISIONS, file_name

QUANTIZE = {"fp32": 32, "fp16": 16}


def configure_upstream(folder: Path) -> None:
    """Call it before the first import of ultralytics: no usage data, no automatic install, no settings in
    the user folder."""
    config = (folder / "ultralytics-config").resolve()
    config.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        ULTRALYTICS_SAFE_LOAD="true", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(config)
    )


def find_checkpoint(source: Path) -> Path:
    """The checkpoint of a training folder of ultralytics, or `source` itself when it is a checkpoint."""
    path = source / "weights" / "best.pt" if source.is_dir() else source
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError(f"{source.name}: give a .pt file, or a training folder that holds weights/best.pt")
    return path


def _refuse(*_args, **_kwargs):
    raise PermissionError("this process downloads nothing")


def load(checkpoint: Path, sha256: str | None = None):
    """Load a detect or pose model that has a one-to-one head.

    A file of a user can be hostile, so ultralytics gets a new network with the numbers of the file, and never the file
    itself. A published checkpoint has a known `sha256`, and only its ONNX files name its dataset.
    """
    if sha256 and hashlib.sha256(checkpoint.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{checkpoint.name}: the SHA-256 is not the value of the family")
    from ultralytics import YOLO
    from ultralytics.nn import tasks
    from ultralytics.utils import downloads

    downloads.safe_download = _refuse  # For the whole process: YOLO_OFFLINE does not stop each download.
    try:
        content = read_checkpoint(checkpoint, keep=("data",) if sha256 else ())
    except UnsupportedError:
        raise
    except Exception as error:  # A file can hold anything, so the error can have each type.
        raise ValueError(
            "the exporter cannot read the checkpoint. It is damaged, it comes from another release of ultralytics, or it is not a "
            "model of ultralytics"
        ) from error
    with mock.patch.object(tasks, "torch_safe_load", lambda *_args, **_kwargs: (content, str(checkpoint))):
        model = YOLO(checkpoint)
    model.overrides.setdefault("data", None)  # With no value, ultralytics looks for a dataset.
    return model


def read_model(model) -> tuple[list[str], list[str] | None, int]:
    """The class names, the keypoint names and the image size of a model of a user. It refuses a model that the later steps cannot use."""
    names = getattr(model.model, "names", None)
    names = dict(enumerate(names)) if isinstance(names, list) else names
    if not isinstance(names, dict) or set(names) != set(range(model.model.model[-1].nc)):
        raise ValueError("it does not have one name for each class")
    classes = [str(names[i]) for i in range(len(names))]
    if not all(name.strip() for name in classes):
        raise ValueError("a class has an empty name. Give each class a name in the data file of the training, and train again")
    seen = [name.strip() for name in classes]  # A user does not see the difference between "cat" and "cat ".
    if twice := sorted({name for name in seen if seen.count(name) > 1}):
        raise ValueError(f"two classes have the name {twice[0]}. Give each class another name in the data file of the training, and train again")
    channels = model.model.yaml.get("channels", 3)
    if channels != 3:
        raise ValueError(f"it takes pictures with {channels} color channels, and FreeMoCap gives 3")
    image_size = model.overrides.get("imgsz", IMAGE_SIZE)
    if type(image_size) is not int or image_size < 1:
        raise ValueError(f"its image size is {image_size}, and only one number is supported")
    points = keypoint_names(model.model.kpt_shape[0], getattr(model.model, "kpt_names", None)) if model.task == "pose" else None
    return classes, points, image_size


def convert(
    source: Path,
    out: Path,
    stem: str,
    *,
    precisions: tuple[str, ...] = PRECISIONS,
    batch: int = BATCH,
    image_size: int | None = None,
    sha256: str | None = None,
) -> tuple[dict[str, Path], dict]:
    """Write one ONNX file for each precision. Return the files and the facts of the model that a sidecar needs.

    `source` is a checkpoint or a training folder, and nothing is written there. `image_size` is by default the size of
    the training. A checkpoint with no `sha256` is of a user: its ONNX files do not get the path of the dataset.
    """
    checkpoint = find_checkpoint(source)
    out.mkdir(parents=True, exist_ok=True)
    # The upstream exporter writes beside the checkpoint, so it works on a copy. An error leaves no file in `out`.
    with tempfile.TemporaryDirectory(dir=out) as work:
        # A fixed name: ultralytics selects another model class for some file names.
        model = load(Path(shutil.copy(checkpoint, Path(work, "model.pt"))), sha256)
        done = {}
        for precision in precisions:
            made = Path(
                model.export(
                    format="onnx",
                    imgsz=image_size or model.overrides.get("imgsz", IMAGE_SIZE),
                    batch=batch,
                    quantize=QUANTIZE[precision],
                    nms=False,
                    max_det=MAX_DETECTIONS,
                    device="cpu",
                )
            )
            if precision == "fp16":
                sort_nodes(made)
            if sha256 is None:
                remove_description(made)
            done[precision] = made.replace(Path(work, file_name(stem, precision, batch)))
        facts = read_graph(done[precisions[0]])
        return {precision: path.replace(out / path.name) for precision, path in done.items()}, facts
