"""Read the numbers and the names of a checkpoint, and make the network new. Nothing of the file runs.

A checkpoint of ultralytics is a pickle of a complete model. The safe load of ultralytics gives back that model, with the
hooks and the replaced functions that a hostile file put on it, and they run with the model. So this module does not use it.
"""

from pathlib import Path

HEADS = {"Detect": "detect", "v10Detect": "detect", "Pose": "pose", "Pose26": "pose"}
# The layers of the detect and pose models in `ultralytics/cfg/models`. `TorchVision` downloads weights, so it is not here.
LAYERS = frozenset(HEADS) | {
    *("A2C2f", "AConv", "ADown", "Bottleneck", "C2", "C2PSA", "C2f", "C2fCIB", "C3", "C3Ghost", "C3k2", "CBFuse", "CBLinear"),
    *("Concat", "Conv", "ELAN1", "GhostConv", "PSA", "RepNCSPELAN4", "SCDown", "SPP", "SPPELAN", "SPPF"),
    *("nn.ConvTranspose2d", "nn.Identity", "nn.MaxPool2d", "nn.Upsample", "nn.ZeroPad2d"),
}
# Older releases of ultralytics run this text as code.
ACTIVATIONS = {f"{module}.{name}()" for module in ("nn", "torch.nn") for name in ("SiLU", "ReLU", "LeakyReLU", "GELU", "Hardswish", "Mish")}


class _Inert:
    """The stand-in for each class and each function that a checkpoint names. It keeps its data and does nothing."""

    state: dict = {}

    def __init__(self, *_args, **_kwargs):
        pass

    def __setstate__(self, state):
        self.state = state if isinstance(state, dict) else {}


def _read(path: Path) -> dict:
    import torch

    torch.serialization.clear_safe_globals()  # A load by ultralytics permits its classes for the whole process.
    names = torch.serialization.get_unsafe_globals_in_checkpoint(path)  # It reads a file with the reader of `torch.load`.
    with torch.serialization.safe_globals([(_Inert, name) for name in names]):
        return torch.load(path, map_location="cpu", weights_only=True)


def _plain(value):
    """A copy of `value`, which can hold only text, numbers, lists and dicts."""
    if type(value) is dict:
        return {_plain(key): _plain(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_plain(item) for item in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"the checkpoint has a {type(value).__name__} in place of text or a number")


def _tensors(module: _Inert, prefix: str = "") -> dict:
    """The `state_dict` of a module that is only data."""
    state = module.state
    found = {prefix + name: value for name, value in state["_parameters"].items() if value is not None}
    for name, value in state["_buffers"].items():
        if value is not None and name not in state.get("_non_persistent_buffers_set", ()):
            found[prefix + name] = value
    for name, child in state["_modules"].items():
        found |= _tensors(child, f"{prefix}{name}.")
    return found


def read_checkpoint(path: Path, keep: tuple[str, ...] = ()) -> dict:
    """The checkpoint as ultralytics uses it, with a new network and with `keep` and the image size of the settings.

    It is a ValueError with a sentence for the user when the model is not a detect or pose model with a one-to-one head.
    """
    content = _read(path)
    saved = content.get("ema") or content["model"]
    plan = _plain(saved.state["yaml"])
    layers = [layer[2] for layer in plan["backbone"] + plan["head"]]
    task = HEADS.get(layers[-1])
    if task is None:
        raise UnsupportedError(f"a model with the head {layers[-1]} is not supported: only detect and pose")
    if unknown := sorted(set(layers) - LAYERS):
        raise UnsupportedError(f"it has the layer {unknown[0]}, which is not a layer of the YOLO models of ultralytics")
    if (activation := plan.get("activation")) and activation not in ACTIVATIONS:
        raise UnsupportedError(f"it has the activation {activation}, which is not one of {', '.join(sorted(ACTIVATIONS))}")

    from ultralytics.nn.tasks import DetectionModel, PoseModel

    network = {"detect": DetectionModel, "pose": PoseModel}[task](plan, ch=plan.get("channels", 3), verbose=False)
    if getattr(network.model[-1], "one2one_cv2", None) is None:
        raise UnsupportedError("the model has no one-to-one head, so it needs NMS. YOLO26 has this head. YOLO11 and YOLOv8 do not.")
    network.load_state_dict(_tensors(saved), strict=True)
    network.task, network.names = task, _plain(saved.state.get("names"))
    if task == "pose":
        network.kpt_names = _plain(saved.state.get("kpt_names"))
    settings = content.get("train_args")
    settings = {key: _plain(settings[key]) for key in ("imgsz", *keep) if key in settings} if type(settings) is dict else {}
    return {"model": network, "train_args": {**settings, "task": task}}


class UnsupportedError(ValueError):
    """The checkpoint is good, but the exporter cannot use the model."""
