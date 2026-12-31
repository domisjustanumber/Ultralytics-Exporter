"""The facts of a model that the upstream exporter writes in the ONNX file."""

import ast
import re
from pathlib import Path

# onnx is imported in the functions: the plugin shows its first screen before it needs onnx.


def keypoint_names(count: int, by_class: dict | None) -> list[str]:
    """The one name list of a pose model. `by_class` is `kpt_names` of ultralytics: the names for each class.

    A model with no names gets the numbers that ultralytics itself gives when a dataset names no keypoint. So does a model
    with another form than a list for each class: ultralytics does not check it.
    """
    if not (isinstance(by_class, dict) and by_class and all(isinstance(points, (list, tuple)) for points in by_class.values())):
        by_class = {0: range(count)}
    # The spec permits no whitespace and no `/` in a point name (V-post.keypoint.landmark_schema-3).
    clean = [[re.sub(r"[\s/]+", "_", str(name).strip()) for name in points] for points in by_class.values()]
    first, *others = clean
    if any(points != first for points in others):
        raise ValueError("the classes have different keypoint names. A sidecar has one list of names.")
    if len(first) != count:
        raise ValueError(f"the model has {count} keypoints and {len(first)} keypoint names")
    return first


def read_graph(path: Path) -> dict:
    """The task, the input, the output, the class names and the keypoints of an ONNX file with one input and one output."""
    import onnx

    model = onnx.load(path)
    (graph_input,), (graph_output,) = model.graph.input, model.graph.output

    def dtype(value) -> str:
        return onnx.helper.tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type).name

    def shape(value) -> list[int]:
        # A symbolic dim has the value 0 here, and the shape check of `build_sidecar` refuses it.
        return [dim.dim_value for dim in value.type.tensor_type.shape.dim]

    metadata = {p.key: p.value for p in model.metadata_props}
    names = ast.literal_eval(metadata["names"])
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"{path.name}: the class indices have a gap")
    facts = {
        "task": metadata["task"],
        "input": (graph_input.name, dtype(graph_input), shape(graph_input)),
        "output": (graph_output.name, dtype(graph_output), shape(graph_output)),
        "classes": [names[i] for i in range(len(names))],
        "points": None,
        "point_values": None,
    }
    if facts["task"] == "pose":
        count, facts["point_values"] = ast.literal_eval(metadata["kpt_shape"])
        facts["points"] = keypoint_names(count, ast.literal_eval(metadata.get("kpt_names", "None")))
    return facts


def remove_description(path: Path) -> None:
    """Remove the metadata key `description`. Ultralytics writes the path of the dataset of the user in it."""
    import onnx

    model = onnx.load(path)
    kept = [p for p in model.metadata_props if p.key != "description"]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    onnx.save(model, path)
