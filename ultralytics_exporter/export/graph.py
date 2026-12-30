"""The facts of a model that the upstream exporter writes in the ONNX file."""

import ast
import re
from pathlib import Path

import onnx


def read_graph(path: Path) -> dict:
    """The task, the input, the output, the class names and the keypoints of an ONNX file with one input and one output."""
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
        # The numbers are the names that ultralytics itself gives when a dataset names no keypoint.
        by_class = ast.literal_eval(metadata["kpt_names"]) if "kpt_names" in metadata else {0: range(count)}
        # The spec permits no whitespace and no `/` in a point name (V-post.keypoint.landmark_schema-3).
        first, *others = [[re.sub(r"[\s/]+", "_", str(name)) for name in points] for points in by_class.values()]
        if any(points != first for points in others):
            raise ValueError("the classes have different keypoint names. A sidecar has one list of names.")
        if len(first) != count:
            raise ValueError(f"the model has {count} keypoints and {len(first)} keypoint names")
        facts["points"] = first
    return facts


def remove_description(path: Path) -> None:
    """Remove the metadata key `description`. Ultralytics writes the path of the dataset of the user in it."""
    model = onnx.load(path)
    kept = [p for p in model.metadata_props if p.key != "description"]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    onnx.save(model, path)
