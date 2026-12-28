"""Write the sidecar of a family from its batch 3 ONNX files, and load it with skellytracker.

    uv run python -m ultralytics_exporter.sidecar.writer --family yolo26_detect --root exports

The files must be in the sidecar folder of the family, under the export root.
"""

import argparse
import ast
import hashlib
import tempfile
import tomllib
from pathlib import Path

import onnx
import yaml
from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.families import BATCH, MIN_SCORE, PRECISIONS, UPSTREAM, load_family, published_onnx, sidecar_path

SCHEMA_VERSION = "2.0.0-alpha.2"
WEIGHTS_LICENSE = {
    "id": "AGPL-3.0-only",
    "url": f"https://github.com/ultralytics/ultralytics/blob/{UPSTREAM['commit']}/LICENSE",
}


def read_graph(path: Path) -> dict:
    """The input, the output, the class names and the keypoint names of an ONNX file with one input and one output."""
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
    return {
        "input": (graph_input.name, dtype(graph_input), shape(graph_input)),
        "output": (graph_output.name, dtype(graph_output), shape(graph_output)),
        "classes": [names[i] for i in range(len(names))],
        # A pose graph names the keypoints of each class. A detect graph has no such key.
        "points": ast.literal_eval(metadata["kpt_names"])[0] if "kpt_names" in metadata else None,
    }


def build_sidecar(family, root: Path, version: str) -> dict:
    sizes, graphs = {}, {}
    for size in family.CHECKPOINTS:
        artifacts = {}
        for precision in PRECISIONS:
            path = published_onnx(family, root, size, precision)
            graphs[path.name] = read_graph(path)
            artifacts[precision] = {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        sizes[size] = artifacts
    # One contract for each size and each precision: the family invariant of the spec.
    first = next(iter(graphs.values()))
    if different := [name for name, graph in graphs.items() if graph != first]:
        raise ValueError(f"these files have a different input, output or class list: {different}")
    (input_name, input_dtype, input_shape), (output_name, output_dtype, output_shape) = first["input"], first["output"]
    batch, channels, height, width = input_shape
    if (batch, channels) != (BATCH, 3) or not height or not width or output_shape[0] != BATCH or 0 in output_shape:
        raise ValueError(f"not a static batch {BATCH} graph: {input_shape} -> {output_shape}")

    return {
        "source": {"name": "ultralytics-exporter", "version": version},
        "model_id": family.MODEL_ID,
        "display_name": family.DISPLAY_NAME,
        "role": family.ROLE,
        "license": {"model": WEIGHTS_LICENSE, "training_data": family.TRAINING_DATA},
        "input": {
            "name": input_name,
            "dtype": {"fp32": input_dtype, "fp16": input_dtype},
            "color_format": "rgb",
            "normalization": "unit_float",
            "resize": {
                "method": "letterbox",
                "pad_position": "center",
                "rounding": "half_even",
                "pad_value": 114,
                "interpolation": "linear",
            },
        },
        "batching": {"batch": BATCH, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [
            {
                "name": output_name,
                "dtype": {"fp32": output_dtype, "fp16": output_dtype},
                "semantic": "packed_detections",
                **family.OUTPUT_FIELDS,
            }
        ],
        "object": {
            "classes": first["classes"],
            "decode": {
                "selection": "none",
                "box_format": "xyxy",
                "box_space": "pixel",
                "score_field": "score",
                "class_field": "class_index",
                "min_score": MIN_SCORE,
                "clamp_boxes": True,
                "max_detections": output_shape[1],
            },
        },
        **({"keypoint": family.KEYPOINT | {"point_names": first["points"]}} if first["points"] else {}),
        "sizes": {
            size: {
                "input": {"shape": [-1, channels, height, width], "resize": {"target_size": [height, width]}},
                "onnx": {"precision_artifacts": artifacts, "output_shapes": [output_shape]},
            }
            for size, artifacts in sizes.items()
        },
    }


class _NoAliases(yaml.SafeDumper):
    def ignore_aliases(self, data) -> bool:
        return True


def write_sidecar(family, root: Path) -> Path:
    """Write the sidecar under the export root. When skellytracker refuses it, the sidecar of the last run stays."""
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    sidecar = build_sidecar(family, root, pyproject["project"]["version"])
    body = yaml.dump(sidecar, Dumper=_NoAliases, sort_keys=False, allow_unicode=True, width=1000)
    # The spec wants quotes on the version. PyYAML writes none.
    data = f'schema_version: "{SCHEMA_VERSION}"\n{body}'.encode()
    with tempfile.TemporaryDirectory() as folder:
        # The spec gives the name of the file, so the draft has it in a root of its own.
        draft = sidecar_path(family, Path(folder))
        draft.parent.mkdir(parents=True)
        draft.write_bytes(data)
        load_sidecar(draft, folder)
    path = sidecar_path(family, root)
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(write_sidecar(args.family, args.root))


if __name__ == "__main__":
    main()
