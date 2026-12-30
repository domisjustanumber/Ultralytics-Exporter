"""Build a sidecar from ONNX files of the convert step. It needs no skellytracker, so it runs in each environment.

The values here are of the library ultralytics: they are the same for each model of a task. The class names, the
keypoint names and the shapes come from the ONNX files. The caller gives what no file holds.
"""

import hashlib
from pathlib import Path

import yaml

from ultralytics_exporter.export.graph import read_graph
from ultralytics_exporter.families import BATCH, MIN_SCORE, UPSTREAM

SCHEMA_VERSION = "2.0.0-alpha.2"
WEIGHTS_LICENSE = {
    "id": "AGPL-3.0-only",
    "url": f"https://github.com/ultralytics/ultralytics/blob/{UPSTREAM['commit']}/LICENSE",
}
FIELDS = ["x1", "y1", "x2", "y2", "score", "class_index"]
ROLES = {"detect": ["object_detector"], "pose": ["object_detector", "keypoint_detector"]}


def build_sidecar(
    sizes: dict[str, dict[str, Path]],
    *,
    version: str,
    model_id: str,
    display_name: str,
    license: dict,
    source: str = "ultralytics-exporter",
    points: list[str] | None = None,
    landmark_schema: str | None = None,
    skeletons: list[dict] | None = None,
) -> dict:
    """The sidecar of one model. `sizes` holds the batch 3 file of each precision of each size.

    A pose model needs the name of a landmark schema that holds its keypoint names. `points` replaces the names of the
    files, in the same order.
    """
    graphs = {path.name: read_graph(path) for files in sizes.values() for path in files.values()}
    # One contract for each size and each precision: the family invariant of the spec.
    first = next(iter(graphs.values()))
    if different := [name for name, graph in graphs.items() if graph != first]:
        raise ValueError(f"these files have a different input, output or class list: {different}")
    (input_name, input_dtype, input_shape), (output_name, output_dtype, output_shape) = first["input"], first["output"]
    batch, channels, height, width = input_shape
    if (batch, channels) != (BATCH, 3) or not height or not width or output_shape[0] != BATCH or 0 in output_shape:
        raise ValueError(f"not a static batch {BATCH} graph: {input_shape} -> {output_shape}")

    packed, keypoint = {}, {}
    if first["points"]:
        points = points or first["points"]
        if len(points) != len(first["points"]):
            raise ValueError(f"the model has {len(first['points'])} keypoints, not {len(points)}")
        # Two values for each keypoint: the model gives no keypoint score.
        packed = {"packed_keypoints": {"offset": len(FIELDS), "components": ["x", "y", "score"][: first["point_values"]]}}
        keypoint = {
            "keypoint": {
                "estimator_type": "bottom_up",
                "geometry": "2d",
                "landmark_schema": landmark_schema,
                "point_names": points,
                "skeletons": skeletons or [],
                # The upstream predictor clamps each keypoint to the source image (utils/ops.py:845).
                "decode": {"method": "coordinate", "clamp_keypoints": True},
            }
        }
    return {
        "source": {"name": source, "version": version},
        "model_id": model_id,
        "display_name": display_name,
        "role": ROLES[first["task"]],
        "license": license,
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
                "fields": FIELDS,
                **packed,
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
        **keypoint,
        "sizes": {
            size: {
                "input": {"shape": [-1, channels, height, width], "resize": {"target_size": [height, width]}},
                "onnx": {
                    "precision_artifacts": {
                        precision: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for precision, path in files.items()
                    },
                    "output_shapes": [output_shape],
                },
            }
            for size, files in sizes.items()
        },
    }


class _NoAliases(yaml.SafeDumper):
    def ignore_aliases(self, data) -> bool:
        return True


def sidecar_bytes(sidecar: dict) -> bytes:
    body = yaml.dump(sidecar, Dumper=_NoAliases, sort_keys=False, allow_unicode=True, width=1000)
    # The spec wants quotes on the version. PyYAML writes none.
    return f'schema_version: "{SCHEMA_VERSION}"\n{body}'.encode()
