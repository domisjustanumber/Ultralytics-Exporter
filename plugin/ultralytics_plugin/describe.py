"""The files that tell FreeMoCap how to run a converted model: the landmark schema, the sidecar and the pipelines."""

from pathlib import Path

from freemocap_plugin_kit import converter

from ultralytics_exporter.families import yolo26_pose
from ultralytics_exporter.sidecar.build import SCHEMA_VERSION, WEIGHTS_LICENSE, build_sidecar

PLUGIN = "ultralytics"
# The points of `yolo26_pose.LANDMARK_SCHEMA`, a schema of skellytracker, in its order.
SIDED = ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")
COCO17 = ["nose", *(f"{side}_{part}" for part in SIDED for side in ("left", "right"))]


def usable_points(names: list[str]) -> list[str] | None:
    """The keypoint names of a model. None when it has only numbers, or names that a sidecar does not permit."""
    try:
        names = converter.point_names(names)
    except ValueError:
        return None
    return None if all(name.isdecimal() for name in names) else names


def describe(
    work: Path, name: str, files: dict[str, Path], size: str, points: list[str] | None, place: converter.DetectorPlace | None
) -> dict[str, list[Path]]:
    """Write the sidecar, the pipeline and the landmark schema. Return the arguments of `Host.done`.

    A model with the points of COCO17 gets the schema and the lines that FreeMoCap knows. Other points get a schema of
    their own and no lines, because ultralytics keeps no lines in a model.
    """
    model = converter.model_id(name)
    schema, skeletons, schemas, pipelines = None, None, [], []
    if points:
        pipelines = [pose_pipeline(model, name, size, len(points))]
    elif place:
        pipelines = [converter.detector_pipeline(place, PLUGIN, model, name, size)]
    if points == COCO17:
        schema, skeletons = yolo26_pose.LANDMARK_SCHEMA, yolo26_pose.SKELETONS
    elif points:
        schema = converter.schema_name(PLUGIN, model)
        schemas = [{"name": schema, "source": f"The training data of the user for the model {name}", "groups": [{"name": "points", "points": points}]}]
    sidecar = build_sidecar(
        {size: files},
        version=converter.MODEL_VERSION,
        model_id=model,
        display_name=name,
        license=converter.license_block(WEIGHTS_LICENSE["id"]),
        source=PLUGIN,
        points=points,
        landmark_schema=schema,
        skeletons=skeletons,
    )
    return converter.write_files(work, [{"schema_version": SCHEMA_VERSION, **sidecar}], pipelines, schemas)


def pose_pipeline(model: str, name: str, size: str, count: int) -> dict:
    """The pose model alone, for the one subject with the best score."""
    params = {"key": converter.model_key(PLUGIN, model), "size": size}
    return {
        "schema_version": "2.0.0-alpha.3",
        "pipeline_id": model,
        "name": name,
        "source": converter.source(PLUGIN),
        "description": f"Your Ultralytics pose model: {count} points of one subject, on each frame.",
        "nodes": [{"id": "subject", "type": "onnx_model", "inputs": {"image": "frame.image"}, "params": params}],
        "outputs": {"keypoints": "subject.keypoints"},
    }
