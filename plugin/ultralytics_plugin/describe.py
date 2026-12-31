"""The files that tell FreeMoCap how to run a converted model: the landmark schema, the sidecar and the pipelines."""

import copy
import re
from pathlib import Path

import yaml

from ultralytics_exporter.families import yolo26_pose
from ultralytics_exporter.sidecar.build import WEIGHTS_LICENSE, build_sidecar, sidecar_bytes

PLUGIN = "ultralytics"
VERSION = "1.0.0"  # Of each imported model. A new import with the same name replaces the old one.
SOURCE = {"name": PLUGIN, "version": VERSION}
# The points of `yolo26_pose.LANDMARK_SCHEMA`, a schema of skellytracker, in its order.
SIDED = ("eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle")
COCO17 = ["nose", *(f"{side}_{part}" for part in SIDED for side in ("left", "right"))]
WINDOWS_NAMES = re.compile(r"con|prn|aux|nul|com[0-9]|lpt[0-9]")


def model_id_for(name: str) -> str:
    """The ID of a model with this name. A name with no Latin letter or digit gives `model`."""
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].rstrip("-")
    return words if words[:1].isalpha() and not WINDOWS_NAMES.fullmatch(words) else f"model-{words}".rstrip("-")


def names_problem(names: list[str], count: int) -> str | None:
    """Why these names cannot be the keypoint names of the model."""
    if len(names) != count:
        return f"The model has {count} keypoints. Give {count} names, one on each line."
    if len(set(names)) != count:
        return "Two keypoints have the same name."
    return None


def clean_names(names: list[str]) -> list[str]:
    return [re.sub(r"[\s/]+", "_", name.strip()) for name in names]


def need_names(names: list[str]) -> bool:
    """True when the model has only numbers for its keypoints, or two equal names."""
    return all(name.isdecimal() for name in names) or len(set(names)) != len(names)


def write_model(work: Path, name: str, files: dict[str, Path], size: str, points: list[str] | None) -> dict[str, list[Path]]:
    """Write the sidecar beside its ONNX files, and the landmark schema of a pose model.

    A model with the points of COCO17 gets the schema and the lines that FreeMoCap knows. Other points get a schema of
    their own and no lines, because ultralytics keeps no lines in a model.
    """
    model_id, written = model_id_for(name), {}
    schema = skeletons = None
    if points == COCO17:
        schema, skeletons = yolo26_pose.LANDMARK_SCHEMA, yolo26_pose.SKELETONS
    elif points:
        schema = f"{PLUGIN}_{model_id.replace('-', '_')}"
        content = {"name": schema, "source": f"The training data of the user for the model {name}", "groups": [{"name": "points", "points": points}]}
        written["landmark_schemas"] = [_write(work / "landmark_schemas" / f"{schema}.yaml", content)]
    sidecar = build_sidecar(
        {size: files},
        version=VERSION,
        model_id=model_id,
        display_name=name,
        license={
            "model": WEIGHTS_LICENSE,
            "training_data": "unknown",
            "training_data_unknown_reason": "The user trained the model. The plugin does not ask for the images.",
        },
        source=PLUGIN,
        points=points,
        landmark_schema=schema,
        skeletons=skeletons,
    )
    path = work / PLUGIN / model_id / f"{model_id}.yaml"
    path.write_bytes(sidecar_bytes(sidecar))
    return {"models": [path], **written}


def pose_pipeline(name: str, size: str, count: int) -> dict:
    """The pose model alone, for the one subject with the best score."""
    return {
        "schema_version": "2.0.0-alpha.3",
        "pipeline_id": model_id_for(name),
        "name": name,
        "source": SOURCE,
        "description": f"Your Ultralytics pose model: {count} points of one subject, on each frame.",
        "nodes": [{"id": "subject", "type": "onnx_model", "inputs": {"image": "frame.image"}, "params": {"key": _key(name), "size": size}}],
        "outputs": {"keypoints": "subject.keypoints"},
    }


def detector_node(pipeline: dict, detectors: set[str]) -> int | None:
    """The place of the one node of a pipeline that runs a box detector. None when there is no such node, or more than one."""
    found = [
        place
        for place, node in enumerate(pipeline["nodes"])
        if node["type"] == "onnx_model" and node["params"]["key"].partition("==")[0] in detectors
    ]
    return found[0] if len(found) == 1 else None


def detector_pipeline(pipeline: dict, place: int, name: str, size: str, keep: str | None) -> dict:
    """A copy of an installed pipeline that finds the subject with the model of the user. `keep` is the class to use."""
    ours = copy.deepcopy(pipeline)
    params = ours["nodes"][place]["params"]
    # The settings of the old detector are for the old detector: its hash, its precision and its decode.
    kept = {key: params[key] for key in ("max_instances", "execution_provider", "ep_options") if key in params}
    ours["nodes"][place]["params"] = {
        "key": _key(name),
        "size": size,
        **kept,
        **({"object_decode": {"keep_classes": [keep]}} if keep else {}),
    }
    ours.update(
        pipeline_id=model_id_for(name),
        name=f"{pipeline['name']} with {name}",
        source=SOURCE,
        description=f"The pipeline {pipeline['name']}. Your Ultralytics model {name} finds the subject.",
    )
    return ours


def write_pipeline(work: Path, pipeline: dict) -> Path:
    return _write(work / "pipelines" / f"{pipeline['pipeline_id']}.pipeline.yaml", pipeline)


def _key(name: str) -> str:
    return f"{model_id_for(name)}@{PLUGIN}=={VERSION}"


def _write(path: Path, content: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n")
    return path
