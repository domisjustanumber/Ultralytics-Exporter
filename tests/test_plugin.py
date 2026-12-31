"""The parts of the FreeMoCap plugin that need no ultralytics. `tests/check_plugin.py` runs the complete plugin."""

import ast
import sys
import zipfile
from pathlib import Path

import onnx
import pytest
import skellytracker
import yaml
from onnx import TensorProto, helper

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "plugin"), str(ROOT / "tools")]

import build_plugin  # noqa: E402
from ultralytics_plugin import describe  # noqa: E402

DETECTOR = {"id": "person", "type": "onnx_model", "inputs": {"image": "frame.image"},
            "params": {"key": "finder@someone==1.0.0", "size": "m", "sidecar_sha256": "0" * 64, "precision": "fp16", "max_instances": 2,
                       "object_decode": {"min_score": 0.5}}}  # fmt: skip
PIPELINE = {"pipeline_id": "old", "name": "Old", "source": {"name": "someone", "version": "1"}, "nodes": [DETECTOR], "outputs": {}}


@pytest.mark.parametrize(
    ("name", "model_id"),
    [("My mouse 2", "my-mouse-2"), ("26 mice", "model-26-mice"), ("小鼠", "model"), ("con", "model-con"), ("a" * 39 + " b", "a" * 39)],
)
def test_model_id(name, model_id):
    assert describe.model_id_for(name) == model_id


def test_keypoint_names():
    assert describe.need_names(["0", "1"]) and describe.need_names(["left_ear", "left_ear"])
    assert not describe.need_names(["snout", "1"])
    names = describe.clean_names([" left ear ", "a/b"])
    assert names == ["left_ear", "a_b"] and describe.names_problem(names, 2) is None
    assert "Give 3 names" in describe.names_problem(names, 3)
    assert "same name" in describe.names_problem(["a", "a"], 2)


def pose_file(work, points):
    """An ONNX file with the input, the output and the facts of a converted pose model."""
    path = work / "ultralytics/my-model/my-model-64x64_b3_fp32.onnx"
    path.parent.mkdir(parents=True)
    ends = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in (("images", [3, 3, 64, 64]), ("output0", [3, 300, 6 + 3 * len(points)]))]  # fmt: skip
    model = helper.make_model(helper.make_graph([helper.make_node("Identity", ["images"], ["output0"])], "g", ends[:1], ends[1:]))
    facts = {"names": "{0: 'person'}", "task": "pose", "kpt_shape": f"[{len(points)}, 3]", "kpt_names": str({0: points})}
    helper.set_model_props(model, facts)
    onnx.save(model, path)
    return {"fp32": path}


def test_only_the_layout_that_freemocap_knows_gets_lines(tmp_path):
    schemas = Path(skellytracker.__file__).parent / "core/model_zoo/landmark_schemas"
    known = yaml.safe_load((schemas / "COCO17.yaml").read_text(encoding="utf-8"))
    assert [point for group in known["groups"] for point in group["points"]] == describe.COCO17

    def keypoint(name, points):
        written = describe.write_model(tmp_path / name, "My model", pose_file(tmp_path / name, points), "64x64", points)
        return yaml.safe_load(written["models"][0].read_bytes())["keypoint"], written.get("landmark_schemas")

    body, own = keypoint("body", describe.COCO17)
    assert (body["landmark_schema"], len(body["skeletons"][0]["edges"]), own) == ("COCO17", 19, None)
    swapped = [describe.COCO17[0], describe.COCO17[2], describe.COCO17[1], *describe.COCO17[3:]]
    for name, points in (("order", swapped), ("mouse", ["snout", "tail"])):
        other, own = keypoint(name, points)
        assert (other["landmark_schema"], other["skeletons"], len(own)) == ("ultralytics_my_model", [], 1)


def test_a_copy_of_a_pipeline_gets_the_model_of_the_user():
    place = describe.detector_node(PIPELINE, {"finder@someone"})
    ours = describe.detector_pipeline(PIPELINE, place, "Mouse", "640x640", "mouse")
    assert ours["nodes"][0]["params"] == {"key": "mouse@ultralytics==1.0.0", "size": "640x640", "max_instances": 2,
                                          "object_decode": {"keep_classes": ["mouse"]}}  # fmt: skip
    assert (ours["pipeline_id"], ours["source"]["name"]) == ("mouse", "ultralytics")
    assert PIPELINE["pipeline_id"] == "old" and DETECTOR["params"]["size"] == "m", "the installed pipeline changed"
    assert "object_decode" not in describe.detector_pipeline(PIPELINE, place, "Mouse", "640x640", None)["nodes"][0]["params"]


def test_a_pipeline_with_no_clear_detector_is_not_offered():
    assert describe.detector_node(PIPELINE, set()) is None
    assert describe.detector_node({**PIPELINE, "nodes": [DETECTOR, DETECTOR]}, {"finder@someone"}) is None


def test_the_zip_is_complete_and_repeatable(tmp_path):
    assert build_plugin.build(ROOT, tmp_path / "a.zip") == build_plugin.build(ROOT, tmp_path / "b.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        names = set(archive.namelist())
        code = {name: archive.read(name).decode() for name in names if name.endswith(".py")}
    assert {"LICENSE", "pyproject.toml", "uv.lock", "ultralytics_plugin/__main__.py"} <= names
    for name, text in code.items():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ultralytics_exporter"):
                path = node.module.replace(".", "/")
                assert {f"{path}.py", f"{path}/__init__.py"} & names, f"{name} imports {node.module}, which is not in the zip"
