"""The convert step with a stand-in for ultralytics. `check_convert.py` runs the real library."""

import sys
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.export import convert as step
from ultralytics_exporter.export.compare import compared
from ultralytics_exporter.export.graph import read_graph
from ultralytics_exporter.sidecar.build import WEIGHTS_LICENSE, build_sidecar, sidecar_bytes

POINTS = ["snout", "tail"]


def make_onnx(path, size=640, task="detect", **more):
    """A small file with the metadata that the upstream exporter writes."""
    metadata = {"description": "trained on C:/private/data.yaml", "task": task, "names": "{0: 'mouse', 1: 'no'}"} | more
    values = 6
    if task == "pose":
        metadata = {"kpt_shape": "[2, 3]", "kpt_names": str({0: POINTS, 1: POINTS})} | metadata
        values += 2 * int(metadata["kpt_shape"][-2])
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [3, 3, size, size])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [3, 300, values])
    shape = helper.make_tensor("shape", TensorProto.INT64, [3], [3, 300, values])
    node = helper.make_node("ConstantOfShape", ["shape"], ["output0"])
    model = helper.make_model(helper.make_graph([node], "g", [x], [y], [shape]))
    helper.set_model_props(model, metadata)
    onnx.save(model, path)
    return path


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A training folder. The stand-in model has a training size of 320 and fails for the precision in `fails`."""
    folder = tmp_path / "train"
    (folder / "weights").mkdir(parents=True)
    (folder / "weights" / "best.pt").write_bytes(b"weights")

    def load(checkpoint, sha256=None):
        def export(imgsz, quantize, **settings):
            if quantize == model.fails:
                raise RuntimeError("no export")
            return str(make_onnx(checkpoint.with_suffix(".onnx"), imgsz))

        model.export = export
        return model

    model = SimpleNamespace(overrides={"imgsz": 320}, fails=None)
    monkeypatch.setattr(step, "load", load)
    return SimpleNamespace(folder=folder, out=tmp_path / "out", model=model)


def metadata(path):
    return {p.key: p.value for p in onnx.load(path).metadata_props}


def test_a_model_of_a_user_gives_its_own_facts_and_no_private_path(run):
    files, facts = step.convert(run.folder, run.out, "mine")
    assert [p.name for p in files.values()] == ["mine_b3_fp32.onnx", "mine_b3_fp16.onnx"] == sorted(p.name for p in run.out.iterdir())[::-1]
    assert facts["classes"] == ["mouse", "no"] and facts["input"][2] == [3, 3, 320, 320]
    assert all("private" not in str(metadata(path)) for path in files.values())
    assert [p.name for p in run.folder.rglob("*")] == ["weights", "best.pt"]


def test_a_published_model_stays_the_file_of_the_upstream_exporter(run):
    files, facts = step.convert(run.folder / "weights" / "best.pt", run.out, "n", precisions=("fp32",), image_size=640, sha256="known")
    assert "description" in metadata(files["fp32"]) and facts["input"][2] == [3, 3, 640, 640]


def test_an_error_leaves_no_file(run):
    run.model.fails = 16
    with pytest.raises(RuntimeError, match="no export"):
        step.convert(run.folder, run.out, "mine")
    assert not any(run.out.iterdir())


def test_a_source_without_a_checkpoint_is_refused(tmp_path):
    (tmp_path / "model.onnx").touch()
    for source in (tmp_path, tmp_path / "model.onnx", tmp_path / "missing.pt"):
        with pytest.raises(ValueError, match="weights/best.pt"):
            step.find_checkpoint(source)


def test_no_checkpoint_loads_when_the_hash_or_the_safe_load_is_wrong(tmp_path, monkeypatch):
    def forbidden(checkpoint):
        raise AssertionError("the checkpoint was loaded")

    tasks = SimpleNamespace(SAFE_LOAD=False, _SafeLoad=SimpleNamespace(SUPPORTED=True))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=forbidden))
    monkeypatch.setitem(sys.modules, "ultralytics.nn", SimpleNamespace(tasks=tasks))
    (tmp_path / "best.pt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="SHA-256"):
        step.load(tmp_path / "best.pt", "0" * 64)
    with pytest.raises(RuntimeError, match="safe load is off"):
        step.load(tmp_path / "best.pt")


def test_only_detections_that_a_pipeline_can_use_are_compared():
    assert compared(np.array([0.002, 0.9, 0.24, 0.25])).tolist() == [1, 3]
    assert compared(np.array([0.002, 0.2])).tolist() == [1, 0]  # nothing to use: the guesses
    assert len(compared(np.full(300, 0.9))) == 10


def test_keypoint_names_of_a_file(tmp_path):
    path = tmp_path / "pose.onnx"
    assert read_graph(make_onnx(path, task="pose"))["points"] == POINTS
    model = onnx.load(make_onnx(path, task="pose"))
    del model.metadata_props[[p.key for p in model.metadata_props].index("kpt_names")]
    onnx.save(model, path)
    assert read_graph(path)["points"] == ["0", "1"]  # an older checkpoint has no names
    assert read_graph(make_onnx(path, task="pose", kpt_names="{0: ['left ear', 'a/b']}"))["points"] == ["left_ear", "a_b"]
    for names, message in (({0: POINTS, 1: ["a", "b"]}, "different keypoint names"), ({0: ["a"]}, "2 keypoints and 1")):
        with pytest.raises(ValueError, match=message):
            read_graph(make_onnx(path, task="pose", kpt_names=str(names)))


@pytest.mark.parametrize("values", [2, 3])
def test_skellytracker_accepts_a_pose_model_of_a_user(tmp_path, values):
    path = make_onnx(tmp_path / "mine_b3_fp32.onnx", 320, "pose", kpt_shape=f"[2, {values}]")
    sidecar = build_sidecar(
        {"n": {"fp32": path}}, version="0", model_id="mine", display_name="Mine", landmark_schema="MINE",
        license={"model": WEIGHTS_LICENSE, "training_data": "unknown", "training_data_unknown_reason": "The user gave none."},
    )  # fmt: skip
    schemas = tmp_path / "landmark_schemas"
    schemas.mkdir()
    (schemas / "MINE.yaml").write_text(f"name: MINE\nsource: made for this test\ngroups:\n  - name: points\n    points: {POINTS}\n", encoding="utf-8", newline="\n")
    (tmp_path / "mine.yaml").write_bytes(sidecar_bytes(sidecar))
    loaded = load_sidecar(tmp_path / "mine.yaml", tmp_path, tmp_path)
    assert loaded.keypoint.point_names == POINTS and loaded.object.classes == ["mouse", "no"]
