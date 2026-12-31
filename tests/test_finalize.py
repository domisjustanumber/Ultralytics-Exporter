import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest
from onnx import TensorProto, helper

from ultralytics_exporter.export.finalize import FP16, finalize
from ultralytics_exporter.families import UPSTREAM

family = SimpleNamespace(MODEL_ID="m", CHECKPOINTS={"n": ("m.pt", "0" * 64)}, SIDECAR_FOLDER="detectors/m")


def make_run(folder, date, op="Abs", version=UPSTREAM["version"]):
    folder.mkdir()
    for precision in ("fp32", "fp16"):
        for batch in (1, 2, 3, 6):
            x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [batch]) for n in "xy")
            model = helper.make_model(helper.make_graph([helper.make_node(op, ["x"], ["y"])], "g", [x], [y]))
            helper.set_model_props(model, {"date": date, "version": version})
            onnx.save(model, folder / f"m-n_b{batch}_{precision}.onnx")
    return folder


def test_the_record_names_each_file(tmp_path):
    runs = [make_run(tmp_path / "a", "1"), make_run(tmp_path / "b", "2")]
    record = json.loads(finalize(family, runs, tmp_path / "root", "c" * 40).read_text(encoding="utf-8"))
    assert len(record["files"]) == 8
    assert all((tmp_path / "root" / file["path"]).is_file() for file in record["files"])
    assert {file["path"].startswith("detectors/m/") for file in record["files"] if file["batch"] == 3} == {True}
    assert [bool(file["graph_changes"]) for file in record["files"]] == [False] * 4 + [True] * 4


def test_one_different_file_is_refused_before_the_first_copy(tmp_path):
    runs = [make_run(tmp_path / "a", "1"), make_run(tmp_path / "b", "1")]
    last = "m-n_b6_fp16.onnx"
    (make_run(tmp_path / "other", "1", op="Neg") / last).replace(runs[1] / last)
    with pytest.raises(ValueError, match="two equal exports"):
        finalize(family, runs, tmp_path / "root", "c" * 40)
    assert not (tmp_path / "root").exists()


def test_one_run_given_two_times_is_refused(tmp_path):
    run = make_run(tmp_path / "a", "1")
    with pytest.raises(ValueError, match="one folder"):
        finalize(family, [run, tmp_path / "b" / ".." / "a"], tmp_path / "root", "c" * 40)


def test_a_file_of_another_upstream_version_is_refused(tmp_path):
    runs = [make_run(tmp_path / name, "1", version="8.0.0") for name in "ab"]
    with pytest.raises(ValueError, match="made by ultralytics 8.0.0"):
        finalize(family, runs, tmp_path / "root", "c" * 40)


def test_the_versions_in_the_record_are_the_pins_of_the_export_environment():
    pins = tomllib.loads((Path(__file__).parents[1] / "export-env/pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    assert {f"ultralytics=={UPSTREAM['version']}", f"onnxruntime=={FP16['version']}"} <= set(pins)
