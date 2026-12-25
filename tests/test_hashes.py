import onnx
import pytest
from onnx import TensorProto, helper

from ultralytics_exporter.export.hashes import sha256_without_date


def write(path, date="2026-01-01", weight=1.0, stride="32"):
    x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in "xy")
    weights = [helper.make_tensor("w", TensorProto.FLOAT, [1], [weight])]
    model = helper.make_model(helper.make_graph([helper.make_node("Mul", ["x", "w"], ["y"])], "g", [x], [y], weights))
    helper.set_model_props(model, {"date": date, "stride": stride})
    onnx.save(model, path)
    return sha256_without_date(path)


def test_the_date_does_not_change_the_hash(tmp_path):
    assert write(tmp_path / "a.onnx") == write(tmp_path / "b.onnx", date="2026-12-25")


@pytest.mark.parametrize("change", [{"weight": 2.0}, {"stride": "16"}])
def test_each_other_change_changes_the_hash(tmp_path, change):
    assert write(tmp_path / "a.onnx") != write(tmp_path / "b.onnx", **change)
