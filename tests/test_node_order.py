import onnx
import pytest
from onnx import TensorProto, helper

from ultralytics_exporter.export.node_order import sort_nodes


def save(path, nodes):
    x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [1]) for n in "xy")
    model = helper.make_model(helper.make_graph(nodes, "g", [x], [y]))
    helper.set_model_props(model, {"date": "2026-12-25"})
    onnx.save(model, path)
    return model


def test_only_the_order_changes(tmp_path):
    nodes = [helper.make_node("Neg", ["b"], ["y"]), helper.make_node("Abs", ["a"], ["b"]), helper.make_node("Cast", ["x"], ["a"], to=1)]
    before = save(tmp_path / "m.onnx", nodes)
    sort_nodes(tmp_path / "m.onnx")
    after = onnx.load(tmp_path / "m.onnx")
    assert [n.op_type for n in after.graph.node] == ["Cast", "Abs", "Neg"]
    after.graph.ClearField("node")
    after.graph.node.extend(before.graph.node)
    assert after == before


def test_a_graph_with_no_order_is_refused(tmp_path):
    save(tmp_path / "m.onnx", [helper.make_node("Abs", ["missing"], ["y"])])
    with pytest.raises(ValueError, match="no order exists"):
        sort_nodes(tmp_path / "m.onnx")
