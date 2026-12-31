import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers.float16 import convert_float_to_float16

from ultralytics_exporter.parity.fp16_overflow import largest_value


def test_a_nan_between_other_values_is_the_largest_value(tmp_path):
    x, y = (helper.make_tensor_value_info(name, TensorProto.FLOAT, [3, 8]) for name in ("x", "y"))
    nodes = [helper.make_node("Log", ["x"], ["inner"]), helper.make_node("Neg", ["inner"], ["y"])]
    model = helper.make_model(helper.make_graph(nodes, "g", [x], [y]), opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    onnx.save(model, tmp_path / "fp32.onnx")
    onnx.save(convert_float_to_float16(model, keep_io_types=True), tmp_path / "fp16.onnx")
    tensors = np.ones((3, 8), np.float32)
    tensors[1, 3] = -1.0
    value, name, *_ = largest_value(tmp_path / "fp32.onnx", tmp_path / "fp16.onnx", tensors)
    assert np.isnan(value) and name in ("inner", "y")


def test_it_finds_a_value_between_two_nodes_in_the_last_image(tmp_path):
    x, y = (helper.make_tensor_value_info(name, TensorProto.FLOAT, [3, 2]) for name in ("x", "y"))
    big, small = (numpy_helper.from_array(np.array(value, np.float32), name) for value, name in ((1000.0, "big"), (0.001, "small")))
    nodes = [helper.make_node("Mul", ["x", "big"], ["inner"]), helper.make_node("Mul", ["inner", "small"], ["y"])]
    model = helper.make_model(helper.make_graph(nodes, "g", [x], [y], [big, small]), opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    onnx.save(model, tmp_path / "fp32.onnx")
    onnx.save(convert_float_to_float16(model, keep_io_types=True), tmp_path / "fp16.onnx")
    tensors = np.zeros((4, 2), np.float32)
    tensors[3, 1] = -40.0  # Not in a full batch of 3.
    # x, inner, y (float16 before its Cast), big and small.
    assert largest_value(tmp_path / "fp32.onnx", tmp_path / "fp16.onnx", tensors) == (40000.0, "inner", 5, [])
