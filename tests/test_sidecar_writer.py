from types import SimpleNamespace

import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from ultralytics_exporter.families import yolo26_detect
from ultralytics_exporter.sidecar.writer import write_sidecar

family = SimpleNamespace(**{k: v for k, v in vars(yolo26_detect).items() if k.isupper()} | {"CHECKPOINTS": {"n": None, "s": None}})


def make_files(root, output_shape=(3, 300, 6), names="{0: 'person', 1: 'no'}", odd_file=None):
    folder = root / family.SIDECAR_FOLDER
    folder.mkdir(parents=True)
    for size in family.CHECKPOINTS:
        for precision in ("fp32", "fp16"):
            name = f"yolo26-{size}_b3_{precision}.onnx"
            shape = [3, 100, 6] if name == odd_file else list(output_shape)
            x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [3, 3, 640, 640])
            y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, shape)
            model = helper.make_model(helper.make_graph([helper.make_node("Identity", ["images"], ["output0"])], "g", [x], [y]))
            helper.set_model_props(model, {"names": names})
            onnx.save(model, folder / name)


def test_skellytracker_accepts_the_sidecar(tmp_path):
    make_files(tmp_path)
    data = write_sidecar(family, tmp_path).read_bytes()
    assert data.startswith(b'schema_version: "2.0.0-alpha.1"\n') and b"\r" not in data
    sidecar = yaml.safe_load(data)
    assert sidecar["object"]["classes"] == ["person", "no"]  # `no` stays a string
    assert sidecar["object"]["decode"]["max_detections"] == 300
    assert list(sidecar["sizes"]) == ["n", "s"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"odd_file": "yolo26-s_b3_fp16.onnx"}, "different input, output"),
        ({"output_shape": ("batch", 300, 6)}, "not a static"),
        ({"names": "{0: 'person', 2: 'car'}"}, "gap"),
    ],
)
def test_wrong_files_are_refused(tmp_path, change, message):
    make_files(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        write_sidecar(family, tmp_path)
