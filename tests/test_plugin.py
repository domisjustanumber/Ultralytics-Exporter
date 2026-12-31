"""The parts of the FreeMoCap plugin that need no ultralytics. `tests/check_plugin.py` runs the complete plugin."""

import ast
import sys
import zipfile
from pathlib import Path

import onnx
import skellytracker
import yaml
from freemocap_plugin_kit.pack import pack
from onnx import TensorProto, helper

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "plugin"))

from ultralytics_plugin.describe import COCO17, describe, usable_points  # noqa: E402


def test_a_model_with_no_usable_keypoint_names():
    for names in (["0", "1"], ["left_ear", "left ear"], ["snout", " "]):
        assert usable_points(names) is None
    assert usable_points(["snout ", "1"]) == ["snout", "1"]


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
    assert [point for group in known["groups"] for point in group["points"]] == COCO17

    def keypoint(name, points):
        written = describe(tmp_path / name, "My model", pose_file(tmp_path / name, points), "64x64", points, None)
        return yaml.safe_load(written["models"][0].read_bytes())["keypoint"], written["landmark_schemas"]

    body, own = keypoint("body", COCO17)
    assert (body["landmark_schema"], len(body["skeletons"][0]["edges"]), own) == ("COCO17", 19, [])
    swapped = [COCO17[0], COCO17[2], COCO17[1], *COCO17[3:]]
    for name, points in (("order", swapped), ("mouse", ["snout", "tail"])):
        other, own = keypoint(name, points)
        assert (other["landmark_schema"], other["skeletons"], len(own)) == ("ultralytics_my_model", [], 1)


def test_the_zip_has_each_module_that_it_imports(tmp_path):
    with zipfile.ZipFile(pack(ROOT / "plugin", tmp_path)) as archive:
        names = set(archive.namelist())
        code = {name: archive.read(name).decode() for name in names if name.endswith(".py")}
    for name, text in code.items():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ultralytics_"):
                if node.module == "ultralytics_platform":  # a package of the lock
                    continue
                # `from package import module` needs the package and the module.
                wanted = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
                for module in wanted:
                    path = module.replace(".", "/")
                    files = {f"{path}.py", f"{path}/__init__.py"}
                    if module == node.module or any((root / file).is_file() for root in (ROOT, ROOT / "plugin") for file in files):
                        assert files & names, f"{name} imports {module}, which is not in the zip"
