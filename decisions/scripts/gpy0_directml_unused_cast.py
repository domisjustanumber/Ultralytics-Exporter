"""Evidence: the fp16 files on `directml`, as published and without the Cast that has no reader. It uses the GPU.

Usage: python decisions/scripts/<this file> <root of the ONNX files> <work>
<work>/parity-detect and <work>/parity-pose hold `upstream-n.npz` of `host.py prepare`. The script changes no file.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import onnx
from skellytracker.core.eps.session import build_session

sys.path.insert(0, str(Path(__file__).parents[2]))
from ultralytics_exporter.parity.fp16_gpu import BATCH, compare


def run(model: bytes, key: str, tensors: np.ndarray):
    session, report = build_session(model, execution_provider=key)
    padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
    source = session.get_inputs()[0].name
    rows = np.concatenate([session.run(None, {source: padded[i : i + BATCH]})[0] for i in range(0, len(padded), BATCH)])
    return rows[: len(tensors)], report


def without_unused_cast(path: Path) -> tuple[bytes, str]:
    model = onnx.load(path)
    read = {name for node in model.graph.node for name in node.input} | {value.name for value in model.graph.output}
    (unused,) = [node for node in model.graph.node if not read & set(node.output)]
    assert unused.op_type == "Cast", unused.op_type
    model.graph.node.remove(unused)
    return model.SerializeToString(), unused.name


for name in ("detect", "pose"):
    family = importlib.import_module(f"ultralytics_exporter.families.yolo26_{name}")
    with np.load(Path(sys.argv[2]) / f"parity-{name}" / "upstream-n.npz") as file:
        tensors = np.stack([file[key] for key in file.files if key.endswith("__tensor")])
    for size in "nsmlx":
        fp32, fp16 = (Path(sys.argv[1]) / family.SIDECAR_FOLDER / f"{family.MODEL_ID}-{size}_b{BATCH}_{p}.onnx" for p in ("fp32", "fp16"))
        print(f"{family.MODEL_ID} {size}: {len(tensors)} inputs")
        try:
            run(fp16.read_bytes(), "directml", tensors)
            print("  published fp16: starts")
        except Exception as error:
            print(f"  published fp16: {type(error).__name__}, {str(error).strip()[-40:]}")
        reference, report = run(fp32.read_bytes(), "directml", tensors)
        print(f"  published fp32: starts on {report.device_name}, CPU nodes {report.cpu_nodes} {report.cpu_op_types}")
        changed, node = without_unused_cast(fp16)
        rows, report = run(changed, "directml", tensors)
        print(f"  fp16 without {node}: starts, CPU nodes {report.cpu_nodes} {report.cpu_op_types}")
        print(f"  against fp32: {compare(reference, rows)}")
        same = np.array_equal(run(fp16.read_bytes(), "cpu", tensors[:BATCH])[0], run(changed, "cpu", tensors[:BATCH])[0])
        print(f"  the same output bits as the published fp16 file on the CPU EP: {same}", flush=True)
