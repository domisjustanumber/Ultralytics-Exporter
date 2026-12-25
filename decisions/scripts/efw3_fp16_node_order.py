"""Evidence: an fp16 file of the upstream exporter, before and after the sort of its nodes.

Usage: python decisions/scripts/<this file> <folder> <model_id>-<size>
The folder holds <model_id>-<size>_b{1,2,3,6}_fp16.onnx as the upstream exporter wrote them, with no sort.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from skellytracker.core.detectors.generic.batch_conversion import model_batch_convert

sys.path.insert(0, str(Path(__file__).parents[2]))
from ultralytics_exporter.export.node_order import sort_nodes

folder, name = Path(sys.argv[1]), sys.argv[2]
images = np.random.default_rng(42).random((6, 3, 640, 640), "f4")


def run(model: bytes, batch: int) -> np.ndarray:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"]).run(None, {"images": images[:batch]})[0]


def refusal(call) -> str:
    try:
        call()
    except (ValueError, onnx.checker.ValidationError) as error:
        return "refused: " + str(error).split("\n")[0][-90:]
    return "accepted"


native = {b: folder / f"{name}_b{b}_fp16.onnx" for b in (1, 2, 3, 6)}
print("upstream file, onnx.checker:", refusal(lambda: onnx.checker.check_model(str(native[3]))))
print("upstream file, model_batch_convert:", refusal(lambda: model_batch_convert(native[3], source_batch=3, target_batch=1)))
with tempfile.TemporaryDirectory() as work:
    fixed = Path(shutil.copy(native[3], work))
    sort_nodes(fixed)
    a, b = onnx.load(native[3]), onnx.load(fixed)
    print("same nodes:", sorted(n.SerializeToString() for n in a.graph.node) == sorted(n.SerializeToString() for n in b.graph.node))
    print("same output bits at batch 3:", np.array_equal(run(native[3].read_bytes(), 3), run(fixed.read_bytes(), 3)))
    for batch in (1, 2, 6):
        converted = run(model_batch_convert(fixed, source_batch=3, target_batch=batch), batch)
        print(f"sorted b3 to b{batch}, maximum difference to the upstream b{batch}:", np.abs(converted - run(native[batch].read_bytes(), batch)).max())
