"""Refuse an fp16 file when a value that it calculates in float16 is above half of the float16 limit. It uses no GPU:

    uv run python -m ultralytics_exporter.parity.fp16_overflow --family yolo26_detect --root exports --work temp/parity

The values come from the fp32 file on the CPU EP, with the input tensors of the parity run: the CPU EP calculates many
nodes of an fp16 file in float32, so the fp16 file itself does not show an overflow. The graph optimization is off, so
that no node is fused. The check reads the graph input, the output of each node and each constant that is float16 in the
fp16 file. A value inside a node, for example a sum, is not visible to it.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

from ultralytics_exporter.families import load_family, published_onnx
from ultralytics_exporter.parity.batches import batches, upstream_tensors

LIMIT = 32752.0  # Half of 65504, the largest float16 value.


def twins(fp32: onnx.GraphProto, fp16: onnx.ModelProto) -> tuple[set[str], list[str]]:
    """The tensors of the fp32 file that the fp16 file has in float16, and the float16 tensors with no such tensor.
    A twin has the same name. For the output of a Cast that the conversion added, it is the input of the Cast. For the
    input of the Cast before a float32 output, it is the output of the Cast."""
    graph = onnx.shape_inference.infer_shapes(fp16).graph
    checked = {v.name for v in graph.value_info if v.type.tensor_type.elem_type == TensorProto.FLOAT16}
    checked |= {t.name for t in graph.initializer if t.data_type == TensorProto.FLOAT16}
    known = {name for node in fp32.node for name in node.output} | {v.name for v in [*fp32.input, *fp32.initializer]}
    casts = [(node.input[0], node.output[0]) for node in graph.node if node.op_type == "Cast"]
    others = {output: source for source, output in casts} | {source: output for source, output in casts if output in known}
    found = {name: name if name in known else others.get(name) for name in checked}
    return {twin for twin in found.values() if twin in known}, sorted(name for name, twin in found.items() if twin not in known)


def largest_value(fp32: Path, fp16: Path, tensors: np.ndarray) -> tuple[float, str, int, list[str]]:
    """The largest absolute value, its tensor, the count of the tensors that the check reads, and those with no twin."""
    model = onnx.shape_inference.infer_shapes(onnx.load(fp32))
    wanted, alone = twins(model.graph, onnx.load(fp16))
    known = {v.name: v.type.tensor_type.elem_type for v in [*model.graph.value_info, *model.graph.output]}
    names = [name for node in model.graph.node for name in node.output if name in wanted and known[name] == TensorProto.FLOAT]
    constants = {t.name: float(np.abs(numpy_helper.to_array(t)).max()) for t in model.graph.initializer if t.name in wanted and t.dims != [0]}
    for index, name in enumerate(names):
        model.graph.node.append(helper.make_node("Abs", [name], [f"abs_{index}"]))
        # ReduceMax drops a NaN on the CPU EP, and ReduceSum keeps it.
        for kind in ("Max", "Sum"):
            model.graph.node.append(helper.make_node(f"Reduce{kind}", [f"abs_{index}"], [f"{kind}_{index}"], keepdims=0))
            model.graph.output.append(helper.make_tensor_value_info(f"{kind}_{index}", TensorProto.FLOAT, []))
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe.onnx"
        onnx.save(model, probe)
        session = onnxruntime.InferenceSession(probe, options, providers=["CPUExecutionProvider"])
        source = session.get_inputs()[0].name
        outputs = [f"{kind}_{index}" for kind in ("Max", "Sum") for index in range(len(names))]
        runs = np.array([session.run(outputs, {source: group}) for group in batches(tensors)], np.float64)
        del session
    maxima, sums = np.split(runs, 2, axis=1)
    largest = np.where(np.isnan(sums), np.nan, maxima).max(axis=0)
    values = dict(zip(names, largest.tolist(), strict=True)) | constants
    if source in wanted:
        values[source] = float(np.abs(tensors).max())
    # A NaN has no order, so it counts as the largest value.
    name = max(values, key=lambda key: np.nan_to_num(values[key], nan=np.inf))
    return values[name], name, len(values), alone


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    failed = False
    for size in args.family.CHECKPOINTS:
        tensors = np.stack(list(upstream_tensors(args.work, size).values()))
        fp32, fp16 = (published_onnx(args.family, args.root, size, precision) for precision in ("fp32", "fp16"))
        value, name, count, alone = largest_value(fp32, fp16, tensors)
        passes = value <= LIMIT
        failed |= not passes
        print(f"{size}: largest value {value:.1f} of {LIMIT:.0f} in {name}, {count} tensors, {len(tensors)} images, no twin: {alone}: {'pass' if passes else 'FAIL'}", flush=True)
    sys.exit(failed)


if __name__ == "__main__":
    main()
