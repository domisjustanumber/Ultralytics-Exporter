"""Compare the fp16 files with the fp32 files on the GPU, with real images. It uses the GPU:

    uv run python -m ultralytics_exporter.parity.fp16_gpu --family yolo26_detect --root exports --work temp/parity

The CPU EP calculates many nodes of an fp16 file in float32, so it does not show an overflow of float16. This check
runs the images of `host.py prepare` through both precisions on each GPU EP and on the CPU EP. It compares the rows of
the graph above MIN_SCORE, in model-input pixels, before the unprojection. It also gives the largest absolute value of
the float tensors of the fp32 graph: a value above 65504 is an overflow in float16. The values inside a node, for
example a sum, are not visible to it.

The exit code is 1 when a comparison is above LIMITS. The limits find a fault. They are not the gates of the parity run.
"""

import argparse
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from skellytracker.core.eps.session import build_session

from ultralytics_exporter.parity.pairs import iou

BATCH = 3
MIN_SCORE = 0.25
FLOAT16_MAX = 65504.0
LIMITS = {"mean score shift": 0.01, "median box": 0.5, "median keypoint": 0.5, "score of a lost row": 0.05}


def run(path: Path, key: str, tensors: np.ndarray) -> np.ndarray:
    session, report = build_session(path, execution_provider=key)
    if report.used_ep != key or (key != "cpu" and report.cpu_nodes):
        raise RuntimeError(f"{path.name}: asked for {key}, got {report.used_ep} with {report.cpu_nodes} nodes on the CPU EP")
    source = session.get_inputs()[0].name
    padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
    outputs = [session.run(None, {source: padded[i : i + BATCH]}) for i in range(0, len(padded), BATCH)]
    return np.concatenate([output[0] for output in outputs])[: len(tensors)]


def overlaps(row: np.ndarray, others: np.ndarray) -> np.ndarray:
    return np.where(others[:, 5] == row[5], iou(row[:4], others[:, :4]), 0.0)


def other_score(row: np.ndarray, others: np.ndarray) -> float:
    """The score that the other side gives to a row that it does not keep: its best row at the same place that is not
    above MIN_SCORE, or 0. A row above MIN_SCORE is another object."""
    here = (overlaps(row, others) > 0.5) & ~(others[:, 4] > MIN_SCORE)
    return float(np.where(here, others[:, 4], 0.0).max())


def compare(reference: np.ndarray, other: np.ndarray) -> dict:
    """Compare the rows above MIN_SCORE of all images. The graph also gives rows with a low score on the same object, so a
    row pairs only with a row that the other side also keeps: the free row of the same class with the largest IoU."""
    pairs, lost = [], []
    for first, second in zip(reference.astype(np.float64), other.astype(np.float64), strict=True):
        kept, others = first[first[:, 4] > MIN_SCORE], second[second[:, 4] > MIN_SCORE]
        free = np.ones(len(others), bool)
        for row in kept:
            overlap = np.where(free, overlaps(row, others), 0.0)
            if overlap.size and overlap.max() > 0.5:
                free[overlap.argmax()] = False
                pairs.append((row, others[overlap.argmax()]))
            else:
                lost.append((row[4], other_score(row, second)))
        lost += [(other_score(row, first), row[4]) for row in others[free]]
    a, b = (np.array(side) for side in zip(*pairs, strict=True))
    box = np.abs(a[:, :4] - b[:, :4]).max(axis=1)
    found = {
        "rows": len(a),
        "mean score": a[:, 4].mean(),
        "mean score shift": (b[:, 4] - a[:, 4]).mean(),
        "max score": np.abs(b[:, 4] - a[:, 4]).max(),
        "median box": np.median(box),
        "max box": box.max(),
        "lost": lost,
        "finite": bool(np.isfinite(other).all()),
    }
    if a.shape[1] > 6:
        points, others = a[:, 6:].reshape(-1, 3), b[:, 6:].reshape(-1, 3)
        distance = np.linalg.norm(points[:, :2] - others[:, :2], axis=1)
        seen = points[:, 2] > 0.5
        found |= {
            "median keypoint": np.median(distance[seen]),
            "max keypoint": distance[seen].max(),
            "mean keypoint score shift": (others[:, 2] - points[:, 2]).mean(),
            "max keypoint score": np.abs(others[:, 2] - points[:, 2]).max(),
        }
    return found


def faults(found: dict) -> list[str]:
    above = [f"{name} {found[name]:.4f}" for name, limit in LIMITS.items() if name in found and not abs(found[name]) <= limit]
    # A row that only one side keeps is a fault when its other score is far from the threshold.
    above += [f"a row {a:.4f} -> {b:.4f}" for a, b in found["lost"] if min(a, b) < MIN_SCORE - LIMITS["score of a lost row"]]
    return above + ([] if found["finite"] else ["a value is not finite"])


def largest_values(path: Path, tensors: np.ndarray) -> list[tuple[float, str]]:
    """The largest absolute value of each float tensor of the graph over the images, from the largest down."""
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    known = {v.name: v.type.tensor_type.elem_type for v in [*model.graph.value_info, *model.graph.output]}
    names = [name for node in model.graph.node for name in node.output if known.get(name) == TensorProto.FLOAT]
    for index, name in enumerate(names):
        model.graph.node.append(helper.make_node("Abs", [name], [f"abs_{index}"]))
        model.graph.node.append(helper.make_node("ReduceMax", [f"abs_{index}"], [f"max_{index}"], keepdims=0))
        model.graph.output.append(helper.make_tensor_value_info(f"max_{index}", TensorProto.FLOAT, []))
    with tempfile.TemporaryDirectory() as folder:
        probe = Path(folder) / "probe.onnx"
        onnx.save(model, probe)
        session, _ = build_session(probe, execution_provider="cpu")
        wanted = [f"max_{index}" for index in range(len(names))]
        source = session.get_inputs()[0].name
        whole = len(tensors) // BATCH * BATCH
        runs = [session.run(wanted, {source: tensors[i : i + BATCH]}) for i in range(0, whole, BATCH)]
        del session
    constants = [(float(np.abs(numpy_helper.to_array(t)).max()), t.name) for t in model.graph.initializer if t.data_type == TensorProto.FLOAT]
    return sorted([*zip(np.max(np.array(runs, np.float64), axis=0).tolist(), names, strict=True), *constants], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, choices=["yolo26_detect", "yolo26_pose"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=list("nsmlx"), choices=list("nsmlx"))
    parser.add_argument("--eps", nargs="+", default=["cuda", "trt-rtx"])
    args = parser.parse_args()
    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    # The input tensor is the same for each size and for both families: letterbox to 640 x 640.
    with np.load(args.work / "upstream-n.npz") as file:
        tensors = np.stack([file[key] for key in file.files if key.endswith("__tensor")])
    bad = 0
    for size in args.sizes:
        paths = {p: args.root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}-{size}_b{BATCH}_{p}.onnx" for p in ("fp32", "fp16")}
        rows = {(p, key): run(paths[p], key, tensors) for key in ("cpu", *args.eps) for p in paths}
        np.savez(args.work / f"fp16-gpu-{family.MODEL_ID}-{size}.npz", **{f"{p}_{key}": value for (p, key), value in rows.items()})
        base = ("fp32", "cpu")
        tests = [(base, ("fp16", "cpu"))]
        for key in args.eps:
            tests += [(("fp32", key), ("fp16", key)), (base, ("fp16", key)), (base, ("fp32", key))]
        for first, second in tests:
            found = compare(rows[first], rows[second])
            problems = faults(found)
            bad += bool(problems)
            values = " | ".join(f"{name} {value:.4f}" for name, value in found.items() if isinstance(value, float))
            lost = ", ".join(f"{a:.4f} -> {b:.4f}" for a, b in found["lost"]) or "none"
            print(f"{size} {'/'.join(second)} against {'/'.join(first)}: rows {found['rows']} | {values} | one side only: {lost} | {problems or 'ok'}", flush=True)
        values = largest_values(paths["fp32"], tensors)
        print(f"{size} largest values, limit {FLOAT16_MAX:.0f}: " + ", ".join(f"{value:.1f} {name}" for value, name in values[:3]), flush=True)
        bad += values[0][0] > FLOAT16_MAX
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
