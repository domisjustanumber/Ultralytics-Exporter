"""The parity run of a family: skellytracker against the upstream library, on the CPU EP.

The gates come from the workflow page `parity.md` of skellyspecs, and each gate is set before the run:

- the input tensor of skellytracker equals the upstream tensor;
- each raw value is within RAW_LIMIT of the value that ONNX Runtime gives for the upstream tensor;
- the export error of each fp32 file (see the next item) is within RAW_LIMIT of fp32 too. Without this gate, a file that
  is not equal to the upstream model gives itself a large limit. An fp16 file is compared with its fp32 file in `fp16_gpu.py`;
- each final row, with its keypoints, is within the export error of the same size and precision (`final_limit`):
  the upstream decode of the ONNX output against the upstream result. A coordinate can differ by one float32 step
  at the model input size more, because the upstream maps it in float32 and skellytracker in float64. A row that
  only one side has must have a score within the score limit of `min_score`.

The steps, from the root of the repo. Give each family its own work folder. The list of images is `parity-images.yaml` of the pinned skellyspecs:

    uv run python -m ultralytics_exporter.parity.host prepare --family yolo26_detect --image-list <file> --images <val2017> --work temp/parity
    (for each size) ultralytics_exporter.parity.upstream reference, in the environment of export-env/
    uv run python -m ultralytics_exporter.parity.host raw --family yolo26_detect --root exports --work temp/parity
    (for each size) ultralytics_exporter.parity.upstream decode, in the environment of export-env/
    uv run python -m ultralytics_exporter.parity.host check --family yolo26_detect --root exports \\
        --image-list <file> --work temp/parity --out payloads/yolo26/parity

`batch-inputs` writes input B of the batch-conversion check of the workflow: six preprocessed images for each size.
They are made from photos, so keep them out of git and out of the bundle, and give their folder to `batch --inputs`.
The bundle gets `inputs.yaml` with this script and the SHA-256 of each file, so that a reviewer can make the same
bytes. Commit this script first. After `prepare`:

    uv run python -m ultralytics_exporter.parity.host batch-inputs --family yolo26_detect --root exports \\
        --work temp/parity --out temp/batch-inputs/yolo26 --bundle payloads/yolo26/batch
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import yaml
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic.inference import run_batches
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor
from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.families import PRECISIONS, SIZES, UPSTREAM, load_family, published_onnx, sidecar_path
from ultralytics_exporter.parity.batches import run_rows, upstream_tensors
from ultralytics_exporter.parity.images import manifest_images, read_images, sha256
from ultralytics_exporter.parity.pairs import compare, export_error, largest

REPO = Path(__file__).parents[2]
BATCH_INPUTS = 6  # The items of input B: the largest verification batch.
SEED = 0  # The manifest needs it. No row is chosen with it.
PACKED_ROWS = 100
RAW_LIMIT = {"fp32": {"box": 0.05, "score": 0.0001}, "fp16": {"box": 1.0, "score": 0.002}}


def code_commit() -> str:
    """The commit of this code, for a record. The code and its lock must be as in the commit."""

    def git(*words: str) -> str:
        return subprocess.run(["git", *words], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()

    if changed := git("status", "--porcelain", "--", "ultralytics_exporter", "pyproject.toml", "uv.lock", "export-env"):
        raise RuntimeError(f"commit the code before a run that records its commit:\n{changed}")
    return git("rev-parse", "HEAD")


def prepare(family, image_list: Path, images: Path, work: Path) -> None:
    found = read_images(family, image_list, images)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "images.npz", **found)
    print(f"{len(found)} images")


def raw_values(family, root: Path, work: Path) -> None:
    """Run each ONNX file on the tensors of the upstream preprocessing, on the ONNX Runtime of skellytracker."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    for size in SIZES:
        tensors = upstream_tensors(work, size)
        found = {}
        for precision in PRECISIONS:
            path = published_onnx(family, root, size, precision)
            session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            rows = run_rows(session, np.stack(list(tensors.values())))
            found |= {f"{key}__raw_{precision}": row for key, row in zip(tensors, rows, strict=True)}
        np.savez(work / f"raw-{size}.npz", **found)
        print(f"raw {size}: {len(found)} results")


def rows_of(found) -> np.ndarray:
    """The rows of one result of skellytracker, in the form of `pairs.py`."""
    rows = np.column_stack([found.boxes, found.scores, found.class_indices])
    if found.keypoints is None:
        return rows
    points = np.concatenate([found.keypoints.keypoints, found.keypoints.scores[..., None]], axis=-1)
    return np.column_stack([rows, points.reshape(len(rows), points.shape[1] * 3)])


def in_model_pixels(found: dict[str, float], scale: float) -> dict[str, float]:
    return {name: value * scale if name in ("box", "keypoint") else value for name, value in found.items()}


def raw_limits(sidecar, precision: str) -> dict[str, float]:
    """The limit of each kind of column of the packed output."""
    limit = RAW_LIMIT[precision]
    return limit | ({"keypoint": limit["box"], "keypoint_score": limit["score"]} if sidecar.outputs[0].packed_keypoints else {})


def column_kinds(count: int) -> np.ndarray:
    """The kind of each column of a row. The class index has no kind, so it takes the smallest limit: that of a score."""
    return np.array(["box"] * 4 + ["score"] * 2 + ["keypoint", "keypoint", "keypoint_score"] * ((count - 6) // 3))


def stored_rows(raw: np.ndarray, sidecar) -> np.ndarray:
    """The rows of the array file: each row, or the 100 rows with the highest score of an output with packed keypoints.
    With all rows, the file of a pose model is larger than the limit of 512 KiB."""
    if not sidecar.outputs[0].packed_keypoints:
        return np.arange(len(raw), dtype=np.int32)
    return np.argsort(-raw[:, 4], kind="stable")[:PACKED_ROWS].astype(np.int32)


def stored_arrays(key: str, output: str, raw: np.ndarray, final: np.ndarray, sidecar) -> dict[str, np.ndarray]:
    """The arrays of one image in the array file."""
    rows = stored_rows(raw, sidecar)
    arrays = {
        f"{key}__raw_rows": rows,
        f"{key}__raw_{output}": raw[rows],
        f"{key}__final_boxes": final[:, :4].astype(np.float32),
        f"{key}__final_scores": final[:, 4].astype(np.float32),
        f"{key}__final_classes": final[:, 5].astype(np.int32),
    }
    if sidecar.outputs[0].packed_keypoints:
        points = final[:, 6:].reshape(len(final), (final.shape[1] - 6) // 3, 3).astype(np.float32)
        arrays |= {f"{key}__final_row_keypoints": points[..., :2], f"{key}__final_row_keypoint_scores": points[..., 2]}
    return arrays


def export_failures(error: dict[str, float], limit: dict[str, float]) -> list[str]:
    """The failures of the export error of an fp32 file. A NaN fails."""
    return [f"the export error of {name} is {value}, above {limit[name]}" for name, value in error.items() if not value <= limit[name]]


def final_failures(measured: dict[str, float], limit: dict[str, float], step: float, alone: list[tuple[str, float]], min_score: float) -> list[str]:
    """The failures of the final values. `not <=` and not `>`: a NaN fails.

    `step` is the rounding allowance of a coordinate. `alone` holds the image and the score of each row of one side."""
    failures = [
        f"final {name}: {value} is above the export error {limit[name]}"
        for name, value in measured.items()
        if not value <= limit[name] + (step if name in ("box", "keypoint") else 0.0)
    ]
    return failures + [f"{key}: only one side has a row with the score {s}" for key, s in alone if not abs(s - min_score) <= limit["score"]]


def check_file(family, version: str, root: Path, size: str, precision: str, images: dict, upstream) -> tuple[dict, dict, list[str]]:
    """Run one ONNX file. Give its arrays, its manifest item without the path and the hash, and the failures."""
    detector = create_detector(
        f"{family.MODEL_ID}@ultralytics-exporter=={version}",
        execution_provider="cpu", size=size, precision=precision, user_root=root, cpu_threads=1,
    )  # fmt: skip
    sidecar = detector.sidecar
    output = sidecar.outputs[0].name
    # One image has one shape, so `preprocess` can take all images. `detect` below runs the full chain.
    tensors = BatchPreprocessor(sidecar, size, precision).preprocess(list(images.values()))[0].copy()
    raw = run_batches(detector.session, sidecar, tensors)[output]
    results = detector.detect(list(images.values()))
    raw_limit, kinds = raw_limits(sidecar, precision), column_kinds(raw.shape[2])

    failures, arrays, inputs, raw_gaps, export_gaps, host_gaps, alone = [], {}, {}, [], [], [], []
    for index, (key, image) in enumerate(images.items()):
        final, tensor = upstream[f"{key}__final"], upstream[f"{key}__tensor"]
        if not np.array_equal(tensors[index], tensor):
            failures.append(f"{key}: the input differs by up to {np.abs(tensors[index] - tensor).max()}")
        gap = np.abs(raw[index] - upstream[f"{key}__raw_{precision}"])
        raw_gaps.append({name: float(gap[:, kinds == name].max()) for name in raw_limit})
        failures += [f"{key}: a raw {name} differs by {value}" for name, value in raw_gaps[-1].items() if not value <= raw_limit[name]]
        scale = min(tensors.shape[2] / image.shape[0], tensors.shape[3] / image.shape[1])
        error = export_error(
            final, upstream[f"{key}__onnx_final_{precision}"], upstream[f"{key}__all"], upstream[f"{key}__onnx_all_{precision}"]
        )
        export_gaps.append(in_model_pixels(error, scale))
        found, *one_side = compare(final, rows_of(results[index]))
        host_gaps.append(in_model_pixels(found, scale))
        alone += [(key, float(row[4])) for rows in one_side for row in rows]
        inputs[key] = sha256(tensors[index].tobytes())
        arrays |= stored_arrays(key, output, raw[index], final, sidecar)
    limit, measured = largest(export_gaps), largest(host_gaps)
    step = float(np.spacing(np.float32(max(tensors.shape[2:]))))
    if precision == "fp32":
        failures += export_failures(limit, raw_limit)
    failures += final_failures(measured, limit, step, alone, sidecar.object.decode.min_score)
    print(
        f"{size} {precision}: {sum(len(upstream[f'{key}__final']) for key in images)} rows; "
        f"raw {', '.join(f'{name} {value:.6f}' for name, value in largest(raw_gaps).items())}; "
        f"final {', '.join(f'{name} {value:.6f} of {limit[name]:.6f}' for name, value in measured.items())}; "
        f"rows of one side {len(alone)}; {'FAIL' if failures else 'pass'}",
        flush=True,
    )
    return arrays, {"raw_limit": {output: raw_limit}, "final_limit": limit, "inputs": inputs}, failures


def check_branches(images: dict, upstream) -> list[str]:
    """The branches of the decode that the images must reach: no row, several rows, and a clamp of a box and of a keypoint
    on each side of an image."""
    finals = {key: upstream[f"{key}__final"] for key in images}
    touched = set()
    for key, rows in finals.items():
        height, width = images[key].shape[:2]
        for column, (side, edge) in enumerate({"left": 0, "top": 0, "right": width, "bottom": height}.items()):
            for kind, values in (("box", rows[:, column]), ("keypoint", rows[:, 6 + column % 2 :: 3])):
                if (values == edge).any():
                    touched.add((kind, side))
    kinds = ("box", "keypoint") if next(iter(finals.values())).shape[1] > 6 else ("box",)
    missing = [f"no {kind} touches the {side} side" for kind in kinds for side in ("left", "top", "right", "bottom") if (kind, side) not in touched]
    counts = [len(rows) for rows in finals.values()]
    if min(counts) > 0 or max(counts) < 2:
        missing.append("no image with 0 rows, or no image with several rows")
    return missing


def check(family, root: Path, image_list: Path, work: Path, out: Path) -> list[str]:
    """Check each file, and write the reference files. With a failure it writes nothing, so the files of the last run stay."""
    commit = code_commit()
    with np.load(work / "images.npz") as file:
        images = dict(file)
    image_entries = manifest_images(family, image_list, images)
    version = load_sidecar(sidecar_path(family, root), root).source.version
    failures, checked = [], {}
    for size in SIZES:
        upstream = {}
        for name in ("upstream", "raw", "decoded"):
            with np.load(work / f"{name}-{size}.npz") as file:
                upstream |= dict(file)
        if upstream["raw_sha256"] != sha256((work / f"raw-{size}.npz").read_bytes()):
            raise ValueError(f"{size}: the upstream decode is of other raw values: run `upstream.py decode` again")
        failures += [f"{size}: {problem}" for problem in check_branches(images, upstream)]
        for precision in PRECISIONS:
            arrays, item, problems = check_file(family, version, root, size, precision, images, upstream)
            failures += [f"{size} {precision}: {problem}" for problem in problems]
            checked[f"{size}.{precision}.npz"] = arrays, item
    print(f"torch {upstream['torch']}, ONNX Runtime {onnxruntime.__version__}, {len(images)} images")
    if failures:
        return failures
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name, (arrays, item) in checked.items():
        np.savez_compressed(out / name, **arrays)
        files.append({"path": name, "sha256": sha256((out / name).read_bytes()), **item})
    manifest = {
        "parity_format": 2,
        "exporter": "Ultralytics-Exporter",
        "commit": commit,
        "script": Path(__file__).relative_to(REPO).as_posix(),
        "upstream": {key: UPSTREAM[key] for key in ("library", "version")},
        "onnx_runtime": onnxruntime.__version__,
        "seed": SEED,
        "images": image_entries,
        "files": files,
    }
    (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n")
    return []


def batch_inputs(family, root: Path, work: Path, out: Path, bundle: Path) -> None:
    commit = code_commit()
    with np.load(work / "images.npz") as file:
        images = [file[key] for key in file.files[:BATCH_INPUTS]]
    sidecar = load_sidecar(sidecar_path(family, root), root)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for size in sidecar.sizes:
        tensors = BatchPreprocessor(sidecar, size, "fp32").preprocess(images)[0]
        np.save(out / f"{size}.npy", tensors)
        hashes[f"{size}.npy"] = sha256((out / f"{size}.npy").read_bytes())
        print(f"{size}: {tensors.dtype} {tensors.shape}")
    script = {
        "repository": "https://github.com/domisjustanumber/Ultralytics-Exporter",
        "commit": commit,
        "path": Path(__file__).relative_to(REPO).as_posix(),
    }
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "inputs.yaml").write_text(yaml.safe_dump({"script": script, "sha256": hashes}, sort_keys=False), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(required=True)
    for name, run, paths in (
        ("prepare", prepare, ("--image-list", "--images", "--work")),
        ("raw", raw_values, ("--root", "--work")),
        ("check", check, ("--root", "--image-list", "--work", "--out")),
        ("batch-inputs", batch_inputs, ("--root", "--work", "--out", "--bundle")),
    ):
        step = steps.add_parser(name)
        step.set_defaults(run=run)
        step.add_argument("--family", required=True, type=load_family)
        for path in paths:
            step.add_argument(path, required=True, type=Path)
    # The options of a step have the names of the parameters of its function.
    options = vars(parser.parse_args())
    if failures := options.pop("run")(**options):
        sys.exit("\n".join(["PARITY FAILED", *failures]))


if __name__ == "__main__":
    main()
