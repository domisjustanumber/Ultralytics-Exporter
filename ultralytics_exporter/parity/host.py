"""The parity run of a family: skellytracker against the upstream library, on the CPU EP.

The gates come from the workflow page `parity.md` of skellyspecs, and each gate is set before the run:

- the input tensor of skellytracker equals the upstream tensor;
- each raw value is within RAW_LIMIT of the value that ONNX Runtime gives for the upstream tensor;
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
import hashlib
import importlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import yaml
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic.inference import run_batches
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor
from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.parity.pairs import compare, export_error, largest

REPO = Path(__file__).parents[2]
BATCH = 3
BATCH_INPUTS = 6  # The items of input B: the largest verification batch.
SEED = 0  # The manifest needs it. No row is chosen with it.
PACKED_ROWS = 100
RAW_LIMIT = {"fp32": {"box": 0.05, "score": 0.0001}, "fp16": {"box": 1.0, "score": 0.002}}
# The standard set reaches no downscale, no scaled side with a fraction, and no image with no detection. For the sizes
# m and l it also reaches no clamp on one side of an image: the crop cuts through persons.
MADE = {
    "flat_gray": {"op": "flat", "size": [64, 48], "value": 114},
    "down_half": {"op": "resize", "from": ["coco_000000001000"], "size": [1280, 721]},  # height 360.5
    "down_above_half": {"op": "resize", "from": ["coco_000000000885"], "size": [1000, 667]},  # height 426.88
    "down_portrait_below_half": {"op": "resize", "from": ["coco_000000077460"], "size": [666, 1000]},  # width 426.24
    "up_below_half": {"op": "resize", "from": ["coco_000000292225"], "size": [500, 333]},  # height 426.24
    "crop_bottom": {"op": "crop", "from": ["coco_000000064084"], "box": [0, 0, 640, 327]},
}
# With the images above, the pose sizes n, m and l reach no clamp of a box on the left or the top side.
MADE_POSE = {"crop_left_top": {"op": "crop", "from": ["coco_000000000872"], "box": [200, 200, 621, 640]}}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_images(image_list: Path) -> list[dict]:
    listed = yaml.safe_load(image_list.read_text(encoding="utf-8"))
    return [{"key": i["key"], "source": listed["source"], "id": i["id"], "sha256": i["sha256"], "stop_gap": True} for i in listed["images"]]


def made_images(family) -> dict:
    return MADE | (MADE_POSE if family.MODEL_ID == "yolo26-coco17" else {})


def prepare(family, image_list: Path, folder: Path, work: Path) -> None:
    images = {}
    for entry in dataset_images(image_list):
        data = (folder / f"{entry['id']:012d}.jpg").read_bytes()
        if sha256(data) != entry["sha256"]:
            raise ValueError(f"{entry['key']}: the SHA-256 is not the value of the list")
        images[entry["key"]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    for key, recipe in made_images(family).items():
        if recipe["op"] == "flat":
            width, height = recipe["size"]
            images[key] = np.full((height, width, 3), recipe["value"], np.uint8)
        elif recipe["op"] == "crop":
            x1, y1, x2, y2 = recipe["box"]
            images[key] = images[recipe["from"][0]][y1:y2, x1:x2]
        else:
            images[key] = cv2.resize(images[recipe["from"][0]], recipe["size"], interpolation=cv2.INTER_AREA)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "images.npz", **images)
    print(f"{len(images)} images")


def raw_values(family, root: Path, work: Path, sizes: list[str]) -> None:
    """Run each ONNX file on the tensors of the upstream preprocessing, on the ONNX Runtime of skellytracker."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    for size in sizes:
        with np.load(work / f"upstream-{size}.npz") as file:
            keys = [name.removesuffix("__tensor") for name in file.files if name.endswith("__tensor")]
            tensors = np.stack([file[f"{key}__tensor"] for key in keys])
        padded = np.concatenate([tensors, np.zeros((-len(tensors) % BATCH, *tensors.shape[1:]), tensors.dtype)])
        found = {}
        for precision in RAW_LIMIT:
            path = root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}-{size}_b{BATCH}_{precision}.onnx"
            session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
            source = session.get_inputs()[0].name
            rows = np.concatenate([session.run(None, {source: padded[i : i + BATCH]})[0] for i in range(0, len(padded), BATCH)])
            found |= {f"{key}__raw_{precision}": rows[index] for index, key in enumerate(keys)}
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


def check_file(family, version: str, root: Path, size: str, precision: str, images: dict, upstream) -> tuple[dict, dict, list[str]]:
    """Run one ONNX file. Give its arrays, its manifest item without the path and the hash, and the failures."""
    detector = create_detector(
        f"{family.MODEL_ID}@ultralytics-exporter=={version}",
        execution_provider="cpu", size=size, precision=precision, user_root=root, cpu_threads=1,
    )  # fmt: skip
    output = detector.sidecar.outputs[0].name
    min_score = detector.sidecar.object.decode.min_score
    # One image has one shape, so `preprocess` can take all images. `detect` below runs the full chain.
    tensors = BatchPreprocessor(detector.sidecar, size, precision).preprocess(list(images.values()))[0].copy()
    raw = run_batches(detector.session, detector.sidecar, tensors)[output]
    results = detector.detect(list(images.values()))
    scales = [min(tensors.shape[2] / i.shape[0], tensors.shape[3] / i.shape[1]) for i in images.values()]

    # The rounding allowance of the final check of a coordinate.
    step = float(np.spacing(np.float32(max(tensors.shape[2:]))))
    raw_limit, kinds = raw_limits(detector.sidecar, precision), column_kinds(raw.shape[2])

    failures, arrays, inputs, raw_gaps, export_gaps, host_gaps, alone = [], {}, {}, [], [], [], []
    for index, key in enumerate(images):
        final = upstream[f"{key}__final"]
        if not np.array_equal(tensors[index], upstream[f"{key}__tensor"]):
            failures.append(f"{key}: the input differs by up to {np.abs(tensors[index] - upstream[f'{key}__tensor']).max()}")
        gap = np.abs(raw[index] - upstream[f"{key}__raw_{precision}"])
        raw_gaps.append({name: float(gap[:, kinds == name].max()) for name in raw_limit})
        failures += [f"{key}: a raw {name} differs by {value}" for name, value in raw_gaps[-1].items() if not value <= raw_limit[name]]
        error = export_error(
            final, upstream[f"{key}__onnx_final_{precision}"], upstream[f"{key}__all"], upstream[f"{key}__onnx_all_{precision}"]
        )
        export_gaps.append(in_model_pixels(error, scales[index]))
        found, *one_side = compare(final, rows_of(results[index]))
        host_gaps.append(in_model_pixels(found, scales[index]))
        alone += [(key, float(row[4])) for rows in one_side for row in rows]
        inputs[key] = sha256(tensors[index].tobytes())
        rows = stored_rows(raw[index], detector.sidecar)
        arrays |= {
            f"{key}__raw_rows": rows,
            f"{key}__raw_{output}": raw[index][rows],
            f"{key}__final_boxes": final[:, :4].astype(np.float32),
            f"{key}__final_scores": final[:, 4].astype(np.float32),
            f"{key}__final_classes": final[:, 5].astype(np.int32),
        }
        if "keypoint" in raw_limit:
            points = final[:, 6:].reshape(len(final), (final.shape[1] - 6) // 3, 3).astype(np.float32)
            arrays |= {f"{key}__final_row_keypoints": points[..., :2], f"{key}__final_row_keypoint_scores": points[..., 2]}
    limit, measured = largest(export_gaps), largest(host_gaps)
    for name, value in measured.items():
        if not value <= limit[name] + (step if name in ("box", "keypoint") else 0.0):
            failures.append(f"final {name}: {value} is above the export error {limit[name]}")
    failures += [f"{key}: only one side has a row with the score {s}" for key, s in alone if abs(s - min_score) > limit["score"]]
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
    rows = {key: upstream[f"{key}__final"] for key in images}
    columns = {"box": {"left": slice(0, 1), "top": slice(1, 2), "right": slice(2, 3), "bottom": slice(3, 4)}}
    if next(iter(rows.values())).shape[1] > 6:
        x, y = slice(6, None, 3), slice(7, None, 3)
        columns["keypoint"] = {"left": x, "top": y, "right": x, "bottom": y}
    missing = []
    for kind, sides in columns.items():
        for side, column in sides.items():
            edge = {"left": lambda _: 0, "top": lambda _: 0, "right": lambda i: i.shape[1], "bottom": lambda i: i.shape[0]}[side]
            if not any((r[:, column] == edge(images[key])).any() for key, r in rows.items()):
                missing.append(f"no {kind} touches the {side} side")
    if not any(len(r) == 0 for r in rows.values()) or not any(len(r) > 1 for r in rows.values()):
        missing.append("no image with 0 rows, or no image with several rows")
    return missing


def check(family, root: Path, image_list: Path, work: Path, out: Path, sizes: list[str]) -> list[str]:
    with np.load(work / "images.npz") as file:
        images = dict(file)
    sidecar = yaml.safe_load((root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    failures, files = [], []
    for size in sizes:
        upstream = {}
        for name in ("upstream", "raw", "decoded"):
            with np.load(work / f"{name}-{size}.npz") as file:
                upstream |= dict(file)
        failures += [f"{size}: {problem}" for problem in check_branches(images, upstream)]
        for precision in RAW_LIMIT:
            arrays, item, problems = check_file(family, sidecar["source"]["version"], root, size, precision, images, upstream)
            failures += [f"{size} {precision}: {problem}" for problem in problems]
            path = out / f"{size}.{precision}.npz"
            np.savez_compressed(path, **arrays)
            files.append({"path": path.name, "sha256": sha256(path.read_bytes()), **item})
    made = [{"key": k, "made": r, "pixels_sha256": sha256(images[k].tobytes()), "stop_gap": True} for k, r in made_images(family).items()]
    manifest = {
        "parity_format": 2,
        "exporter": "Ultralytics-Exporter",
        "commit": head_commit(),
        "script": Path(__file__).relative_to(REPO).as_posix(),
        "upstream": {"library": "ultralytics", "version": "8.4.234"},
        "onnx_runtime": onnxruntime.__version__,
        "seed": SEED,
        "images": dataset_images(image_list) + made,
        "files": files,
    }
    (out / "parity.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8", newline="\n")
    print(f"torch {upstream['torch']}, ONNX Runtime {onnxruntime.__version__}, {len(images)} images")
    return failures


def head_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def batch_inputs(family, root: Path, work: Path, out: Path, bundle: Path) -> None:
    with np.load(work / "images.npz") as file:
        images = [file[key] for key in file.files[:BATCH_INPUTS]]
    sidecar = load_sidecar(root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml", root)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for size in sidecar.sizes:
        tensors = BatchPreprocessor(sidecar, size, "fp32").preprocess(images)[0]
        np.save(out / f"{size}.npy", tensors)
        hashes[f"{size}.npy"] = sha256((out / f"{size}.npy").read_bytes())
        print(f"{size}: {tensors.dtype} {tensors.shape}")
    script = {
        "repository": "https://github.com/domisjustanumber/Ultralytics-Exporter",
        "commit": head_commit(),
        "path": Path(__file__).relative_to(REPO).as_posix(),
    }
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "inputs.yaml").write_text(yaml.safe_dump({"script": script, "sha256": hashes}, sort_keys=False), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    first, second, third, fourth = (steps.add_parser(name) for name in ("prepare", "check", "batch-inputs", "raw"))
    for step in (first, second, third, fourth):
        step.add_argument("--work", required=True, type=Path)
        step.add_argument("--family", required=True, choices=["yolo26_detect", "yolo26_pose"])
    for step in (first, second):
        step.add_argument("--image-list", required=True, type=Path)
    for step in (second, third, fourth):
        step.add_argument("--root", required=True, type=Path)
    for step in (second, third):
        step.add_argument("--out", required=True, type=Path)
    for step in (second, fourth):
        step.add_argument("--sizes", nargs="+", default=list("nsmlx"), choices=list("nsmlx"))
    first.add_argument("--images", required=True, type=Path)
    third.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    if args.step == "prepare":
        prepare(family, args.image_list, args.images, args.work)
        return
    if args.step == "raw":
        raw_values(family, args.root, args.work, args.sizes)
        return
    if args.step == "batch-inputs":
        batch_inputs(family, args.root, args.work, args.out, args.bundle)
        return
    if failures := check(family, args.root, args.image_list, args.work, args.out, args.sizes):
        sys.exit("\n".join(["PARITY FAILED", *failures]))


if __name__ == "__main__":
    main()
