"""The parity run of a detect family: skellytracker against the upstream library, on the CPU EP.

The gates come from the workflow page `parity.md` of skellyspecs, and each gate is set before the run:

- the input tensor of skellytracker equals the upstream tensor;
- each raw value is within RAW_LIMIT of the value that ONNX Runtime gives for the upstream tensor;
- each final row is within the export error of the same size and precision (`final_limit`): the upstream
  decode of the ONNX output against the upstream result. A row that only one side has must have a score
  within the score limit of `min_score`.

The steps, from the root of the repo. The list of images is `parity-images.yaml` of the pinned skellyspecs:

    uv run python -m ultralytics_exporter.parity.host prepare --image-list <file> --images <val2017> --work temp/parity
    (for each size) ultralytics_exporter.parity.upstream reference, in the environment of export-env/
    uv run python -m ultralytics_exporter.parity.host raw --family yolo26_detect --root exports --work temp/parity
    (for each size) ultralytics_exporter.parity.upstream decode, in the environment of export-env/
    uv run python -m ultralytics_exporter.parity.host check --family yolo26_detect --root exports \\
        --image-list <file> --work temp/parity --out payloads/yolo26/parity

`batch-inputs` writes input B of the batch-conversion check of the workflow: six preprocessed images for each size.
They are made from photos, so keep them out of git and out of the bundle, and give their folder to `batch --inputs`. The lineage record of the family gets the images
and the SHA-256 of each file, so that a reviewer can make the same bytes. After `prepare`:

    uv run python -m ultralytics_exporter.parity.host batch-inputs --family yolo26_detect --root exports \\
        --work temp/parity --out temp/batch-inputs/yolo26
"""

import argparse
import hashlib
import importlib
import json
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

from ultralytics_exporter.parity.pairs import compare, export_error

REPO = Path(__file__).parents[2]
BATCH = 3
BATCH_INPUTS = 6  # The items of input B: the largest verification batch.
SEED = 0  # The manifest needs it. Each raw row is in the files, so no row is chosen with it.
RAW_LIMIT = {"fp32": 0.05, "fp16": 1.0}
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


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_images(image_list: Path) -> list[dict]:
    listed = yaml.safe_load(image_list.read_text(encoding="utf-8"))
    return [{"key": i["key"], "source": listed["source"], "id": i["id"], "sha256": i["sha256"], "stop_gap": True} for i in listed["images"]]


def prepare(image_list: Path, folder: Path, work: Path) -> None:
    images = {}
    for entry in dataset_images(image_list):
        data = (folder / f"{entry['id']:012d}.jpg").read_bytes()
        if sha256(data) != entry["sha256"]:
            raise ValueError(f"{entry['key']}: the SHA-256 is not the value of the list")
        images[entry["key"]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    for key, recipe in MADE.items():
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


def rows_of(boxes, scores, classes) -> np.ndarray:
    return np.column_stack([boxes, scores, classes]).astype(np.float64).reshape(-1, 6)


def largest(gaps: list[tuple], scales: list[float]) -> dict[str, float]:
    """The largest differences of all images: the box in model-input pixels, and the score."""
    return {"box": max(gap[0] * scale for gap, scale in zip(gaps, scales, strict=True)), "score": max(gap[1] for gap in gaps)}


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

    failures, arrays, inputs, export_gaps, host_gaps, alone = [], {}, {}, [], [], []
    raw_box = raw_score = 0.0
    for index, key in enumerate(images):
        final = upstream[f"{key}__final"]
        if not np.array_equal(tensors[index], upstream[f"{key}__tensor"]):
            failures.append(f"{key}: the input differs by up to {np.abs(tensors[index] - upstream[f'{key}__tensor']).max()}")
        gap = np.abs(raw[index] - upstream[f"{key}__raw_{precision}"])
        raw_box, raw_score = max(raw_box, float(gap[:, :4].max())), max(raw_score, float(gap[:, 4].max()))
        if gap.max() > RAW_LIMIT[precision]:
            failures.append(f"{key}: a raw value differs by {gap.max()}")
        export_gaps.append(
            export_error(final, upstream[f"{key}__onnx_final_{precision}"], upstream[f"{key}__all"], upstream[f"{key}__onnx_all_{precision}"])
        )
        found = results[index]
        box, score, *one_side = compare(final, rows_of(found.boxes, found.scores, found.class_indices))
        host_gaps.append((box, score))
        alone += [(key, float(row[4])) for rows in one_side for row in rows]
        inputs[key] = sha256(tensors[index].tobytes())
        arrays |= {
            f"{key}__raw_rows": np.arange(len(raw[index]), dtype=np.int32),
            f"{key}__raw_{output}": raw[index],
            f"{key}__final_boxes": final[:, :4].astype(np.float32),
            f"{key}__final_scores": final[:, 4].astype(np.float32),
            f"{key}__final_classes": final[:, 5].astype(np.int32),
        }
    limit, measured = largest(export_gaps, scales), largest(host_gaps, scales)
    for name in ("box", "score"):
        if measured[name] > limit[name]:
            failures.append(f"final {name}: {measured[name]} is above the export error {limit[name]}")
    failures += [f"{key}: only one side has a row with the score {s}" for key, s in alone if abs(s - min_score) > limit["score"]]
    print(
        f"{size} {precision}: {sum(len(upstream[f'{key}__final']) for key in images)} rows; "
        f"raw box {raw_box:.6f} px, raw score {raw_score:.6f}; "
        f"final box {measured['box']:.6f} of {limit['box']:.6f} px, final score {measured['score']:.6f} of {limit['score']:.6f}; "
        f"rows of one side {len(alone)}; {'FAIL' if failures else 'pass'}",
        flush=True,
    )
    return arrays, {"raw_limit": {output: RAW_LIMIT[precision]}, "final_limit": limit, "inputs": inputs}, failures


def check_branches(images: dict, upstream) -> list[str]:
    """The branches of the decode that the images must reach: no row, several rows, and a clamp on each side of an image."""
    rows = {key: upstream[f"{key}__final"] for key in images}
    corner = {
        "left": any((r[:, 0] == 0).any() for r in rows.values()),
        "top": any((r[:, 1] == 0).any() for r in rows.values()),
        "right": any((r[:, 2] == images[k].shape[1]).any() for k, r in rows.items()),
        "bottom": any((r[:, 3] == images[k].shape[0]).any() for k, r in rows.items()),
    }
    missing = [f"no box touches the {side} side" for side, reached in corner.items() if not reached]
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
    made = [{"key": k, "made": r, "pixels_sha256": sha256(images[k].tobytes()), "stop_gap": True} for k, r in MADE.items()]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    manifest = {
        "parity_format": 1,
        "exporter": "Ultralytics-Exporter",
        "commit": commit,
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


def batch_inputs(family, root: Path, work: Path, out: Path) -> None:
    with np.load(work / "images.npz") as file:
        keys = file.files[:BATCH_INPUTS]
        images = [file[key] for key in keys]
    sidecar = load_sidecar(root / family.SIDECAR_FOLDER / f"{family.MODEL_ID}.yaml", root)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for size in sidecar.sizes:
        tensors = BatchPreprocessor(sidecar, size, "fp32").preprocess(images)[0]
        np.save(out / f"{size}.npy", tensors)
        hashes[f"{size}.npy"] = sha256((out / f"{size}.npy").read_bytes())
        print(f"{size}: {tensors.dtype} {tensors.shape}")
    path = root / "lineage" / f"{family.MODEL_ID}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["batch_inputs"] = {"script": Path(__file__).relative_to(REPO).as_posix(), "images": keys, "sha256": hashes}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    first, second, third, fourth = (steps.add_parser(name) for name in ("prepare", "check", "batch-inputs", "raw"))
    for step in (first, second, third, fourth):
        step.add_argument("--work", required=True, type=Path)
    for step in (first, second):
        step.add_argument("--image-list", required=True, type=Path)
    for step in (second, third, fourth):
        step.add_argument("--family", required=True, choices=["yolo26_detect"])
        step.add_argument("--root", required=True, type=Path)
    for step in (second, third):
        step.add_argument("--out", required=True, type=Path)
    for step in (second, fourth):
        step.add_argument("--sizes", nargs="+", default=list("nsmlx"), choices=list("nsmlx"))
    first.add_argument("--images", required=True, type=Path)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.image_list, args.images, args.work)
        return
    family = importlib.import_module(f"ultralytics_exporter.families.{args.family}")
    if args.step == "raw":
        raw_values(family, args.root, args.work, args.sizes)
        return
    if args.step == "batch-inputs":
        batch_inputs(family, args.root, args.work, args.out)
        return
    if failures := check(family, args.root, args.image_list, args.work, args.out, args.sizes):
        sys.exit("\n".join(["PARITY FAILED", *failures]))


if __name__ == "__main__":
    main()
