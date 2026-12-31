"""Copy the files of two equal export runs into the export root, and write their lineage record.

    uv run python -m ultralytics_exporter.export.finalize --family yolo26_detect --runs temp/a temp/b \\
        --root exports --commit <commit of the export code>

The batch 3 files go to the sidecar folder. The other batches, which only verify the batch conversion, go to
<root>/verification/<model_id>/. The record <root>/lineage/<model_id>.json is in git, the ONNX files are not.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import onnx

from ultralytics_exporter.export.hashes import sha256_without_date
from ultralytics_exporter.families import BATCH, BATCHES, PRECISIONS, UPSTREAM, load_family, onnx_name

CHECKPOINT_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
FP16 = {"tool": "onnxruntime.transformers.float16.convert_float_to_float16", "version": "1.30.0", "called_by": "ultralytics", "io": "float32"}


def equal_exports(names: list[str], runs: list[Path]) -> dict[str, str]:
    """The SHA-256 without the date of each file. Each file must be the same in two different runs."""
    if len({run.resolve() for run in runs}) < 2:
        raise ValueError("the two runs are one folder")
    hashes = {}
    for name in names:
        same = {sha256_without_date(run / name) for run in runs}
        if len(same) != 1:
            raise ValueError(f"{name}: needs two equal exports")
        # The record gives this version, so the file must have it.
        version = {p.key: p.value for p in onnx.load(runs[0] / name).metadata_props}.get("version")
        if version != UPSTREAM["version"]:
            raise ValueError(f"{name}: made by ultralytics {version}, and the record says {UPSTREAM['version']}")
        hashes[name] = same.pop()
    return hashes


def finalize(family, runs: list[Path], root: Path, commit: str) -> Path:
    exports = {onnx_name(family, s, p, b): (s, p, b) for s in family.CHECKPOINTS for p in PRECISIONS for b in BATCHES}
    # Check all files before the first copy: a refused run changes no file of the export root.
    hashes = equal_exports(list(exports), runs)
    files = []
    for name, (size, precision, batch) in exports.items():
        checkpoint, checkpoint_sha256 = family.CHECKPOINTS[size]
        folder = root / (family.SIDECAR_FOLDER if batch == BATCH else f"verification/{family.MODEL_ID}")
        folder.mkdir(parents=True, exist_ok=True)
        path = Path(shutil.copy2(runs[0] / name, folder / name))
        model = onnx.load(path)
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": size,
                "precision": precision,
                "batch": batch,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "sha256_without_date": hashes[name],
                "bytes": path.stat().st_size,
                "checkpoint": {"url": CHECKPOINT_URL + checkpoint, "sha256": checkpoint_sha256},
                "export_tool": f"{model.producer_name} {model.producer_version}",
                "opset": model.opset_import[0].version,
                "ir_version": model.ir_version,
                "graph_changes": [{"change": "sort_nodes", "decision": "EFW3"}] if precision == "fp16" else [],
                "fp16_conversion": FP16 if precision == "fp16" else None,
                "published": None,  # The verdict of the batch-conversion check sets it.
            }
        )
    record = {"model_id": family.MODEL_ID, "source_commit": commit, "upstream": UPSTREAM, "files": files}
    path = root / "lineage" / f"{family.MODEL_ID}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--runs", required=True, nargs=2, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    print(finalize(args.family, args.runs, args.root, args.commit))


if __name__ == "__main__":
    main()
