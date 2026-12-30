"""Write the sidecar of a family from its batch 3 ONNX files, and load it with skellytracker.

    uv run python -m ultralytics_exporter.sidecar.writer --family yolo26_detect --root exports

The files must be in the sidecar folder of the family, under the export root.
"""

import argparse
import tempfile
import tomllib
from pathlib import Path

from skellytracker.core.model_spec.loader import load_sidecar

from ultralytics_exporter.families import PRECISIONS, load_family, published_onnx, sidecar_path
from ultralytics_exporter.sidecar.build import WEIGHTS_LICENSE, build_sidecar, sidecar_bytes


def write_sidecar(family, root: Path) -> Path:
    """Write the sidecar under the export root. When skellytracker refuses it, the sidecar of the last run stays."""
    pyproject = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    data = sidecar_bytes(
        build_sidecar(
            {size: {p: published_onnx(family, root, size, p) for p in PRECISIONS} for size in family.CHECKPOINTS},
            version=pyproject["project"]["version"],
            model_id=family.MODEL_ID,
            display_name=family.DISPLAY_NAME,
            license={"model": WEIGHTS_LICENSE, "training_data": family.TRAINING_DATA},
            landmark_schema=family.LANDMARK_SCHEMA,
            skeletons=family.SKELETONS,
        )
    )
    with tempfile.TemporaryDirectory() as folder:
        # The spec gives the name of the file, so the draft has it in a root of its own.
        draft = sidecar_path(family, Path(folder))
        draft.parent.mkdir(parents=True)
        draft.write_bytes(data)
        load_sidecar(draft, folder)
    path = sidecar_path(family, root)
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(write_sidecar(args.family, args.root))


if __name__ == "__main__":
    main()
