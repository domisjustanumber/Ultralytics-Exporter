"""Export the published checkpoints of a family. Run it in the environment of export-env/:

    uv run --project export-env --no-sync python -m ultralytics_exporter.export.raw_export \\
        --family yolo26_detect --checkpoints <folder> --out temp/raw --sizes n --precisions fp32 --batches 3
"""

import argparse
import hashlib
from pathlib import Path

from ultralytics_exporter.export.convert import configure_upstream, convert
from ultralytics_exporter.families import BATCHES, IMAGE_SIZE, PRECISIONS, SIZES, load_family, model_stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", required=True, type=load_family)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    parser.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    parser.add_argument("--batches", nargs="+", type=int, default=BATCHES, choices=BATCHES)
    args = parser.parse_args()
    configure_upstream(args.out)
    for size in args.sizes:
        name, sha256 = args.family.CHECKPOINTS[size]
        for batch in args.batches:
            files, _ = convert(
                args.checkpoints / name,
                args.out,
                model_stem(args.family, size),
                precisions=args.precisions,
                batch=batch,
                image_size=IMAGE_SIZE,
                sha256=sha256,
            )
            for path in files.values():
                print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
