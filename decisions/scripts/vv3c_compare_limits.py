"""Measure how far the published ONNX files are from ultralytics in the comparison of the plugin (decision VV3C).

    uv run --project export-env --no-sync python decisions/scripts/vv3c_compare_limits.py \\
        yolo26n.pt exports/detectors/object_detectors/yolo26/yolo26-n_b3 [<checkpoint> <start of the ONNX names> ...]

It runs on one CPU thread, on the two pictures that ultralytics brings.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from ultralytics_exporter.export.compare import compare  # noqa: E402
from ultralytics_exporter.export.convert import configure_upstream, load  # noqa: E402
from ultralytics_exporter.families import BATCH, IMAGE_SIZE, PRECISIONS  # noqa: E402


def main(pairs: list[str]) -> None:
    import cv2
    import torch
    from ultralytics.utils import ASSETS

    torch.set_num_threads(1)
    for checkpoint, stem in zip(pairs[::2], pairs[1::2], strict=True):
        model = load(Path(checkpoint))
        for picture in ("bus", "zidane"):
            image = cv2.imread(str(ASSETS / f"{picture}.jpg"))
            for precision in PRECISIONS:
                worst, count, _ = compare(model, Path(f"{stem}_{precision}.onnx"), image, IMAGE_SIZE, BATCH)
                print(Path(checkpoint).stem, picture, precision, {kind: round(value, 5) for kind, value in worst.items()}, count, flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        configure_upstream(Path(folder))
        main(sys.argv[1:])
