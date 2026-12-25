"""List the nodes of each fp16 file that run on the CPU EP in a GPU session of skellytracker. It uses the GPU:

    uv run python -m ultralytics_exporter.parity.placement --files <folder> --eps cuda trt-rtx

It reads each batch 3 fp16 file of the folder. The exit code is 1 when a session fails or a node is on the CPU EP.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from skellytracker.core.eps.session import build_session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", required=True, type=Path)
    parser.add_argument("--eps", nargs="+", default=["cuda", "trt-rtx"])
    args = parser.parse_args()
    paths = sorted(args.files.glob("*_b3_fp16.onnx"))
    if not paths:
        sys.exit("no batch 3 fp16 file in the folder")
    bad = 0
    for path in paths:
        for key in args.eps:
            try:
                session, report = build_session(path, execution_provider=key)
                source = session.get_inputs()[0]
                output = session.run(None, {source.name: np.zeros(source.shape, np.float32)})[0]
            except Exception as error:  # Report each file and each EP, also after a failure.
                bad += 1
                print(f"{path.name} {key}: FAILED {type(error).__name__}: {error}", flush=True)
                continue
            bad += report.cpu_nodes > 0
            print(
                f"{path.name} {key} {report.pack_version}: nodes {dict(report.nodes_by_ep)}, CPU {report.cpu_nodes} {list(report.cpu_op_types)}, "
                f"finite output {bool(np.isfinite(output).all())}, build {report.build_ns / 1e9:.1f} s",
                flush=True,
            )
            del session
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
