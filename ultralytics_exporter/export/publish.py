"""Set `published` in a lineage record from the report of the batch-conversion check.

    uv run python -m ultralytics_exporter.export.publish --record exports/lineage/yolo26.json \\
        --report payloads/yolo26/batch/report.json

The verdict `converts` publishes the batch 3 files. For another verdict the published batch is a choice of the user,
so the command refuses it.
"""

import argparse
import json
from pathlib import Path

from ultralytics_exporter.families import BATCH


def publish(record_path: Path, report_path: Path) -> None:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["batch_conversion"] != "converts":
        raise ValueError(f"the verdict of the batch-conversion check is {report['batch_conversion']!r}, not 'converts'")
    checked = {item[side]["sha256"] for item in report["tuples"] for side in ("source", "native")}
    if checked != {file["sha256"] for file in record["files"]}:
        raise ValueError("the report and the record do not name the same files")
    for file in record["files"]:
        file["published"] = file["batch"] == BATCH
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    publish(args.record, args.report)


if __name__ == "__main__":
    main()
