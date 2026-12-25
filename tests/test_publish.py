import json

import pytest

from ultralytics_exporter.export.publish import publish


def write(tmp_path, verdict="converts", checked=("s1", "s3")):
    record, report = tmp_path / "record.json", tmp_path / "report.json"
    record.write_text(json.dumps({"files": [{"batch": b, "sha256": f"s{b}", "published": None} for b in (1, 3)]}), encoding="utf-8")
    native, source = ({"sha256": sha256} for sha256 in checked)
    report.write_text(json.dumps({"batch_conversion": verdict, "tuples": [{"source": source, "native": native}]}), encoding="utf-8")
    return record, report


def test_only_the_batch_3_files_are_published(tmp_path):
    record, report = write(tmp_path)
    publish(record, report)
    assert {f["batch"]: f["published"] for f in json.loads(record.read_text(encoding="utf-8"))["files"]} == {1: False, 3: True}


@pytest.mark.parametrize("change", [{"verdict": "to run"}, {"checked": ("other", "s3")}])
def test_another_verdict_and_other_files_are_refused(tmp_path, change):
    record, report = write(tmp_path, **change)
    before = record.read_bytes()
    with pytest.raises(ValueError):
        publish(record, report)
    assert record.read_bytes() == before
