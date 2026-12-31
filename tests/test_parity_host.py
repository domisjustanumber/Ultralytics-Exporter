from types import SimpleNamespace

import numpy as np
import pytest

from ultralytics_exporter.families import SIZES, yolo26_detect
from ultralytics_exporter.parity import host
from ultralytics_exporter.parity.host import PACKED_ROWS, check_branches, export_failures, final_failures, stored_rows


def sidecar(packed: bool) -> SimpleNamespace:
    return SimpleNamespace(outputs=[SimpleNamespace(packed_keypoints=packed)])


def test_stored_rows_are_the_rows_with_the_highest_score() -> None:
    raw = np.zeros((300, 57), np.float32)
    raw[:, 4] = np.random.default_rng(0).permutation(300)
    rows = stored_rows(raw, sidecar(packed=True))
    assert len(rows) == PACKED_ROWS
    assert raw[rows, 4].min() > np.delete(raw[:, 4], rows).max()


def test_each_row_is_stored_without_packed_keypoints() -> None:
    assert stored_rows(np.zeros((300, 6), np.float32), sidecar(packed=False)).tolist() == list(range(300))


def test_a_final_value_that_is_nan_fails_and_a_coordinate_has_the_rounding_allowance() -> None:
    limit = {"box": 0.5, "score": 0.01}
    assert final_failures({"box": 0.6, "score": 0.01}, limit, 0.1, [("a", 0.255)], 0.25) == []
    assert len(final_failures({"box": 0.61, "score": 0.011}, limit, 0.1, [("a", 0.27)], 0.25)) == 3
    assert len(final_failures({"box": np.nan, "score": np.nan}, limit, 0.1, [("a", np.nan)], 0.25)) == 3


def test_a_large_export_error_fails() -> None:
    limit = {"box": 0.05, "score": 0.0001}
    assert export_failures({"box": 0.05, "score": 0.0001}, limit) == []
    assert len(export_failures({"box": 40.0, "score": np.nan}, limit)) == 2


def test_each_side_of_an_image_must_have_a_clamped_box_and_a_clamped_keypoint() -> None:
    images = {"a": np.zeros((40, 80, 3), np.uint8), "none": np.zeros((4, 4, 3), np.uint8)}
    box, inside = [0, 0, 80, 40, 0.9, 0], [5, 5, 60, 30, 0.9, 0]
    finals = {"a__final": np.array([box, inside], np.float32), "none__final": np.empty((0, 6), np.float32)}
    assert check_branches(images, finals) == []
    finals["a__final"][0, 2] = 79
    assert check_branches(images, finals) == ["no box touches the right side"]
    pose = [[*box, 0, 0, 0.9, 80, 39, 0.9], [*inside, 5, 5, 0.9, 5, 5, 0.9]]
    finals = {"a__final": np.array(pose, np.float32), "none__final": np.empty((0, 12), np.float32)}
    assert check_branches(images, finals) == ["no keypoint touches the bottom side"]
    del images["none"]
    assert "no image with 0 rows, or no image with several rows" in check_branches(images, finals)


@pytest.mark.parametrize("problems", [[], ["a fault"]])
def test_a_failed_check_writes_no_reference_file(tmp_path, monkeypatch, problems) -> None:
    for name in ("images", *(f"{step}-{size}" for step in ("upstream", "raw", "decoded") for size in SIZES)):
        np.savez(tmp_path / f"{name}.npz", torch="0")
    for size in SIZES:
        np.savez(tmp_path / f"decoded-{size}.npz", raw_sha256=host.sha256((tmp_path / f"raw-{size}.npz").read_bytes()))
    monkeypatch.setattr(host, "code_commit", lambda: "c" * 40)
    monkeypatch.setattr(host, "manifest_images", lambda *_: [])
    monkeypatch.setattr(host, "load_sidecar", lambda *_: SimpleNamespace(source=SimpleNamespace(version="0")))
    monkeypatch.setattr(host, "check_branches", lambda *_: [])
    monkeypatch.setattr(host, "check_file", lambda *_: ({"a": np.zeros(1)}, {}, problems))
    failures = host.check(yolo26_detect, tmp_path, tmp_path, tmp_path, tmp_path / "out")
    assert len(failures) == 10 * len(problems)
    assert len(list(tmp_path.glob("out/*"))) == (0 if problems else 11)
    np.savez(tmp_path / "raw-n.npz", torch="1")
    with pytest.raises(ValueError, match="other raw values"):
        host.check(yolo26_detect, tmp_path, tmp_path, tmp_path, tmp_path / "out")
