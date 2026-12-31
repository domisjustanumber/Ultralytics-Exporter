import numpy as np

from ultralytics_exporter.families import yolo26_detect
from ultralytics_exporter.parity import fp16_gpu
from ultralytics_exporter.parity.fp16_gpu import compare, lost_inputs

ROWS = np.array([[[0, 0, 10, 10, 0.9, 0], [50, 50, 90, 90, 0.52, 0], [200, 0, 240, 40, 0.26, 1], [0, 200, 9, 209, 0.01, 2]]], np.float32)
# One object of 300 x 400 px (a diagonal of 500 px), with 10 keypoints at one place.
POSE = np.array([[[0, 0, 300, 400, 0.9, 0, *[100, 100, 0.1] * 10]]], np.float32)


def moved(rows: np.ndarray, column: int, value: float) -> np.ndarray:
    other = rows.copy()
    other[0, 0, column] = value
    return other


def test_the_row_order_does_not_count_and_a_row_of_one_side_fails_also_near_the_threshold():
    assert compare(ROWS, ROWS[:, ::-1])["detections"] == (0, 3)
    for first, second in ((ROWS, moved(ROWS, 4, 0.24)), (moved(ROWS, 4, 0.24), ROWS)):
        found = compare(first, second)
        assert (found["pairs"], found["one side"], found["detections"], found["row score"]) == (2, 1, (1, 3), 0.0)
        assert not found["passes"]


def test_the_largest_overlap_pairs_first_and_only_in_one_class():
    first = np.array([[[0, 0, 10, 8, 0.5, 0], [0, 0, 10, 10, 0.9, 0]]], np.float32)
    second = np.array([[[0, 0, 10, 10, 0.9, 0]]], np.float32)
    found = compare(first, second)
    assert found["row score"] == 0.0 and found["detections"] == (1, 2)
    assert compare(second, moved(second, 5, 1))["pairs"] == 0


def test_a_box_fails_only_when_it_overlaps_too_little_and_moves_too_far():
    small = np.array([[[0, 0, 5, 5, 0.9, 0]]], np.float32)
    assert compare(small, moved(small, 2, 5.9))["detections"] == (0, 1)
    assert compare(small, moved(small, 2, 6.1))["detections"] == (1, 1)


def test_each_keypoint_counts_with_one_percent_of_the_diagonal_and_a_missing_one_fails():
    assert compare(POSE, moved(POSE, 6, 104.9))["keypoints"] == (0, 10)
    one = compare(POSE, moved(POSE, 6, 105.1))
    assert one["keypoints"] == (1, 10) and one["passes"]
    gone = moved(POSE, 8, 0.0)
    assert compare(POSE, gone)["keypoints"] == (1, 10) and compare(gone, gone)["keypoints"] == (0, 9)
    two = moved(moved(POSE, 6, np.nan), 9, 200)
    assert compare(POSE, two)["keypoints"] == (2, 10) and not compare(POSE, two)["passes"]


def test_a_score_mean_above_the_limit_and_no_pair_fail():
    assert compare(POSE, moved(POSE, 4, 0.86))["passes"] and not compare(POSE, moved(POSE, 4, 0.84))["passes"]
    halved = POSE.copy()
    halved[..., 8::3] += 0.06
    assert not compare(POSE, halved)["passes"]
    assert not compare(ROWS[:, 3:], ROWS[:, 3:])["passes"]


def test_an_input_is_lost_only_when_the_reference_is_finite_and_the_other_file_is_not():
    three = np.concatenate([ROWS] * 3)
    other, reference = three.copy(), three.copy()
    other[0, 3, 0], other[1, 0, 4], reference[1, 2, 2] = np.inf, np.nan, np.nan
    assert (lost_inputs(three, three), lost_inputs(three, other), lost_inputs(reference, other)) == (0, 2, 1)


def test_a_file_that_does_not_start_or_has_a_node_on_the_cpu_fails_and_each_ep_is_reported(tmp_path, monkeypatch, capsys):
    def run(path, key, tensors):
        if key == "broken" and "fp16" in path.name:
            raise RuntimeError("does not start")
        return ROWS, int(key == "partly")

    monkeypatch.setattr(fp16_gpu, "run", run)
    results = {key: fp16_gpu.judge(yolo26_detect, tmp_path, tmp_path, "n", [key], ROWS) for key in ("good", "partly", "broken")}
    assert results == {"good": True, "partly": False, "broken": False}
    assert not fp16_gpu.judge(yolo26_detect, tmp_path, tmp_path, "n", ["broken", "good"], ROWS)
    assert "n broken: FAILED RuntimeError" in capsys.readouterr().out
    with np.load(tmp_path / "fp16-gpu-yolo26-n.npz") as file:
        assert set(file.files) == {"fp32_cpu", "fp32_broken", "fp32_good", "fp16_good"}


def test_an_fp32_file_is_compared_with_itself_on_the_cpu(tmp_path, monkeypatch):
    """With the fp32 file of the same EP as the reference, a fault of that EP would not show."""

    def run(path, key, tensors):
        assert "fp32" in path.name
        return (moved(ROWS, 2, 90) if key == "wrong" else ROWS), int(key in ("directml", "cuda"))

    monkeypatch.setattr(fp16_gpu, "run", run)
    results = {key: fp16_gpu.judge(yolo26_detect, tmp_path, tmp_path, "n", [key], ROWS, "fp32") for key in ("directml", "cuda", "wrong")}
    assert results == {"directml": True, "cuda": False, "wrong": False}  # A node on the CPU EP is only a record on directml.
