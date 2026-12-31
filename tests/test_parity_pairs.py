import numpy as np
import pytest

from ultralytics_exporter.parity.pairs import compare, export_error

A = [0, 0, 10, 10, 0.9, 0]
B = [50, 50, 80, 80, 0.8, 0]
NONE = np.empty((0, 6))


def test_rows_pair_by_class_and_overlap_in_any_order():
    moved = [50, 50, 80.5, 80, 0.79, 0]
    found, lost, gained = compare(np.array([A, B]), np.array([moved, A]))
    assert (found["box"], len(lost), len(gained)) == (0.5, 0, 0)
    assert found["score"] == pytest.approx(0.01)


def test_a_row_of_one_side_is_reported():
    other_class = [*A[:5], 1]
    lost, gained = compare(np.array([A, B]), np.array([B, other_class]))[1:]
    assert (lost.tolist(), gained.tolist()) == ([A], [other_class])
    assert compare(NONE, np.array([B]))[2].tolist() == [B]
    assert compare(NONE, NONE)[0] == {"box": 0.0, "score": 0.0}


def test_one_row_pairs_only_one_time():
    assert compare(np.array([A, A]), np.array([A]))[1].tolist() == [A]


def test_the_largest_overlap_pairs_first():
    near = [0, 0, 10, 8, 0.5, 0]
    found, lost, gained = compare(np.array([near, A]), np.array([A]))
    assert (found["box"], lost.tolist(), len(gained)) == (0.0, [near], 0)


def test_the_export_error_holds_a_row_that_falls_below_the_threshold():
    low = [0, 0, 10, 10.25, 0.24, 0]
    high = [*A[:4], 0.27, 0]
    for first, second in ((high, low), (low, high)):
        # Only one side is above 0.25.
        up, out = [np.array([row]) if row[4] > 0.25 else NONE for row in (first, second)]
        found = export_error(up, out, np.array([first]), np.array([second]))
        assert found == {"box": 0.25, "score": pytest.approx(0.03)}
    with pytest.raises(ValueError, match="no row of the other side"):
        export_error(np.array([high]), NONE, np.array([high]), NONE)


def test_keypoints_that_are_missing_are_compared_by_score_only():
    nan = float("nan")
    first = [*A, 1, 1, 0.9, 2, 2, 0.0, 3, 3, 0.001]
    second = [*A, 1.5, 1, 0.8, 99, 99, 0.0, nan, nan, 0.0]
    found = compare(np.array([first]), np.array([second]))[0]
    assert found == {"box": 0.0, "score": 0.0, "keypoint": 0.5, "keypoint_score": pytest.approx(0.1)}
    # A keypoint that one side does not give, with a high score on the other side, is a large score difference.
    second[8] = nan
    assert compare(np.array([first]), np.array([second]))[0]["keypoint_score"] == pytest.approx(0.9)
    assert compare(np.empty((0, 9)), np.empty((0, 9)))[0]["keypoint"] == 0.0


def test_a_nan_stays_in_the_largest_difference():
    found = compare(np.array([A, B]), np.array([[*A[:4], float("nan"), 0], B]))[0]
    assert np.isnan(found["score"]) and found["box"] == 0.0
