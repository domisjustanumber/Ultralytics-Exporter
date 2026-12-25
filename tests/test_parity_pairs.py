import numpy as np
import pytest

from ultralytics_exporter.parity.pairs import compare, export_error

A = [0, 0, 10, 10, 0.9, 0]
B = [50, 50, 80, 80, 0.8, 0]
NONE = np.empty((0, 6))


def test_rows_pair_by_class_and_overlap_in_any_order():
    moved = [50, 50, 80.5, 80, 0.79, 0]
    box, score, lost, gained = compare(np.array([A, B]), np.array([moved, A]))
    assert (box, len(lost), len(gained)) == (0.5, 0, 0)
    assert score == pytest.approx(0.01)


def test_a_row_of_one_side_is_reported():
    other_class = [*A[:5], 1]
    lost, gained = compare(np.array([A, B]), np.array([B, other_class]))[2:]
    assert (lost.tolist(), gained.tolist()) == ([A], [other_class])
    assert compare(NONE, np.array([B]))[3].tolist() == [B]
    assert compare(NONE, NONE)[:2] == (0.0, 0.0)


def test_one_row_pairs_only_one_time():
    assert compare(np.array([A, A]), np.array([A]))[2].tolist() == [A]


def test_the_export_error_holds_a_row_that_falls_below_the_threshold():
    low = [0, 0, 10, 10.25, 0.24, 0]
    high = [*A[:4], 0.27, 0]
    for first, second in ((high, low), (low, high)):
        # Only one side is above 0.25.
        up, out = [np.array([row]) if row[4] > 0.25 else NONE for row in (first, second)]
        box, score = export_error(up, out, np.array([first]), np.array([second]))
        assert (box, score) == (0.25, pytest.approx(0.03))
    with pytest.raises(ValueError, match="no row of the other side"):
        export_error(np.array([high]), NONE, np.array([high]), NONE)
