import numpy as np

from ultralytics_exporter.parity.fp16_gpu import compare, faults

ROWS = np.array([[[0, 0, 10, 10, 0.9, 0], [50, 50, 90, 90, 0.52, 0], [200, 0, 240, 40, 0.26, 1], [0, 200, 9, 209, 0.01, 2]]], np.float32)


def test_equal_rows_and_a_row_near_the_threshold_are_no_fault():
    other = ROWS[:, ::-1].copy()
    other[0, 1, 4] = 0.24
    found = compare(ROWS, other)
    assert found["rows"] == 2 and len(found["lost"]) == 1 and not faults(found)


def test_a_low_row_on_the_same_object_does_not_take_the_pair():
    double = np.array([[[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10.4, 0.004, 0]]], np.float32)
    other = np.array([[[0, 0, 10, 10.4, 0.9, 0], [0, 0, 10, 10, 0.004, 0]]], np.float32)
    found = compare(double, other)
    assert found["rows"] == 1 and not found["lost"] and not faults(found)


def test_a_lost_row_does_not_take_the_score_of_an_object_that_overlaps_it():
    two = np.array([[[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 8, 0.5, 0]]], np.float32)
    one = np.array([[[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 8, 0.1, 0]]], np.float32)
    assert [round(b, 3) for _, b in compare(two, one)["lost"]] == [0.1]
    assert faults(compare(two, one))


def test_wrong_scores_a_lost_row_and_nan_are_faults():
    low, gone, broken = ROWS.copy(), ROWS.copy(), ROWS.copy()
    low[0, :, 4] *= 0.56
    gone[0, 1, 4] = 0.0
    broken[0, 3, 0] = np.nan
    assert all(faults(compare(ROWS, other)) for other in (low, gone, broken))
    assert faults(compare(gone, ROWS))
