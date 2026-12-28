import numpy as np

from ultralytics_exporter.parity.nan_score import crafted_rows, mark_missing


def test_a_keypoint_with_no_score_or_no_finite_coordinate_is_missing():
    rows = mark_missing(crafted_rows("pose"))
    points = rows[:, 6:].reshape(len(rows), 17, 3)
    assert np.flatnonzero(np.isnan(points[0, :, 0])).tolist() == [0, 2, 3, 4, 5, 6]
    assert np.array_equal(points[0, 1], np.float32([-3, 700, 0.01]))
    assert (points[0, [0, 2, 3, 4, 5, 6], 2] == 0).all()
