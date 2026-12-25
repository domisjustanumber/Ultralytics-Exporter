from types import SimpleNamespace

import numpy as np

from ultralytics_exporter.parity.host import PACKED_ROWS, stored_rows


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
