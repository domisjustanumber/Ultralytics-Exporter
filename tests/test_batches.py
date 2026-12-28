from types import SimpleNamespace

import numpy as np
import pytest

from ultralytics_exporter.parity.batches import run_rows

SESSION = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda _, feeds: [feeds["x"] * 2])


@pytest.mark.parametrize("count", [1, 3, 5])
def test_each_tensor_gives_its_row_and_each_call_has_a_full_batch(count):
    sizes = []
    session = SimpleNamespace(get_inputs=SESSION.get_inputs, run=lambda names, feeds: sizes.append(len(feeds["x"])) or SESSION.run(names, feeds))
    tensors = np.arange(count * 2, dtype=np.float32).reshape(count, 2)
    assert np.array_equal(run_rows(session, tensors), tensors * 2)
    assert set(sizes) == {3}
