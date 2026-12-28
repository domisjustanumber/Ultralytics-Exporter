from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ultralytics_exporter.parity import images as module
from ultralytics_exporter.parity.images import manifest_images, read_images, sha256

FAMILY = SimpleNamespace(PARITY_IMAGES={"cut": {"op": "crop", "from": ["one"], "box": [1, 2, 4, 6]}})


@pytest.fixture
def image_list(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "MADE", {"half": {"op": "resize", "from": ["one"], "size": [5, 4]}, "flat": {"op": "flat", "size": [3, 2], "value": 7}})
    data = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (8, 10, 3), np.uint8))[1].tobytes()
    (tmp_path / "000000000001.jpg").write_bytes(data)
    path = tmp_path / "list.yaml"
    path.write_text(f"source: set\nimages: [{{key: one, id: 1, sha256: {sha256(data)}}}]\n", encoding="utf-8")
    return path


def test_the_made_images_come_from_the_set_and_the_manifest_names_each_image(tmp_path, image_list):
    images = read_images(FAMILY, image_list, tmp_path)
    assert {key: image.shape for key, image in images.items()} == {"one": (8, 10, 3), "half": (4, 5, 3), "flat": (2, 3, 3), "cut": (4, 3, 3)}
    assert np.array_equal(images["cut"], images["one"][2:6, 1:4])
    entries = manifest_images(FAMILY, image_list, images)
    assert [entry["key"] for entry in entries] == list(images)
    assert entries[3]["pixels_sha256"] == sha256(images["cut"].tobytes())


def test_other_bytes_and_the_images_of_another_family_are_refused(tmp_path, image_list):
    images = read_images(FAMILY, image_list, tmp_path)
    with pytest.raises(ValueError, match="not of this family"):
        manifest_images(SimpleNamespace(PARITY_IMAGES={}), image_list, images)
    del images["cut"]
    with pytest.raises(ValueError, match="not of this family"):
        manifest_images(FAMILY, image_list, images)
    (tmp_path / "000000000001.jpg").write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        read_images(FAMILY, image_list, tmp_path)
