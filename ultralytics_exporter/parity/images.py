"""The images of the parity run: the standard set of skellyspecs, and images that this exporter makes from it."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import yaml

# The standard set reaches no downscale, no scaled side with a fraction, and no image with no detection. For the sizes
# m and l it also reaches no clamp on one side of an image: the crop cuts through persons.
MADE = {
    "flat_gray": {"op": "flat", "size": [64, 48], "value": 114},
    "down_half": {"op": "resize", "from": ["coco_000000001000"], "size": [1280, 721]},  # height 360.5
    "down_above_half": {"op": "resize", "from": ["coco_000000000885"], "size": [1000, 667]},  # height 426.88
    "down_portrait_below_half": {"op": "resize", "from": ["coco_000000077460"], "size": [666, 1000]},  # width 426.24
    "up_below_half": {"op": "resize", "from": ["coco_000000292225"], "size": [500, 333]},  # height 426.24
    "crop_bottom": {"op": "crop", "from": ["coco_000000064084"], "box": [0, 0, 640, 327]},
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_images(image_list: Path) -> list[dict]:
    listed = yaml.safe_load(image_list.read_text(encoding="utf-8"))
    return [{"key": i["key"], "source": listed["source"], "id": i["id"], "sha256": i["sha256"], "stop_gap": True} for i in listed["images"]]


def make_image(recipe: dict, images: dict[str, np.ndarray]) -> np.ndarray:
    if recipe["op"] == "flat":
        width, height = recipe["size"]
        return np.full((height, width, 3), recipe["value"], np.uint8)
    (source,) = recipe["from"]
    if recipe["op"] == "crop":
        x1, y1, x2, y2 = recipe["box"]
        return images[source][y1:y2, x1:x2]
    return cv2.resize(images[source], recipe["size"], interpolation=cv2.INTER_AREA)


def read_images(family, image_list: Path, folder: Path) -> dict[str, np.ndarray]:
    """The images of the standard set from a folder of val2017, and then the made images."""
    images = {}
    for entry in dataset_images(image_list):
        data = (folder / f"{entry['id']:012d}.jpg").read_bytes()
        if sha256(data) != entry["sha256"]:
            raise ValueError(f"{entry['key']}: the SHA-256 is not the value of the list")
        images[entry["key"]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    for key, recipe in (MADE | family.PARITY_IMAGES).items():
        images[key] = make_image(recipe, images)
    return images


def manifest_images(family, image_list: Path, images: dict[str, np.ndarray]) -> list[dict]:
    """The key `images` of `parity.yaml`. It must name the images of the run."""
    listed, made = dataset_images(image_list), MADE | family.PARITY_IMAGES
    if [*(entry["key"] for entry in listed), *made] != list(images):
        raise ValueError("images.npz is not of this family and this image list: run the step `prepare` again")
    return listed + [{"key": key, "made": recipe, "pixels_sha256": sha256(images[key].tobytes()), "stop_gap": True} for key, recipe in made.items()]
