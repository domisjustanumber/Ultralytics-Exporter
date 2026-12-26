"""The YOLO26 detect family: plain values for the export chain and the sidecar writer."""

MODEL_ID = "yolo26"
TASK = "detect"
# size: (checkpoint of the release v8.4.0 of ultralytics/assets, its SHA-256)
CHECKPOINTS = {
    "n": ("yolo26n.pt", "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"),
    "s": ("yolo26s.pt", "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"),
    "m": ("yolo26m.pt", "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"),
    "l": ("yolo26l.pt", "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26"),
    "x": ("yolo26x.pt", "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92"),
}

PARITY_IMAGES = {}  # The parity run needs only the shared images.

DISPLAY_NAME = "YOLO26"
ROLE = ["object_detector"]
SIDECAR_FOLDER = "detectors/object_detectors/yolo26"
OUTPUT_FIELDS = {"fields": ["x1", "y1", "x2", "y2", "score", "class_index"]}
TRAINING_DATA = [
    {
        "name": "COCO 2017 (train2017)",
        "url": "https://cocodataset.org/",
        "use": "training",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"},
    },
    # Its page permits only academic use. It gives CC BY 4.0 for the annotations and the Flickr terms for the images.
    {
        "name": "Objects365 v1",
        "url": "https://www.objects365.org/",
        "use": "pretraining",
        "license": {"id": "CC-BY-4.0 AND LicenseRef-Objects365-Terms", "url": "https://www.objects365.org/download.html"},
    },
]
