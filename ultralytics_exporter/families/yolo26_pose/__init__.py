"""The YOLO26 pose family: plain values for the export chain and the sidecar writer."""

# The checkpoints have the datasets of the detect family: `train_args` names coco-pose.yaml and yolo26{size}-objv1-150.pt.
from ultralytics_exporter.families.yolo26_detect import TRAINING_DATA as TRAINING_DATA

MODEL_ID = "yolo26-coco17"
TASK = "pose"
# size: (checkpoint of the release v8.4.0 of ultralytics/assets, its SHA-256)
CHECKPOINTS = {
    "n": ("yolo26n-pose.pt", "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9"),
    "s": ("yolo26s-pose.pt", "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"),
    "m": ("yolo26m-pose.pt", "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4"),
    "l": ("yolo26l-pose.pt", "ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf"),
    "x": ("yolo26x-pose.pt", "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d"),
}

# Images that the parity run makes for this family. With only the shared images, no box of the sizes n and l touches the
# left side of an image, and no box of m the top side.
PARITY_IMAGES = {"crop_left_top": {"op": "crop", "from": ["coco_000000000872"], "box": [200, 200, 621, 640]}}

DISPLAY_NAME = "YOLO26 Pose"
ROLE = ["object_detector", "keypoint_detector"]
SIDECAR_FOLDER = "detectors/keypoint_detectors/yolo26/coco17"
OUTPUT_FIELDS = {
    "fields": ["x1", "y1", "x2", "y2", "score", "class_index"],
    "packed_keypoints": {"offset": 6, "components": ["x", "y", "score"]},
}
# The skeleton that the upstream `Annotator` draws (utils/plotting.py:425-445), as names.
EDGES = [
    ["left_ankle", "left_knee"],
    ["left_knee", "left_hip"],
    ["right_ankle", "right_knee"],
    ["right_knee", "right_hip"],
    ["left_hip", "right_hip"],
    ["left_shoulder", "left_hip"],
    ["right_shoulder", "right_hip"],
    ["left_shoulder", "right_shoulder"],
    ["left_shoulder", "left_elbow"],
    ["right_shoulder", "right_elbow"],
    ["left_elbow", "left_wrist"],
    ["right_elbow", "right_wrist"],
    ["left_eye", "right_eye"],
    ["nose", "left_eye"],
    ["nose", "right_eye"],
    ["left_eye", "left_ear"],
    ["right_eye", "right_ear"],
    ["left_ear", "left_shoulder"],
    ["right_ear", "right_shoulder"],
]
KEYPOINT = {
    "estimator_type": "bottom_up",
    "geometry": "2d",
    "landmark_schema": "COCO17",
    "point_names": [],  # The writer reads the names from the graph.
    "skeletons": [{"name": "coco_17", "edges": EDGES}],
    # The upstream predictor clamps each keypoint to the source image (utils/ops.py:845).
    "decode": {"method": "coordinate", "clamp_keypoints": True},
}
