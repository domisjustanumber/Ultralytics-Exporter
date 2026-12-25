"""The YOLO26 pose family: plain values for the export chain and the sidecar writer."""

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

SIDECAR_FOLDER = "detectors/keypoint_detectors/yolo26/coco17"
