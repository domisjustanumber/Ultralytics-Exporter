# 2FS6 — The designed comparison rule for fp16 files on a GPU EP, tested on the 10 fp16 files

**Status:** evidence, 2026-12-25 (request of the skellyspecs coordinator, for the open item 4 of its ADR-P55N).

## Evidence

- Script: [`2fs6_fp16_comparison_rule.py`](../scripts/2fs6_fp16_comparison_rule.py). Its docstring gives the rule and the
  choices that the text of the rule leaves open. Input: the raw outputs that [37V2](37V2-proposed-fp16-rule-on-a-gpu-ep.md)
  names.
- Each fp16 file passes on each EP: 20 of 20. The largest mean shift is 0.0032 for the row score and 0.00027 for the
  keypoint score. The limit is 0.01. No position fails. No row with no partner is far from the threshold.
- Two controls fail in each run, as they must: the fp16 row scores multiplied by 0.5 (20 of 20), and the fp16 keypoint
  scores multiplied by 0.5 (10 of 10). The rule of 37V2 passed one run of the first control and does not see the second.
- The open choices change no result: a pair at any overlap or from an IoU of 0.5, and a keypoint threshold of 0, 0.25
  or 0.5.

| File | EP | Pairs | Rows with no partner (near, counted) | Mean shift of the row score | Mean shift of the keypoint score | Failing positions | Boxes only | Keypoints only | Result | Control: row scores x 0.5 (means) | Control: keypoint scores x 0.5 (means) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `yolo26` n | `cuda` | 96 | 0, 0 | -0.0003 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.375, +0.000) | - |
| `yolo26` n | `trt-rtx` | 95 | 1, 0 | +0.0032 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.371, +0.000) | - |
| `yolo26` s | `cuda` | 146 | 0, 0 | +0.0003 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.382, +0.000) | - |
| `yolo26` s | `trt-rtx` | 144 | 2, 0 | +0.0001 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.382, +0.000) | - |
| `yolo26` m | `cuda` | 153 | 1, 0 | +0.0005 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.379, +0.000) | - |
| `yolo26` m | `trt-rtx` | 152 | 1, 0 | +0.0001 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.379, +0.000) | - |
| `yolo26` l | `cuda` | 163 | 0, 0 | -0.0001 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.381, +0.000) | - |
| `yolo26` l | `trt-rtx` | 161 | 1, 0 | -0.0001 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.382, +0.000) | - |
| `yolo26` x | `cuda` | 167 | 0, 0 | +0.0004 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.376, +0.000) | - |
| `yolo26` x | `trt-rtx` | 166 | 2, 0 | +0.0015 | - | 0.00% | 0.00% | 0.00% | pass | fail (-0.374, +0.000) | - |
| `yolo26-coco17` n | `cuda` | 37 | 0, 0 | -0.0008 | -0.00002 | 0.00% | 0.00% | 0.00% | pass | fail (-0.416, -0.000) | fail (-0.001, -0.408) |
| `yolo26-coco17` n | `trt-rtx` | 37 | 0, 0 | -0.0003 | +0.00027 | 0.00% | 0.00% | 0.00% | pass | fail (-0.415, +0.000) | fail (-0.000, -0.408) |
| `yolo26-coco17` s | `cuda` | 48 | 0, 0 | +0.0005 | +0.00000 | 0.00% | 0.00% | 0.00% | pass | fail (-0.405, -0.000) | fail (+0.001, -0.362) |
| `yolo26-coco17` s | `trt-rtx` | 47 | 1, 0 | +0.0000 | +0.00004 | 0.00% | 0.00% | 0.00% | pass | fail (-0.405, +0.000) | fail (+0.000, -0.361) |
| `yolo26-coco17` m | `cuda` | 42 | 0, 0 | -0.0005 | +0.00004 | 0.00% | 0.00% | 0.00% | pass | fail (-0.421, +0.000) | fail (-0.000, -0.380) |
| `yolo26-coco17` m | `trt-rtx` | 42 | 0, 0 | +0.0009 | +0.00009 | 0.00% | 0.00% | 0.00% | pass | fail (-0.419, +0.000) | fail (+0.001, -0.380) |
| `yolo26-coco17` l | `cuda` | 44 | 0, 0 | +0.0005 | +0.00005 | 0.00% | 0.00% | 0.00% | pass | fail (-0.421, +0.000) | fail (+0.000, -0.370) |
| `yolo26-coco17` l | `trt-rtx` | 44 | 0, 0 | +0.0002 | +0.00001 | 0.00% | 0.00% | 0.00% | pass | fail (-0.422, -0.000) | fail (+0.000, -0.370) |
| `yolo26-coco17` x | `cuda` | 42 | 0, 0 | +0.0003 | -0.00000 | 0.00% | 0.00% | 0.00% | pass | fail (-0.410, -0.000) | fail (+0.000, -0.383) |
| `yolo26-coco17` x | `trt-rtx` | 43 | 0, 0 | +0.0020 | +0.00004 | 0.00% | 0.00% | 0.00% | pass | fail (-0.413, -0.000) | fail (+0.002, -0.385) |
