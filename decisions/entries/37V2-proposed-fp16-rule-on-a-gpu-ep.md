# 37V2 — A proposed rule for fp16 files on a GPU EP, tested on the 10 fp16 files

**Status:** evidence, 2026-12-25 (request of the skellyspecs coordinator, for the open item 4 of its ADR-P55N).

## Evidence

- Script: [`37v2_fp16_gpu_rule.py`](../scripts/37v2_fp16_gpu_rule.py). Its docstring gives the rule. Input: the raw
  outputs of `ultralytics_exporter/parity/fp16_gpu.py` on an RTX 3070, driver 610.88, `cuda` 0.2.0, `trt-rtx` 0.5.0,
  19 images, one run at commit 41b75c4d350838a92563391f3bc6057748baf3a0. skellytracker
  0df92efb1e527a7a25cbc35c26ff3bff08eb5cf5 decodes them.
- Each fp16 file passes on each EP: 20 of 20.
- The largest value between two nodes of the fp32 files is 902 (detect) and 1178 (pose). The proposed limit is 32752.

| File | EP | Pairs | Lowest IoU (limit 0.9) | Largest keypoint move (limit 0.01) | fp32 score of each changed decision | Result | Control: halved scores |
|---|---|---|---|---|---|---|---|
| `yolo26` n | `cuda` | 96 | 0.9690 | 0.0000 | none | pass | FAIL |
| `yolo26` n | `trt-rtx` | 95 | 0.9685 | 0.0000 | 0.2493 | pass | FAIL |
| `yolo26` s | `cuda` | 146 | 0.9132 | 0.0000 | none | pass | FAIL |
| `yolo26` s | `trt-rtx` | 144 | 0.9118 | 0.0000 | 0.2535, 0.2503 | pass | FAIL |
| `yolo26` m | `cuda` | 153 | 0.9408 | 0.0000 | 0.2863 | pass | FAIL |
| `yolo26` m | `trt-rtx` | 152 | 0.9409 | 0.0000 | 0.2504 | pass | FAIL |
| `yolo26` l | `cuda` | 163 | 0.9370 | 0.0000 | none | pass | FAIL |
| `yolo26` l | `trt-rtx` | 161 | 0.9375 | 0.0000 | 0.2263 | pass | FAIL |
| `yolo26` x | `cuda` | 167 | 0.9434 | 0.0000 | none | pass | FAIL |
| `yolo26` x | `trt-rtx` | 166 | 0.9437 | 0.0000 | 0.2485, 0.2508 | pass | FAIL |
| `yolo26-coco17` n | `cuda` | 37 | 0.9916 | 0.0073 | none | pass | FAIL |
| `yolo26-coco17` n | `trt-rtx` | 37 | 0.9918 | 0.0045 | none | pass | FAIL |
| `yolo26-coco17` s | `cuda` | 48 | 0.9911 | 0.0045 | none | pass | FAIL |
| `yolo26-coco17` s | `trt-rtx` | 47 | 0.9907 | 0.0085 | 0.2490 | pass | FAIL |
| `yolo26-coco17` m | `cuda` | 42 | 0.9882 | 0.0046 | none | pass | FAIL |
| `yolo26-coco17` m | `trt-rtx` | 42 | 0.9882 | 0.0046 | none | pass | FAIL |
| `yolo26-coco17` l | `cuda` | 44 | 0.9890 | 0.0045 | none | pass | FAIL |
| `yolo26-coco17` l | `trt-rtx` | 44 | 0.9897 | 0.0046 | none | pass | FAIL |
| `yolo26-coco17` x | `cuda` | 42 | 0.9926 | 0.0045 | none | pass | pass |
| `yolo26-coco17` x | `trt-rtx` | 43 | 0.9930 | 0.0077 | none | pass | FAIL |

- The control shows a gap. The rule has no limit for a score, so it finds halved object scores only through an object
  that falls below `min_score`. `yolo26-coco17` x on `cuda` has no fp32 object between 0.35 and 0.5, and the control passes.
- The rule does not compare the scores of the keypoints.
- The lowest IoU is of a small box: `yolo26` s, a kite, 0.9118. Its coordinates differ by about 0.2 model-input px. A
  fixed IoU limit is strict for a small box.

## Not repeated

- A comparison of the raw outputs row by row shows nothing: the rows are in the order of the score, and a small
  difference moves them. Between fp32 on a GPU EP and fp32 on the CPU EP, 38 to 77 % of the rows hold another object.
