# 9HHA — The float64 unprojection of skellytracker is an accepted difference for the two YOLO26 models

**Status:** accepted, 2026-12-26 (user; question and answer relayed by the coordinator session).

## Decision

1. For `yolo26` (boxes) and `yolo26-coco17` (boxes and keypoints), the difference between the float32 unprojection of the
   upstream library and the float64 unprojection of skellytracker is accepted.
2. Row D11a of the two intakes is `near-miss`, accepted, and cites this entry. It does not become `exact`.
3. The acceptance covers these two models and this property only.

The question to the user (Q83), with the parts on these two models: "Mapping points and boxes back onto the image. The original
libraries give the result as 32-bit numbers, and SkellyTracker keeps 64-bit. That's the only cause of these differences". Its
table gave these values: YOLO26 detect, boxes, largest 0.000061 px, 5 of 19 images; YOLO26 pose, boxes and body points, largest
0.000051 px, 6 of 20 images. It said that the difference grows a little with the image size: about 0.0003 px expected on 4K
video, not measured. It ended: "Do you accept both differences for these models?" The second difference is not of these models.

The answer of the user, word for word: "Yes, accept both".

## Reason

- The workflow of skellyspecs calls a different arithmetic precision a `near-miss`, and only the user can accept one
  ([Accepted near-misses](https://github.com/domisjustanumber/skellyspecs/blob/4f87fabe8d0da68f40b97fb11821921c509fc10c/model-sidecars/model-addition-workflow/phase-1-intake.md#accepted-near-misses)).
- The parity gate passes with its limits as they are.

## Evidence

- Upstream value: `scale_boxes` and `scale_coords` calculate in place on float32 tensors
  ([`ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266),
  [`ops.py:839-845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L839-L845)).
- Script: [`9hha_unprojection_precision.py`](../scripts/9hha_unprojection_precision.py), with skellytracker
  1334066d000f6c22568e33c18c813225d69cf7a6, on the saved arrays of the parity run: 5 sizes, fp32 and fp16. The two sides get the
  same rows of the ONNX files.

| Model | Values | Inputs that reach the difference | Largest, source px | Largest, model-input px | Coordinates that differ |
|---|---|---|---|---|---|
| `yolo26` | boxes | 5 of 19 | 0.0000610 | 0.0000638 | 1460 of 5800 |
| `yolo26-coco17` | boxes | 6 of 20 | 0.0000507 | 0.0000388 | 388 of 1804 |
| `yolo26-coco17` | keypoints | 6 of 20 | 0.0000496 | 0.0000317 | 3503 of 15334 |

- Control: the same formula in float32 gives the upstream bits for each coordinate. Thus the precision is the only cause.
- Each input that reaches the difference is one that the resize scales. The largest of them is 1280 x 721 px.
