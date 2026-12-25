# Z5QY — The pose sidecar clamps keypoints to the image

**Status:** accepted, 2026-12-25 (user; relayed by the coordinator session).

## Decision

1. The pose sidecar writes `keypoint.decode.clamp_keypoints: true`. The spec gets this field, with the
   default `false`. A pipeline can set it to `false` for a node.
2. Do not write the field before a pinned `skellyspecs` commit defines it.
3. Parity compares with the clamped keypoints of `predict(..., nms=False, rect=False)`.

## Reason

- The upstream predictor clamps each keypoint, so the sidecar describes what the upstream does.

## Evidence

- `PosePredictor.construct_result` calls `scale_coords` with the keypoints of shape `(N, K, 3)`
  ([`predict.py:62-64`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L62-L64)).
- `scale_coords` removes the padding, divides by the gain of each axis, and then calls `clip_coords`
  ([`ops.py:839-845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L839-L845)).
- `clip_coords` clamps x to `[0, width]` and y to `[0, height]`, not to `width - 1`. It does not change
  the third column, which is the score ([`ops.py:322-326`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L322-L326)).
