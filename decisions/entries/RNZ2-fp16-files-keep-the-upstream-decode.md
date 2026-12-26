# RNZ2 — The fp16 files keep the float16 decode of the upstream exporter

**Status:** accepted, 2026-12-25 (user).

## Decision

1. The fp16 files calculate the boxes and the keypoints in float16, as the upstream exporter makes them. The
   exporter adds no float32 step.
2. The fp16 file of the size m of `yolo26` is published, also with the one person that it does not find
   ([37V2](37V2-proposed-fp16-rule-on-a-gpu-ep.md#evidence): the fp32 score is 0.2863 on `cuda`, and the fp16
   score is below `min_score` 0.25).

## Reason

- The user wants the published models to be the models that the upstream library makes
  ([ADR-6HPC](6HPC-onnx-runtime-in-the-export-environment.md#decision)).
- The step of float16 is 0.25 px from 256 to 512 px and 0.5 px from 512 to 1024 px, in pixels of the model input.
  This is small for a box or a keypoint.
- The person of item 2 has a score near the threshold in each precision. `yolo26` m has 153 other pairs on `cuda`.

## Consequences

- A coordinate of an fp16 file moves in steps of 0.5 px at most in the model input. This is about 1.5 px in an
  image 1920 px wide.

## Alternatives rejected

- Decode in float32 in the fp16 files. A trial gave a lower typical error, but not a lower largest error, because
  the largest errors come from the network. The file is then not the file of the upstream exporter. The script of
  the trial is not in this repository, so this entry gives no numbers.
