# GPY0 — The fp16 files do not start on `directml`, because of one unused Cast

**Status:** evidence, 2026-12-26 (request of the skellyspecs coordinator).

## Evidence

- Script: [`gpy0_directml_unused_cast.py`](../scripts/gpy0_directml_unused_cast.py), one run on an RTX 3070, driver 610.88,
  `onnxruntime-windowsml` 1.30.0, skellytracker 6b0d709c91228293570096d5dd057f36780fe4b0. The inputs are the input tensors of the
  parity run. The limits are the limits of `ultralytics_exporter/parity/fp16_gpu.py`.
- No published fp16 file starts on `directml`: 10 of 10 end with the error `80070057 The parameter is incorrect` when the
  session is built. Thus the published files have no fp16 result on this EP.
- Each published fp32 file starts. One node is on the CPU EP: `/model.23/Mod`, a `Mod` of int64 values.
- The cause is the node `/model.23/TopK_output_0_cast_to_fp16_node`. `convert_float_to_float16` of ONNX Runtime adds this
  Cast to the values of the first TopK. The graph uses only the indices of that TopK, so no node reads the Cast.
- Without this one node, each of the 10 files starts and passes against its fp32 file. The same `Mod` is on the CPU EP. On the
  CPU EP, the output of the changed file has the same bits as the output of the published file.

| File | Inputs | Published fp16 file | Pairs | Mean of the row score | Mean of the keypoint score | One-side detections | Detections that fail | Keypoints that fail | Result without the Cast |
|---|---|---|---|---|---|---|---|---|---|
| `yolo26` n | 19 | does not start | 96 | 0.00297 | none | 0 | 0 of 96 | none | pass |
| `yolo26` s | 19 | does not start | 145 | 0.00244 | none | 1 | 1 of 146 | none | pass |
| `yolo26` m | 19 | does not start | 152 | 0.00243 | none | 2 | 2 of 154 | none | pass |
| `yolo26` l | 19 | does not start | 161 | 0.00398 | none | 2 | 2 of 163 | none | pass |
| `yolo26` x | 19 | does not start | 166 | 0.00303 | none | 1 | 1 of 167 | none | pass |
| `yolo26-coco17` n | 20 | does not start | 40 | 0.00230 | 0.00058 | 0 | 0 of 40 | 0 of 680 | pass |
| `yolo26-coco17` s | 20 | does not start | 50 | 0.00118 | 0.00075 | 0 | 0 of 50 | 0 of 850 | pass |
| `yolo26-coco17` m | 20 | does not start | 44 | 0.00220 | 0.00072 | 0 | 0 of 44 | 0 of 748 | pass |
| `yolo26-coco17` l | 20 | does not start | 46 | 0.00494 | 0.00072 | 0 | 0 of 46 | 2 of 782 | pass |
| `yolo26-coco17` x | 20 | does not start | 45 | 0.01054 | 0.00081 | 2 | 2 of 47 | 0 of 765 | pass |

## Not repeated

- These changes do not help. All sizes: no `value_info` and no duplicate `value_info`. Size n: a lower level of the graph optimization, no metadata,
  and float32 for the ReduceMax, GatherElements, Resize, Softmax or Sigmoid nodes.
- With the session option `ep.dml.disable_graph_fusion` = `1`, each published fp16 file starts and passes. skellytracker has no
  setting for it. This trial and the trials above are not in the script.
