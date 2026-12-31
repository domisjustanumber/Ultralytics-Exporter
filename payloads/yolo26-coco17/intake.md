# Model intake: yolo26-coco17

The template is `model-sidecars/templates/model-intake.md` of skellyspecs at the commit in the header. Each link to
the upstream code goes to the commit of the release 8.4.234.

**Status: final.** The verdict is `describes`.

## Inputs before you start

| Input | Path, URL or command | Status |
|---|---|---|
| The ONNX files: every size and precision, at the verification batches 1, 2, 3 and 6. The `dynamic` export, if you plan to publish it. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` gives the exceptions | `exports/detectors/keypoint_detectors/yolo26/coco17/` (batch 3) and `exports/verification/yolo26-coco17/` (batches 1, 2 and 6). The header lists each file with its SHA-256. The files are not in git. No `dynamic` export: it is not planned. | found |
| Input B of the batch-conversion check: `batch/inputs.yaml` with the script that writes `<size>.npy` for each size, with 6 different preprocessed images, and the SHA-256 of each file. The bundle does not hold the files. "Publishing" in `model-sidecars/model-addition-workflow/validation-and-publishing.md` tells when the check does not run | `batch/inputs.yaml` of this bundle; [`ultralytics_exporter/parity/host.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/host.py), step `batch-inputs` | found |
| The upstream inference config (the test pipeline, not the training pipeline) | [`cfg/default.yaml:1`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L1) and the call in the row "Upstream reference" of the parity proof | found |
| The upstream preprocessing code | [`data/augment.py:1797-1817`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1797-L1817), [`engine/predictor.py:264-282`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L264-L282) | found |
| The upstream postprocessing code | [`models/yolo/pose/predict.py:60-66`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L60-L66), [`utils/ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266) | found |
| One reference output of the upstream library on a known image | `parity/`: the final values of the upstream library for each image | found |
| The license of the weights, the upstream training config, and the config of each checkpoint that the training started from (`common.license`) | rows LC1 to LC6 | found |

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `yolo26-coco17` |
| Sizes | n, s, m, l, x |
| Exporter repo | domisjustanumber/Ultralytics-Exporter |
| Exporter commit | 7d242ab80a7b025a32f381fad48d3c6b6d111146 |
| Upstream library and version | ultralytics 8.4.234 |
| Upstream config | [`cfg/default.yaml`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml), commit f6f72e65c430e546eda64f0ba02f9ebfeca89905 |
| skellyspecs commit | 1afdfa1ec4c22b30463aa90953e4821aa6da359e |
| skellytracker commit | 54c3891f7a9e5d68b45d9a1d595d5124aaedbe51 |
| Spec version | 2.0.0 |
| Date | 2026-12-25 |

**ONNX files.** The paths start at `exports/`.

| File | Size | Batch | Precision | Use | SHA-256 |
|---|---|---|---|---|---|
| `verification/yolo26-coco17/yolo26-coco17-n_b1_fp32.onnx` | n | 1 | fp32 | verification-only | `8a5b2e526a0935d2ce9ad149e23cccec02683354757ba05171444123d79e90f8` |
| `verification/yolo26-coco17/yolo26-coco17-n_b2_fp32.onnx` | n | 2 | fp32 | verification-only | `8890be3d3146f329d823fa3b50bbb127efabe99df8f59f53f8804e5b24028e65` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-n_b3_fp32.onnx` | n | 3 | fp32 | published | `1955675c511b93d8db4e7e1021e10729c9c3f653c5130554f285277257a4e9a3` |
| `verification/yolo26-coco17/yolo26-coco17-n_b6_fp32.onnx` | n | 6 | fp32 | verification-only | `e87180cc410f394c47f7d378c0d4a9b87177ef4012d7b343d5878bc55a0d18a9` |
| `verification/yolo26-coco17/yolo26-coco17-n_b1_fp16.onnx` | n | 1 | fp16 | verification-only | `d5181db1a1f678c2a4a8a9f4bbbb0cb6c0ef23cff0961b56b06496b5c82542f2` |
| `verification/yolo26-coco17/yolo26-coco17-n_b2_fp16.onnx` | n | 2 | fp16 | verification-only | `13891d897efd66994bcebdedc01c496eab7bae7e6e85e4e6b6a22338b0880b13` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-n_b3_fp16.onnx` | n | 3 | fp16 | published | `4f74e2645733c40140fc0624fd4a8ada0fcc3ce370bb28053912ea1adc4076a4` |
| `verification/yolo26-coco17/yolo26-coco17-n_b6_fp16.onnx` | n | 6 | fp16 | verification-only | `a2414aff12bab86b8e74b7e7bd877ac71554290ba89e27d4f4df893bc3c16e0d` |
| `verification/yolo26-coco17/yolo26-coco17-s_b1_fp32.onnx` | s | 1 | fp32 | verification-only | `6b4cbe14519680847679239f672dc463ead44ad6a875df9d623a43e9ace4e941` |
| `verification/yolo26-coco17/yolo26-coco17-s_b2_fp32.onnx` | s | 2 | fp32 | verification-only | `57e9fb6cf38a9b869f237c6e15a97ecb5168c8ea0dbbe4a63c04e2f63fffe5a6` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-s_b3_fp32.onnx` | s | 3 | fp32 | published | `90e887de34419636749ad9b5323adb266a49782edabd73662f03535e9cd3070b` |
| `verification/yolo26-coco17/yolo26-coco17-s_b6_fp32.onnx` | s | 6 | fp32 | verification-only | `7592021f096906fd85cce96a89b0713f787a8be80d8a1701534b555d929551e2` |
| `verification/yolo26-coco17/yolo26-coco17-s_b1_fp16.onnx` | s | 1 | fp16 | verification-only | `eb882a028e4a71608668533a28b26590d8fe5cc6ee93b1f71f7363ce1123d1aa` |
| `verification/yolo26-coco17/yolo26-coco17-s_b2_fp16.onnx` | s | 2 | fp16 | verification-only | `87787d376c48d91d80541023f2a00aaa9d80a31359fab470d5db50434074f4df` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-s_b3_fp16.onnx` | s | 3 | fp16 | published | `6ad2418baaf63e21ef655c638ff3afb23320392318896f6c412fbdfc7dcc1c35` |
| `verification/yolo26-coco17/yolo26-coco17-s_b6_fp16.onnx` | s | 6 | fp16 | verification-only | `b83dd0d46ddab832bcef6d560b4df742be1ef1dea18d5710f69f7614bdfefcf3` |
| `verification/yolo26-coco17/yolo26-coco17-m_b1_fp32.onnx` | m | 1 | fp32 | verification-only | `137a9116292416025af1b84782764211fff9fdb056f1fd6070bd5e276c324db8` |
| `verification/yolo26-coco17/yolo26-coco17-m_b2_fp32.onnx` | m | 2 | fp32 | verification-only | `3b67c6652ccd3addc994af083f35c5bc1c0acbb47eede6183fe5d1119f14b6af` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-m_b3_fp32.onnx` | m | 3 | fp32 | published | `6a78158dbef79be94a5eef8b4f750d60a6f9aa5fc477eb7ddd07df3c4b4f4d3c` |
| `verification/yolo26-coco17/yolo26-coco17-m_b6_fp32.onnx` | m | 6 | fp32 | verification-only | `d0c135e1f8190d338f9d7cd3d4e118500a81e787589f0f61d12ca947a8619b7a` |
| `verification/yolo26-coco17/yolo26-coco17-m_b1_fp16.onnx` | m | 1 | fp16 | verification-only | `4dcaefd7f9847be288146c0994914fa01e730e61b04500362af54b6b88787328` |
| `verification/yolo26-coco17/yolo26-coco17-m_b2_fp16.onnx` | m | 2 | fp16 | verification-only | `03ab9161cf93c52e7978204909dd3d93d7c5a06e882a89afc2908445f78f05c1` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-m_b3_fp16.onnx` | m | 3 | fp16 | published | `48dc2d1f20f6060e28cca1eca720074e8613fcce5a9888026c7ccc6e904bd9af` |
| `verification/yolo26-coco17/yolo26-coco17-m_b6_fp16.onnx` | m | 6 | fp16 | verification-only | `eb0fde9627451c50fda191dab0173e7299a8e787603524729226f6430bd1e30c` |
| `verification/yolo26-coco17/yolo26-coco17-l_b1_fp32.onnx` | l | 1 | fp32 | verification-only | `94e493a255ed91eacc7711c4e1add10e3d231b09171304dd4e9ddd5586bb0cae` |
| `verification/yolo26-coco17/yolo26-coco17-l_b2_fp32.onnx` | l | 2 | fp32 | verification-only | `3defef21c28b7cd6bfdd314f04d6b3f420ceff5b3086c1dd1e514e604b610f39` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-l_b3_fp32.onnx` | l | 3 | fp32 | published | `7af17bb130de1b9a2334a3dedf2f48d0dfa680bb2f79c17e07070040ac5c928f` |
| `verification/yolo26-coco17/yolo26-coco17-l_b6_fp32.onnx` | l | 6 | fp32 | verification-only | `c40e65a78785a9abd06679f5e595736693e8ffafdd0f80b14275790971015f43` |
| `verification/yolo26-coco17/yolo26-coco17-l_b1_fp16.onnx` | l | 1 | fp16 | verification-only | `a8333b091536c4a4315019f3683953d57d1ab7fb871f988134fdb11724dde7ae` |
| `verification/yolo26-coco17/yolo26-coco17-l_b2_fp16.onnx` | l | 2 | fp16 | verification-only | `800522576216724316892375ab74313205e06307195f94d73a695149b7567e50` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-l_b3_fp16.onnx` | l | 3 | fp16 | published | `3de34e831b230846c6a5c35fc4d0b0a217d6dbbf79ed36c42ad70d7713153abf` |
| `verification/yolo26-coco17/yolo26-coco17-l_b6_fp16.onnx` | l | 6 | fp16 | verification-only | `86102153cc3bf5abbcca1177cf3f291fd0cedcaabc32eb4a35f8ffdfe10eece1` |
| `verification/yolo26-coco17/yolo26-coco17-x_b1_fp32.onnx` | x | 1 | fp32 | verification-only | `b85f3e2e20b7228f306faa7fbe6a34406225efdeeb89fc02dc206eee71bec174` |
| `verification/yolo26-coco17/yolo26-coco17-x_b2_fp32.onnx` | x | 2 | fp32 | verification-only | `d25671081f20ffcef01e706f57ec336b5b8dcbe4f072642587ea751cb2f211a7` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-x_b3_fp32.onnx` | x | 3 | fp32 | published | `f01ef4df1cfaf149ee0bacba49fe5d4e56bf1a0d1d936dba1f2cfc45c503850f` |
| `verification/yolo26-coco17/yolo26-coco17-x_b6_fp32.onnx` | x | 6 | fp32 | verification-only | `acf7b9b32acc21737cfc11eaa5989800da89a52b3ce69c082b78a07bac6c99e3` |
| `verification/yolo26-coco17/yolo26-coco17-x_b1_fp16.onnx` | x | 1 | fp16 | verification-only | `e00b85f9e49c55d7a9094e639847ee9262e6ca5d2a11be4a813383385e9f2aad` |
| `verification/yolo26-coco17/yolo26-coco17-x_b2_fp16.onnx` | x | 2 | fp16 | verification-only | `1f59afcc4deda073bd5363b8224636bb43e7306bb5580aac5a779a2392929d7c` |
| `detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17-x_b3_fp16.onnx` | x | 3 | fp16 | published | `7279d5a4f9d7e6cc5ca81bdbb8865093246facf68aa72cd3a9d5ffc6d244a4bc` |
| `verification/yolo26-coco17/yolo26-coco17-x_b6_fp16.onnx` | x | 6 | fp16 | verification-only | `d10cd82070838983b798a9e6a8168a250c751845a09b2180663872416901deff` |

## Property table

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | [`engine/exporter.py:1297`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1297); graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)) | `common.input` | `images` | exact | — |
| G2 | Input dtype | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): FLOAT in all 40 files | `common.input` | `fp32: float32`, `fp16: float32` | exact | — |
| G3 | Input layout | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): [B, 3, 640, 640]; [`engine/predictor.py:201`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L201) | `common.input` | `not used` | exact | — |
| G4 | Input dims (batch, channels, height, width) for each size | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): [B, 3, 640, 640] for each size | `common.sizes_and_artifacts`, `common.input` | `shape: [-1, 3, 640, 640]` | exact | — |
| G5 | Output: name, dtype and shape | [`engine/exporter.py:1272`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1272); graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): FLOAT, [B, 300, 57] for each size | `common.outputs` | `output0`, `output_shapes: [[3, 300, 57]]` | exact | — |
| G6 | Batch of each file: a static `N`, or dynamic | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): static 1, 2, 3 and 6 | `common.batching` (`batching.batch`), `common.sizes_and_artifacts` (Batch forms) | `batch: 3` | exact | — |
| G6a | Batch axis: dim 0 of each input and each output | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): dim 0 of `images` and of `output0` | `common.batching` | `not used` | exact | — |
| G6b | Batch conversion: the verdict of the batch-conversion check | The tool `batch`: the verdict `converts` ([`payloads/yolo26-coco17/batch/report.json`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/payloads/yolo26-coco17/batch/report.json)) | `common.batch_conversion` | `batch_conversion: {profile_id: static-batch-v1}` | exact | — |
| G7 | I/O dtype for each precision: the input and every output | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): FLOAT for the input and the output of each precision | `common.input`, `common.outputs` | float32 for each | exact | — |
| G8 | Normalization inside the graph (Sub, Div or Mul near the input) | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): the first node is Conv (fp32), or Cast and then Conv (fp16) | `pre.normalize` | `unit_float` on the host | exact | — |
| G9 | NMS or TopK inside the graph (near the outputs) | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): 2 TopK, no NonMaxSuppression; [`nn/modules/head.py:249-288`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L249-L288) | `post.object.decode` (Selection behaviour) | `selection: none` | exact | — |
| G9a | Parameters of the NMS inside the graph: IoU threshold, score threshold and row caps, compared with the upstream test config | [`nn/modules/head.py:263`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L263): the graph has no IoU threshold and no score threshold. The cap is 300 rows. The default `max_det` of the predictor is 1000 ([`cfg/default.yaml:57`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L57)), but this head gives 300 rows for the parity call. | `post.object.selection.none` | `not used` | exact | — |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | [`ultralytics_exporter/families/yolo26_pose/__init__.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/families/yolo26_pose/__init__.py) | `common.identity` | `yolo26-coco17` | exact | — |
| F2 | `role`: `object_detector`, `keypoint_detector`, or both | [`models/yolo/detect/predict.py:189-202`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/detect/predict.py#L189-L202); [`models/yolo/pose/predict.py:60-66`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L60-L66) | `common.identity` | `[object_detector, keypoint_detector]` | exact | — |
| F3 | Sizes, and what differs between them | The checkpoint names yolo26n-pose.pt to yolo26x-pose.pt of the release v8.4.0 of ultralytics/assets; [`exports/lineage/yolo26-coco17.json`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/exports/lineage/yolo26-coco17.json) | `common.sizes_and_artifacts` | `n`, `s`, `m`, `l`, `x` | exact | — |
| F4 | One contract for all sizes: channel order, normalization, resize method, output semantics, selection mode, NMS parameters, classes | One predictor class for each size; `build_sidecar` refuses files with a different input, output or class list | `common.sizes_and_artifacts` (family invariant) | one top level | exact | — |
| F5 | ONNX file names: `{model_id}-{size}_b{batch}_{precision}.onnx`, where `{batch}` is `batching.batch`, or `{model_id}-{size}_{precision}.onnx` for the batch `dynamic` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.file_layout` | `yolo26-coco17-{size}_b3_{precision}.onnx` | exact | — |
| F6 | `display_name` (required) | [`ultralytics_exporter/families/yolo26_pose/__init__.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/families/yolo26_pose/__init__.py) | `common.identity` | `YOLO26 Pose` | exact | — |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image that the upstream pipeline reads (BGR or RGB) | [`engine/predictor.py:211`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L211): a list of BGR uint8 arrays | `common.input` | `not used` | exact | — |
| T2 | Resize method | [`engine/predictor.py:274-284`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L274-L284), with `rect=False` as the export has a static square input | `common.input` (`input.resize`), `pre.resize.letterbox` | `letterbox` | exact | — |
| T3 | Target size `[height, width]` for each size | [`cfg/default.yaml:16`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L16) | `common.input` (`input.resize`), `common.sizes_and_artifacts` | `[640, 640]` | exact | — |
| T4 | Scale factor: its formula, for example `min(T_w / src_w, T_h / src_h)` | [`data/augment.py:1797`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1797); `scaleup` is true ([`data/augment.py:1712`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1712)) | `pre.resize.letterbox` | `not used` | exact | — |
| T4a | Rounding of the scaled size | [`data/augment.py:1803`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1803): Python `round`, at least 1 | `pre.resize.letterbox` | `rounding: half_even` | exact | — |
| T4b | Arithmetic of the scale, the scaled size and the offsets: float32 or float64, and the order of the operations | [`data/augment.py:1797-1817`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1797-L1817): Python float64, ratio first and then the product. 20,005 source sizes compared with the spec formula: no difference. | `pre.resize.letterbox` | `not used` | exact | — |
| T5 | Position of the image on the canvas | [`data/augment.py:1812-1817`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1812-L1817): `round(d - 0.1)`. For a whole number of pad pixels this is `floor(pad / 2)`; the rest goes to the right and the bottom. | `pre.resize.letterbox` | `pad_position: center` | exact | — |
| T5a | `fit` geometry: a scale that is not rounded, offsets `left` and `top` that are centred and fractional, and one warp matrix `M` | the method is `letterbox` | `pre.resize.fit` | `not used` | exact | — |
| T6 | Pad value or border value | [`data/augment.py:1853-1855`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1853-L1855): 114 for each channel | `common.input` (`pad_value`), `pre.resize.affine_crop` (`crop_policy.pad_value`) | `pad_value: 114` | exact | — |
| T7 | Interpolation filter, and no antialias | [`data/augment.py:1716`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1716) | `pre.resize.interpolation` | `interpolation: linear` | exact | — |
| T7a | Resize call and its pixel-centre convention | [`data/augment.py:1844-1845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1844-L1845): `cv2.resize` | `pre.resize.letterbox`, `pre.resize.interpolation` | `not used` | exact | — |
| T7b | Dtype of the image when the upstream resizes and pads it | [`engine/predictor.py:217-221`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L217-L221): uint8 until the normalization | `pre.resize.interpolation` | `compute_dtype` omitted (default `uint8`) | exact | — |
| T8 | Crop policy: expand ratio and aspect ratio | the method is `letterbox` | `pre.resize.affine_crop` | `not used` | exact | — |
| T9 | Channel order of the tensor that the model consumes | [`engine/predictor.py:202-203`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L202-L203) | `common.input`, `pre.normalize` | `color_format: rgb` | exact | — |
| T10 | Normalization for each precision | [`engine/predictor.py:204`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L204): float32 division by 255 | `pre.normalize` | `normalization: unit_float` | exact | — |
| T11 | Layout change (HWC to CHW) and cast to `input.dtype` | [`engine/predictor.py:201-204`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L201-L204) | `common.input`, `pre.normalize` (Cast to `input.dtype`) | float32 for each precision | exact | — |
| T12 | Order of the steps: the upstream order compared with the order of the spec | [`engine/predictor.py:217-221`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L217-L221): resize, pad, layout, channel order, normalization. The parity run gives equal tensors for each image. | `pre.normalize` | `not used` | exact | — |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of each output | [`nn/modules/head.py:257-264`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L257-L264) | `common.outputs`, `post.object.outputs` | `packed_detections` | exact | — |
| D2 | Fields of a detection row | [`nn/modules/head.py:259`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L259); [`nn/modules/head.py:247`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L247): xyxy for the one-to-one head. 51 keypoint columns come after the 6 columns. | `post.object.outputs`, `post.object.decode` | `fields: [x1, y1, x2, y2, score, class_index]`, `box_format: xyxy` | exact | — |
| D3 | Box space: model-input pixels or normalized | [`nn/modules/head.py:226`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L226): the boxes times the strides | `post.object.decode`, `post.unprojection` | `box_space: pixel` | exact | — |
| D4 | Selection: graph-final rows | [`utils/nms.py:71-82`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L71-L82): only a score mask for an end-to-end model | `post.object.decode` (`selection`), `post.object.selection.none` | `selection: none` | exact | — |
| D5 | Score activation: sigmoid inside the graph or on the host | [`nn/modules/head.py:217`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L217): in the graph | `post.object.decode`, `post.object.selection.top_k` (`score_activation`) | `not used` | exact | — |
| D6 | Score source and class source | [`nn/modules/head.py:264`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L264) | `post.object.decode`, `post.object.selection.top_k` (`class_logits_output`) | `score_field: score`, `class_field: class_index` | exact | — |
| D7 | Thresholds from the upstream test config: NMS IoU, NMS score and the box-size filter (mmdet `min_bbox_size`), final confidence | [`engine/predictor.py:168-169`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L168-L169): 0.25. No IoU threshold applies to this head. No size filter exists. | `post.object.selection.nms` (`nms`), `post.object.decode` (`min_box_size`, `min_score`) | `min_score: 0.25` | exact | — |
| D8 | Threshold comparison | [`utils/nms.py:72`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L72): `>` on float32 scores. The rows keep the order of the graph. | `post.object.decode` (Selection behaviour) | strict `>` of the spec | exact | — |
| D9 | Row limits: graph-final row count | graph output [B, 300, 57]; [`utils/nms.py:75`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L75) | `post.object.selection.none`, `post.object.selection.top_k`, `post.object.selection.nms` | `max_detections: 300` | exact | — |
| D10 | Classes: `object.classes` (the class names in model index order) and `object.decode.keep_classes` (the classes that the host keeps) | the metadata key `names` of each ONNX file: one name, `person`; `classes` is not set in the parity call ([`cfg/default.yaml:72`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L72)) | `post.object.decode` | `person`, no `keep_classes` | exact | — |
| D11 | Unprojection of boxes and keypoints to the source image (the inverse of the resize method) | [`utils/ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266) (boxes) and [`utils/ops.py:839-844`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L839-L844) (keypoints): subtract the pad, then divide by the scale of each axis, from the rounded size | `post.unprojection`, `pre.resize.letterbox` (Inverse), `post.keypoint.decode.coordinate` | `not used` | exact | Only the formula. Row D11a gives the arithmetic. |
| D11a | Arithmetic of the unprojection | [`utils/ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266) (boxes) and [`utils/ops.py:839-845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L839-L845) (keypoints): float32 tensors | `post.unprojection` | `not used` | near-miss | Accepted near-miss. The upstream calculates in float32 and skellytracker in float64. The difference is against the only upstream chain of the model: the ultralytics library is the origin of the weights and the parity reference. It is accepted by the user in ADR-9HHA, items 1 and 2 ([`decisions/entries/9HHA-accepted-precision-of-the-unprojection.md`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/decisions/entries/9HHA-accepted-precision-of-the-unprojection.md)). Effect on the final output: boxes: 6 of 20 inputs, largest 0.0000507 source px; keypoints: 6 of 20 inputs, largest 0.0000496 source px, measured with [`decisions/scripts/9hha_unprojection_precision.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/decisions/scripts/9hha_unprojection_precision.py). The parity gate passes with its limits as they are. |
| D12 | Box clamp to the source image | [`utils/ops.py:297-298`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L297-L298): x to [0, W], y to [0, H]. No area filter: a box with no area stays. | `post.object.decode` | `clamp_boxes: true`, no `min_box_size` | exact | — |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | [`models/yolo/pose/predict.py:60`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L60): the full image gives each row with its keypoints | `post.keypoint.schema` | `bottom_up` | exact | — |
| K2 | `point_names` in native output order | the metadata key `kpt_names` of each ONNX file; `build_sidecar` reads it | `post.keypoint.schema` (`keypoint.point_names`) | 17 names | exact | — |
| K3 | Skeletons: named skeletons and their edges | [`utils/plotting.py:425-445`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/plotting.py#L425-L445): the 19 index pairs of the upstream `Annotator`, written as names in the same order | `post.keypoint.schema` (`keypoint.skeletons`) | one skeleton `coco_17`, 19 edges | exact | The upstream gives no name. `coco_17` is a choice of the exporter. |
| K4 | Output geometry | [`nn/modules/head.py:765-775`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L765-L775); the metadata key `kpt_shape`: [17, 3] | `post.keypoint.schema` (`keypoint.geometry`, `keypoint.decode`), `post.keypoint.decode.coordinate` | `geometry: 2d`, `method: coordinate` | exact | — |
| K5 | Keypoint axis and keypoint count of each pose output | the output is `packed_detections` | `post.keypoint.schema` (`keypoint_axis`, `keypoint_count`) | `not used` | exact | — |
| K6 | Bottom-up row alignment: pose row `q` belongs to detection row `q` | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): the keypoints are columns of the detection row | `post.keypoint.bottom_up` | `not used` | exact | — |
| K7 | Keypoints packed into the detection row | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py)): [B, 300, 57] = 6 + 17 x 3; [`models/yolo/pose/predict.py:62`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L62) | `post.keypoint.bottom_up` | `packed_keypoints: {offset: 6, components: [x, y, score]}` | exact | — |
| K8 | Keypoint score: its source, and its activation | [`nn/modules/head.py:774`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L774): the sigmoid is in the graph | `post.keypoint.decode.coordinate`, `post.keypoint.bottom_up`, `post.keypoint.schema` (Decoded keypoints) | `score` in `components` | exact | — |
| K10 | Overlay (optional) | the overlay is optional, and the upstream has only colours for its own drawing | `post.keypoint.overlay` | omitted | exact | — |
| K11 | Landmark schema | the names and the order of `kpt_names` equal the schema; `load_sidecar` checks it | `post.keypoint.schema` (`keypoint.landmark_schema`), `post.keypoint.landmark_schema`, `post.keypoint.canonical_mapping` | `COCO17` | exact | — |
| K12 | Score map of a `simcc` model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.score_map` | `not used` | exact | — |
| K13 | Keypoint clamp to the source image | [`models/yolo/pose/predict.py:64`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/pose/predict.py#L64); [`utils/ops.py:845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L845); [`utils/ops.py:325-326`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L325-L326): x to [0, W], y to [0, H], for each score | `post.keypoint.schema` | `clamp_keypoints: true` | exact | — |
| K14 | Crop score of a top-down model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |
| K15 | Binary class of a top-down model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |
| K16 | Depth `z` of a `3d` model | the decode method is `coordinate`, and the model is bottom-up and 2D | `post.keypoint.schema` | `not used` | exact | — |

### License

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys: `model` and `training_data`, and `training_data_unknown_reason` only with `training_data: unknown` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `common.license` | `model` and `training_data` | exact | — |
| LC2 | License of the weights | The key `license` of each checkpoint: `AGPL-3.0 (https://ultralytics.com/license)`; [LICENSE](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/LICENSE). Ultralytics also sells an Enterprise license. | `common.license` | `AGPL-3.0-only` | exact | The upstream writes `AGPL-3.0` and no "or later". SPDX deprecated that id. |
| LC3 | The datasets of the training run | `train_args.data` of each checkpoint: coco-pose.yaml; [`cfg/datasets/coco-pose.yaml:13`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/datasets/coco-pose.yaml#L13) | `common.license` | COCO 2017 (train2017), `use: training` | exact | — |
| LC4 | The datasets of each checkpoint that the training started from | `train_args.pretrained` of each checkpoint: yolo26{size}-objv1-150.pt. `distill_model` is not set. | `common.license` | Objects365 v1, `use: pretraining` | exact | — |
| LC5 | License of each dataset | Read on 2026-12-25. COCO: [terms of use](https://cocodataset.org/#termsofuse). Objects365: its [download page](https://www.objects365.org/download.html) says that the dataset is for "the academic purpose only". The page gives CC BY 4.0 for the annotations and the Flickr terms for the images. Ultralytics gives only [CC-BY-4.0](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/docs/en/datasets/detect/objects365.md#L7-L9). SPDX License List 3.29.0. | `common.license` | `CC-BY-4.0 AND LicenseRef-COCO-Images`, `CC-BY-4.0 AND LicenseRef-Objects365-Terms` | exact | The name `LicenseRef-Objects365-Terms` is a choice of the exporter. This row does not say what the terms mean for a user of the weights. |
| LC6 | Each `unknown` value and its reason: a license object with `id: unknown` and `unknown_reason`, or `training_data: unknown` and `training_data_unknown_reason` | no value is unknown | `common.license` | `not used` | exact | — |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` is the int `3`, the int `1` or the string `dynamic`, once for the sidecar | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `common.batching` (`batching.batch`), `common.sizes_and_artifacts` (`sizes.<size>.onnx`) | `batch: 3` | exact | — |
| Y2 | `schema_version` is the open target as a quoted string, for example `"2.0.0-alpha.2"` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.versioning` | `"2.0.0-alpha.2"` | exact | — |
| Y3 | Each size contains only `input.shape`, `input.resize.target_size`, `onnx` and `score_map` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `common.sizes_and_artifacts` | only these keys | exact | — |
| Y4 | No `null` values | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.composition` | no `null` | exact | — |
| Y5 | Each `$ref` path resolves and stays inside `{sidecar_root}` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.composition` | no `$ref`, no `base` | exact | — |
| Y6 | Each key is a key that the spec defines | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.composition` | only keys of the spec | exact | — |
| Y7 | A top-level `source`; a `sha256` on every `$ref` and every `filename` artifact; UTF-8 without BOM; LF line endings | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `common.identity` (`source`), `format.composition` (Reference hashes), `common.sizes_and_artifacts` (`sha256`) | `source`, `sha256`, UTF-8, LF | exact | — |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path: `<export root>/detectors/object_detectors/{family}/{model_id}.yaml` for the `role` `[object_detector]`, where `{family}` is the `model_id`; or `<export root>/detectors/keypoint_detectors/{family}/{group}/{model_id}.yaml` for a `role` with `keypoint_detector`, also with both roles | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) | `format.file_layout` (Storage layout) | `exports/detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17.yaml` | exact | — |
| L2 | The ONNX files are in the same folder as the sidecar | [`ultralytics_exporter/export/finalize.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/export/finalize.py) | `format.file_layout` (File pairing rules) | same folder | exact | — |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Rectangular canvas of the predictor | [`engine/predictor.py:264-282`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L264-L282); [`engine/model.py:548`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/model.py#L548): `rect=True` is the default of the predictor for a .pt model and makes a smaller canvas | `pre.resize.letterbox` | `not used` | out of scope | A choice of the caller. The static export has a square input. The parity call sets `rect=False`. |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file | [`exports/detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17.yaml`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/exports/detectors/keypoint_detectors/yolo26/coco17/yolo26-coco17.yaml) |
| Exporter code that writes it | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/sidecar/writer.py) |
| Is the file tracked in git? | yes |
| Export command | `uv run python -m ultralytics_exporter.sidecar.writer --family yolo26_pose --root exports` |
| Differences from the spec reference example of the same family | The spec has no file for this example: ADR-NBG2 removed it |
| Rows that are `unverified` | none |

**Draft.** none

## Validation checklist

`write_sidecar` calls `load_sidecar` of the skellytracker commit in the header. It runs `check_sidecar`. The front
matter of each of these sections says `validate: implemented`.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1` | pass | `load_sidecar` in `write_sidecar` |
| Identity and composition | `V-format.versioning-2` | n/a until a final release loads the target | the open target is `2.0.0` |
| Identity and composition | `V-format.composition-1`, `V-format.composition-2`, `V-format.composition-3`, `V-format.composition-4`, `V-format.composition-5`, `V-format.composition-6` | pass | `load_sidecar` in `write_sidecar` |
| Identity and composition | `V-common.identity-1`, `V-common.identity-2`, `V-common.identity-3`, `V-common.identity-4`, `V-common.identity-5`, `V-common.identity-6`, `V-common.identity-7`, `V-common.identity-8`, `V-common.identity-9` | pass | `load_sidecar` in `write_sidecar` |
| License | `V-common.license-1`, `V-common.license-2`, `V-common.license-3`, `V-common.license-4`, `V-common.license-5`, `V-common.license-6`, `V-common.license-7` | pass | `load_sidecar` in `write_sidecar` |
| Sizes and artifacts | `V-common.sizes_and_artifacts-1`, `V-common.sizes_and_artifacts-2`, `V-common.sizes_and_artifacts-3`, `V-common.sizes_and_artifacts-4`, `V-common.sizes_and_artifacts-5`, `V-common.sizes_and_artifacts-6`, `V-common.sizes_and_artifacts-7`, `V-common.sizes_and_artifacts-8`, `V-common.sizes_and_artifacts-9`, `V-common.sizes_and_artifacts-10`, `V-common.sizes_and_artifacts-11`, `V-common.sizes_and_artifacts-12` | pass | `load_sidecar` in `write_sidecar` |
| Sizes and artifacts | `V-common.batch_conversion-1`, `V-common.batch_conversion-2`, `V-common.batch_conversion-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-common.input-1`, `V-common.input-2`, `V-common.input-3`, `V-common.input-4`, `V-common.input-5` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.normalize-1`, `V-pre.normalize-2`, `V-pre.normalize-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.resize.interpolation-1`, `V-pre.resize.interpolation-2`, `V-pre.resize.interpolation-3` | pass | `load_sidecar` in `write_sidecar` |
| Input, resize, normalization | `V-pre.resize.letterbox-1` | pass | `load_sidecar` in `write_sidecar` |
| Outputs (common) | `V-common.outputs-1`, `V-common.outputs-2`, `V-common.outputs-3`, `V-common.outputs-4` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.outputs-1`, `V-post.object.outputs-2`, `V-post.object.outputs-3`, `V-post.object.outputs-4` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.decode-1`, `V-post.object.decode-2`, `V-post.object.decode-3`, `V-post.object.decode-4`, `V-post.object.decode-5`, `V-post.object.decode-8`, `V-post.object.decode-9`, `V-post.object.decode-10`, `V-post.object.decode-11` | pass | `load_sidecar` in `write_sidecar` |
| Detection | `V-post.object.selection.none-1` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-1` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-3`, `V-post.keypoint.schema-4`, `V-post.keypoint.schema-5` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-7` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-9`, `V-post.keypoint.schema-10`, `V-post.keypoint.schema-11`, `V-post.keypoint.schema-12`, `V-post.keypoint.schema-13` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.landmark_schema-1`, `V-post.keypoint.landmark_schema-2`, `V-post.keypoint.landmark_schema-3` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.bottom_up-2`, `V-post.keypoint.bottom_up-3` | pass | `load_sidecar` in `write_sidecar` |
| Pose | `V-post.keypoint.schema-6` | n/a | the sidecar has no `derived_points` |
| Pose | `V-post.keypoint.schema-8` | n/a | the sidecar sets no `keypoint_count` |
| Pose | `V-post.keypoint.schema-14`, `V-post.keypoint.schema-15`, `V-post.keypoint.schema-16` | n/a | no output has the semantic `crop_score` or `binary_class`, and the sidecar has no `min_crop_score` and no `keypoint.binary_class` |
| Pose | `V-post.keypoint.bottom_up-1` | n/a | the sidecar has no `instance_keypoints` output: the keypoints are packed |
| Pose | `V-post.keypoint.decode.coordinate-1` | n/a | the sidecar has no `coordinate_space`: the space is `object.decode.box_space` |
| Overlay | not used | not used | the sidecar has no overlay |

**Checks of the exporter.**

| Check | Script or command | Result |
|---|---|---|
| Unit tests | `uv run pytest tests` | pass |
| Hashes and line ends | `tools/sidecar_refs.py --check` of skellyspecs at the commit in the header | pass |
| Parity files | the function `parity_problems()` of `tools/parity_check.py` of skellyspecs at the commit in the header, on `parity/` | no finding |

## Parity proof

The ONNX host is the skellytracker package at the commit in the header. The exporter has no host implementation, so
this bundle has no `vector-runs.yaml`.

**Parity result.** The result is `pass`. The files are in `parity/`. The run was at the exporter commit 8bc2524aee3abbcca311ebd91c45db0182b5ef85, on Windows 11, x86-64, on the CPU EP, with one thread for each session. Box and keypoint values are in model-input px. A repeat of the step `check` at commit 137e336f810993c13daeafda865fb26017e6a430 with the skellytracker commit in the header gives the same bytes for each array file.

| File | Rows | Raw difference | Final difference of the export error | Rows of one side | Result |
|---|---|---|---|---|---|
| `n.fp32` | 40 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.000214 of 0.000214, score 0.000031 of 0.000031, keypoint 0.001312 of 0.001312, keypoint_score 0.000002 of 0.000002 | 0 | pass |
| `n.fp16` | 40 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.320190 of 0.320190, score 0.009709 of 0.009709, keypoint 1.593353 of 1.593353, keypoint_score 0.003543 of 0.003543 | 0 | pass |
| `s.fp32` | 50 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.000366 of 0.000366, score 0.000006 of 0.000006, keypoint 0.000908 of 0.000916, keypoint_score 0.000004 of 0.000004 | 0 | pass |
| `s.fp16` | 50 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.425415 of 0.425415, score 0.005257 of 0.005257, keypoint 0.815613 of 0.815613, keypoint_score 0.003072 of 0.003072 | 0 | pass |
| `m.fp32` | 44 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.000214 of 0.000214, score 0.000017 of 0.000017, keypoint 0.000366 of 0.000366, keypoint_score 0.000004 of 0.000004 | 0 | pass |
| `m.fp16` | 44 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.361594 of 0.361594, score 0.018049 of 0.018049, keypoint 0.474487 of 0.474487, keypoint_score 0.003523 of 0.003523 | 0 | pass |
| `l.fp32` | 46 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.000214 of 0.000214, score 0.000023 of 0.000023, keypoint 0.000855 of 0.000859, keypoint_score 0.000005 of 0.000005 | 0 | pass |
| `l.fp16` | 46 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.664950 of 0.664950, score 0.019137 of 0.019137, keypoint 0.926726 of 0.926736, keypoint_score 0.006132 of 0.006132 | 0 | pass |
| `x.fp32` | 46 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.000244 of 0.000244, score 0.000052 of 0.000052, keypoint 0.000244 of 0.000244, keypoint_score 0.000006 of 0.000006 | 0 | pass |
| `x.fp16` | 46 | box 0.000000, score 0.000000, keypoint 0.000000, keypoint_score 0.000000 | box 0.224656 of 0.224654, score 0.005899 of 0.005899, keypoint 0.756348 of 0.756348, keypoint_score 0.001913 of 0.001913 | 1 | pass |

| Item | Value |
|---|---|
| Gates, set before the run | Pass gates of `parity.md`. Input tensor: equal. Raw value: 0.05 px and 0.0001 for a score (fp32), 1.0 px and 0.002 for a score (fp16). Final box, keypoint and score: the export error of the same size and precision. A coordinate has the rounding allowance of 0.00006103515625 model-input px (ADR-2XB7). A row of only one side: its score is within the score limit of `min_score`. |
| Test images | The 13 images of `parity-images.yaml`: landscape, portrait, square, odd gap, and an upscale with no fraction. Made images: `flat_gray` (no detection, except one row of 0.32 for s, which the upstream library also gives), `down_half` (downscale, height 360.5), `down_above_half` (426.88), `down_portrait_below_half` (426.24), `up_below_half` (upscale, 426.24), `crop_bottom` (a crop through persons: without it, no box of `yolo26` touches the bottom side for m or the left side for l), `crop_left_top` (without it, no box touches the left side for n and l or the top side for m). The script checks for each size that a box and a keypoint touch each side of an image (the clamp). |
| Branches that no real image reaches | A tie at the threshold: the vector case `threshold-is-strict` of `post.object.selection.none`. A class gap: not used, because no name is `null`. A class index other than 0: the model has one class, and the graph calculates the index modulo 1 ([`nn/modules/head.py:288`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L288)). A score that is NaN: the committed check [`ultralytics_exporter/parity/nan_score.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/nan_score.py), run with `--family yolo26_pose`, sends crafted rows through the upstream predictor of this model and through skellytracker with this sidecar. Result: equal bit for bit, and both drop each NaN row. The same rows cover the keypoint clamp of an infinite value and of a finite value outside the image: equal bit for bit. They also cover a missing keypoint (a NaN coordinate, a NaN score, the score 0 and a negative score). The upstream has no rule for a missing keypoint, so the check applies the rule of `post.keypoint.schema` to the upstream keypoints before it compares them. The vector cases `packed-row-with-a-score-component` and `packed-row-clamp-true` of `post.keypoint.schema` have the same branches. |
| Upstream reference | ultralytics 8.4.234, torch 2.15.0+cpu: `predict(image, imgsz=640, rect=False, nms=False, conf=0.25, max_det=300)`. The script checks that the end-to-end head ran. |
| Chain reference | none: the upstream library gives the final output of this one model |
| Chain run | not applicable |
| Negative controls of the chain run | not applicable |
| Export error | `final_limit` of each file in the manifest. It is the second number of each final difference in the table above. |
| Preprocessed input | maximum absolute difference 0 for each image |
| Raw output | in the table above |
| Row count for each image | equal, except the rows of one side in the table above: the export error moves their score across `min_score` |
| Boxes, scores and classes | in the table above |
| Keypoints and keypoint scores | in the table above |
| Final outputs of another role | not used |
| Result | pass |
| Script path in the exporter repo | [`ultralytics_exporter/parity/host.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/host.py), [`ultralytics_exporter/parity/upstream.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/upstream.py) |
| Exporter commit of the script | 8bc2524aee3abbcca311ebd91c45db0182b5ef85 |
| Command | in the docstring of `host.py` |

## Batch conversion check

| Item | Value |
|---|---|
| Verdict | converts |
| Forced fallback form | `null` |
| No static graph | `null` |
| Reason, for `to run` | `null` |
| Failed tuples | none of 30. The largest difference is 0, for input A and input B. |
| Published batch form | b3 |
| Dynamic check (V6) | not used |
| Command and versions | `intake_gate.py batch` of the skellytracker commit in the header, onnx 1.22.0, onnxruntime 1.30.0. `tools/skellyspecs_pin.py check --exact`: `../skellyspecs agrees with 1afdfa1ec4c22b30463aa90953e4821aa6da359e`. `batch-inputs` of [`ultralytics_exporter/parity/host.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/host.py) writes input B. `batch/inputs.yaml` has the script and the SHA-256 of each file. |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 |
| Newest opset that both support | 20: the limit of the TorchScript exporter of torch 2.15.0 |
| Reason for an older opset | The upstream exporter selects 18, and the user keeps it. The upstream code says that the CUDA provider runs some nodes of opset 19 and higher on the CPU. |
| Nodes on the CPU EP for each fp16 file | 0 for each size at batch 3, on `cuda` and on `trt-rtx`. `coreml`: `to run`, because the exporter has no Mac. On `directml`, no file starts: see below |
| Overflow test of each fp16 file: the largest absolute value of a twin in the fp32 run and its tensor (the limit is 32752), and each float16 tensor with no twin | n: 1177.3 in `/model.23/Mul_3_output_0`; s: 755.4 in `/model.23/Mul_3_output_0`; m: 768.9 in `/model.23/Mul_2_output_0`; l: 790.3 in `/model.23/Mul_2_output_0`; x: 731.0 in `/model.23/Mul_3_output_0`. Each of the 5 files passes. No float16 tensor is without a twin. [`ultralytics_exporter/parity/fp16_overflow.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/fp16_overflow.py) on the images of the parity run, at commit 137e336f810993c13daeafda865fb26017e6a430 with skellytracker 54c3891f7a9e5d68b45d9a1d595d5124aaedbe51. The test does not see a value inside a node. |
| How you got the counts | [`ultralytics_exporter/parity/placement.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/placement.py) on an RTX 3070, driver 610.88, ONNX Runtime 1.30.0, `cuda` 0.2.0, `trt-rtx` 0.5.0. The run was at commit 137e336f810993c13daeafda865fb26017e6a430 with skellytracker 54c3891f7a9e5d68b45d9a1d595d5124aaedbe51 |
| fp32 on a GPU EP against fp32 on the CPU EP, for each fp32 file on each of `trt-rtx`, `cuda` and `directml` with an NVIDIA GPU: the values of the row above with the same limits, the size of the batch, the model of the GPU, and the result, or `to run` with the reason | Each of the 5 files passes on each of the 3 EPs, at batch 3, on an RTX 3070. The values are in the last table of this section |

**fp16 against fp32 on a deciding EP.** Each fp16 file passes on `cuda` and on `trt-rtx`. The rule is "Opset and GPU placement" of
`validation-and-publishing.md` (ADR-V59Y, ADR-A1C0): each mean of `|fp16 - fp32|` is 0.05 or smaller, and at most 10 % of the detections and at most 10 % of the keypoints
can fail. No input can be lost: an input is lost when the fp16 file gives a value that is not finite and the fp32 file on the CPU EP gives only finite values. [`ultralytics_exporter/parity/fp16_gpu.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/ultralytics_exporter/parity/fp16_gpu.py), run at commit 137e336f810993c13daeafda865fb26017e6a430 with skellytracker 54c3891f7a9e5d68b45d9a1d595d5124aaedbe51,
on the RTX 3070 of the table above. The inputs are the input tensors of the parity run. The deciding EP
`coreml` is `to run`: the exporter has no Mac.

| Size | EP | Inputs | Pairs | Mean of the row score | Mean of the keypoint score | One-side detections | Detections that fail | Keypoints that fail | Lost inputs | Result |
|---|---|---|---|---|---|---|---|---|---|---|
| n | `cuda` | 20 | 40 | 0.00243 | 0.00033 | 0 | 0 of 40 (0.00%) | 0 of 680 (0.00%) | 0 | pass |
| n | `trt-rtx` | 20 | 40 | 0.00392 | 0.00068 | 0 | 0 of 40 (0.00%) | 0 of 680 (0.00%) | 0 | pass |
| s | `cuda` | 20 | 50 | 0.00095 | 0.00032 | 0 | 0 of 50 (0.00%) | 0 of 850 (0.00%) | 0 | pass |
| s | `trt-rtx` | 20 | 49 | 0.00204 | 0.00077 | 1 | 1 of 50 (2.00%) | 0 of 833 (0.00%) | 0 | pass |
| m | `cuda` | 20 | 44 | 0.00097 | 0.00029 | 0 | 0 of 44 (0.00%) | 0 of 748 (0.00%) | 0 | pass |
| m | `trt-rtx` | 20 | 44 | 0.00274 | 0.00066 | 0 | 0 of 44 (0.00%) | 0 of 748 (0.00%) | 0 | pass |
| l | `cuda` | 20 | 46 | 0.00135 | 0.00029 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 0 | pass |
| l | `trt-rtx` | 20 | 46 | 0.00136 | 0.00067 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 0 | pass |
| x | `cuda` | 20 | 45 | 0.00460 | 0.00028 | 0 | 0 of 45 (0.00%) | 0 of 765 (0.00%) | 0 | pass |
| x | `trt-rtx` | 20 | 45 | 0.01269 | 0.00082 | 1 | 1 of 46 (2.17%) | 0 of 765 (0.00%) | 0 | pass |

- The one-side detection of x on `trt-rtx` is a second row on one person of `crop_left_top`, not a lost person. The two
  rows of that person have the scores 0.7129 and 0.6088 in fp32, and 0.8882 and 0.1801 in fp16. The upstream library also gives the two rows
  (0.79 and 0.51): the one-to-one head has no NMS, and it can give two rows on one object.

**Record: `directml`, which is not a deciding EP.** No published fp16 file starts. The cause is one unused Cast node of the fp16
converter (ADR-GPY0 of the exporter). The published fp32 files start, with one node on the CPU EP: a `Mod` of int64 values.
skellytracker uses fp32 by default on this EP (its ADR-FZ7Y). The record is valid only for the GPU of the run: an RTX 3070, driver
610.88, ONNX Runtime 1.30.0, DirectML 1.15.4. The run was with skellytracker 6b0d709c91228293570096d5dd057f36780fe4b0.

**fp32 on a GPU EP against fp32 on the CPU EP.** Each fp32 file passes on `trt-rtx`, `cuda` and `directml` (ADR-JVH3). The limits and the
inputs are those of the first table. [`ultralytics_exporter/parity/fp16_gpu.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/18d2a581d6154c436771cd78e2a190d58cbea4c5/ultralytics_exporter/parity/fp16_gpu.py) with `--precision fp32`, run at commit 18d2a581d6154c436771cd78e2a190d58cbea4c5 with
skellytracker 54c3891f7a9e5d68b45d9a1d595d5124aaedbe51, on an RTX 3070, driver 610.88, ONNX Runtime 1.30.0, `cuda` 0.2.0, `trt-rtx` 0.5.0. The node on the CPU EP is the `Mod` of int64 values.

| Size | EP | Inputs | Pairs | Mean of the row score | Mean of the keypoint score | One-side detections | Detections that fail | Keypoints that fail | Nodes on the CPU EP | Lost inputs | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| n | `trt-rtx` | 20 | 40 | 0.00229 | 0.00041 | 0 | 0 of 40 (0.00%) | 0 of 680 (0.00%) | 0 | 0 | pass |
| n | `cuda` | 20 | 40 | 0.00106 | 0.00011 | 0 | 0 of 40 (0.00%) | 0 of 680 (0.00%) | 0 | 0 | pass |
| n | `directml` | 20 | 40 | 0.00000 | 0.00000 | 0 | 0 of 40 (0.00%) | 0 of 680 (0.00%) | 1 | 0 | pass |
| s | `trt-rtx` | 20 | 49 | 0.00095 | 0.00023 | 1 | 1 of 50 (2.00%) | 0 of 833 (0.00%) | 0 | 0 | pass |
| s | `cuda` | 20 | 50 | 0.00017 | 0.00009 | 0 | 0 of 50 (0.00%) | 0 of 850 (0.00%) | 0 | 0 | pass |
| s | `directml` | 20 | 50 | 0.00000 | 0.00000 | 0 | 0 of 50 (0.00%) | 0 of 850 (0.00%) | 1 | 0 | pass |
| m | `trt-rtx` | 20 | 44 | 0.00049 | 0.00014 | 0 | 0 of 44 (0.00%) | 0 of 748 (0.00%) | 0 | 0 | pass |
| m | `cuda` | 20 | 44 | 0.00023 | 0.00007 | 0 | 0 of 44 (0.00%) | 0 of 748 (0.00%) | 0 | 0 | pass |
| m | `directml` | 20 | 44 | 0.00000 | 0.00000 | 0 | 0 of 44 (0.00%) | 0 of 748 (0.00%) | 1 | 0 | pass |
| l | `trt-rtx` | 20 | 46 | 0.00054 | 0.00017 | 0 | 0 of 46 (0.00%) | 4 of 782 (0.51%) | 0 | 0 | pass |
| l | `cuda` | 20 | 46 | 0.00025 | 0.00006 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 0 | 0 | pass |
| l | `directml` | 20 | 46 | 0.00000 | 0.00000 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 1 | 0 | pass |
| x | `trt-rtx` | 20 | 46 | 0.00536 | 0.00012 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 0 | 0 | pass |
| x | `cuda` | 20 | 45 | 0.00372 | 0.00008 | 1 | 1 of 46 (2.17%) | 0 of 765 (0.00%) | 0 | 0 | pass |
| x | `directml` | 20 | 46 | 0.00000 | 0.00000 | 0 | 0 of 46 (0.00%) | 0 of 782 (0.00%) | 1 | 0 | pass |

## Proposals and reference files

**Proposals.** none

**Reference implementations.** The host is the skellytracker package, so the list of step 7 is empty.

## Final verdict

| Item | Value |
|---|---|
| Verdict | describes |
| Batch conversion | converts |
| Reason | Each model property has a sidecar value, or is the accepted near-miss D11a, and the parity run passes. |
| Missing evidence and runs | `to run`: each fp16 file on the deciding EP `coreml` (the placement of the nodes, and fp16 against fp32). The exporter has no Mac. |
| Accepted near-misses | D11a, against the ultralytics library (the only upstream chain): accepted by the user in ADR-9HHA, items 1 and 2 ([`decisions/entries/9HHA-accepted-precision-of-the-unprojection.md`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/decisions/entries/9HHA-accepted-precision-of-the-unprojection.md)). Effect on the final output: boxes: 6 of 20 inputs, largest 0.0000507 source px; keypoints: 6 of 20 inputs, largest 0.0000496 source px, measured with [`decisions/scripts/9hha_unprojection_precision.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/7d242ab80a7b025a32f381fad48d3c6b6d111146/decisions/scripts/9hha_unprojection_precision.py) |
| `out of scope` rows to tell the user | X1 |
| Spec defects that you found and did not propose | none |
| Notes and questions to the maintainer | The fp16 files calculate the boxes and the keypoints in float16, as the exporter of Ultralytics makes them. The step of float16 is 0.25 px from 256 to 512 px and 0.5 px from 512 to 1024 px. The metadata of each ONNX file is as the exporter of Ultralytics writes it: `description` holds a folder path of the upstream authors, and `date` is the time of the export (ADR-NA0J). |
