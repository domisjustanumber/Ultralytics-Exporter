# Model intake: yolo26

The template is `model-sidecars/templates/model-intake.md` of skellyspecs at the commit in the header. Each link to
the upstream code goes to the commit of the release 8.4.234.

**Status: draft.** The verdict is `pending`: row D11a is `unverified`, and the parity run is `to run`.

## Header

| Field | Value |
|---|---|
| Model (`model_id`) | `yolo26` |
| Sizes | n, s, m, l, x |
| Exporter repo | domisjustanumber/Ultralytics-Exporter |
| Exporter commit | 41b75c4d350838a92563391f3bc6057748baf3a0 |
| Upstream library and version | ultralytics 8.4.234 |
| Upstream config | [`cfg/default.yaml`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml), commit f6f72e65c430e546eda64f0ba02f9ebfeca89905 |
| skellyspecs commit | f02d7be6d41fcfb64e9e1d94dd5db006d1ab3d35 |
| skellytracker commit | 744be87d66801dc953b70cc0be8b537245fc4673 |
| Spec version | 2.0.0 |
| Date | 2026-12-25 |

**ONNX files.** The paths start at `exports/`.

| File | Size | Batch | Precision | Use | SHA-256 |
|---|---|---|---|---|---|
| `verification/yolo26/yolo26-n_b1_fp32.onnx` | n | 1 | fp32 | verification-only | `fd2868ee854366b59270e82518020b3eb37f08d39b1bf0961c9ab0c5a5837ca7` |
| `verification/yolo26/yolo26-n_b2_fp32.onnx` | n | 2 | fp32 | verification-only | `484d1c63c33cd6af808d5470b1a7756ea8a05a955bbbeef6f35a45a4f53a026e` |
| `detectors/object_detectors/yolo26/yolo26-n_b3_fp32.onnx` | n | 3 | fp32 | published | `038bf75947ff2d074064924c76c3cf718f664cdf4ca16edf3f1e3bf25b2c90c7` |
| `verification/yolo26/yolo26-n_b6_fp32.onnx` | n | 6 | fp32 | verification-only | `a94fadf111725586a45993fdbe0d313139b464b560f043f29e8b4a96ec1b0829` |
| `verification/yolo26/yolo26-n_b1_fp16.onnx` | n | 1 | fp16 | verification-only | `24b44d3329ad07f711ac9151a6a0b1d36fc177e44400d8705835dfd000566e90` |
| `verification/yolo26/yolo26-n_b2_fp16.onnx` | n | 2 | fp16 | verification-only | `ae45dc7dab6595448ab4c457319ece92136b15c738ab861031bd28b6a05482c2` |
| `detectors/object_detectors/yolo26/yolo26-n_b3_fp16.onnx` | n | 3 | fp16 | published | `d7211e091e42dce8c1a13cef6d72009afd993e315bb703b0a63402309190e7a5` |
| `verification/yolo26/yolo26-n_b6_fp16.onnx` | n | 6 | fp16 | verification-only | `5885be7e7f2be1f2d2029f52c9bf074cf14f8576922c9fff00cc609af59212ad` |
| `verification/yolo26/yolo26-s_b1_fp32.onnx` | s | 1 | fp32 | verification-only | `51962ccdd74998597bd253bc379861e795bdb4f7cf680db09b7e27566a5437b9` |
| `verification/yolo26/yolo26-s_b2_fp32.onnx` | s | 2 | fp32 | verification-only | `1371063c343f618b8cb82f56532b9d6d481995d5e4b8b9ed86a1a6a4fb10e094` |
| `detectors/object_detectors/yolo26/yolo26-s_b3_fp32.onnx` | s | 3 | fp32 | published | `0283e09a67280c4fd0e5b032bfe4024ee5906cdd96f043108650cfa2ccc05f89` |
| `verification/yolo26/yolo26-s_b6_fp32.onnx` | s | 6 | fp32 | verification-only | `89f2b7e267b908e8387be05b1a3bceeabf651f402599f6db2a4f97a0d224fee1` |
| `verification/yolo26/yolo26-s_b1_fp16.onnx` | s | 1 | fp16 | verification-only | `9f54cc6cb0f7ba4a3a3c2745a3be53d91a0a9be32b05e213d3d27bd8bbf908f1` |
| `verification/yolo26/yolo26-s_b2_fp16.onnx` | s | 2 | fp16 | verification-only | `1e5fb6773b7bb06d347790e4a5cf38a71cb338e5931d54defeb6fccc54494deb` |
| `detectors/object_detectors/yolo26/yolo26-s_b3_fp16.onnx` | s | 3 | fp16 | published | `627641bf16a0edf2100a02038f47dc6906ac10a9808ff5fb311f42a01c74ebc2` |
| `verification/yolo26/yolo26-s_b6_fp16.onnx` | s | 6 | fp16 | verification-only | `e026ea295814ff06bb6f37331d734fea9b9e413bb3a206921393c8cbec537f50` |
| `verification/yolo26/yolo26-m_b1_fp32.onnx` | m | 1 | fp32 | verification-only | `87f82d2eaec60fdf48e7606f668f1bb30ff563a6ea8f53a7733f327f9719f7d5` |
| `verification/yolo26/yolo26-m_b2_fp32.onnx` | m | 2 | fp32 | verification-only | `972409e75b349daa5fa456fc5cd89a2d98929af3eee98fe48f646ee040bb49e4` |
| `detectors/object_detectors/yolo26/yolo26-m_b3_fp32.onnx` | m | 3 | fp32 | published | `dbac47281faf36b8e1b012f4a315ab87327883e3f58304a36c5f3b852312cc5b` |
| `verification/yolo26/yolo26-m_b6_fp32.onnx` | m | 6 | fp32 | verification-only | `f72287ca4b5a197682e7006137959be6610d976aeb929ec69e31772a3637dffb` |
| `verification/yolo26/yolo26-m_b1_fp16.onnx` | m | 1 | fp16 | verification-only | `68ec256378ec31340e39ce1135097330e7753fbff9cb1a3772757d9d3c30d9da` |
| `verification/yolo26/yolo26-m_b2_fp16.onnx` | m | 2 | fp16 | verification-only | `fc93b568f8c586d0e078b77b70f198da59e0b0889b0637504efa3d6887959c94` |
| `detectors/object_detectors/yolo26/yolo26-m_b3_fp16.onnx` | m | 3 | fp16 | published | `c99ee545ee10d31f5045961072d63f8dd425e8c0880c6339b914147069143644` |
| `verification/yolo26/yolo26-m_b6_fp16.onnx` | m | 6 | fp16 | verification-only | `2f676738a8a35faba6d9109664295536fe95a94200d951a474a57a3dfe0f628c` |
| `verification/yolo26/yolo26-l_b1_fp32.onnx` | l | 1 | fp32 | verification-only | `58b3f4a99d312b40f4a6a4365ee4c291022f6c517787f3538e8204931209a0f4` |
| `verification/yolo26/yolo26-l_b2_fp32.onnx` | l | 2 | fp32 | verification-only | `556a2dfddb95663606f7b75c3e949e8dc9b01917030f8ba1c9a64fc39aa098b4` |
| `detectors/object_detectors/yolo26/yolo26-l_b3_fp32.onnx` | l | 3 | fp32 | published | `f9ecd1df35463acb551500da022d7a0ef819731701d0c3cf947e29a8cb1be45a` |
| `verification/yolo26/yolo26-l_b6_fp32.onnx` | l | 6 | fp32 | verification-only | `a5d050c312cf76d3fc9e99e0b9e29df73027ccbc47abbdff3a427eb0eace7ec0` |
| `verification/yolo26/yolo26-l_b1_fp16.onnx` | l | 1 | fp16 | verification-only | `3ada573747c6e59952077afc6cabba9c83d9cde7e14dcda0210ebb8355e8fe70` |
| `verification/yolo26/yolo26-l_b2_fp16.onnx` | l | 2 | fp16 | verification-only | `5a6bac39c7478889b03f05fd961a71d0f69c48f57c6fce6be36287cce086268d` |
| `detectors/object_detectors/yolo26/yolo26-l_b3_fp16.onnx` | l | 3 | fp16 | published | `9a5c145b29b151c41f201776a2db48a43dfd372559cc58daffee9d47e800082e` |
| `verification/yolo26/yolo26-l_b6_fp16.onnx` | l | 6 | fp16 | verification-only | `51ffeb659f6a018392e8edf99425ce548408732f8f8f826eeeec5fc5c3bac8bd` |
| `verification/yolo26/yolo26-x_b1_fp32.onnx` | x | 1 | fp32 | verification-only | `5e4a1b6b93d5c115dc4747b336448adab9e87948f344b54c71e45ec95d444c41` |
| `verification/yolo26/yolo26-x_b2_fp32.onnx` | x | 2 | fp32 | verification-only | `e350503cb24e8dae65bd753621571370a5d16c6d38bfe03ee5a20c0b868ba2c9` |
| `detectors/object_detectors/yolo26/yolo26-x_b3_fp32.onnx` | x | 3 | fp32 | published | `1205f4cf5695e1d950e076d342d26635395999c700c7e0eda00e86371dc0c89b` |
| `verification/yolo26/yolo26-x_b6_fp32.onnx` | x | 6 | fp32 | verification-only | `dffb0824d3e468d54e03c83eec21e7e1fc4c1213e5ddcedcab250136e5fd9bf7` |
| `verification/yolo26/yolo26-x_b1_fp16.onnx` | x | 1 | fp16 | verification-only | `880ed6fe034c8b7cc74647fe407dc22c8d1c49eb0ddfc0dc54d4dffb7e795d1d` |
| `verification/yolo26/yolo26-x_b2_fp16.onnx` | x | 2 | fp16 | verification-only | `5225b5693eaae2993b7854cbaf88880758416172b2610d95c97db7f5377d2059` |
| `detectors/object_detectors/yolo26/yolo26-x_b3_fp16.onnx` | x | 3 | fp16 | published | `0176612b8584297d6d5cebdd2d267d07d6b2a662c2bc35583f2662a818245f6d` |
| `verification/yolo26/yolo26-x_b6_fp16.onnx` | x | 6 | fp16 | verification-only | `77b8233b12288759e0e41cd36115ad89a482436dd97dceba459ceaf98baa12c2` |

## Property table

### Graph

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| G1 | Input name | [`engine/exporter.py:1297`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1297); graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)) |  | `images` | exact | — |
| G2 | Input dtype | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): FLOAT in all 40 files |  | `fp32: float32`, `fp16: float32` | exact | — |
| G3 | Input layout | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): [B, 3, 640, 640]; [`engine/predictor.py:201`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L201) | `not used` | `not used` | exact | — |
| G4 | Input dims (batch, channels, height, width) for each size | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): [B, 3, 640, 640] for each size |  | `shape: [-1, 3, 640, 640]` | exact | — |
| G5 | Output: name, dtype and shape | [`engine/exporter.py:1272`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1272); graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): FLOAT, [B, 300, 6] for each size |  | `output0`, `output_shapes: [[3, 300, 6]]` | exact | — |
| G6 | Batch of each file: a static `N`, or dynamic | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): static 1, 2, 3 and 6 |  | `batch: 3` | exact | — |
| G6a | Batch axis: dim 0 of each input and each output | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): dim 0 of `images` and of `output0` | `not used` | `not used` | exact | — |
| G6b | Batch conversion: the verdict of the batch-conversion check | The tool `batch`: the verdict `converts` ([`payloads/yolo26/batch/report.json`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/payloads/yolo26/batch/report.json)) | `batching.batch_conversion`, or `not used` | `batch_conversion: {profile_id: static-batch-v1}` | exact | — |
| G7 | I/O dtype for each precision: the input and every output | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): FLOAT for the input and the output of each precision |  | float32 for each | exact | — |
| G8 | Normalization inside the graph (Sub, Div or Mul near the input) | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): the first node is Conv (fp32), or Cast and then Conv (fp16) |  | `unit_float` on the host | exact | — |
| G9 | NMS or TopK inside the graph (near the outputs) | graph read with onnx 1.22.0 (`read_graph` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py)): 2 TopK, no NonMaxSuppression; [`nn/modules/head.py:249-288`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L249-L288) |  | `selection: none` | exact | — |
| G9a | Parameters of the NMS inside the graph: IoU threshold, score threshold and row caps, compared with the upstream test config | [`nn/modules/head.py:263`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L263): the graph has no IoU threshold and no score threshold. The cap is 300 rows. The default `max_det` of the predictor is 1000 ([`cfg/default.yaml:57`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L57)), but this head gives 300 rows for the parity call. | `not used` | `not used` | exact | — |

### Family

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| F1 | `model_id` | [`ultralytics_exporter/families/yolo26_detect/__init__.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/families/yolo26_detect/__init__.py) |  | `yolo26` | exact | — |
| F2 | `role`: `object_detector`, `keypoint_detector`, or both | [`models/yolo/detect/predict.py:189-202`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/models/yolo/detect/predict.py#L189-L202) |  | `[object_detector]` | exact | — |
| F3 | Sizes, and what differs between them | The checkpoint names yolo26n.pt to yolo26x.pt of the release v8.4.0 of ultralytics/assets; [`exports/lineage/yolo26.json`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/exports/lineage/yolo26.json) |  | `n`, `s`, `m`, `l`, `x` | exact | — |
| F4 | One contract for all sizes: channel order, normalization, resize method, output semantics, selection mode, NMS parameters, classes | One predictor class for each size; `build_sidecar` refuses files with a different input, output or class list |  | one top level | exact | — |
| F5 | ONNX file names: `{model_id}-{size}_b{batch}_{precision}.onnx`, where `{batch}` is `batching.batch`, or `{model_id}-{size}_{precision}.onnx` for the batch `dynamic` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `yolo26-{size}_b3_{precision}.onnx` | exact | — |
| F6 | `display_name` (required) | [`ultralytics_exporter/families/yolo26_detect/__init__.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/families/yolo26_detect/__init__.py) |  | `YOLO26` | exact | — |

### Preprocessing

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| T1 | Channel order of the source image that the upstream pipeline reads (BGR or RGB) | [`engine/predictor.py:211`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L211): a list of BGR uint8 arrays | `not used` | `not used` | exact | — |
| T2 | Resize method | [`engine/predictor.py:274-284`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L274-L284), with `rect=False` as the export has a static square input |  | `letterbox` | exact | — |
| T3 | Target size `[height, width]` for each size | [`cfg/default.yaml:16`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L16) |  | `[640, 640]` | exact | — |
| T4 | Scale factor: its formula, for example `min(T_w / src_w, T_h / src_h)` | [`data/augment.py:1797`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1797); `scaleup` is true ([`data/augment.py:1712`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1712)) |  | `not used` | exact | — |
| T4a | Rounding of the scaled size | [`data/augment.py:1803`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1803): Python `round`, at least 1 |  | `rounding: half_even` | exact | — |
| T4b | Arithmetic of the scale, the scaled size and the offsets: float32 or float64, and the order of the operations | [`data/augment.py:1797-1817`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1797-L1817): Python float64, ratio first and then the product. 20,005 source sizes compared with the spec formula: no difference. |  | `not used` | exact | — |
| T5 | Position of the image on the canvas | [`data/augment.py:1812-1817`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1812-L1817): `round(d - 0.1)`. For a whole number of pad pixels this is `floor(pad / 2)`; the rest goes to the right and the bottom. |  | `pad_position: center` | exact | — |
| T5a | `fit` geometry: a scale that is not rounded, offsets `left` and `top` that are centred and fractional, and one warp matrix `M` | the method is `letterbox` |  | `not used` | exact | — |
| T6 | Pad value or border value | [`data/augment.py:1853-1855`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1853-L1855): 114 for each channel |  | `pad_value: 114` | exact | — |
| T7 | Interpolation filter, and no antialias | [`data/augment.py:1716`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1716) |  | `interpolation: linear` | exact | — |
| T7a | Resize call and its pixel-centre convention | [`data/augment.py:1844-1845`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/data/augment.py#L1844-L1845): `cv2.resize` |  | `not used` | exact | — |
| T7b | Dtype of the image when the upstream resizes and pads it | [`engine/predictor.py:217-221`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L217-L221): uint8 until the normalization |  | `compute_dtype` omitted (default `uint8`) | exact | — |
| T8 | Crop policy: expand ratio and aspect ratio | the method is `letterbox` |  | `not used` | exact | — |
| T9 | Channel order of the tensor that the model consumes | [`engine/predictor.py:202-203`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L202-L203) |  | `color_format: rgb` | exact | — |
| T10 | Normalization for each precision | [`engine/predictor.py:204`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L204): float32 division by 255 |  | `normalization: unit_float` | exact | — |
| T11 | Layout change (HWC to CHW) and cast to `input.dtype` | [`engine/predictor.py:201-204`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L201-L204) |  | float32 for each precision | exact | — |
| T12 | Order of the steps: the upstream order compared with the order of the spec | [`engine/predictor.py:217-221`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L217-L221): resize, pad, layout, channel order, normalization. The parity run gives equal tensors for each image. |  | `not used` | exact | — |

### Outputs and decode

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| D1 | Semantic of each output | [`nn/modules/head.py:257-264`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L257-L264) |  | `packed_detections` | exact | — |
| D2 | Fields of a detection row | [`nn/modules/head.py:259`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L259); [`nn/modules/head.py:247`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L247): xyxy for the one-to-one head |  | `fields: [x1, y1, x2, y2, score, class_index]`, `box_format: xyxy` | exact | — |
| D3 | Box space: model-input pixels or normalized | [`nn/modules/head.py:226`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L226): the boxes times the strides |  | `box_space: pixel` | exact | — |
| D4 | Selection: graph-final rows | [`utils/nms.py:71-82`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L71-L82): only a score mask for an end-to-end model |  | `selection: none` | exact | — |
| D5 | Score activation: sigmoid inside the graph or on the host | [`nn/modules/head.py:217`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L217): in the graph |  | `not used` | exact | — |
| D6 | Score source and class source | [`nn/modules/head.py:264`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L264) |  | `score_field: score`, `class_field: class_index` | exact | — |
| D7 | Thresholds from the upstream test config: NMS IoU, NMS score and the box-size filter (mmdet `min_bbox_size`), final confidence | [`engine/predictor.py:168-169`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L168-L169): 0.25. No IoU threshold applies to this head. No size filter exists. |  | `min_score: 0.25` | exact | — |
| D8 | Threshold comparison | [`utils/nms.py:72`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L72): `>` on float32 scores. The rows keep the order of the graph. |  | strict `>` of the spec | exact | — |
| D9 | Row limits: graph-final row count | graph output [B, 300, 6]; [`utils/nms.py:75`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/nms.py#L75) |  | `max_detections: 300` | exact | — |
| D10 | Classes: `object.classes` (the class names in model index order) and `object.decode.keep_classes` (the classes that the host keeps) | the metadata key `names` of each ONNX file: 80 names, index 0 is `person`; `classes` is not set in the parity call ([`cfg/default.yaml:72`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L72)) |  | 80 names, no `keep_classes` | exact | — |
| D11 | Unprojection of boxes and keypoints to the source image (the inverse of the resize method) | [`utils/ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266): subtract the pad, then divide by the scale of each axis, from the rounded size |  | `not used` | exact | Only the formula. Row D11a gives the arithmetic. |
| D11a | Arithmetic of the unprojection | [`utils/ops.py:243-266`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L243-L266): float32 tensors | `post.unprojection` | `not used` | unverified | skellytracker calculates in float64. The largest difference is 0.0000574 model-input px. The final gate has no margin for it, and fp32 fails for m and l. The maintainer must rule. |
| D12 | Box clamp to the source image | [`utils/ops.py:297-298`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/ops.py#L297-L298): x to [0, W], y to [0, H]. No area filter: a box with no area stays. |  | `clamp_boxes: true`, no `min_box_size` | exact | — |

### Pose

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| K1 | Estimator type | the model has no keypoint output |  | `not used` | exact | — |
| K2 | `point_names` in native output order | the model has no keypoint output |  | `not used` | exact | — |
| K3 | Skeletons: named skeletons and their edges | the model has no keypoint output |  | `not used` | exact | — |
| K4 | Output geometry | the model has no keypoint output |  | `not used` | exact | — |
| K5 | Keypoint axis and keypoint count of each pose output | the model has no keypoint output |  | `not used` | exact | — |
| K6 | Bottom-up row alignment: pose row `q` belongs to detection row `q` | the model has no keypoint output |  | `not used` | exact | — |
| K7 | Keypoints packed into the detection row | the model has no keypoint output |  | `not used` | exact | — |
| K8 | Keypoint score: its source, and its activation | the model has no keypoint output |  | `not used` | exact | — |
| K10 | Overlay (optional) | the model has no keypoint output |  | `not used` | exact | — |
| K11 | Landmark schema | the model has no keypoint output |  | `not used` | exact | — |
| K12 | Score map of a `simcc` model | the model has no keypoint output |  | `not used` | exact | — |

### License

| # | Property | Upstream evidence (file and line, or config key) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| LC1 | The `license` mapping and its keys: `model` and `training_data`, and `training_data_unknown_reason` only with `training_data: unknown` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `model` and `training_data` | exact | — |
| LC2 | License of the weights | The key `license` of each checkpoint: `AGPL-3.0 (https://ultralytics.com/license)`; [LICENSE](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/LICENSE). Ultralytics also sells an Enterprise license. |  | `AGPL-3.0-only` | exact | The upstream writes `AGPL-3.0` and no "or later". SPDX deprecated that id. |
| LC3 | The datasets of the training run | `train_args.data` of each checkpoint: coco.yaml; [training recipe](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/docs/en/guides/yolo26-training-recipe.md#L21) |  | COCO 2017 (train2017), `use: training` | exact | — |
| LC4 | The datasets of each checkpoint that the training started from | `train_args.model` of each checkpoint: yolo26{size}-objv1-150.pt; [training recipe](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/docs/en/guides/yolo26-training-recipe.md#L34). `distill_model` is not set. |  | Objects365 v1, `use: pretraining` | exact | — |
| LC5 | License of each dataset | Read on 2026-12-25. COCO: [terms of use](https://cocodataset.org/#termsofuse). Objects365: its [download page](https://www.objects365.org/download.html) says that the dataset is for "the academic purpose only". The page gives CC BY 4.0 for the annotations and the Flickr terms for the images. Ultralytics gives only [CC-BY-4.0](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/docs/en/datasets/detect/objects365.md#L7-L9). SPDX License List 3.29.0. |  | `CC-BY-4.0 AND LicenseRef-COCO-Images`, `CC-BY-4.0 AND LicenseRef-Objects365-Terms` | exact | The name `LicenseRef-Objects365-Terms` is a choice of the exporter. This row does not say what the terms mean for a user of the weights. |
| LC6 | Each `unknown` value and its reason: a license object with `id: unknown` and `unknown_reason`, or `training_data: unknown` and `training_data_unknown_reason` | no value is unknown |  | `not used` | exact | — |

### YAML

| # | Property | Evidence (exporter code that writes the value) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| Y1 | `batching.batch` is the int `3`, the int `1` or the string `dynamic`, once for the sidecar | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `batch: 3` | exact | — |
| Y2 | `schema_version` is the open target as a quoted string, for example `"2.0.0-alpha.1"` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `"2.0.0-alpha.1"` | exact | — |
| Y3 | Each size contains only `input.shape`, `input.resize.target_size`, `onnx` and `score_map` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | only these keys | exact | — |
| Y4 | No `null` values | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | no `null` | exact | — |
| Y5 | Each `$ref` path resolves and stays inside `{sidecar_root}` | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | no `$ref`, no `base` | exact | — |
| Y6 | Each key is a key that the spec defines | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | only keys of the spec | exact | — |
| Y7 | A top-level `source`; a `sha256` on every `$ref` and every `filename` artifact; UTF-8 without BOM; LF line endings | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `source`, `sha256`, UTF-8, LF | exact | — |

### Path in the storage layout

| # | Property | Evidence (exporter code that writes the file) | Section ID (the `id` in the section file's front matter) | Sidecar value | Verdict | What differs or what is missing |
|---|---|---|---|---|---|---|
| L1 | Sidecar path: `<export root>/detectors/object_detectors/{family}/{model_id}.yaml` for the `role` `[object_detector]`, where `{family}` is the `model_id`; or `<export root>/detectors/keypoint_detectors/{family}/{group}/{model_id}.yaml` for a `role` with `keypoint_detector`, also with both roles | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |  | `exports/detectors/object_detectors/yolo26/yolo26.yaml` | exact | — |
| L2 | The ONNX files are in the same folder as the sidecar | [`ultralytics_exporter/export/finalize.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/export/finalize.py) |  | same folder | exact | — |

### Steps outside the model contract

| # | Property | Upstream evidence (file and line, or config key) | Section | Sidecar value | Verdict | What the step does |
|---|---|---|---|---|---|---|
| X1 | Rectangular canvas of the predictor | [`engine/predictor.py:264-282`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/predictor.py#L264-L282); [`engine/model.py:548`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/model.py#L548): `rect=True` is the default of the predictor for a .pt model and makes a smaller canvas |  | `not used` | out of scope | A choice of the caller. The static export has a square input. The parity call sets `rect=False`. |

## The sidecar

| Item | Value |
|---|---|
| Sidecar file | [`exports/detectors/object_detectors/yolo26/yolo26.yaml`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/exports/detectors/object_detectors/yolo26/yolo26.yaml) |
| Exporter code that writes it | `build_sidecar` and `write_sidecar` of [`ultralytics_exporter/sidecar/writer.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/sidecar/writer.py) |
| Is the file tracked in git? | yes |
| Export command | `uv run python -m ultralytics_exporter.sidecar.writer --family yolo26_detect --root exports` |
| Differences from the spec reference example of the same family | The spec has no file for this example: ADR-NBG2 removed it |
| Rows that are `unverified` | D11a. The draft uses the value that we expect. |

**Draft.** none

## Validation checklist

`write_sidecar` calls `load_sidecar` of the skellytracker commit in the header. It runs `check_sidecar`. The front
matter of each of these sections says `validate: implemented`.

| Group | Rule ID | Result | How checked |
|---|---|---|---|
| Identity and composition | `V-format.versioning-1`, `V-format.versioning-2` | pass | `load_sidecar` in `write_sidecar` |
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
| Pose | not used | not used | the model has no keypoint output |
| Overlay | not used | not used | the model has no keypoint output |

**Checks of the exporter.**

| Check | Script or command | Result |
|---|---|---|
| Unit tests | `uv run pytest tests` | pass |
| Hashes and line ends | `tools/sidecar_refs.py --check` of skellyspecs at the commit in the header | pass |

## Parity proof

The ONNX host is the skellytracker package at the commit in the header. The exporter has no host implementation, so
this bundle has no `vector-runs.yaml`.

**Parity result.** The result is `to run`. The numbers below are a trial run on 2026-12-25 with the same ONNX files.
They are not evidence: the official run waits for the ruling of row D11a.
The numbers are of the run with the skellytracker commit in the header. An earlier run with the commit
9c11ab838c7c5e075e475645b625a37ff889d86c and without `crop_bottom` had the same two failures. The run was on Windows 11, x86-64, on the CPU EP,
with one thread for each session, one time.

| Item | Value |
|---|---|
| Gates, set before the run | Pass gates of `parity.md`. Input tensor: equal. Raw value: 0.05 (fp32), 1.0 (fp16). Final box and score: the export error of the same size and precision, with no margin. A row of only one side: its score is within the score limit of `min_score`. |
| Test images | The 13 images of `parity-images.yaml`: landscape, portrait, square, odd gap, and an upscale with no fraction. Made images: `flat_gray` (no detection), `down_half` (downscale, height 360.5), `down_above_half` (426.88), `down_portrait_below_half` (426.24), `up_below_half` (upscale, 426.24), `crop_bottom` (a crop through persons: without it, no box touches the bottom side for m or the left side for l). The script checks for each size that a box touches each side of an image (the clamp). |
| Branches that no real image reaches | A tie at the threshold: the vector case `threshold-is-strict` of `post.object.selection.none`. A class gap: not used, because no name is `null`. A class index outside [0, 80): the graph calculates the index modulo 80 ([`nn/modules/head.py:288`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/nn/modules/head.py#L288)). A score that is NaN: the committed check [`ultralytics_exporter/parity/nan_score.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/nan_score.py) sends crafted rows through the upstream predictor and through skellytracker. Result: equal bit for bit, and both drop each NaN row. |
| Upstream reference | ultralytics 8.4.234, torch 2.15.0+cpu: `predict(image, imgsz=640, rect=False, nms=False, conf=0.25, max_det=300)`. The script checks that the end-to-end head ran. |
| Export error | Final quantity, box in model-input px and score. fp32: n 0.000305, 0.000029; s 0.000366, 0.000088; m 0.000351, 0.000043; l 0.000183, 0.000042; x 0.001160, 0.000012. fp16: n 1.041138, 0.020917; s 0.259644, 0.012358; m 0.491760, 0.042736; l 0.498535, 0.035437; x 0.297485, 0.019880. |
| Preprocessed input | maximum absolute difference 0 for each image |
| Raw output | Largest difference 0 px for the boxes and 0 for the scores, each size and precision. One `raw_limit` applies to boxes and scores, because they are in one output. |
| Row count for each image | Equal, except fp16 m on `coco_000000064084` (one row: 0.2687 in the upstream, 0.2260 in the export) and fp16 l on `coco_000000028993` (one row: 0.2506 and 0.2498). In both, `min_score` drops the row of the export. |
| Boxes, scores and classes | Box in model-input px. fp16: equal to the export error for each size, and the score is within the limit. fp32: equal to the export error for n, s and x. m: 0.000366, above 0.000351. l: 0.000185, above 0.000183. |
| Keypoints and keypoint scores | not used |
| Final outputs of another role | not used |
| Result | to run. The trial fails for fp32 m and l (row D11a). |
| Script path in the exporter repo | [`ultralytics_exporter/parity/host.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/host.py), [`ultralytics_exporter/parity/upstream.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/upstream.py) |
| Exporter commit of the script | 41b75c4d350838a92563391f3bc6057748baf3a0 |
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
| Command and versions | `intake_gate.py batch` of the skellytracker commit in the header, onnx 1.22.0, onnxruntime 1.30.0. `tools/skellyspecs_pin.py check --exact`: `../skellyspecs agrees with f02d7be6d41fcfb64e9e1d94dd5db006d1ab3d35`. `batch-inputs` of [`ultralytics_exporter/parity/host.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/host.py) writes input B. The bundle does not hold input B, because it is made from photos: the images and the SHA-256 of each file are in [`exports/lineage/yolo26.json`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/exports/lineage/yolo26.json). |

**Opset and GPU placement.**

| Item | Value |
|---|---|
| Opset of each ONNX file | 18 |
| Newest opset that both support | 20: the limit of the TorchScript exporter of torch 2.15.0 |
| Reason for an older opset | The upstream exporter selects 18, and the user keeps it. The upstream code says that the CUDA provider runs some nodes of opset 19 and higher on the CPU. |
| Nodes on the CPU EP for each fp16 file | 0 for each size at batch 3, on `cuda` and on `trt-rtx` |
| How you got the counts | [`ultralytics_exporter/parity/placement.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/placement.py) on an RTX 3070, driver 610.88, ONNX Runtime 1.30.0, `cuda` 0.2.0, `trt-rtx` 0.5.0 |

**fp16 against fp32 on a GPU EP.** [`ultralytics_exporter/parity/fp16_gpu.py`](https://github.com/domisjustanumber/Ultralytics-Exporter/blob/41b75c4d350838a92563391f3bc6057748baf3a0/ultralytics_exporter/parity/fp16_gpu.py), run at commit 41b75c4d350838a92563391f3bc6057748baf3a0 on
the RTX 3070 of the table above, with the 19 images of the trial run. Each fp16 run is compared with the fp32 run of the same EP, on the
rows above 0.25, in model-input px. The limits of the script, set before the run, find a fault and are not a gate: mean score shift
0.01, median box 0.5 px, and a row of one side with a score more than 0.05 below 0.25.

| File | EP | Rows | Mean score shift | Largest score difference | Median box | Largest box | Rows that one side keeps (fp32, fp16) | Result |
|---|---|---|---|---|---|---|---|---|
| n | `cuda` | 96 | -0.0003 | 0.0850 | 0.115 | 0.700 | none | no flag |
| n | `trt-rtx` | 95 | +0.0032 | 0.0689 | 0.140 | 1.199 | 0.2493, 0.2502 | no flag |
| s | `cuda` | 146 | +0.0003 | 0.0264 | 0.124 | 0.471 | none | no flag |
| s | `trt-rtx` | 144 | +0.0001 | 0.0398 | 0.134 | 0.732 | 0.2535, 0.2487; 0.2503, 0.2480 | no flag |
| m | `cuda` | 153 | +0.0005 | 0.0224 | 0.124 | 0.698 | 0.2863, 0.1755 | flag |
| m | `trt-rtx` | 152 | +0.0001 | 0.0336 | 0.134 | 0.797 | 0.2504, 0.2494 | no flag |
| l | `cuda` | 163 | -0.0001 | 0.0269 | 0.119 | 0.576 | none | no flag |
| l | `trt-rtx` | 161 | -0.0001 | 0.1070 | 0.128 | 0.678 | 0.2263, 0.3091 | no flag |
| x | `cuda` | 167 | +0.0004 | 0.0268 | 0.114 | 0.639 | none | no flag |
| x | `trt-rtx` | 166 | +0.0015 | 0.1582 | 0.125 | 4.449 | 0.2485, 0.2510; 0.2508, 0.2494 | no flag |

- The flag of m is one person of `coco_000000064084`. fp32 gives it 0.2686 (CPU), 0.2863 (`cuda`) and 0.2146 (`trt-rtx`). fp16 gives it 0.2260
  (CPU), 0.1755 (`cuda`) and 0.1624 (`trt-rtx`). The user has not decided on it.
- The largest box difference of x is one side of one person of about 340 x 545 px. Its score is 0.64 in fp32 and 0.65 in fp16.
- No sign of an overflow: the largest value of a tensor between two nodes is 902, and the limit of float16 is 65504. The check does not see a value inside a node.

## Proposals and reference files

**Proposals.** none

**Reference implementations.** The host is the skellytracker package, so the list of step 7 is empty.

## Final verdict

| Item | Value |
|---|---|
| Verdict | pending |
| Batch conversion | converts |
| Reason | Each model property has a sidecar value, but the final gate needs a ruling. |
| Missing evidence and runs | D11a: the ruling on the float32 arithmetic of the upstream. Then the parity run with the committed script. |
| `out of scope` rows to tell the user | X1 |
| Spec defects that you found and did not propose | Workflow: one `raw_limit` for an output that holds boxes and scores. Workflow: `final_limit` has no text for a row that the export error moves across `min_score`. |
| Notes and questions to the maintainer | The fp16 files calculate the boxes in float16. The boxes differ from the upstream by about 0.12 px in the median, and by at most 1.04 px (n). |
