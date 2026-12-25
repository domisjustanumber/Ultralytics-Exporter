# EFW3 — Sort the nodes of each fp16 file

**Status:** accepted, 2026-12-25 (user).

## Decision

1. After the upstream exporter makes an fp16 file, `sort_nodes` of `ultralytics_exporter/export/` puts
   each node after the nodes that make its inputs. It changes nothing else in the file.
2. An fp32 file stays as the upstream exporter makes it.

## Reason

- ONNX needs the nodes in the order in which they run. `convert_float_to_float16` of ONNX Runtime adds its
  Cast nodes at the end of the list, and the upstream exporter saves that order
  ([`exporter.py:1338-1354`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1338-L1354)).
- `model_batch_convert` of skellytracker refuses such a file.

## Evidence

- Script: [`efw3_fp16_node_order.py`](../scripts/efw3_fp16_node_order.py), on `yolo26-n` and `yolo26-coco17-n`
  (ultralytics 8.4.234, onnx 1.22.0, ONNX Runtime 1.30.0, CPU provider, seeded random input, one run).
- `onnx.checker` and `model_batch_convert` refuse the upstream file. ONNX Runtime runs it.
- The sorted file has the same nodes and the same output bits. Its conversions to the batches 1, 2 and 6
  give the same output as the upstream files of these batches: the maximum difference is 0.
- The fp32 files of batch 3 convert to the batches 1, 2 and 6 with no change, also with a difference of 0.

## Alternatives rejected

- Sort in `model_batch_convert`. The published file is then byte for byte the upstream file, but
  skellytracker must change, and each other strict tool still refuses the file.
- Use another ONNX Runtime version. The converter of nine versions from 1.20.0 to 1.32.0, and of `main` on
  2026-12-25, has no sort.

## Not repeated

- The guide says to remove `value_info` after an fp16 conversion. These files convert with it and without
  it, so it stays.
