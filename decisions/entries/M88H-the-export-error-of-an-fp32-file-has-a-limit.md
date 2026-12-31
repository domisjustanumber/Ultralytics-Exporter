# M88H — The export error of an fp32 file has a limit

**Status:** accepted, 2026-12-30 (agent; the user did not decide it).

## Decision

1. `ultralytics_exporter/parity/host.py check` fails an fp32 file when its export error is above the raw limit of fp32:
   0.05 pixels for a coordinate and 0.0001 for a score. The export error is the largest difference between the results of
   the ONNX file and the results of the upstream model.
2. The `final_limit` in `parity.yaml` stays the measured export error, as `parity.md` of `skellyspecs` says.
3. An fp16 file gets no such limit here. The parity run only records its export error. The comparison with its fp32 file on
   the GPU (`parity/fp16_gpu.py`) has the limits for it.
4. `check` refuses an upstream decode of older raw values.

## Reason

- The export error is the limit for the results of skellytracker, and nothing gave a limit for the export error itself.
  So a file that is not equal to the upstream model gave itself a large limit, and the run passed.
- [ADR-V1CE](V1CE-scope-pins-and-folders.md) says to stop when the export shows a defect. Now the run finds it.

## Evidence

- A strict review of the repository found this. Rows with a box that moved 40 pixels and a score that changed by 0.4 gave no
  failure.
- The saved parity data of the ten published fp32 files, all images: the largest export errors are 0.0012 pixels for a
  box, 0.0013 pixels for a keypoint and 0.000088 for a score. So each file passes. The margin of the score is small.
- `tests/test_parity_host.py` tests the limit and the refused decode.
