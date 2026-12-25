# KR91 — Scope of the rebuild

**Status:** accepted, 2026-12-25 (user; the coordinator session relayed the scope and items 5 to 8).

## Decision

1. This branch builds the exporter again, with no history, to the
   [exporter guide](https://github.com/domisjustanumber/skellyspecs/blob/3d4fa6a97fed37bb2ad4e937dc3db4700326ac21/exporter-guide/README.md).
   The spec text is at that `skellyspecs` commit. The user approved the branch `v2` and its folder
   in the session of the rebuild.
2. The families are YOLO26 detect and YOLO26 pose. Each family has the sizes n, s, m, l and x, each
   in fp32 and fp16. The detect family keeps all 80 classes.
3. The exported head is the one-to-one head, which needs no NMS. A graph gives at most 300
   detections. Shapes are static. The verification batches are 1, 2, 3 and 6. Only batch 3 is
   published. An fp16 file has float32 inputs and outputs.
4. The upstream library is `ultralytics` 8.4.234, commit `f6f72e65c430e546eda64f0ba02f9ebfeca89905`
   ([ADR-NA0J](NA0J-source-and-export-settings.md)). When its export shows a defect, stop and ask the
   user.
5. Upload nothing to Hugging Face. Test locally first.
6. Open no issue, no spec PR and no model PR. The work of a family stops at the final ONNX files, the
   sidecar from the writer code, the parity proof and a `pack --dry-run` with no finding.
7. Make no accuracy report and no benchmark.
8. The published files are the files that the upstream exporter makes
   ([ADR-6HPC](6HPC-onnx-runtime-in-the-export-environment.md)). The user decides each change to a
   graph, also a change with bit-identical outputs.
9. The EP keys of the fp16 placement check are `cuda` and `trt-rtx`.
10. Nothing lands on `main` without the user.

## Reason

- The rebuild makes each family agree with one guide and one spec.
- The one-to-one head removes the host NMS, so a host needs no NMS parameters.

## Consequences

- The model zoo of skellytracker has no YOLO26 sidecar at the pinned commit. Thus no shipped size
  can go away.

## Evidence

- The guide says not to read the old code. Before the session read that rule, it read `README.md` and
  `pyproject.toml` of `main`. It also read old local ONNX files for questions about the spec. It read
  no old Python file. No decision of this log uses that material as evidence.

## Open work

[open-work.md](../open-work.md)
