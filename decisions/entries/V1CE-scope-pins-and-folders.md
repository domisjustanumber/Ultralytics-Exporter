# V1CE — Scope, pins and folders of the rebuild

**Status:** accepted, 2026-12-25 (user; the coordinator session relayed the scope, items 5 to 8 and
the pins).

This entry replaces [ADR-KR91](KR91-scope-of-the-rebuild.md) and
[ADR-7K2P](7K2P-skellytracker-dependency-and-folders.md). Only the rule of the pins changes.

## Decision

1. This branch, `v2`, builds the exporter again, with no history, to the
   [exporter guide](https://github.com/domisjustanumber/skellyspecs/blob/313f98a30b2fea4b851b7b2a3ac95fb20c15a31d/exporter-guide/README.md).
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
11. **Pins.** A pair of commits, one of `skellyspecs` and one of skellytracker, comes from the coordinator
    session. `pyproject.toml` holds the skellytracker commit. The section "Sidecars" of `AGENTS.md` holds
    the `skellyspecs` commit. A commit that takes a new pair cites this entry and needs no new entry.
12. Take a new pair only between two runs, not in a run. `[tool.skellyspecs]` of the skellytracker commit
    must name the `skellyspecs` commit of the pair. Each record of a family names the pair that made it.
    When the pair changes, make each parity run and each check of an earlier family again.
13. The package is `ultralytics-exporter`. This name is the `source.name` of each sidecar. The version
    starts at 0.2.0, above the version 0.1.0 of `main`.
14. Each direct dependency has an exact pin. Each package that skellytracker also locks has the version
    of the `uv.lock` of the skellytracker commit.
15. The folders are `ultralytics_exporter/` (with `families/<family>/`, `export/`, `sidecar/` and
    `parity/`), `tests/`, `exports/`, `export-env/` for the environment of the upstream library, and
    `payloads/<bundle>/` for the payload drafts. Scratch output goes in `temp/`. Make a folder when its
    first file exists.

## Reason

- The rebuild makes each family agree with one guide and one spec.
- The one-to-one head removes the host NMS, so a host needs no NMS parameters.
- One pair for a run gives each record of the run the same host.
- A different version of `onnx` or `protobuf` can write a different ONNX file.
- The detect family can use the first pair now. The pose family waits for a pair with
  `clamp_keypoints` ([ADR-Z5QY](Z5QY-pose-keypoints-are-clamped.md)).

## Evidence

- The first pair is `skellyspecs` `313f98a30b2fea4b851b7b2a3ac95fb20c15a31d` and skellytracker
  `9c11ab838c7c5e075e475645b625a37ff889d86c`. Its `exporter-guide/` and its `uv.lock` are the same as in the pair
  that phase 1 used. Its model zoo has no YOLO26 sidecar, so no shipped size can go away.
- The guide says not to read the old code. Before the session read that rule, it read `README.md` and
  `pyproject.toml` of `main`. It also read old local ONNX files for questions about the spec. It read
  no old Python file. No decision of this log uses that material as evidence.

## Not repeated

- A new `uv lock` with no old lock takes newer versions of 12 indirect packages. After a relock,
  compare the versions with the `uv.lock` of skellytracker.
