# 6HPC — Ultralytics makes both precisions, with its own ONNX Runtime

**Status:** accepted, 2026-12-25 (user).

## Decision

1. The exporter of `ultralytics` makes each fp32 file and each fp16 file, with the tools that it uses.
   This repository does not convert a file to fp16 itself.
2. The project in `export-env/` pins one `onnxruntime` version. It is there only for the export of the
   upstream library.
3. The root project declares no `onnxruntime*` package.
4. No host check, no parity run and no placement check runs in the export environment.
5. Each batch 3 file must load in the ONNX Runtime of skellytracker. The `batch` check shows this.

## Reason

- The user wants the published models to be the models that the upstream library makes.
- The fp16 export of the upstream library imports `onnxruntime.transformers.float16`
  ([`exporter.py:1338-1352`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1338-L1352)).
- The upstream library also asks for `onnxruntime` in its fp32 export, because `simplify` is on by default
  ([`exporter.py:1247-1255`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1247-L1255)).
- The guide says that the exporter has no `onnxruntime*` dependency
  ([Environment](https://github.com/domisjustanumber/skellyspecs/blob/3d4fa6a97fed37bb2ad4e937dc3db4700326ac21/exporter-guide/features/environment.md)).
  It does not say if the rule applies to a second environment. This is a gap of the guide.

## Alternatives rejected

- Export fp32 with the upstream library, and make fp16 with the ONNX Runtime of skellytracker. It has
  the same converter, and one version is less work. But the fp16 file is then not a file of the
  upstream exporter.
