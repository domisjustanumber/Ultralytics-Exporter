# 6HPC — ONNX Runtime in the export environment

**Status:** proposed, 2026-12-25 (coordinator session; it waits for the user).

## Decision

1. The project in `export-env/` can pin one `onnxruntime` version. It is a dependency of the fp16
   export of the upstream library, and it has no other use.
2. The root project declares no `onnxruntime*` package.
3. No host check, no parity run and no placement check runs in the export environment.
4. Each batch 3 file must load in the ONNX Runtime of skellytracker. The `batch` check shows this.

## Reason

- The fp16 export of the upstream library imports `onnxruntime.transformers.float16`
  ([`exporter.py:1380-1389`](https://github.com/ultralytics/ultralytics/blob/d7226080395a72b10f3339a836d7ed26cb07f537/ultralytics/engine/exporter.py#L1380-L1389)).
- The guide says that the exporter has no `onnxruntime*` dependency
  ([Environment](https://github.com/domisjustanumber/skellyspecs/blob/3d4fa6a97fed37bb2ad4e937dc3db4700326ac21/exporter-guide/features/environment.md)).
  It does not say if the rule applies to a second environment. This is a gap of the guide.

## Open work

[open-work.md](../open-work.md)
