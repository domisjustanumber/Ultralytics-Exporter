# NA0J — Source and export settings

**Status:** accepted, 2026-12-25 (user; relayed by the coordinator session).

## Decision

1. Pin the newest release of `ultralytics` that is at least 14 days old. On 2026-12-25 this is 8.4.234
   of 2026-12-11. `exclude-newer` in `export-env/pyproject.toml` applies the same age to each package
   of PyPI in that environment.
2. Keep the opset that the upstream exporter selects, 18.
3. Keep the metadata `date` that the upstream exporter writes. It is the one known difference between
   two exports of a model. The determinism check compares the graph, the weights and each other
   metadata key.
4. `min_score` of each sidecar is 0.25, the default `conf` of the upstream `predict`.
5. Give `max_det=300` and `nms=False` to each export. The upstream default of `max_det` is 1000.
   `nms=False` selects the one-to-one head.
6. Use the local copy of a checkpoint only when its SHA-256 is the value below. Else, get the file from
   the release `v8.4.0` of `ultralytics/assets`.

## Reason

- An older release had time to show its defects.
- The upstream code says that opset 19 and higher make the CUDA provider run some nodes on the CPU
  ([`engine.py`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/utils/export/engine.py)).
- A file without its `date` is not the file that the upstream exporter makes
  ([ADR-6HPC](6HPC-onnx-runtime-in-the-export-environment.md)).

## Evidence

- The defaults of `conf` and `max_det` are in [`default.yaml:55-57`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/cfg/default.yaml#L55-L57).
- `nms=False` sets `end2end` ([`exporter.py:820-823`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L820-L823)).
- `date` is in [`exporter.py:1099`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1099).
- On 2026-12-25, the SHA-256 of each local checkpoint was the digest that the GitHub API gives for the
  file of the release:

| Checkpoint | SHA-256 |
|---|---|
| `yolo26l-pose.pt` | `ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf` |
| `yolo26l.pt` | `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26` |
| `yolo26m-pose.pt` | `2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4` |
| `yolo26m.pt` | `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7` |
| `yolo26n-pose.pt` | `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9` |
| `yolo26n.pt` | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| `yolo26s-pose.pt` | `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` |
| `yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| `yolo26x-pose.pt` | `08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d` |
| `yolo26x.pt` | `9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92` |
