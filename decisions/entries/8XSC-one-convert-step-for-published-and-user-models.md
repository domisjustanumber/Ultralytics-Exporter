# 8XSC — One convert step for published models and for models of users

**Status:** accepted, 2026-12-30 (user).

## Decision

1. `convert` of `ultralytics_exporter/export/convert.py` makes the ONNX files of each model: a published
   checkpoint, or a checkpoint that a user trained. It takes a `.pt` file or a training folder, and it
   returns the files and the facts for a sidecar. It writes nothing in the folder of the user.
2. Each checkpoint loads with the safe load of `ultralytics`. When the safe load is off, the step stops.
   A published checkpoint also needs its known SHA-256.
3. The class names, the keypoint names and the picture size of a user model come from its files. In a
   keypoint name, `_` replaces whitespace and `/`, which the spec does not permit. The values of the
   library are in `ultralytics_exporter/sidecar/build.py`. The values of one published model are in its
   family.
4. The step accepts detect and pose models that have a one-to-one head. It refuses each other model
   with a message, also YOLO11 and YOLOv8, which need NMS.
5. The step removes the metadata key `description` from the ONNX files of a user model. It does not
   change the published files ([ADR-6HPC](6HPC-onnx-runtime-in-the-export-environment.md)).
6. The work is on the branch `dom/plugins`, which starts from `v2`.

## Reason

- A converter plugin of FreeMoCap will use this step. Then each published export also tests the plugin.
- A checkpoint is a pickle, and a full load can run code. The file of a user has no known hash.
- `ultralytics` writes the path of the dataset of the user in `description`
  ([`exporter.py:1094-1097`](https://github.com/ultralytics/ultralytics/blob/f6f72e65c430e546eda64f0ba02f9ebfeca89905/ultralytics/engine/exporter.py#L1094-L1097)).
- The sidecar spec has no output kind for the raw head of YOLO11 and YOLOv8.

## Consequences

- `export-env/` is locked to Windows. A plugin for another system needs its own lock and its own check.
- A sidecar has one list of keypoint names. The step refuses a model that gives different names for two classes.

## Evidence

- `tests/check_convert.py` trains YOLO26 detect, YOLOv10 detect and YOLO26 pose models for one epoch on
  made pictures and converts them. It also shows that the safe load refuses a checkpoint that runs code.
- The new step exported the 20 published files again, and the batches 1, 2 and 6 of YOLO26 detect n. Each file has the
  SHA-256 without the date of the earlier export (one run, `ultralytics_exporter/export/hashes.py`). The two sidecars are
  byte-identical.

## Not repeated

- `ultralytics` selects another model class for some file names, for example a name that contains `yoloe`.
  The step gives its copy of the checkpoint a fixed name.
- Without `ULTRALYTICS_SAFE_LOAD`, or with a `torch` older than 2.6, `ultralytics` does a full load and
  gives no message.
