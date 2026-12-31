# S7KX — The plugin supports Linux x86-64, and it accepts only known activations

**Status:** accepted, 2026-12-30 (agent, with the session that makes the plugin releases). It replaces item 7 of
[ADR-GD3E](GD3E-a-model-of-a-user-opens-no-address-and-no-file.md) and adds to
[ADR-6A63](6A63-a-checkpoint-gives-only-numbers-and-names.md).

## Decision

1. `systems` of the plugin is Windows x86-64 and Linux x86-64. A system goes there after an import from the zip passes on it. The
   lock also covers macOS arm64, which is not in `systems`.
2. The layer list of a checkpoint can name an activation. The exporter accepts only the values of `ACTIVATIONS` in
   `ultralytics_exporter/export/checkpoint.py`, and it refuses each other value.

## Reason

- Older releases of ultralytics run the text of the activation as code. The pinned release does not, but a list does not depend on
  the release.
- The exporter does not ignore the value: a model that was trained with ReLU would get SiLU, and the weights would fit.

## Evidence

- The release session installed the zip of commit 40f010e in an Ubuntu 24.04 container on x86-64, and it imported one pose model
  from a `.pt` file, with the checks of skellytracker. The largest difference from the original was 0.0002 px for fp32 and 0.27 px
  for fp16. The installation has 1560 MB. On Windows 11 it has 1100 MB.
- `tests/check_convert.py` has a file with code in the activation (refused, nothing ran), and a model with ReLU, which keeps ReLU.
- Not tested on Linux: a detect model, a training folder, an account and `tests/check_plugin.py`.
