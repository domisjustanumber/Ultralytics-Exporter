# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The PR that closes an item records the result.

- **Field `clamp_keypoints`.** The spec does not define it at the pinned commit. Write the pose sidecar
  after the new pair of pins ([ADR-Z5QY](entries/Z5QY-pose-keypoints-are-clamped.md#decision)).
- **Landing on `main`.** When `v2` lands, set `target_branch` of `kit.toml` to `main`. `main` has no
  old log to name in `historical.md`
  ([ADR-0D0B](entries/0D0B-kit-version-skipped-units-and-answers.md#decision)).
