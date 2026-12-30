# VV3C — A FreeMoCap plugin for the models of users, with online accounts

**Status:** accepted, 2026-12-30 (user).

## Decision

1. `plugin/` holds a converter plugin of FreeMoCap with the name `ultralytics`. It uses the convert step of
   [ADR-8XSC](8XSC-one-convert-step-for-published-and-user-models.md). `tools/build_plugin.py` makes its zip.
2. The user gives a training folder, a `.pt` file, or the API key of an account of Ultralytics Platform.
3. The plugin reaches an account only with `ultralytics-platform`, the client that Ultralytics publishes. It only reads:
   the account, the projects, the models and the files of one model.
4. The plugin does not keep the key. It never writes the key or the signed download address in the log. The screen tells
   the user to make a key only for FreeMoCap.
5. A checkpoint of an account gets the same safe load as each other checkpoint of a user.
6. The plugin has its own lock, with the versions of `export-env/`. So `plugin/` is the second place that pins
   `onnxruntime`. The rule of [ADR-6HPC](6HPC-onnx-runtime-in-the-export-environment.md) for the root project stays.
7. The plugin writes the license AGPL-3.0 in each model and tells the user. It gives no choice.
8. A pose model gets a pipeline for one subject. A detect model can replace the one box detector of a copy of an
   installed pipeline.
9. Before the import, the plugin compares one picture in ultralytics and in each ONNX file. `LIMITS` of
   `ultralytics_exporter/export/compare.py` holds the limits. An fp32 file above its limit stops the import. An fp16 file
   above its limit is left out.
10. The plugin runs only on Windows. Nothing is published.

## Reason

- The user wants the accounts in the first version.
- The terms of Ultralytics forbid access of a third party with the credentials of a user, and automated access with no
  permission. They do not name API keys [@ultralytics-terms]. Ultralytics documents the keys and the download of model
  files for programs [@ultralytics-platform-api]. The use of its own client, with a key that stays on the computer of the
  user, is our reading of what the terms permit. Ultralytics did not confirm it.

## Consequences

- A user gives the key again for each import.
- The list of an account holds at most 500 projects and 100 models of one project. The API has no second page.
- A plugin for another system needs its own lock entries and its own check.

## Evidence

- `tests/check_plugin.py` runs the plugin from its zip in the test host of FreeMoCap, with the checks of skellytracker. It
  covers a folder, a file, an account, keypoints with no names, a taken name and a refused model. The account is a server
  on the same computer.
- Published models, 2 pictures of ultralytics, CPU, one run of `decisions/scripts/vv3c_compare_limits.py`: YOLO26 detect n
  and m, and YOLO26 pose n. The largest differences are 0.0003 pixels and 0.0001 in the score for fp32, and 0.96 pixels
  and 0.0041 for fp16. The limits are 0.05 pixels and 0.001 for fp32, and 2 pixels and 0.01 for fp16.
- Not tested: a real account, and a model that a user trained for real work.
