# Decision log

This log records the technical decisions of the Ultralytics exporter, with their reasons and evidence. Read this
file and [open-work.md](open-work.md) before you change the export code, the sidecar writer, the parity code, the CI or the agent instructions. The
[Rules](#rules) tell you which entries to read
([ADR-0001](entries/0001-decision-log-agents-md-and-private-data.md)).

Each entry gives the decision, its reason, the evidence (when there is evidence), the alternatives
rejected and a "Not repeated" section for pitfalls already found. When a decision changes, add a new
entry that supersedes the old entry in full. The body of a decided entry changes only by the edits
that the skill [`change-decision-log`](../.agents/skills/change-decision-log/SKILL.md) allows. To write an entry,
load that skill and use [template.md](template.md).

## Index

### Active

These entries are `accepted`.

| # | Decision | Status |
|---|----------|--------|
| [0001](entries/0001-decision-log-agents-md-and-private-data.md) | Decision log and its rules; `AGENTS.md` files hold the instructions; `plans/` is local; no private data | accepted |
| [V1CE](entries/V1CE-scope-pins-and-folders.md) | Scope of the rebuild: YOLO26 detect and pose, five sizes, fp32 and fp16, no upload and no PR; the pair of pins; package name, version and folders | accepted |
| [0D0B](entries/0D0B-kit-version-skipped-units-and-answers.md) | Kit version 1.0.0-alpha.0, the four skipped groups of units and the kit answers | accepted |
| [6HPC](entries/6HPC-onnx-runtime-in-the-export-environment.md) | The upstream exporter makes both precisions; ONNX Runtime is pinned only in `export-env/` | accepted |
| [NA0J](entries/NA0J-source-and-export-settings.md) | Upstream release at least 14 days old; opset 18, `max_det` 300, `min_score` 0.25; the export date stays; checkpoint hashes | accepted |
| [Z5QY](entries/Z5QY-pose-keypoints-are-clamped.md) | The pose sidecar writes `clamp_keypoints: true`, as the upstream predictor clamps | accepted |
| [EFW3](entries/EFW3-sort-the-nodes-of-fp16-files.md) | The exporter sorts the nodes of each fp16 file after the upstream export, and changes nothing else | accepted |
| [RNZ2](entries/RNZ2-fp16-files-keep-the-upstream-decode.md) | The fp16 files keep the float16 decode of the upstream exporter, and one borderline miss of detect m is accepted | accepted |
| [9HHA](entries/9HHA-accepted-precision-of-the-unprojection.md) | The float64 unprojection of skellytracker, against float32 of the upstream, is an accepted near-miss for the two YOLO26 models | accepted |
| [8XSC](entries/8XSC-one-convert-step-for-published-and-user-models.md) | One convert step makes the ONNX files of a published model and of a model that a user trained; only safe loads; the names come from the file | accepted |
| [VV3C](entries/VV3C-freemocap-plugin-for-models-of-users.md) | A FreeMoCap plugin imports the models of users from a file, a folder or an Ultralytics account; it does not keep the key; `plugin/` also pins ONNX Runtime | accepted |
| [W4A2](entries/W4A2-lines-for-the-layout-that-freemocap-knows.md) | A pose model of a user with exactly the points of `COCO17` gets that schema and its lines; other layouts get none; the helper is `freemocap-plugin-kit` | accepted |
| [Q0T3](entries/Q0T3-license-of-the-repository.md) | The license of the repository is `AGPL-3.0-only`; copied files keep their own license | accepted |
| [673S](entries/673S-v2-is-the-default-branch.md) | `v2` is the default branch and the target of PRs; `main` and `yolo26-33-plan` are deleted from GitHub | accepted |
| [28SD](entries/28SD-the-plugin-compares-only-usable-detections.md) | The plugin compares only detections that a pipeline can use; with none, it compares the strongest guesses; the limits stay | accepted |
| [M88H](entries/M88H-the-export-error-of-an-fp32-file-has-a-limit.md) | The parity run fails an fp32 file with an export error above 0.05 pixels or 0.0001 | accepted |
| [GD3E](entries/GD3E-a-model-of-a-user-opens-no-address-and-no-file.md) | A user model can open no address and no file; the plugin uses `freemocap_plugin_kit` | accepted |
| [6A63](entries/6A63-a-checkpoint-gives-only-numbers-and-names.md) | A checkpoint gives only numbers and names; the exporter makes the network new | accepted |
| [S7KX](entries/S7KX-the-plugin-supports-linux.md) | The plugin supports Linux x86-64, and it accepts only known activations | accepted |

### Proposed

These entries wait for a decision of the user. Section is the section or area of the change, or
`none`.

| # | Decision | Section | Status |
|---|----------|---------|--------|

The entries that are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done` are in [historical.md](historical.md).
The entries that are `evidence` are in [evidence.md](evidence.md).

## Open work

The open work is in [open-work.md](open-work.md).

## Rules

<!-- kit:reading-rules -->
- Read the Active entries that apply to your task. Then you do not repeat a settled question. Before
  you make a measurement, scan the rows of `evidence.md` of each log, and read the entries that
  apply. Then you do not repeat a completed measurement. `evidence.md` and its entries are not in
  the read path. Read a Proposed entry only for work in its section, or when a skill
  tells you to. Read an entry of [historical.md](historical.md) only to find the reason for a
  decision.
- A decision that a document or code refers to must be in an entry. "This log" in an older entry or
  in the Rules means all logs.
- Delete an open-work item when the work is done. Put a dated fact in `open-work.md` or in an
  entry, not in `AGENTS.md`.
- Before you add or change an entry, a status or a row of a table, load the skill
  [`change-decision-log`](../.agents/skills/change-decision-log/SKILL.md). It gives the rules for
  each change to a log.
<!-- /kit -->
