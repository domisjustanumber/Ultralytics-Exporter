# Q0T3 — The license of the repository is AGPL-3.0

**Status:** accepted, 2026-12-30 (user).

## Decision

1. The license of the code of this repository is `AGPL-3.0-only`. `LICENSE` has the text, and `pyproject.toml` names it.
2. A copied file from another project keeps its own license, for example the skills in `.agents/skills/`.
3. `plugin/LICENSE` stays, because the zip of the plugin contains it.

## Reason

- The repository will become public, and without a license no other person may use the code.
- The export and the plugin import `ultralytics`, which has the license AGPL-3.0. The plugin has this license already
  ([ADR-VV3C](VV3C-freemocap-plugin-for-models-of-users.md)).

## Consequences

- GitHub shows the license of the default branch only. So it shows this license after this change is on that branch.
