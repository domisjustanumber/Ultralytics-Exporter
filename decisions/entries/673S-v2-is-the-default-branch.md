# 673S — `v2` is the default branch, and the old branches leave GitHub

**Status:** accepted, 2026-12-30 (user).

## Decision

1. `v2` is the default branch on GitHub, and PRs target it. This replaces the target `main` in decision 3 of
   [ADR-0D0B](0D0B-kit-version-skipped-units-and-answers.md).
2. The branches `main` and `yolo26-33-plan`, with the old code, are deleted from GitHub. The user keeps a copy of both.
   Do not push them again.

## Reason

- The repository will become public. The old branches have private data of the user in their history.
- `v2` shares no history with the old branches, so the data is not in its history.

## Consequences

- GitHub can still show a commit of a deleted branch to a person who knows its ID.
