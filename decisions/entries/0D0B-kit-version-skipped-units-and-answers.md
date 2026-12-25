# 0D0B — Kit version, skipped units and kit answers

**Status:** accepted, 2026-12-25 (user; relayed by the coordinator session).

## Decision

1. The repository takes the kit version 1.0.0-alpha.0 at commit
   `c80a930d81ac889cecc205420ace5f9d39b7f956`
   ([kit README](https://github.com/domisjustanumber/project/blob/c80a930d81ac889cecc205420ace5f9d39b7f956/repo-kit/README.md)).
2. It skips four groups of units: the other systems, the tree rule of certify, the UI style, and the
   versions and releases. `skip` of `kit.toml` lists each unit ID. `tools/release.py` and its test stay,
   because a commit hook runs the check.
3. The answers to the kit questions are the proposed answers of
   [kit values](https://github.com/domisjustanumber/skellyspecs/blob/3d4fa6a97fed37bb2ad4e937dc3db4700326ac21/exporter-guide/scaffold/kit-values.md#questions-of-the-kit).
   PRs target `main`. The only module is `research/`. There is no other normative document.
4. The allowlist of email addresses is empty.
5. `target_branch` of `kit.toml` is `v2` until the branch lands.

## Reason

- The exporter has no self-test, no UI and no release in the freemocap organization.

## Consequences

- The coordinator session also relayed a permission to push the work branch without a question each
  time. `AGENTS.md` keeps the stricter kit rule until the user confirms the permission in a session
  of this repository.

## Not repeated

- Do not delete `CERTIFY_REPO` from `kit.toml`. The page `kit-values.md` says that only skipped units use
  it. The block `file-formats` of `AGENTS.md` also uses it, and this repository takes that block. This
  is a gap of the guide.
