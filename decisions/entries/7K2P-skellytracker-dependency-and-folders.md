# 7K2P — skellytracker dependency and folder names

**Status:** superseded by [V1CE](V1CE-scope-pins-and-folders.md), 2026-12-25.

## Decision

1. The exporter takes skellytracker from GitHub at commit
   `76a96fe17732ebdcd45836c2fee7b4e7a1da25d6`. The pin does not change during the pass.
2. The package is `ultralytics-exporter`. This name is the `source.name` of each sidecar. The version
   starts at 0.2.0, above the version 0.1.0 of `main`.
3. Each direct dependency has an exact pin. Each package that skellytracker also locks has the version
   of its [`uv.lock`](https://github.com/domisjustanumber/skellytracker/blob/76a96fe17732ebdcd45836c2fee7b4e7a1da25d6/uv.lock).
4. The folders are `ultralytics_exporter/` (with `families/<family>/`, `export/`, `sidecar/` and
   `parity/`), `tests/`, `exports/`, `export-env/` for the environment of the upstream library, and
   `payloads/<bundle>/` for the payload drafts. Scratch output goes in `temp/`.
5. Make a folder when its first file exists.

## Reason

- One commit for the package gives each record of the pass the same host.
- A different version of `onnx` or `protobuf` can write a different ONNX file.

## Evidence

- `uv.lock` gives skellytracker at the pinned commit, and `import skellytracker` works on
  Python 3.13.18 on Windows (uv 0.13.7).
- `[tool.skellyspecs]` of skellytracker pins `skellyspecs` at
  `67da0589c3296ec84f48f650d6b575bc3cdbe409`. `git diff` from that commit to the commit of
  [ADR-KR91](KR91-scope-of-the-rebuild.md) lists no file of `model-sidecars/`.

## Not repeated

- A new `uv lock` with no old lock takes newer versions of 12 indirect packages. After a relock,
  compare the versions with the `uv.lock` of skellytracker.
