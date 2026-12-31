# W4A2 — The plugin gives lines to a pose model with the points of COCO17

**Status:** accepted, 2026-12-30 (user; relayed by the session that plans the plugins).

## Decision

1. A pose model of a user with the 17 points of the landmark schema `COCO17` of skellytracker, with the same names in the
   same order, gets that schema and the skeleton of our YOLO26 pose sidecar.
2. Each other model keeps its own landmark schema and gets no lines
   ([ADR-VV3C](VV3C-freemocap-plugin-for-models-of-users.md)).
3. The plugin uses the helper package of FreeMoCap with its new name, `freemocap-plugin-kit`. The interface is the same.

## Reason

- `ultralytics` keeps the names of the points in a model, and no lines between them. So the lines must come from a layout
  that FreeMoCap knows.
- With `COCO17`, the model also gets the canonical mapping of skellytracker.
- Points with the same names in another order are a different output, so the match is exact.

## Consequences

- A model with 17 body points and only numbers as names gets the lines when the user types these names.
- Other layouts of skellytracker, for example `Halpe26`, stay without lines until the user decides about them.

## Evidence

- `tests/test_plugin.py` compares the point list with the schema file of skellytracker, and tests the three cases.
