# 28SD — The plugin compares only the detections that a pipeline can use

**Status:** accepted, 2026-12-30 (agent; the user did not decide it).

## Decision

1. The comparison of [ADR-VV3C](VV3C-freemocap-plugin-for-models-of-users.md) uses the strongest detections of
   `ultralytics` with a score of `MIN_SCORE` or more, at most 10. When the picture has none, it uses the 10 strongest
   guesses, as before.
2. `LIMITS` does not change. Each keypoint of a compared detection counts, also one with a low score.

## Reason

- The comparison took 10 detections with each score. In a portrait of one person, the person was in agreement, but a
  guess with a score of 0.002 was 2.7 pixels away in the fp16 file. So the import had no fp16 file.
- A pipeline drops each detection below `MIN_SCORE`. Such a guess tells nothing about the results that a user gets.

## Consequences

- In a picture where the model finds nothing, a guess can still remove the fp16 file. The screen then tells the user that
  the plugin compared guesses.

## Evidence

- The portrait, YOLO26 pose n, fp16, CPU, one run: the person has a score of 0.93, and its box and each of its 17 points
  are within 0.27 pixels. The points with a score below 0.25 are part of this. The picture is not in the repository.
- Published models, one run of `decisions/scripts/vv3c_compare_limits.py` with this change: the largest differences are
  0.0003 pixels for fp32, and 0.34 pixels and 0.0008 in the score for fp16. The entry VV3C has the values before it.
- `tests/test_convert.py` tests the choice of the detections.
