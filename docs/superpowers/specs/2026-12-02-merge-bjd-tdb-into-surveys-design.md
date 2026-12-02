# Merge PR #653 (BJD_TDB at mid-exposure) into the feature step refactor

## Goal

`refactor/feature-step-surveys` carries the whole change of PR #653
(`fix/lc-classifier-bjd-tdb`), merged with its history. The one conflict is
`feature_step/features/utils/parsers.py`: the refactor deleted it and #653 adds
`exptime` to it. The file stays deleted and the two edits go where its code now
lives, `feature_step/features/surveys/ztf/astro_object.py`.

## Non-goals

1. No change to what #653 does: its `lc_classifier` code and its tests are taken as
   they are.
2. No change to the refactor beyond the two `exptime` edits.
3. LSST parsing is not touched (#653 does not change it).
4. No version bump, no image.

## Acceptance criteria

1. `origin/fix/lc-classifier-bjd-tdb` is an ancestor of the branch (a merge commit,
   not a copy of the diff).
2. `feature_step/features/utils/parsers.py` does not exist.
3. `detections_to_astro_object` of `features/surveys/ztf/astro_object.py` has
   `"exptime"` in its `detection_keys`, after `"forced"`, and coerces the column to
   float after the frame is built (`NaN` where the epoch has none).
4. `test_exptime_reaches_the_astro_object` of #653 passes, unedited.
5. Every test that passes on `refactor/feature-step-surveys` passes here, the golden
   tests included, unless #653 itself changes its result; any such test is listed in
   the PR.

## Done looks like

```bash
~/.pyenv/versions/feature-step/bin/python .claude/scripts/test_delta.py check feature_step
~/.pyenv/versions/feature-step/bin/python .claude/scripts/test_delta.py check lc_classifier
```

both exit 0 (no failure outside the baselines).

## Branch and PR

`merge/bjd-tdb-into-feature-step-surveys`, cut from `refactor/feature-step-surveys`.
Draft PR against that branch.
