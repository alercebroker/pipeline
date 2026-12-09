# Feature tables: `step_version_id` / `step_version_name` columns and `created_date`

## Goal

Make the feature tables name their version columns the way the classifier tables do, as agreed with
Alejandra on 2026-11-17, and record when each version row was created.

| table | today | after |
|---|---|---|
| `feature_version_lut` | `version_id` | `step_version_id` |
| `feature_version_lut` | `version_name` | `step_version_name` |
| `feature_version_lut` | `feature_version` | unchanged |
| `feature_version_lut` | `sid`, `tid` | unchanged |
| `feature_version_lut` | (none) | `created_date` |
| `feature` | `version` | `step_version_id` |
| `feature_name_lut` | | unchanged |

The branch starts from `refactor/feature-step-surveys` and its PR targets `multisurvey`, so it is ready to
merge right after #646.

## Non-goals

- No change to the Kafka payload: the step keeps sending `features_version`, the scribe keeps reading it.
- No change to how the id is chosen (`MAX + 1` per `sid`, `tid`) or to `FEATURE_VERSION` handling.
- No `updated_date` on `feature_version_lut`.
- The migration SQL is not committed: it runs once, and the models are the versioned record of the schema.
  Francisco gets it at deploy time and runs it on db1.
- Building images and deploying: those happen after the merge, by Francisco.
- The TAP schema (Ignacio) and any offline script outside this repo's tracked code that reads `feature.version`.
- Feature values, feature names and `feature_name_lut`.

## Acceptance criteria

1. `FeatureVersionLut` in `libs/db-plugins-multisurvey/db_plugins/db/sql/models_pipeline.py` has the columns
   `step_version_id`, `step_version_name`, `feature_version`, `sid`, `tid`, `created_date`, and no `version_id`
   or `version_name`. Its primary key is (`step_version_id`, `sid`).
2. `created_date` is `Column(Date, server_default=func.now())`, the same as `FeatureNameLut.created_date`.
3. `Feature` in the same file has `step_version_id` (`SmallInteger`, not null) and no `version`. Its primary
   key is unchanged.
4. Every SQL statement in `feature_step/features/database.py` that touches `feature_version_lut` uses
   `step_version_id` and `step_version_name`; none contains a bare `version_id` or `version_name` column. The
   insert does not set `created_date` (the server default fills it).
5. `get_or_create_version_id` returns the same id as before for the same table contents: the existing id when
   the (`step_version_name`, `feature_version`, `sid`, `tid`) row exists, otherwise `MAX(step_version_id) + 1`
   for that `sid`, `tid`.
6. `parse_features` in `scribe_multisurvey/sql_scribe/sql/command/parser.py` returns rows with the key
   `step_version_id` and without the key `version`. The value is the same integer as before.
7. The feature upsert in `scribe_multisurvey/sql_scribe/sql/command/commands.py` updates `step_version_id`
   from the excluded row on conflict, together with `value` and `updated_date` as today.
8. The Kafka payload produced by the ZTF and LSST surveys of the step is byte-identical to the one before this
   change for the same input (the existing golden tests stay green untouched).

## Done looks like

```bash
~/.pyenv/versions/feature-step/bin/python .claude/scripts/test_delta.py check feature_step
```

exits 0, and the new unit tests for criteria 1-7 pass.

## Decisions

- **Existing rows get the migration day as `created_date`** (Francisco, 2026-12-09): the column is added with
  `DEFAULT now()`, so no row is NULL.
- **Scribe tests are the minimum** (Francisco, 2026-12-09): one new unit test file under
  `scribe_multisurvey/tests/unittest/` with two tests, one for criterion 6 and one for criterion 7. No other
  scribe test is added and the existing integration tests are not touched. The interpreter to run it is
  settled in the plan.

## Calls I made (change any of them)

- **Constraint names stay** (`pk_feature_version_lut_versionid_sid`, `pk_feature_oid_featureid_band`): the
  scribe upsert targets the second one by name, and a rename buys nothing.
- **Python names stay** (`get_or_create_version_id`, `extractor_version`, the `features_version` argument).
  Only column names and the two log lines that print them change (`Found existing step_version_id ...`).

## Needs your yes

Two committed test files pin the old column names and will fail after the rename:
`feature_step/tests/unittest/test_feature_version_lut.py` (27 mentions) and
`feature_step/tests/unittest/test_surveys_step.py` (4 mentions). Committed tests are read-only for me, so I
need your authorization to rename the columns in them, with no change to what they assert.

## Deploy note (not part of the PR)

The step, the scribe and the db1 rename have to switch together: stop the two feature steps and the scribe,
run the SQL, start the new images. The step writes only `feature_version_lut` and the scribe writes only
`feature`, and the payload between them does not change. Any other schema a new scribe image points at
(`multisurvey_testing`) needs the same `feature` rename first. Afterwards: tell Ignacio (TAP schema) and post
in the channel.
