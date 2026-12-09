# Feature version columns rename Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the feature version columns to `step_version_id` / `step_version_name` in the models, the feature step SQL and the scribe, and add `created_date` to `feature_version_lut`.

**Architecture:** The models in `libs/db-plugins-multisurvey` are the record of the schema. The scribe writes `feature` through the `Feature` model, so the model rename and the scribe change land in one task. The feature step talks to `feature_version_lut` with raw SQL in `features/database.py`, which is the second task. The Kafka payload between step and scribe does not change.

**Tech Stack:** Python 3.10, SQLAlchemy models, raw SQL through `sqlalchemy.text`, pytest / unittest.

**Spec:** `docs/superpowers/specs/2026-12-09-feature-step-version-columns-design.md` (PR #656)

## Global Constraints

- Every new or changed line of code carries a `#` comment saying what the line does; every public function and class has a docstring. A `def` / `class` line with a docstring below needs no `#`.
- Python names stay: `get_or_create_version_id`, its arguments `version_name` and `feature_version`, `extractor_version`, the `features_version` payload key and argument.
- Constraint names stay: `pk_feature_version_lut_versionid_sid`, `pk_feature_oid_featureid_band`.
- No SQL migration file is committed. No `updated_date` on `feature_version_lut`.
- Committed test files are read-only, with one exception authorized by Francisco on 2026-12-09: `feature_step/tests/unittest/test_feature_version_lut.py`, column renames only, no change to what it asserts. The golden tests (`test_surveys_golden.py`) are not touched.
- Never commit `poetry.lock`, `ci/utils.py`, or the modified `P4J/` and `mhps/` files in the working tree. Stage files by name.
- Interpreter for every command: `PY=~/.pyenv/versions/feature-step/bin/python`. It resolves `db_plugins` from `libs/db-plugins-multisurvey` in this checkout.
- Green means `$PY .claude/scripts/test_delta.py check feature_step` (run from the repo root) exits 0.

## Review Focus

- A feature row whose `value` is `None` still carries `step_version_id` (the key must not depend on the value). Pinned in Task 1, scribe test 1.
- `features_version` arriving as `6`, `"6"` or `"1.0.0"` gives the same integer as before. Not tested by decision (scribe tests are the minimum; `parse_feature_version` is not edited).
- Any leftover reader of `Feature.version` or of a row key `"version"` in the scribe fails only at runtime. Pinned by the grep step of Task 1.
- Bind parameter names in `database.py` drifting from the dict keys passed to `execute` raises at runtime, not at import. Pinned by the Task 2 tests, which assert SQL text and parameters together.
- `created_date` set by the step instead of the server would stamp the pod's clock. Pinned in Task 2 (the insert names no `created_date`).

---

### Task 1: Models and scribe (criteria 1, 2, 3, 6, 7)

**Files:**
- Modify: `libs/db-plugins-multisurvey/db_plugins/db/sql/models_pipeline.py:1064-1115`
- Modify: `scribe_multisurvey/sql_scribe/sql/command/parser.py:515-523`
- Modify: `scribe_multisurvey/sql_scribe/sql/command/commands.py:496-503`
- Test (create): `feature_step/tests/unittest/test_feature_version_columns.py`
- Test (create): `scribe_multisurvey/tests/unittest/__init__.py` (empty), `scribe_multisurvey/tests/unittest/test_feature_step_version_id.py`

**Interfaces:**
- Produces: `FeatureVersionLut.step_version_id`, `FeatureVersionLut.step_version_name`, `FeatureVersionLut.created_date`, `Feature.step_version_id`; `parse_features` rows keyed `step_version_id`.

- [ ] **Step 1: Write the failing model tests** in `feature_step/tests/unittest/test_feature_version_columns.py`, class `TestModels(unittest.TestCase)`:

```python
def test_feature_version_lut_columns(self):  # criterion 1
    cols = set(FeatureVersionLut.__table__.columns.keys())
    self.assertEqual(cols, {"step_version_id", "step_version_name", "feature_version", "sid", "tid", "created_date"})
    self.assertEqual([c.name for c in FeatureVersionLut.__table__.primary_key.columns], ["step_version_id", "sid"])

def test_created_date_matches_feature_name_lut(self):  # criterion 2
    new, ref = FeatureVersionLut.__table__.c.created_date, FeatureNameLut.__table__.c.created_date
    self.assertIsInstance(new.type, Date)
    self.assertEqual(str(new.server_default.arg), str(ref.server_default.arg))

def test_feature_columns(self):  # criterion 3
    cols = Feature.__table__.columns
    self.assertNotIn("version", cols.keys())
    self.assertIsInstance(cols["step_version_id"].type, SmallInteger)
    self.assertFalse(cols["step_version_id"].nullable)
    self.assertEqual([c.name for c in Feature.__table__.primary_key.columns], ["oid", "sid", "feature_id", "band"])
```

- [ ] **Step 2: Write the two failing scribe tests** in `scribe_multisurvey/tests/unittest/test_feature_step_version_id.py`. `sql_scribe.sql.command.commands` calls `version("scribe-multisurvey")` at import and the package is not installed in this interpreter, so import the scribe modules inside `with mock.patch("importlib.metadata.version", return_value="0.0.0"):` at module top.

```python
PAYLOAD = {"oid": 1, "sid": 1, "features_version": 6, "features": [{"feature_id": 2, "band": 0, "value": None}]}

def test_parse_features_rows_carry_step_version_id(self):  # criterion 6
    (row,) = parse_features(PAYLOAD)
    self.assertEqual(row["step_version_id"], 6)
    self.assertNotIn("version", row)

def test_upsert_updates_step_version_id(self):  # criterion 7
    session = mock.Mock()  # records the statement
    FeatureCommand.db_operation(session, parse_features(PAYLOAD))
    stmt, rows = session.execute.call_args.args
    sql = str(stmt.compile(dialect=postgresql.dialect()))
    self.assertIn("step_version_id = excluded.step_version_id", sql)
    self.assertIn("value = excluded.value", sql)
    self.assertIn("updated_date = now()", sql)
    self.assertEqual(set(rows[0]), {"oid", "sid", "feature_id", "band", "step_version_id", "value"})
```

- [ ] **Step 3: Run both files and see them fail**

Run from `feature_step/`: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=<repo>/alerce_classifiers $PY -m pytest tests/unittest/test_feature_version_columns.py -q`
Run from `scribe_multisurvey/`: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $PY -m pytest tests/unittest -q`
Expected: 3 failures and 2 failures, all on the old column names.

- [ ] **Step 4: Rename in the models.** `FeatureVersionLut`: `version_id` -> `step_version_id`, `version_name` -> `step_version_name`, add `created_date = Column(Date, server_default=func.now())` after `tid`, primary key columns `("step_version_id", "sid")` with the constraint name unchanged. `Feature`: `version` -> `step_version_id`, same type and nullability.

- [ ] **Step 5: Rename in the scribe.** `parser.py`: the row key `"version"` -> `"step_version_id"` (the local variable and `parse_feature_version` stay). `commands.py`: the `set_` entry becomes `"step_version_id": stmt.excluded.step_version_id`.

- [ ] **Step 6: Check nothing else reads the old names**

Run from the repo root: `git grep -n -E "\.version_id|\.version_name|excluded\.version\b|\"version\":" -- scribe_multisurvey/sql_scribe libs/db-plugins-multisurvey/db_plugins`
Expected: no output.

- [ ] **Step 7: Run the tests of Step 3 again, then the baseline check**

Expected: 3 passed, 2 passed, and `$PY .claude/scripts/test_delta.py check feature_step` exits 0.

- [ ] **Step 8: Commit**

```bash
git add libs/db-plugins-multisurvey/db_plugins/db/sql/models_pipeline.py scribe_multisurvey/sql_scribe/sql/command/parser.py scribe_multisurvey/sql_scribe/sql/command/commands.py scribe_multisurvey/tests/unittest feature_step/tests/unittest/test_feature_version_columns.py
git commit -m "refactor(db-plugins,scribe): step_version_id columns in feature tables, created_date in feature_version_lut"
```

### Task 2: Feature step SQL (criteria 4, 5, 8)

**Files:**
- Modify: `feature_step/features/database.py:117-157`
- Modify (authorized, renames only): `feature_step/tests/unittest/test_feature_version_lut.py`
- Test (extend): `feature_step/tests/unittest/test_feature_version_columns.py`

**Interfaces:**
- Consumes: nothing from Task 1 at runtime (raw SQL).
- Produces: `get_or_create_version_id(db_sql, schema, version_name, feature_version, sid, tid, logger=None) -> int`, signature unchanged.

- [ ] **Step 1: Write the failing tests**, class `TestVersionSql(unittest.TestCase)` in `test_feature_version_columns.py`. Use a fake session that records `(str(statement), params)` per `execute` and returns scripted rows, the same shape as `FakeSession` in `test_feature_version_lut.py` (write it in the new file, do not import it). Exact statements for schema `multisurvey`:

```python
SELECT_SQL = "SELECT step_version_id FROM multisurvey.feature_version_lut WHERE step_version_name = :step_version_name AND feature_version = :feature_version AND sid = :sid AND tid = :tid"
MAX_SQL = "SELECT COALESCE(MAX(step_version_id), 0) FROM multisurvey.feature_version_lut WHERE sid = :sid AND tid = :tid"
INSERT_SQL = "INSERT INTO multisurvey.feature_version_lut (step_version_id, step_version_name, feature_version, sid, tid) VALUES (:step_version_id, :step_version_name, :feature_version, :sid, :tid)"
```

  - `test_existing_row_returns_its_id` (criteria 4, 5): select finds `6` -> returns `6`; one statement run, equal to `SELECT_SQL`, params `{"step_version_name": "27.10.0", "feature_version": "1.1.0", "sid": 1, "tid": 1}`.
  - `test_missing_row_inserts_max_plus_one` (criteria 4, 5): select finds nothing, max returns `6` -> returns `7`; statements equal `[SELECT_SQL, MAX_SQL, INSERT_SQL]`; insert params `{"step_version_id": 7, "step_version_name": "27.10.0", "feature_version": "1.1.0", "sid": 1, "tid": 1}`.
  - `test_no_old_column_names_and_no_created_date` (criterion 4): for every recorded statement, `re.search(r"(?<!step_)version_(id|name)", sql)` is `None` and `"created_date"` is not in it.
  - `test_log_lines_name_the_new_columns`: with a `mock.Mock()` logger, the found case logs `"Found existing step_version_id 6 for step_version_name '27.10.0', feature_version '1.1.0', sid=1, tid=1"` and the created case logs `"Created new step_version_id 7 for step_version_name '27.10.0', feature_version '1.1.0', sid=1, tid=1"`.

- [ ] **Step 2: Run and see them fail**

Run from `feature_step/`: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=<repo>/alerce_classifiers $PY -m pytest tests/unittest/test_feature_version_columns.py -q`
Expected: the 4 new tests fail on the SQL text; the 3 model tests pass.

- [ ] **Step 3: Rename in `database.py`.** Column names and bind parameter names in the three statements become the ones above; the dict keys passed to `execute` follow the bind names; the two log lines take the wording above. Function name, arguments, docstring meaning, id arithmetic and error handling stay.

- [ ] **Step 4: Update `test_feature_version_lut.py`.** Replace the old column and bind names in `SELECT_SQL`, `MAX_SQL`, `INSERT_SQL`, in the expected parameter dicts and in any model-column assertion, with the new names. No assertion is added, removed or weakened.

- [ ] **Step 5: Run the whole unit suite against the baseline** (criterion 8: the golden tests pass untouched)

Run from the repo root: `$PY .claude/scripts/test_delta.py check feature_step`
Expected: exit 0. `git diff --stat origin/refactor/feature-step-surveys...HEAD -- feature_step/tests/unittest/test_surveys_golden.py` prints nothing.

- [ ] **Step 6: Commit**

```bash
git add feature_step/features/database.py feature_step/tests/unittest/test_feature_version_lut.py feature_step/tests/unittest/test_feature_version_columns.py
git commit -m "refactor(feature_step): feature_version_lut SQL uses step_version_id and step_version_name"
```
