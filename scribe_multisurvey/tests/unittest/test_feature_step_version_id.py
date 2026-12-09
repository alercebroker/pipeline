import unittest  # test framework
from unittest import mock  # patch the package metadata lookup and the session

from sqlalchemy.dialects import postgresql  # dialect used to render the upsert

# commands.py reads the scribe package version at import and the package is not installed here
with mock.patch("importlib.metadata.version", return_value="0.0.0"):
    from sql_scribe.sql.command.commands import FeatureCommand  # command under test
    from sql_scribe.sql.command.parser import parse_features  # parser under test

# one feature message with a single feature
PAYLOAD = {"oid": 1, "sid": 1, "features_version": 6, "features": [{"feature_id": 2, "band": 0, "value": None}]}


class TestFeatureStepVersionId(unittest.TestCase):
    """Checks that the scribe writes the feature version as step_version_id."""

    def test_parse_features_rows_carry_step_version_id(self):  # criterion 6
        # the single row of the payload
        (row,) = parse_features(PAYLOAD)
        # the version is keyed with the new name
        self.assertEqual(row["step_version_id"], 6)
        # the old key is gone
        self.assertNotIn("version", row)

    def test_upsert_updates_step_version_id(self):  # criterion 7
        session = mock.Mock()  # records the statement
        # run the command on the parsed rows
        FeatureCommand.db_operation(session, parse_features(PAYLOAD))
        # statement and rows passed to the session
        stmt, rows = session.execute.call_args.args
        # render the statement as postgres would
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        # the conflict update sets the three columns
        self.assertIn("step_version_id = excluded.step_version_id", sql)
        self.assertIn("value = excluded.value", sql)
        self.assertIn("updated_date = now()", sql)
        # mjd is stripped, the rest is written
        self.assertEqual(set(rows[0]), {"oid", "sid", "feature_id", "band", "step_version_id", "value"})
