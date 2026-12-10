import unittest  # test framework
from unittest import mock  # patch the package metadata lookup and the session

from sqlalchemy.dialects import postgresql  # dialect used to render the upsert

# commands.py reads the scribe package version at import and the package is not installed here
with mock.patch("importlib.metadata.version", return_value="0.0.0"):  # patch the lookup around the imports
    from sql_scribe.sql.command.commands import FeatureCommand  # command under test
    from sql_scribe.sql.command.parser import parse_features  # parser under test

PAYLOAD = {"oid": 1, "sid": 1, "features_version": 6, "features": [{"feature_id": 2, "band": 0, "value": None}]}  # one message with a single feature


class TestFeatureStepVersionId(unittest.TestCase):
    """Checks that the scribe writes the feature version as step_version_id."""

    def test_parse_features_rows_carry_step_version_id(self):
        """parse_features keys the version as step_version_id and drops the old key (criterion 6)."""
        (row,) = parse_features(PAYLOAD)  # the single row of the payload
        self.assertEqual(row["step_version_id"], 6)  # the version is keyed with the new name
        self.assertNotIn("version", row)  # the old key is gone

    def test_upsert_updates_step_version_id(self):
        """The feature upsert updates step_version_id on conflict and writes the renamed row keys (criterion 7)."""
        session = mock.Mock()  # records the statement
        FeatureCommand.db_operation(session, parse_features(PAYLOAD))  # run the command on the parsed rows
        stmt, rows = session.execute.call_args.args  # statement and rows passed to the session
        sql = str(stmt.compile(dialect=postgresql.dialect()))  # render the statement as postgres would
        self.assertIn("step_version_id = excluded.step_version_id", sql)  # the version column is updated
        self.assertIn("value = excluded.value", sql)  # value is updated
        self.assertIn("updated_date = now()", sql)  # updated_date is refreshed
        self.assertEqual(set(rows[0]), {"oid", "sid", "feature_id", "band", "step_version_id", "value"})  # mjd is stripped, the rest is written
