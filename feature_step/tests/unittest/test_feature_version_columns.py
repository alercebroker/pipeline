import re  # search the old column names in the sql text
import unittest  # test framework
from contextlib import contextmanager  # build the session context manager of the fake db
from unittest import mock  # logger double

from features.database import get_or_create_version_id  # function under test
from db_plugins.db.sql.models_pipeline import (  # models under test
    Feature,  # feature table model
    FeatureNameLut,  # reference lookup model
    FeatureVersionLut,  # lookup model under test
)  # end of the model imports
from sqlalchemy import Date, SmallInteger  # column types to assert


class TestModels(unittest.TestCase):
    """Checks the version columns of the feature tables in the SQLAlchemy models."""

    def test_feature_version_lut_columns(self):
        """FeatureVersionLut has the renamed columns plus created_date and the renamed key (criterion 1)."""
        cols = set(FeatureVersionLut.__table__.columns.keys())  # column names of the lookup table
        self.assertEqual(  # the renamed columns plus created_date must be exactly the table columns
            cols,  # actual columns
            {"step_version_id", "step_version_name", "feature_version", "sid", "tid", "created_date"},  # expected columns
        )  # end of the column assertion
        self.assertEqual(  # the primary key follows the rename
            [c.name for c in FeatureVersionLut.__table__.primary_key.columns],  # actual key columns
            ["step_version_id", "sid"],  # expected key columns
        )  # end of the key assertion

    def test_created_date_matches_feature_name_lut(self):
        """created_date has the type and server default of feature_name_lut (criterion 2)."""
        new, ref = FeatureVersionLut.__table__.c.created_date, FeatureNameLut.__table__.c.created_date  # new column and its reference
        self.assertIsInstance(new.type, Date)  # same type
        self.assertEqual(str(new.server_default.arg), str(ref.server_default.arg))  # same server default

    def test_feature_columns(self):
        """Feature renames version to step_version_id and keeps type, nullability and key (criterion 3)."""
        cols = Feature.__table__.columns  # columns of the feature table
        self.assertNotIn("version", cols.keys())  # the old name is gone
        self.assertIsInstance(cols["step_version_id"].type, SmallInteger)  # the new column keeps the type
        self.assertFalse(cols["step_version_id"].nullable)  # and the nullability
        self.assertEqual(  # the primary key is unchanged
            [c.name for c in Feature.__table__.primary_key.columns],  # actual key columns
            ["oid", "sid", "feature_id", "band"],  # expected key columns
        )  # end of the key assertion


SELECT_SQL = "SELECT step_version_id FROM multisurvey.feature_version_lut WHERE step_version_name = :step_version_name AND feature_version = :feature_version AND sid = :sid AND tid = :tid"  # expected select
MAX_SQL = "SELECT COALESCE(MAX(step_version_id), 0) FROM multisurvey.feature_version_lut WHERE sid = :sid AND tid = :tid"  # expected max query
INSERT_SQL = "INSERT INTO multisurvey.feature_version_lut (step_version_id, step_version_name, feature_version, sid, tid) VALUES (:step_version_id, :step_version_name, :feature_version, :sid, :tid)"  # expected insert, no created_date
ARGS = ("27.10.0", "1.1.0", 1, 1)  # version_name, feature_version, sid, tid


class FakeResult:
    """Scripted query result whose fetchone returns one row or None."""

    def __init__(self, row):
        """Keep the row to return."""
        self.row = row  # tuple or None

    def fetchone(self):
        """Return the scripted row."""
        return self.row  # None when nothing was found


class FakeSession:
    """Session that records (sql text, params) per execute and returns scripted results."""

    def __init__(self, results):
        """Keep the scripted results; calls start empty."""
        self.results = list(results)  # popped one per execute
        self.calls = []  # (str(statement), params) of every execute

    def execute(self, statement, params=None):
        """Record the call and return the next scripted result."""
        self.calls.append((" ".join(str(statement).split()), params))  # what the code sent, whitespace collapsed
        return self.results.pop(0)  # next scripted answer

    def commit(self):
        """Accept the commit."""


class FakeDb:
    """Connection whose session() yields one FakeSession."""

    def __init__(self, results):
        """Build the single session with the scripted results."""
        self.fake_session = FakeSession(results)  # shared by every session() call

    @contextmanager  # makes session() a context manager
    def session(self):
        """Yield the fake session like PSQLConnection.session does."""
        yield self.fake_session  # no real transaction


class TestVersionSql(unittest.TestCase):
    """Checks the SQL that get_or_create_version_id sends to feature_version_lut."""

    def test_existing_row_returns_its_id(self):
        """A found row returns its id with the select only (criteria 4, 5)."""
        db = FakeDb([FakeResult((6,))])  # select finds id 6
        self.assertEqual(get_or_create_version_id(db, "multisurvey", *ARGS), 6)  # returns the stored id
        self.assertEqual(len(db.fake_session.calls), 1)  # one statement only
        sql, params = db.fake_session.calls[0]  # the select
        self.assertEqual(sql, SELECT_SQL)  # new column and bind names
        self.assertEqual(params, {"step_version_name": "27.10.0", "feature_version": "1.1.0", "sid": 1, "tid": 1})  # new bind keys

    def test_missing_row_inserts_max_plus_one(self):
        """A miss inserts MAX + 1 with the new names (criteria 4, 5)."""
        db = FakeDb([FakeResult(None), FakeResult((6,)), None])  # select misses, max is 6, insert
        self.assertEqual(get_or_create_version_id(db, "multisurvey", *ARGS), 7)  # next id
        calls = db.fake_session.calls  # recorded statements
        self.assertEqual([c[0] for c in calls], [SELECT_SQL, MAX_SQL, INSERT_SQL])  # three statements in order
        self.assertEqual(calls[2][1], {"step_version_id": 7, "step_version_name": "27.10.0", "feature_version": "1.1.0", "sid": 1, "tid": 1})  # insert params

    def test_no_old_column_names_and_no_created_date(self):
        """No statement names the old columns or created_date (criterion 4)."""
        db = FakeDb([FakeResult(None), FakeResult((6,)), None])  # takes the insert path
        get_or_create_version_id(db, "multisurvey", *ARGS)  # runs all three statements
        for sql, _ in db.fake_session.calls:  # each recorded statement
            self.assertIsNone(re.search(r"(?<!step_)version_(id|name)", sql))  # old names are gone
            self.assertNotIn("created_date", sql)  # left to the server default

    def test_log_lines_name_the_new_columns(self):
        """The found and created log lines use the new column names."""
        logger = mock.Mock()  # records the log calls
        get_or_create_version_id(FakeDb([FakeResult((6,))]), "multisurvey", *ARGS, logger=logger)  # found case
        logger.info.assert_called_with("Found existing step_version_id 6 for step_version_name '27.10.0', feature_version '1.1.0', sid=1, tid=1")  # found line
        get_or_create_version_id(FakeDb([FakeResult(None), FakeResult((6,)), None]), "multisurvey", *ARGS, logger=logger)  # created case
        logger.info.assert_called_with("Created new step_version_id 7 for step_version_name '27.10.0', feature_version '1.1.0', sid=1, tid=1")  # created line
