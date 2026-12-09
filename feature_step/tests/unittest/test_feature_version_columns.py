import unittest  # test framework

from db_plugins.db.sql.models_pipeline import (  # models under test
    Feature,
    FeatureNameLut,
    FeatureVersionLut,
)
from sqlalchemy import Date, SmallInteger  # column types to assert


class TestModels(unittest.TestCase):
    """Checks the version columns of the feature tables in the SQLAlchemy models."""

    def test_feature_version_lut_columns(self):  # criterion 1
        # column names of the lookup table
        cols = set(FeatureVersionLut.__table__.columns.keys())
        # the renamed columns plus created_date must be exactly the table columns
        self.assertEqual(
            cols,
            {"step_version_id", "step_version_name", "feature_version", "sid", "tid", "created_date"},
        )
        # the primary key follows the rename
        self.assertEqual(
            [c.name for c in FeatureVersionLut.__table__.primary_key.columns],
            ["step_version_id", "sid"],
        )

    def test_created_date_matches_feature_name_lut(self):  # criterion 2
        # new column and its reference in the sibling lookup table
        new, ref = FeatureVersionLut.__table__.c.created_date, FeatureNameLut.__table__.c.created_date
        # same type
        self.assertIsInstance(new.type, Date)
        # same server default
        self.assertEqual(str(new.server_default.arg), str(ref.server_default.arg))

    def test_feature_columns(self):  # criterion 3
        # columns of the feature table
        cols = Feature.__table__.columns
        # the old name is gone
        self.assertNotIn("version", cols.keys())
        # the new column keeps type and nullability
        self.assertIsInstance(cols["step_version_id"].type, SmallInteger)
        self.assertFalse(cols["step_version_id"].nullable)
        # the primary key is unchanged
        self.assertEqual(
            [c.name for c in Feature.__table__.primary_key.columns],
            ["oid", "sid", "feature_id", "band"],
        )
