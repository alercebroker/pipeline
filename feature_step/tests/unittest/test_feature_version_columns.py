import unittest  # test framework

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
