"""Step settings are read and validated outside the step (slim refactor, task 4).

Covers features.settings.read_settings, the line and substring budget of step.py
and the order in which FeatureStep reports a config with two faults.
No database, no Kafka, no network.
"""
import unittest  # test case base class
from pathlib import Path  # locate step.py
from unittest import mock  # patch the database functions of the step module

import features.step as step_module  # module whose database functions are patched
from features.step import FeatureStep  # step under test

from .test_surveys_golden import CONSUMER_CONFIG, PRODUCER_CONFIG, SCRIBE_PRODUCER_CONFIG  # mocked Kafka configs


def base(**extra):
    """Return the smallest valid settings config with `extra` keys added."""
    return {"FEATURE_VERSION": "1.0.0", "SCRIBE_PRODUCER_CONFIG": {}, **extra}  # version and an empty producer block


class SettingsTestCase(unittest.TestCase):
    """read_settings returns today's values and defaults."""

    def test_defaults(self):
        """Only the version and an empty producer block give the defaults."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        s = read_settings(base())  # settings under test
        self.assertEqual(s.feature_version, "1.0.0")  # as configured
        self.assertEqual(s.min_detections_features, 1)  # default one detection
        self.assertIs(s.use_xmatch, False)  # xmatch off
        self.assertEqual(s.xmatch_catalogs, ["allwise", "gaia"])  # default catalogs
        self.assertEqual(s.xmatch_config, {})  # no client arguments
        self.assertEqual(s.schema, "multisurvey")  # default schema
        self.assertIsNone(s.scribe_topic)  # no topic

    def test_values_are_read(self):
        """Every field comes from its own key."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        s = read_settings(base(  # config with every key set
            MIN_DETECTIONS_FEATURES=5,  # minimum epochs
            USE_XMATCH=True,  # xmatch on
            XMATCH_CATALOGS=["vizier"],  # one catalog
            XMATCH_CONFIG={"url": "http://x"},  # client arguments
            DB_CONFIG={"SCHEMA": "other"},  # schema
            SCRIBE_PRODUCER_CONFIG={"TOPIC": "scribe-x"},  # topic
        ))  # end of the config
        self.assertEqual(s.min_detections_features, 5)  # from MIN_DETECTIONS_FEATURES
        self.assertIs(s.use_xmatch, True)  # from USE_XMATCH
        self.assertEqual(s.xmatch_catalogs, ["vizier"])  # from XMATCH_CATALOGS
        self.assertEqual(s.xmatch_config, {"url": "http://x"})  # from XMATCH_CONFIG
        self.assertEqual(s.schema, "other")  # from DB_CONFIG.SCHEMA
        self.assertEqual(s.scribe_topic, "scribe-x")  # from SCRIBE_PRODUCER_CONFIG.TOPIC

    def test_min_detections_as_string(self):
        """A string minimum is converted to int."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        self.assertEqual(read_settings(base(MIN_DETECTIONS_FEATURES="8")).min_detections_features, 8)  # "8" -> 8

    def test_feature_version_is_stripped(self):
        """Surrounding blanks are removed."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        self.assertEqual(read_settings(base(FEATURE_VERSION=" 1.0.0 ")).feature_version, "1.0.0")  # stripped

    def test_feature_version_errors(self):
        """Missing, blank and non-string versions raise ValueError with today's messages."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        missing = {"SCRIBE_PRODUCER_CONFIG": {}}  # no FEATURE_VERSION key
        with self.assertRaises(ValueError) as raised:  # missing key
            read_settings(missing)  # call under test
        self.assertIn("FEATURE_VERSION is missing from the step config", str(raised.exception))  # today's text
        for value in ("", "  "):  # empty and blank
            with self.subTest(value=value):  # report each value on its own
                with self.assertRaises(ValueError) as raised:  # blank version
                    read_settings(base(FEATURE_VERSION=value))  # call under test
                self.assertIn("FEATURE_VERSION is empty in the step config", str(raised.exception))  # today's text
        for value in (1.1, 0, False, ["1.0.0"]):  # what an unquoted yaml scalar or a list gives
            with self.subTest(value=value):  # report each value on its own
                with self.assertRaises(ValueError) as raised:  # non-string version
                    read_settings(base(FEATURE_VERSION=value))  # call under test
                self.assertIn(f"FEATURE_VERSION must be a quoted string, got {value!r}", str(raised.exception))  # today's text


    def test_old_read_order_is_kept(self):
        """A DB_CONFIG of None fails on its schema read before the missing FEATURE_VERSION is seen."""
        from features.settings import read_settings  # imported here so a missing module fails this test only

        with self.assertRaises(AttributeError):  # the schema read came first in the old __init__
            read_settings({"DB_CONFIG": None, "SCRIBE_PRODUCER_CONFIG": {}})  # two faults, no FEATURE_VERSION


class StepTestCase(unittest.TestCase):
    """step.py keeps only orchestration and reports faults in the same order as before."""

    def test_step_py_is_only_orchestration(self):
        """Criterion 7: at most 215 lines and none of the moved substrings."""
        text = (Path(step_module.__file__)).read_text()  # source of step.py
        self.assertLessEqual(len(text.splitlines()), 215)  # line budget
        for forbidden in ("json.dumps", ".produce(", "conesearch", "FEATURE_VERSION"):  # moved out of the step
            with self.subTest(forbidden=forbidden):  # report each substring on its own
                self.assertNotIn(forbidden, text)  # not in code, comments or docstrings

    def test_unknown_survey_wins_over_missing_version(self):
        """A config with an unknown SURVEY and no FEATURE_VERSION raises the SURVEY error."""
        config = {  # two faults
            "PRODUCER_CONFIG": PRODUCER_CONFIG,  # mocked producer
            "CONSUMER_CONFIG": CONSUMER_CONFIG,  # mocked consumer
            "SCRIBE_PRODUCER_CONFIG": SCRIBE_PRODUCER_CONFIG,  # mocked scribe producer
            "SURVEY": "not-a-survey",  # unknown survey
        }  # end of the config
        with mock.patch.object(step_module, "get_or_create_version_id"):  # no version lookup in the db
            with mock.patch.object(step_module, "get_feature_name_lut"):  # no LUT read from the db
                with self.assertRaises(ValueError) as raised:  # the first fault wins
                    FeatureStep(config=config, db_sql=mock.MagicMock())  # step under test
        self.assertIn("unknown SURVEY 'not-a-survey'", str(raised.exception))  # the survey error itself
        self.assertNotIn("FEATURE_VERSION", str(raised.exception))  # not the version one

    def test_valid_step_keeps_its_attributes(self):
        """A valid config with every key set shows up unchanged on the step attributes."""
        config = {  # every key the settings read
            "PRODUCER_CONFIG": PRODUCER_CONFIG,  # mocked producer
            "CONSUMER_CONFIG": CONSUMER_CONFIG,  # mocked consumer
            "SCRIBE_PRODUCER_CONFIG": {**SCRIBE_PRODUCER_CONFIG, "TOPIC": "scribe-x"},  # mocked scribe producer with a topic
            "SURVEY": "lsst",  # known survey
            "FEATURE_VERSION": "2.0.0",  # version
            "DB_CONFIG": {"SCHEMA": "other"},  # schema
            "XMATCH_CATALOGS": ["vizier"],  # catalogs
            "MIN_DETECTIONS_FEATURES": "4",  # minimum, as a string
            "USE_XMATCH": False,  # xmatch off
        }  # end of the config
        with mock.patch.object(step_module, "get_or_create_version_id"):  # no version lookup in the db
            with mock.patch.object(step_module, "get_feature_name_lut"):  # no LUT read from the db
                step = FeatureStep(config=config, db_sql=mock.MagicMock())  # step under test
        self.assertEqual(step.scribe_topic_name, "scribe-x")  # from the producer block
        self.assertEqual(step.schema, "other")  # from DB_CONFIG
        self.assertEqual(step.xmatch_catalogs, ["vizier"])  # from XMATCH_CATALOGS
        self.assertEqual(step.min_detections_features, 4)  # converted to int
        self.assertIs(step.use_xmatch, False)  # from USE_XMATCH
        self.assertEqual(step.feature_version, "2.0.0")  # from FEATURE_VERSION
        self.assertFalse(hasattr(step, "xmatch_client"))  # no client when the xmatch is off
