"""The xmatch can be switched on after the step was built with it off (slim refactor, final review).

Covers FeatureStep.pre_execute when USE_XMATCH was false at construction.
Mock client, survey and producer only: no network, no Kafka, no database.
"""
import unittest  # test case base class
from unittest import mock  # fake client, survey and producer

import features.step as step_module  # module whose database functions are patched
from features.step import FeatureStep  # step under test

from .test_surveys_golden import CONSUMER_CONFIG, PRODUCER_CONFIG, SCRIBE_PRODUCER_CONFIG  # mocked Kafka configs


class XmatchToggleTestCase(unittest.TestCase):
    """pre_execute follows the use_xmatch flag and the client the step holds at that moment."""

    def build(self):
        """Return a real step built with USE_XMATCH false, a mock scribe producer and a mock survey."""
        config = {  # smallest valid config with the xmatch off
            "PRODUCER_CONFIG": PRODUCER_CONFIG,  # mocked producer
            "CONSUMER_CONFIG": CONSUMER_CONFIG,  # mocked consumer
            "SCRIBE_PRODUCER_CONFIG": {**SCRIBE_PRODUCER_CONFIG, "TOPIC": "t"},  # mocked scribe producer with a topic
            "SURVEY": "lsst",  # known survey
            "FEATURE_VERSION": "1.0.0",  # version
            "USE_XMATCH": False,  # xmatch off at construction
        }  # end of the config
        with mock.patch.object(step_module, "get_or_create_version_id"):  # no version lookup in the db
            with mock.patch.object(step_module, "get_feature_name_lut"):  # no LUT read from the db
                step = FeatureStep(config=config, db_sql=mock.MagicMock())  # real step, no xmatch client
        step.scribe_producer = mock.MagicMock()  # records producer calls
        step.survey = mock.Mock()  # survey whose epochs are not needed
        step.survey.epochs_from_message.return_value = [{}]  # one epoch per message
        step.min_detections_features = 1  # keep every message
        return step  # ready for pre_execute

    def test_xmatch_switched_on_after_construction(self):
        """Flag and client set after construction: the client is queried, the match attached and sent."""
        step = self.build()  # xmatch off at construction
        step.use_xmatch = True  # switched on afterwards
        step.xmatch_catalogs = ["allwise"]  # one request, so one match and one command
        step.xmatch_client = mock.Mock()  # client set afterwards
        step.xmatch_client.conesearch_with_metadata.return_value = [  # one allwise match for the oid
            {"oid": "1", "catalog": "allwise", "distance": 1.5, "match_id": "allwise-1"}  # service shape
        ]  # end of the scripted answer
        out = step.pre_execute([{"oid": 1, "sid": 0, "meanra": 0.5, "meandec": -0.5}])  # call under test
        step.xmatch_client.conesearch_with_metadata.assert_called()  # the client the step holds was queried
        self.assertEqual(out[0]["xmatches"]["match_id"], "allwise-1")  # the match is attached
        self.assertEqual(step.scribe_producer.producer.produce.call_count, 1)  # one command sent
        step.scribe_producer.producer.flush.assert_called_once_with()  # one flush

    def test_xmatch_off_does_not_touch_the_client(self):
        """With the xmatch left off no client exists and the scribe producer is not touched."""
        step = self.build()  # xmatch off at construction
        message = {"oid": 1, "sid": 0, "meanra": 0.5, "meandec": -0.5}  # one message
        out = step.pre_execute([message])  # call under test
        self.assertEqual(out, [{**message, "detections": [{}]}])  # the message passes through with its epochs, no xmatches key
        self.assertFalse(hasattr(step, "xmatch_client"))  # no client when the xmatch is off
        self.assertEqual(step.scribe_producer.mock_calls, [])  # producer not touched
