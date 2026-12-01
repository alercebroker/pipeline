"""Message preparation helpers live outside the step (slim refactor, task 3).

Covers features.messages: gather_epochs, has_enough_detections, with_index_column
and collect_candids. Plain dicts and a mock survey: no Kafka, no database.
"""
import unittest  # test case base class
from unittest import mock  # fake survey

from features.step import FeatureStep  # step under test


class MessagesTestCase(unittest.TestCase):
    """The four helpers keep the behaviour the step had inline."""

    def test_gather_epochs_copies_and_sets_detections(self):
        """Returned dicts are new objects with the survey epochs; the inputs are untouched."""
        from features.messages import gather_epochs  # imported here so a missing module fails this test only

        survey = mock.Mock()  # survey that decides the epochs
        survey.epochs_from_message.side_effect = lambda m: [{"e": m["oid"]}]  # one epoch per message
        messages = [{"oid": 1}, {"oid": 2}]  # two incoming messages
        out = gather_epochs(messages, survey)  # call under test
        self.assertEqual(out, [{"oid": 1, "detections": [{"e": 1}]}, {"oid": 2, "detections": [{"e": 2}]}])  # epochs set
        self.assertIsNot(out[0], messages[0])  # a new object, not the input
        self.assertNotIn("detections", messages[0])  # input keeps its own keys
        self.assertNotIn("detections", messages[1])  # input keeps its own keys

    def test_has_enough_detections_counts_non_forced(self):
        """Forced epochs do not count toward the minimum."""
        from features.messages import has_enough_detections  # imported here so a missing module fails this test only

        message = {"detections": [{}, {"forced": False}, {"forced": True}]}  # two non-forced, one forced
        self.assertTrue(has_enough_detections(message, 2))  # two are enough for two
        self.assertFalse(has_enough_detections(message, 3))  # the forced one is not counted

    def test_with_index_column(self):
        """Each epoch gets "<id>_<oid>" on a new dict; the input is not modified."""
        from features.messages import with_index_column  # imported here so a missing module fails this test only

        epochs = [{"measurement_id": 7, "oid": 5}]  # one epoch
        out = with_index_column(epochs, "measurement_id")  # call under test
        self.assertEqual(out, [{"measurement_id": 7, "oid": 5, "index_column": "7_5"}])  # key added, others kept
        self.assertEqual(epochs, [{"measurement_id": 7, "oid": 5}])  # input dict not modified

    def test_collect_candids_concatenates_per_oid(self):
        """Messages of the same oid concatenate their ids in message order."""
        from features.messages import collect_candids  # imported here so a missing module fails this test only

        messages = [  # two messages of oid 5 and one of oid 6
            {"oid": 5, "measurement_id": [1, 2]},  # first of oid 5
            {"oid": 6, "measurement_id": [4]},  # oid 6
            {"oid": 5, "measurement_id": [3]},  # repeated oid 5
        ]  # end of the messages
        self.assertEqual(collect_candids(messages, "measurement_id"), {5: [1, 2, 3], 6: [4]})  # concatenated per oid


class StepExecuteTestCase(unittest.TestCase):
    """FeatureStep.execute collects candids per message, after the references read."""

    def build(self):
        """Return a step with a mocked survey and mocked heavy collaborators."""
        step = FeatureStep.__new__(FeatureStep)  # no __init__: no Kafka, no database
        step.survey = mock.Mock()  # survey that builds the objects
        step.survey.needs_references = True  # the references read happens
        step.id_column = "measurement_id"  # key holding the detection ids
        step._get_sql_references = mock.Mock(return_value=None)  # database read replaced
        step.lightcurve_preprocessor = mock.Mock()  # preprocessing replaced
        step.feature_extractor = mock.Mock()  # extraction replaced
        step.produce_to_scribe = mock.Mock()  # scribe sending replaced
        return step  # ready to run execute

    def test_missing_id_column_raises_after_references_and_first_build(self):
        """The KeyError of the second message comes after the references read and the first build."""
        step = self.build()  # scripted step
        messages = [{"oid": 1, "measurement_id": [1]}, {"oid": 2}]  # second message lacks the id column
        with self.assertRaises(KeyError):  # raised by the second message
            step.execute(messages)  # call under test
        step._get_sql_references.assert_called_once()  # references were read first
        step.survey.build_astro_object.assert_called_once()  # only the first message was built

    def test_repeated_oid_candids_reach_output_messages(self):
        """Two messages of one oid give one concatenated list to output_messages."""
        step = self.build()  # scripted step
        messages = [{"oid": 5, "measurement_id": [1, 2]}, {"oid": 5, "measurement_id": [3]}]  # repeated oid
        step.execute(messages)  # call under test
        self.assertEqual(step.survey.output_messages.call_args[0][2], {5: [1, 2, 3]})  # third argument is candids
