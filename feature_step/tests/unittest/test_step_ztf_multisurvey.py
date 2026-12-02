"""ZTF multisurvey path: `magstats_ms_ztf` message -> features.

Covers the flat, three-array input contract (no `extra_fields`) that
`schemas/magstats_ms_step/ztf/output.avsc` defines.
"""
import io
import json
import logging
import os
import random
import unittest

import fastavro
import fastavro.schema
from unittest import mock

import numpy as np
import pandas as pd

from features.step import FeatureStep
from features.surveys.lsst.scribe import prepare_ao_features_for_db_lsst  # lsst feature rows for the db
from features.surveys.ztf.astro_object import (  # ztf parser functions
    detections_to_astro_object,  # ztf epochs -> AstroObject
    get_bogus_flags_for_each_detection,  # rb and procstatus per epoch
)  # end of the ztf parser imports
from features.surveys.ztf.scribe import prepare_ao_features_for_db  # ztf feature rows for the db
from lc_classifier.features.core.base import query_ao_table
from lc_classifier.features.composites.ztf import ZTFFeatureExtractor
from lc_classifier.features.preprocess.ztf import ZTFLightcurvePreprocessor

from ..message_factory_ztf_ms import (
    allwise_match,
    candidate,
    forced_photometry,
    generate_message,
)

CONSUMER_CONFIG = {
    "CLASS": "unittest.mock.MagicMock",
    "PARAMS": {"bootstrap.servers": "server", "group.id": "group_id"},
    "TOPICS": ["topic"],
}
PRODUCER_CONFIG = {"CLASS": "unittest.mock.MagicMock", "TOPIC": "test"}
SCRIBE_PRODUCER_CONFIG = {"CLASS": "unittest.mock.MagicMock", "TOPIC": "test-scribe"}


def build_step(**extra_config):
    config = {
        "PRODUCER_CONFIG": PRODUCER_CONFIG,
        "CONSUMER_CONFIG": CONSUMER_CONFIG,
        "SCRIBE_PRODUCER_CONFIG": SCRIBE_PRODUCER_CONFIG,
        "SURVEY": "ztf",
        "FEATURE_VERSION": "0.1.0",  # version row of feature_version_lut
        **extra_config,
    }
    step = FeatureStep(config=config, db_sql=mock.MagicMock())
    # `produce_to_scribe` reaches through to `scribe_producer.producer.produce`,
    # so a plain MagicMock (not an autospec of GenericProducer) is what fits.
    step.scribe_producer = mock.MagicMock()
    # The mocked db_sql makes these two MagicMocks; pin them so scribe commands
    # stay JSON-serializable.
    step.extractor_version = 1
    step.feature_name_lut = {}
    return step


def astro_object_from(message, xmatches=None, references_db=None):
    """pre_execute + execute packing, without Kafka."""
    step = build_step()
    prepared = step.pre_execute([message])[0]
    epochs = [
        {**e, "aid": e["oid"], "index_column": f'{e["measurement_id"]}_{e["oid"]}'}
        for e in prepared["detections"]
    ]
    return detections_to_astro_object(epochs, [], xmatches, references_db)


class PreExecuteTestCase(unittest.TestCase):
    def test_three_arrays_are_merged_into_detections(self):
        message = generate_message(
            n_detections=6, n_previous_detections=4, n_forced=5
        )
        result = build_step().pre_execute([message])[0]

        self.assertEqual(15, len(result["detections"]))
        measurement_ids = {d["measurement_id"] for d in result["detections"]}
        for source in ("detections", "previous_detections", "forced_photometries"):
            for epoch in message[source]:
                self.assertIn(epoch["measurement_id"], measurement_ids)

    def test_missing_forced_photometries_is_not_none(self):
        message = generate_message()
        message["forced_photometries"] = None
        result = build_step().pre_execute([message])[0]

        self.assertEqual(10, len(result["detections"]))

        del message["forced_photometries"]
        result = build_step().pre_execute([message])[0]
        self.assertEqual(10, len(result["detections"]))

    def test_forced_rows_outside_allowed_procstatus_are_dropped(self):
        rng = random.Random(1)
        oid = 36028941624528297
        message = generate_message(oid=oid)
        message["detections"] = [candidate(oid, 1, "g", 60000.0, rng, rb=0.9)]
        message["previous_detections"] = []
        message["forced_photometries"] = [
            forced_photometry(oid, 10, "g", 60001.0, rng, procstatus="0"),
            forced_photometry(oid, 11, "g", 60002.0, rng, procstatus="57"),
            forced_photometry(oid, 12, "g", 60003.0, rng, procstatus="2"),
            forced_photometry(oid, 13, "g", 60004.0, rng, procstatus=0),
            forced_photometry(oid, 14, "g", 60005.0, rng, procstatus=2),
        ]

        result = build_step().pre_execute([message])[0]

        kept = [d["measurement_id"] for d in result["detections"]]
        self.assertEqual([1, 10, 11, 13], sorted(kept))

    def test_low_rb_detections_are_dropped(self):
        rng = random.Random(2)
        oid = 36028941624528297
        message = generate_message(oid=oid)
        message["detections"] = [
            candidate(oid, 1, "g", 60000.0, rng, rb=0.9),
            candidate(oid, 2, "g", 60001.0, rng, rb=0.1),
        ]
        message["previous_detections"] = []
        message["forced_photometries"] = []

        result = build_step().pre_execute([message])[0]

        self.assertEqual([1], [d["measurement_id"] for d in result["detections"]])

    def test_min_detections_counts_only_non_forced_rows(self):
        message = generate_message(
            n_detections=1, n_previous_detections=0, n_forced=8
        )
        step = build_step(MIN_DETECTIONS_FEATURES=2)

        self.assertEqual(0, len(step.pre_execute([message])))

        message = generate_message(
            n_detections=2, n_previous_detections=0, n_forced=0
        )
        self.assertEqual(1, len(step.pre_execute([message])))


class ParserTestCase(unittest.TestCase):
    def test_forced_epochs_keep_their_corrected_magnitude(self):
        message = generate_message(n_detections=4, n_previous_detections=2, n_forced=3)
        ao = astro_object_from(message)

        forced_mag = ao.forced_photometry[ao.forced_photometry["unit"] == "magnitude"]
        self.assertEqual(3, len(forced_mag))
        self.assertTrue(forced_mag["brightness"].notna().all())
        self.assertTrue(forced_mag["e_brightness"].notna().all())

        expected = sorted(f["mag_corr"] for f in message["forced_photometries"])
        self.assertEqual(expected, sorted(forced_mag["brightness"].tolist()))

    def test_detections_keep_their_corrected_magnitude(self):
        message = generate_message(n_detections=4, n_previous_detections=2, n_forced=3)
        ao = astro_object_from(message)

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        self.assertEqual(6, len(det_mag))
        self.assertTrue(det_mag["brightness"].notna().all())

        expected = sorted(
            d["magpsf_corr"]
            for d in message["detections"] + message["previous_detections"]
        )
        self.assertEqual(expected, sorted(det_mag["brightness"].tolist()))

    def test_previous_detections_reach_the_astro_object(self):
        message = generate_message(n_detections=3, n_previous_detections=4, n_forced=0)
        ao = astro_object_from(message)

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        got = set(det_mag["candid"].tolist())
        for epoch in message["previous_detections"]:
            self.assertIn(epoch["measurement_id"], got)

    def test_forced_rows_keep_distnr_rfid_and_procstatus(self):
        message = generate_message(n_detections=4, n_previous_detections=2, n_forced=3)
        ao = astro_object_from(message)

        forced_mag = ao.forced_photometry[ao.forced_photometry["unit"] == "magnitude"]
        self.assertTrue(forced_mag["distnr"].notna().all())
        self.assertTrue(forced_mag["rfid"].notna().all())
        self.assertEqual({"0"}, set(forced_mag["procstatus"].unique()))

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        self.assertTrue(det_mag["rb"].notna().all())
        self.assertTrue(det_mag["distnr"].notna().all())

    def test_exptime_reaches_the_astro_object(self):
        # candidate and forced_photometry carry exptime; prv_candidate does not.
        message = generate_message(n_detections=2, n_previous_detections=2, n_forced=2)
        message["detections"][0]["exptime"] = 240.0
        ao = astro_object_from(message)

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        exptime = dict(zip(det_mag["candid"], det_mag["exptime"]))
        self.assertEqual(240.0, exptime[message["detections"][0]["measurement_id"]])
        self.assertEqual(30.0, exptime[message["detections"][1]["measurement_id"]])
        for epoch in message["previous_detections"]:
            self.assertTrue(np.isnan(exptime[epoch["measurement_id"]]))

        forced_mag = ao.forced_photometry[ao.forced_photometry["unit"] == "magnitude"]
        self.assertTrue((forced_mag["exptime"] == 30.0).all())

    def test_parser_indexes_detections_by_aid(self):
        # Given epochs that already carry `aid` (execute stamps it; so does
        # astro_object_from), the parser must index on it rather than leave the
        # index NaN. The execute-side stamp itself is pinned by ExecuteTestCase.
        message = generate_message()
        ao = astro_object_from(message)

        aid = query_ao_table(ao.metadata, "aid")
        self.assertFalse(pd.isna(aid))
        self.assertEqual(message["oid"], aid)
        self.assertEqual([message["oid"]], list(ao.detections.index.unique()))

    def test_i_band_epochs_are_labelled_not_nan(self):
        # ZTF i-band is rare but real; the band map must keep its `i` entry so
        # those rows are labelled rather than becoming NaN.
        rng = random.Random(3)
        oid = 36028941624528297
        message = generate_message(oid=oid)
        message["detections"] = [
            candidate(oid, 1, "g", 60000.0, rng),
            candidate(oid, 2, "r", 60001.0, rng),
            candidate(oid, 3, "i", 60002.0, rng),
        ]
        message["previous_detections"] = []
        message["forced_photometries"] = []

        ao = astro_object_from(message)

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        self.assertEqual({"g", "r", "i"}, set(det_mag["fid"]))

    def test_forced_argument_must_be_empty(self):
        message = generate_message()
        prepared = build_step().pre_execute([message])[0]
        epochs = [
            {**e, "aid": e["oid"], "index_column": "x"} for e in prepared["detections"]
        ]

        with self.assertRaises(NotImplementedError):
            detections_to_astro_object(epochs, [epochs[0]], None, None)

    def test_uncorrected_epochs_get_nan_brightness_not_a_neighbours_value(self):
        # Both spellings are nullable. A row that populates neither must end up
        # NaN -- never silently filled from the other column or another row.
        rng = random.Random(9)
        oid = 36028941624528297
        message = generate_message(oid=oid)
        message["detections"] = [
            candidate(oid, i, "g", 60000.0 + i, rng) for i in range(1, 5)
        ]
        message["detections"][0]["magpsf_corr"] = None
        message["detections"][0]["sigmapsf_corr_ext"] = None
        message["previous_detections"] = []
        message["forced_photometries"] = [
            forced_photometry(oid, 100 + i, "g", 60010.0 + i, rng) for i in range(2)
        ]
        message["forced_photometries"][0]["mag_corr"] = None
        message["forced_photometries"][0]["e_mag_corr_ext"] = None

        ao = astro_object_from(message)

        det_mag = ao.detections[ao.detections["unit"] == "magnitude"]
        forced_mag = ao.forced_photometry[ao.forced_photometry["unit"] == "magnitude"]

        self.assertEqual([1], det_mag[det_mag["brightness"].isna()]["candid"].tolist())
        self.assertEqual(
            [100], forced_mag[forced_mag["brightness"].isna()]["candid"].tolist()
        )
        self.assertEqual(
            [2, 3, 4], sorted(det_mag[det_mag["brightness"].notna()]["candid"])
        )
        self.assertEqual(
            [101], sorted(forced_mag[forced_mag["brightness"].notna()]["candid"])
        )

    def test_int_procstatus_survives_the_bogus_flag_frame(self):
        # `procstatus` is re-checked by the preprocessor after passing through a
        # DataFrame. A column mixing ints with None becomes float64, and 0 would
        # stringify to "0.0" — dropping every forced epoch.
        rng = random.Random(4)
        oid = 36028941624528297
        message = generate_message(oid=oid)
        message["detections"] = [
            candidate(oid, i, "g", 60000.0 + i, rng) for i in range(1, 6)
        ]
        message["previous_detections"] = []
        message["forced_photometries"] = [
            forced_photometry(oid, 100 + i, "g", 60010.0 + i, rng, procstatus=0)
            for i in range(3)
        ]

        ao = astro_object_from(message)
        self.assertEqual({"0"}, set(ao.forced_photometry["procstatus"]))

        ZTFLightcurvePreprocessor(drop_bogus=True).preprocess_single_object(ao)
        self.assertEqual(6, len(ao.forced_photometry))

    def test_int_procstatus_outside_the_allowed_set_is_dropped_at_the_frame_layer(self):
        # Bypasses pre_execute on purpose: pre_execute's discard_bogus_detections
        # already strips procstatus=2 forced rows before get_bogus_flags_for_each_
        # detection ever runs (that path is covered by
        # test_forced_rows_outside_allowed_procstatus_are_dropped), so building the
        # message and calling astro_object_from here would never exercise this
        # frame's stringification at all -- the assertion would pass even if the
        # Task 5b fix regressed to mixing ints with None and producing "2.0"
        # instead of "2", since "2.0" also fails the {"0", "57"} membership check.
        # Call the frame builder directly on hand-built epochs instead, and pin
        # the exact string it renders so a dtype-coercion regression is caught
        # for what it actually breaks, not for a coincidentally-correct outcome.
        rng = random.Random(5)
        oid = 36028941624528297
        detections = [candidate(oid, i, "g", 60000.0 + i, rng) for i in range(1, 6)]
        forced = [
            forced_photometry(oid, 100 + i, "g", 60010.0 + i, rng, procstatus=2)
            for i in range(3)
        ]
        epochs = [
            {**e, "aid": oid, "index_column": f'{e["measurement_id"]}_{oid}'}
            for e in detections + forced
        ]

        bogus_flags = get_bogus_flags_for_each_detection(epochs)
        forced_procstatus = bogus_flags["procstatus"].iloc[len(detections):]
        self.assertEqual({"2"}, set(forced_procstatus))

        ao = detections_to_astro_object(epochs, [], None, None)
        ZTFLightcurvePreprocessor(drop_bogus=True).preprocess_single_object(ao)
        self.assertEqual(0, len(ao.forced_photometry))

    def test_wise_magnitudes_come_from_the_allwise_match(self):
        message = generate_message()
        ao = astro_object_from(message, xmatches=allwise_match(message["oid"]))

        self.assertEqual(15.1, query_ao_table(ao.metadata, "W1"))
        self.assertEqual(14.9, query_ao_table(ao.metadata, "W2"))
        self.assertEqual(12.5, query_ao_table(ao.metadata, "W3"))
        self.assertEqual(9.1, query_ao_table(ao.metadata, "W4"))

    def test_wise_magnitudes_are_nan_without_a_match(self):
        message = generate_message()
        ao = astro_object_from(message, xmatches=None)

        for name in ("W1", "W2", "W3", "W4"):
            self.assertTrue(pd.isna(query_ao_table(ao.metadata, name)))

    def test_wise_magnitudes_are_nan_for_another_catalog(self):
        message = generate_message()
        other = allwise_match(message["oid"])
        other["catalog"] = "gaia"
        ao = astro_object_from(message, xmatches=other)

        self.assertTrue(pd.isna(query_ao_table(ao.metadata, "W1")))

    def test_oid_keeps_full_precision(self):
        # ZTF multisurvey oids exceed 2**53; a float64 metadata column rounds them.
        oid = 36028941624528297
        message = generate_message(oid=oid)
        ao = astro_object_from(message)

        self.assertEqual(oid, int(query_ao_table(ao.metadata, "oid")))
        self.assertEqual(oid, int(query_ao_table(ao.metadata, "aid")))


class ExecuteTestCase(unittest.TestCase):
    def test_execute_stamps_aid_and_passes_no_separate_forced_list(self):
        step = build_step()
        spy = mock.patch("features.surveys.ztf.detections_to_astro_object", wraps=detections_to_astro_object).start()  # spy on the parser ZTFSurvey.build_astro_object calls
        self.addCleanup(mock.patch.stopall)  # remove the spy after the test

        message = generate_message(n_detections=4, n_previous_detections=2, n_forced=3)
        step.execute(step.pre_execute([message]))

        passed_detections, passed_forced = spy.call_args[0][0], spy.call_args[0][1]
        self.assertEqual([], passed_forced)
        self.assertEqual(9, len(passed_detections))
        for epoch in passed_detections:
            self.assertEqual(epoch["oid"], epoch["aid"])
            self.assertEqual(
                f'{epoch["measurement_id"]}_{epoch["oid"]}', epoch["index_column"]
            )

    def test_execute_produces_features_and_scribe_commands(self):
        step = build_step()
        step.feature_name_lut = {0: "Amplitude", 1: "Multiband_period"}
        messages = [
            generate_message(
                oid=36028941624528297 + i,
                seed=42 + i,
                n_detections=30,
                n_previous_detections=20,
                n_forced=20,
                with_xmatch=True,
            )
            for i in range(2)
        ]

        results = step.execute(step.pre_execute(messages))

        self.assertEqual(2, len(results))
        for message, result in zip(messages, results):
            self.assertEqual(message["oid"], result["oid"])
            self.assertTrue(len(result["features"]) > 0)
        step.scribe_producer.producer.produce.assert_called()


class FeatureIdTestCase(unittest.TestCase):
    def _astro_object_with_features(self, names):
        features = pd.DataFrame(
            [[name, 1.0 + i, None] for i, name in enumerate(names)],
            columns=["name", "value", "fid"],
        )
        ao = mock.MagicMock()
        ao.features = features
        return ao

    def test_feature_ids_come_from_the_injected_lut(self):
        lut = {7: "Amplitude", 11: "Beyond1Std", 42: "Multiband_period"}
        ao = self._astro_object_with_features(
            ["Amplitude", "Beyond1Std", "Multiband_period"]
        )

        result = prepare_ao_features_for_db(ao, lut)

        self.assertEqual(
            [7, 11, 42], result.sort_values("feature_id")["feature_id"].tolist()
        )

    def test_ids_are_stable_across_batches_with_different_feature_sets(self):
        lut = {7: "Amplitude", 11: "Beyond1Std", 42: "Multiband_period"}

        first = prepare_ao_features_for_db(
            self._astro_object_with_features(["Amplitude", "Multiband_period"]), lut
        )
        second = prepare_ao_features_for_db(
            self._astro_object_with_features(["Beyond1Std", "Multiband_period"]), lut
        )

        def id_of(frame, name):
            return frame[frame["name"] == name]["feature_id"].iloc[0]

        self.assertEqual(id_of(first, "Multiband_period"), id_of(second, "Multiband_period"))
        self.assertEqual(42, id_of(first, "Multiband_period"))

    def test_unknown_feature_name_is_dropped_and_warns(self):
        # A name the LUT does not know must not reach the scribe: feature_id is
        # NOT NULL and part of the PK, so one unmapped row fails the whole batch.
        lut = {7: "Amplitude"}
        ao = self._astro_object_with_features(["Amplitude", "NotInTheLut"])

        with self.assertLogs("alerce.FeatureStep", level=logging.WARNING) as logs:
            result = prepare_ao_features_for_db(ao, lut)

        self.assertEqual(["Amplitude"], result["name"].tolist())
        self.assertEqual([7], result["feature_id"].tolist())
        self.assertIn("NotInTheLut", "".join(logs.output))

    def test_unknown_feature_name_is_dropped_and_warns_lsst(self):
        lut = {7: "Amplitude"}
        ao = self._astro_object_with_features(["Amplitude", "NotInTheLut"])

        with self.assertLogs("alerce.FeatureStep", level=logging.WARNING) as logs:
            result = prepare_ao_features_for_db_lsst(ao, lut)

        self.assertEqual([7], result["feature_id"].tolist())
        self.assertIn("NotInTheLut", "".join(logs.output))


class ExtractorParityTestCase(unittest.TestCase):
    """The deployed feature_name_lut has 127 rows; the step must emit all of them."""

    def test_extractor_emits_the_127_seeded_feature_names(self):
        message = generate_message(
            n_detections=30, n_previous_detections=20, n_forced=20
        )
        ao = astro_object_from(message, xmatches=allwise_match(message["oid"]))
        ZTFLightcurvePreprocessor(drop_bogus=True).preprocess_single_object(ao)
        ZTFFeatureExtractor().compute_features_single_object(ao)

        names = set(ao.features["name"].unique())
        self.assertEqual(127, len(names))
        for name in ("SPM_mjd_ref", "TDE_mjd_ref", "fleet_mjd_ref", "ulens_mjd_ref"):
            self.assertIn(name, names)

    def test_the_mjd_ref_features_carry_a_real_reference_epoch(self):
        # Presence in the LUT is not enough: a *_mjd_ref that always emits NaN
        # would still round the count to 127. Pin the values to the light curve.
        message = generate_message(
            n_detections=30, n_previous_detections=20, n_forced=20
        )
        ao = astro_object_from(message, xmatches=allwise_match(message["oid"]))
        ZTFLightcurvePreprocessor(drop_bogus=True).preprocess_single_object(ao)
        ZTFFeatureExtractor().compute_features_single_object(ao)

        # The reference epoch may come from a forced epoch, so bound it by the
        # whole light curve rather than by `detections` alone.
        epochs = pd.concat([ao.detections["mjd"], ao.forced_photometry["mjd"]])
        first_mjd, last_mjd = epochs.min(), epochs.max()
        for name in ("SPM_mjd_ref", "TDE_mjd_ref", "fleet_mjd_ref", "ulens_mjd_ref"):
            values = ao.features[ao.features["name"] == name]["value"]
            self.assertTrue(values.notna().any(), f"{name} is NaN in every band")
            for value in values.dropna():
                self.assertGreaterEqual(value, first_mjd, name)
                self.assertLessEqual(value, last_mjd, name)


if __name__ == "__main__":
    unittest.main()


def service_allwise_match(oid):
    """The row the xmatch service really returns: every `metadata` entry is a
    `{Float64, Valid}` map except the row's own `id`, a plain string."""
    return {
        "oid": str(oid),
        "query_ra": 259.04,
        "query_dec": -7.29,
        "match_id": "2593m076_ac51-046081",
        "catalog": "allwise",
        "match_ra": 259.04,
        "match_dec": -7.29,
        "distance": 0.68,
        "metadata": {
            "id": "2593m076_ac51-046081",
            "w1mpro": {"Float64": 14.977, "Valid": True},
            "w1sigmpro": {"Float64": 0.038, "Valid": True},
            "w2mpro": {"Float64": 15.163, "Valid": True},
            "w2sigmpro": {"Float64": 0.091, "Valid": True},
            "w3mpro": {"Float64": 12.258, "Valid": True},
            "w3sigmpro": {"Float64": 0, "Valid": False},
            "w4mpro": {"Float64": 8.87, "Valid": True},
            "w4sigmpro": {"Float64": 0, "Valid": False},
        },
    }


class XmatchOutputTestCase(unittest.TestCase):
    """The output topic is Avro: `xmatches.metadata` must be a map of maps."""

    SCHEMA = os.path.join(
        os.path.dirname(__file__), "..", "..", "..", "schemas", "feature_ms_step", "ztf", "output.avsc"
    )

    def _run(self):
        step = build_step(USE_XMATCH=True, XMATCH_CONFIG={"base_url": "http://xmatch.test"})
        step.xmatch_client = mock.MagicMock()
        message = generate_message(
            oid=36028949625357731, seed=7, n_detections=30, n_previous_detections=20, n_forced=20
        )
        step.xmatch_client.conesearch_with_metadata.side_effect = lambda **kw: (
            [service_allwise_match(message["oid"])] if kw.get("catalog") == "allwise" else []
        )
        prepared = step.pre_execute([message])
        return step, prepared, step.post_execute(step.execute(prepared))

    def test_scalar_metadata_entries_are_dropped_from_the_attached_match(self):
        _, prepared, results = self._run()
        self.assertNotIn("id", prepared[0]["xmatches"]["metadata"])
        self.assertNotIn("id", results[0]["xmatches"]["metadata"])
        self.assertEqual(14.977, results[0]["xmatches"]["metadata"]["w1mpro"]["Float64"])

    def test_scribe_xmatch_command_is_unaffected(self):
        step, _, _ = self._run()
        payloads = [
            json.loads(call.kwargs["value"])
            for call in step.scribe_producer.producer.produce.call_args_list
        ]
        xmatch_cmds = [p for p in payloads if p.get("step") == "xmatch"]
        self.assertEqual(1, len(xmatch_cmds))
        self.assertEqual("2593m076_ac51-046081", xmatch_cmds[0]["payload"]["oid_catalog"])

    def test_output_message_serializes_against_the_output_schema(self):
        _, _, results = self._run()
        schema = fastavro.schema.load_schema(self.SCHEMA)
        out = io.BytesIO()
        fastavro.schemaless_writer(out, schema, results[0])
        out.seek(0)
        decoded = fastavro.schemaless_reader(out, schema)
        self.assertEqual("allwise", decoded["xmatches"]["catalog"])
        self.assertNotIn("id", decoded["xmatches"]["metadata"])
