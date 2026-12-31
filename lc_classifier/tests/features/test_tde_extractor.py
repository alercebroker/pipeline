import unittest

import numpy as np

from lc_classifier.features.extractors.tde_extractor import (
    TDETailExtractor,
    FleetExtractor,
)
from lc_classifier.examples.data import (
    get_ztf_example,
    get_ztf_forced_training_examples,
    get_elasticc_example,
    get_tde_example,
)

# from lc_classifier.utils import plot_astro_object
from lc_classifier.features.extractors.tde_extractor import ColorVariationExtractor


class TestTDETailExtractor(unittest.TestCase):
    def test_no_diff_flux(self):
        astro_object = get_ztf_example(2)
        feature_extractor = TDETailExtractor(bands=list("gr"))
        feature_extractor.compute_features_single_object(astro_object)
        assert np.all(np.isnan(astro_object.features["value"].values))

    def test_ztf_forced_phot(self):
        astro_object = get_tde_example()
        feature_extractor = TDETailExtractor(bands=list("gr"))
        feature_extractor.compute_features_single_object(astro_object)
        print(astro_object.features)

    def test_insufficient_post_peak_observations(self):
        import pandas as pd
        from lc_classifier.features.core.base import AstroObject

        points = [
            # Band g: brightest observation is last (0 post-peak points)
            ("g", 60000.0, 100.0),
            ("g", 60005.0, 400.0),
            ("g", 60010.0, 1000.0),
            # Band r: only 1 post-peak point (underdetermined 2-param fit)
            ("r", 60000.0, 200.0),
            ("r", 60005.0, 1000.0),
            ("r", 60020.0, 500.0),
            # Band i: 4 post-peak points (valid decay fit control)
            ("i", 60000.0, 1000.0),
            ("i", 60010.0, 700.0),
            ("i", 60030.0, 400.0),
            ("i", 60060.0, 200.0),
            ("i", 60100.0, 100.0),
        ]
        rows = [
            {
                "oid": "test",
                "mjd": mjd,
                "brightness": flux,
                "e_brightness": 5.0,
                "fid": fid,
                "sid": "ztf",
                "tid": "ztf",
                "unit": "diff_flux",
            }
            for fid, mjd, flux in points
        ]
        ao = AstroObject(detections=pd.DataFrame(rows), metadata=pd.DataFrame())
        TDETailExtractor(bands=["g", "r", "i"]).compute_features_single_object(ao)
        feat = {(r["fid"], r["name"]): r["value"] for _, r in ao.features.iterrows()}
        for band, expected_t_d in (("g", 60010.0), ("r", 60005.0)):
            assert np.isnan(feat[(band, "TDE_decay")])
            assert np.isnan(feat[(band, "TDE_decay_chi")])
            assert np.isnan(feat[(band, "TDE_mag0")])
            assert feat[(band, "TDE_mjd_ref")] == expected_t_d
        assert np.isfinite(feat[("i", "TDE_decay")])
        assert np.isfinite(feat[("i", "TDE_decay_chi")])
        assert np.isfinite(feat[("i", "TDE_mag0")])
        assert feat[("i", "TDE_mjd_ref")] == 60000.0


class TestFleetExtractor(unittest.TestCase):
    def test_ztf(self):
        # this object has no diff_flux obs
        astro_object = get_ztf_example(2)
        feature_extractor = FleetExtractor(bands=list("gr"))
        feature_extractor.compute_features_single_object(astro_object)
        self.assertTrue(all(np.isnan(astro_object.features["value"])))
        print(astro_object.features)

    def test_ztf_forced_phot_not_transient(self):
        astro_objects = get_ztf_forced_training_examples()
        # plot_astro_object(astro_objects[0], unit='diff_flux', use_forced_phot=True)
        feature_extractor = FleetExtractor(bands=list("gr"))
        astro_object = astro_objects[0]
        feature_extractor.compute_features_single_object(astro_object)
        print(astro_object.features)

    def test_elasticc(self):
        astro_object = get_elasticc_example()
        feature_extractor = FleetExtractor(bands=list("ugrizY"))
        # plot_astro_object(astro_object, unit='diff_flux', use_forced_phot=True)
        feature_extractor.compute_features_single_object(astro_object)
        print(astro_object.features)


class TestColorVariationExtractor(unittest.TestCase):
    def test_ztf(self):
        # this object has no diff_flux obs
        astro_object = get_ztf_example(2)
        feature_extractor = ColorVariationExtractor(
            window_len=20, band_1="g", band_2="r"
        )
        feature_extractor.compute_features_single_object(astro_object)
        print(astro_object.features)

    def test_ztf_forced_phot_not_transient(self):
        astro_objects = get_ztf_forced_training_examples()
        astro_object = astro_objects[0]
        feature_extractor = ColorVariationExtractor(
            window_len=20, band_1="g", band_2="r"
        )
        feature_extractor.compute_features_single_object(astro_object)
        print(astro_object.features)

    def test_elasticc(self):
        astro_object = get_elasticc_example()
        feature_extractor = ColorVariationExtractor(
            window_len=20, band_1="i", band_2="z"
        )
        feature_extractor.compute_features_single_object(astro_object)
        self.assertTrue(
            len(astro_object.features.dropna()) == 0
        )  # no obs with 'magnitude', just fluxes
