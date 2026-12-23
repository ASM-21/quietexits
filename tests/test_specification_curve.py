"""Track 9 tests.

The specification curve is only meaningful if two things hold: the grid contains
defensible specifications, and the point marked "preferred" is genuinely the one
the repository reports. Both failed at first, so both are tested.
"""

from __future__ import annotations

import numpy as np
import pytest

from quietexits.tracks import t03_survival, t04_geography
from quietexits.tracks import t09_specification_curve as t9

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def hub(panel):
    return t9.hub_premium_curve(panel["cohort"])


@pytest.fixture(scope="module")
def velocity(panel):
    return t9.velocity_curve(panel["cohort"])


class TestPreferredSpecificationIsReal:
    """The percentile is worthless if it marks a model nobody ships.

    This caught a live error: the velocity grid marked stage_control=True as
    preferred while track 3 ships without a stage control, so the curve was
    locating the wrong model.
    """

    def test_hub_preferred_matches_shipped_estimate(self, panel, hub):
        shipped = t04_geography.first_round_premium(panel["cohort"])["pct_premium"]
        assert hub["preferred_specification_estimate"] == pytest.approx(shipped, abs=0.05)

    def test_velocity_preferred_matches_shipped_estimate(self, panel, velocity):
        shipped = t03_survival.fixed_window_logit(panel["cohort"], window_months=48)
        or_shipped = shipped["odds_ratios_vs_fast"]["slow_gt24m"]["odds_ratio"]
        assert velocity["preferred_specification_estimate"] == pytest.approx(or_shipped, abs=0.005)


class TestForbiddenControls:
    def test_post_treatment_controls_are_named_and_excluded(self):
        # n_equity_rounds is downstream of survival. Including it drove the odds
        # ratio to 0.64 and produced a confident result contradicting track 3.
        assert "n_equity_rounds" in t9.FORBIDDEN_VELOCITY_CONTROLS

    def test_exposure_is_not_a_researcher_degree_of_freedom(self):
        # Slow raisers reach their second round later and so have less observed
        # time to be seen failing. Exposure must be controlled in every spec.
        assert "exposure_years" not in t9.VELOCITY_FACTORS


class TestHubPremiumIsRobust:
    def test_every_specification_agrees(self, hub):
        assert hub["n_specifications"] == 512
        assert hub["share_significant_and_same_sign"] == 1.0
        assert hub["range"][0] > 0

    def test_preferred_estimate_is_not_cherry_picked(self, hub):
        # Below the median: the shipped number is the conservative one.
        assert 20 < hub["preferred_specification_percentile"] < 60


class TestVelocityNullIsRobust:
    def test_no_specification_finds_an_effect(self, velocity):
        assert velocity["n_specifications"] == 256
        assert velocity["share_significant_at_05"] == 0.0

    def test_median_sits_near_the_null(self, velocity):
        assert 0.9 < velocity["median"] < 1.25

    def test_preferred_estimate_is_high_within_the_curve(self, velocity):
        # Worth stating plainly: the shipped estimate sits high in its own
        # distribution. It does not change the conclusion, because no
        # specification is significant, but it is the kind of thing that
        # should be visible rather than buried.
        assert velocity["preferred_specification_percentile"] > 70


class TestGridIntegrity:
    def test_grid_size_matches_the_declared_factors(self):
        expected_hub = int(np.prod([len(v) for v in t9.HUB_FACTORS.values()]))
        expected_vel = int(np.prod([len(v) for v in t9.VELOCITY_FACTORS.values()]))
        assert expected_hub == 512
        assert expected_vel == 256

    def test_preferred_values_exist_in_the_grid(self):
        for factor, value in t9.HUB_PREFERRED.items():
            assert value in t9.HUB_FACTORS[factor], f"{factor}={value} not in grid"
        for factor, value in t9.VELOCITY_PREFERRED.items():
            assert value in t9.VELOCITY_FACTORS[factor], f"{factor}={value} not in grid"
