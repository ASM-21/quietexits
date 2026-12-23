"""Track 8 helper tests.

The cross-source matcher moved to `quietexits.matching` and is tested in
test_matching.py, since track 7 now shares it. What remains here is track 8's
own logic: orphan detection and the shape of the coverage output.
"""

from __future__ import annotations

from datetime import date

import pytest

from quietexits.company import Company, Round
from quietexits.panel import companies_frame
from quietexits.tracks import t08_coverage as t8


def _company(cid, stage, year, hub=False, amount=1e6):
    return Company(
        company_id=cid, name=cid, source="crunchbase2015", founding_year=year,
        sector="software_other", hq_country="USA",
        hq_region="SF Bay Area" if hub else "Austin", hq_city="X",
        outcome="active", outcome_date=None,
        funding_rounds=[Round(company_id=cid, round_id=f"{cid}-0", stage=stage,
                              funded_at=date(year, 1, 1), amount_usd=amount)],
    )


class TestOrphanDetection:
    @pytest.fixture
    def frame(self):
        return companies_frame(
            [
                _company("seed_start", "seed", 2010),
                _company("a_start", "series_a", 2010),
                _company("b_start", "series_b", 2010),
                _company("c_start", "series_c", 2010),
                _company("pe_start", "growth_pe", 2010),
                _company("unspec_start", "venture_unspecified", 2010),
            ]
        )

    def test_flags_only_late_first_rounds(self, frame):
        res = t8.orphan_first_rounds(frame)
        assert res["overall_rate"] == pytest.approx(3 / 6)

    def test_seed_and_series_a_are_not_orphans(self):
        f = companies_frame([_company("s", "seed", 2010), _company("a", "series_a", 2010)])
        assert t8.orphan_first_rounds(f)["overall_rate"] == 0.0

    def test_unlettered_venture_is_not_counted_as_orphan(self):
        # An unlettered round has no ladder position, so it cannot be evidence
        # of a missing earlier round.
        f = companies_frame([_company("u", "venture_unspecified", 2010)])
        assert t8.orphan_first_rounds(f)["overall_rate"] == 0.0


@pytest.mark.data
class TestCoverageAgainstRealData:
    def test_coverage_is_a_proper_rate(self, panel):
        c = t8.coverage_against_known_universe()
        assert 0.0 < c["overall_coverage"] <= 1.0
        # Coverage is exactly the non-"none", non-"conflict" share of the universe.
        methods = c["match_methods"]
        matched = sum(v for k, v in methods.items() if k not in ("none", "conflict"))
        assert c["overall_coverage"] == pytest.approx(matched / c["n_universe"], abs=1e-4)

    def test_gap_is_reported_in_percentage_points(self, panel):
        c = t8.coverage_against_known_universe()
        assert c["coverage_gap_pp"] == pytest.approx(
            (c["coverage_bay_area"] - c["coverage_elsewhere"]) * 100, abs=0.02
        )

    def test_amount_missingness_covers_every_stage(self, panel):
        a = t8.amount_missingness(panel["rounds"], panel["cohort"])
        stages = set(panel["rounds"].loc[panel["rounds"]["company_id"].isin(
            set(panel["cohort"]["company_id"])), "stage"])
        assert stages <= set(a["recorded_rate_by_stage"])
        assert all(0 <= v <= 1 for v in a["recorded_rate_by_stage"].values())


@pytest.fixture(scope="module")
def weights(panel):
    return t8.ipw_weights(panel["cohort"])


@pytest.mark.data
class TestInverseProbabilityWeights:
    def test_weights_are_normalised_to_mean_one(self, weights):
        assert float(weights.mean()) == pytest.approx(1.0, abs=1e-9)

    def test_weights_are_positive_and_bounded(self, weights):
        assert (weights > 0).all()
        # A weight above ~5 would mean one company standing in for five, which
        # at this coverage level would indicate the model has extrapolated.
        assert float(weights.max()) < 2.0

    def test_dead_companies_get_larger_weights(self, panel, weights):
        coh = panel["cohort"].assign(w=weights)
        assert coh.loc[coh["shutdown"] == 1, "w"].mean() > coh.loc[coh["shutdown"] == 0, "w"].mean()

    def test_non_hub_companies_get_larger_weights(self, panel, weights):
        coh = panel["cohort"].assign(w=weights)
        assert coh.loc[~coh["is_hub"], "w"].mean() > coh.loc[coh["is_hub"], "w"].mean()

    def test_vintage_is_clipped_to_the_fitted_window(self, panel):
        # A 1996 company must not receive a more extreme weight than a 2005 one
        # purely by extrapolating the year trend.
        coh = panel["cohort"].assign(w=t8.ipw_weights(panel["cohort"]))
        early = coh[coh["first_round_year"] < 2005]
        boundary = coh[coh["first_round_year"] == 2005]
        assert len(early) > 100
        assert float(early["w"].max()) <= float(boundary["w"].max()) + 1e-9

    def test_reweighting_raises_the_shutdown_rate(self, panel):
        res = t8.ipw_reweighted_headlines(panel["cohort"])
        sr = res["shutdown_rate"]
        assert sr["ipw"] > sr["unweighted"], "dead companies are under-recorded, so IPW must raise this"
        assert sr["change_pp"] == pytest.approx(1.89, abs=0.15)

    def test_hub_premium_is_robust_to_reweighting(self, panel):
        res = t8.ipw_reweighted_headlines(panel["cohort"])
        hp = res["hub_premium_pct"]
        assert abs(hp["ipw"] - hp["unweighted"]) < 3.0
        assert res["hub_premium_by_era"]["ipw"]["post2008_pct"] > 45

    def test_scope_limits_are_stated_in_the_output(self, panel):
        res = t8.ipw_reweighted_headlines(panel["cohort"])
        assert "not amount recording" in res["scope"]
        assert "extrapolated" in res["scope"]


@pytest.fixture(scope="module")
def missingness(panel):
    return t8.amount_missingness(panel["rounds"], panel["cohort"])


@pytest.mark.data
class TestClusteredInference:
    """Rounds are nested in companies, so round-level models must cluster.

    This is the quality bar these tests exist to enforce: a pooled round-level
    model with iid errors will report a significant coefficient that a correctly
    clustered one will not.
    """

    def test_clustering_widens_the_interval(self, missingness):
        iid = missingness["hub_ci_iid_do_not_use"]
        clustered = missingness["hub_ci_clustered"]
        assert (clustered[1] - clustered[0]) > (iid[1] - iid[0])

    def test_hub_effect_on_amount_recording_is_not_significant(self, missingness):
        # The headline that would have been wrong without clustering.
        assert missingness["hub_p_iid"] < 0.05
        assert missingness["hub_p_clustered"] > 0.05
        assert missingness["clustering_changes_the_verdict"]
        assert missingness["hub_ci_clustered"][0] < 1.0 < missingness["hub_ci_clustered"][1]

    def test_stage_pattern_survives_regardless(self, missingness):
        # The finding that does hold: small rounds report amounts far less often.
        by_stage = missingness["recorded_rate_by_stage"]
        assert by_stage["seed"] < 0.80
        assert by_stage["series_e_plus"] > 0.93

    def test_rounds_really_are_nested(self, missingness):
        assert missingness["n_rounds"] > missingness["n_companies"]
