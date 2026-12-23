"""Estimator tests. These check that the machinery is right, independently of
what it says about venture capital."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from quietexits.company import Company, Round
from quietexits.panel import rounds_frame
from quietexits.tracks import t02_power_law as t2
from quietexits.tracks import t05_cycles as t5


class TestPowerLawEstimator:
    def test_recovers_known_alpha(self):
        # Inverse-transform sample from a continuous power law with alpha=2.5.
        rng = np.random.default_rng(7)
        alpha, xmin, n = 2.5, 10.0, 20000
        x = xmin * (1 - rng.random(n)) ** (-1 / (alpha - 1))
        fit = t2.fit_power_law(x)
        assert fit.alpha == pytest.approx(alpha, abs=0.08)
        assert fit.ks_distance < 0.03

    def test_recovers_alpha_with_a_contaminated_body(self):
        # A power-law tail glued onto a lognormal body: xmin selection should
        # find the tail rather than fitting the whole thing.
        rng = np.random.default_rng(11)
        alpha, xmin = 2.2, 50.0
        tail = xmin * (1 - rng.random(8000)) ** (-1 / (alpha - 1))
        body = rng.lognormal(0.5, 0.6, 8000)
        fit = t2.fit_power_law(np.concatenate([tail, body]))
        assert fit.alpha == pytest.approx(alpha, abs=0.15)
        assert fit.xmin >= xmin * 0.5

    def test_rejects_tiny_samples(self):
        with pytest.raises(ValueError, match="at least 20"):
            t2.fit_power_law(np.array([1.0, 2.0, 3.0]))

    def test_ignores_non_positive_values(self):
        rng = np.random.default_rng(3)
        x = 10.0 * (1 - rng.random(3000)) ** (-1 / 1.5)
        fit_clean = t2.fit_power_law(x)
        fit_dirty = t2.fit_power_law(np.concatenate([x, np.zeros(50)]))
        assert fit_dirty.alpha == pytest.approx(fit_clean.alpha, abs=0.05)


class TestModelComparison:
    @pytest.mark.parametrize("alpha", [1.5, 2.0, 2.5, 3.5])
    def test_cannot_reject_a_true_power_law(self, alpha):
        # The correct behaviour, and the one the literature reports: on genuine
        # power-law data a truncated lognormal with a large sigma mimics the
        # tail closely enough that the likelihood ratio is not decisive. The
        # sign of R is noise here; only decisiveness is meaningful. This is why
        # track 2 reports "not distinguishable" rather than "it is a power law".
        rng = np.random.default_rng(21)
        x = 10.0 * (1 - rng.random(30000)) ** (-1 / (alpha - 1))
        res = t2.compare_lognormal(x, 10.0)
        assert not res["decisive"]

    def test_prefers_lognormal_on_lognormal_data(self):
        rng = np.random.default_rng(22)
        x = rng.lognormal(3.0, 2.0, 20000)
        res = t2.compare_lognormal(x, np.percentile(x, 70))
        assert res["favours"] == "lognormal"
        assert res["decisive"]


class TestConcentration:
    def test_gini_of_equal_values_is_zero(self):
        assert t2._gini(np.ones(500)) == pytest.approx(0.0, abs=1e-9)

    def test_gini_of_maximal_inequality_approaches_one(self):
        v = np.concatenate([np.zeros(999), [1.0]])
        assert t2._gini(v) > 0.99

    def test_top_shares_sum_correctly(self):
        v = np.arange(1, 1001, dtype=float)
        c = t2.concentration(v)
        assert 0 < c["top_1pct_share"] < c["top_5pct_share"] < c["top_10pct_share"] < 1

    def test_mean_over_median_is_one_for_symmetric_data(self):
        c = t2.concentration(np.arange(1, 1002, dtype=float))
        assert c["mean_over_median"] == pytest.approx(1.0, abs=0.01)


def _rounds(cid, specs):
    return Company(
        company_id=cid, name=cid, source="crunchbase2015", founding_year=2008,
        sector="x", hq_country="USA", hq_region="X", hq_city="X",
        outcome="active", outcome_date=None,
        funding_rounds=[
            Round(company_id=cid, round_id=f"{cid}-{i}", stage=s, funded_at=d, amount_usd=a)
            for i, (s, d, a) in enumerate(specs)
        ],
    )


class TestStepDownDetection:
    def test_flags_a_smaller_later_round_on_the_ladder(self):
        c = _rounds("a", [("series_a", date(2010, 1, 1), 10e6), ("series_b", date(2012, 1, 1), 4e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert bool(pairs["step_down"].iloc[0])

    def test_does_not_flag_a_larger_later_round(self):
        c = _rounds("b", [("series_a", date(2010, 1, 1), 4e6), ("series_b", date(2012, 1, 1), 10e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert not bool(pairs["step_down"].iloc[0])

    def test_ignores_pairs_involving_unlettered_venture_rounds(self):
        c = _rounds("c", [("venture_unspecified", date(2010, 1, 1), 10e6),
                          ("series_b", date(2012, 1, 1), 4e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert not bool(pairs["ladder_pair"].iloc[0])
        assert not bool(pairs["step_down"].iloc[0])

    def test_ignores_debt_rounds_entirely(self):
        c = _rounds("d", [("series_a", date(2010, 1, 1), 10e6), ("debt", date(2012, 1, 1), 1e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert len(pairs) == 0

    def test_does_not_flag_a_step_backward_down_the_ladder(self):
        # A "series_a after series_b" sequence is a data oddity, not a step-down.
        c = _rounds("e", [("series_b", date(2010, 1, 1), 10e6), ("series_a", date(2012, 1, 1), 4e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert not bool(pairs["ladder_pair"].iloc[0])

    def test_requires_both_amounts(self):
        c = _rounds("f", [("series_a", date(2010, 1, 1), None), ("series_b", date(2012, 1, 1), 4e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert len(pairs) == 0

    def test_same_stage_pair_counts(self):
        c = _rounds("g", [("seed", date(2010, 1, 1), 2e6), ("seed", date(2011, 1, 1), 1e6)])
        pairs = t5.round_pairs(rounds_frame([c]))
        assert bool(pairs["step_down"].iloc[0])


@pytest.mark.data
class TestStepDownClustering:
    def test_clustered_ci_is_reported_and_contains_the_rate(self, panel):
        res = t5.step_down_rate_with_clustered_ci(t5.round_pairs(panel["rounds"]))
        lo, hi = res["ci_clustered"]
        assert lo < res["rate"] < hi

    def test_within_company_correlation_is_negligible_here(self, panel):
        # Unlike the amount-recording model, clustering barely moves this one.
        # Recorded so that a future change in the panel would surface if that
        # stopped being true.
        res = t5.step_down_rate_with_clustered_ci(t5.round_pairs(panel["rounds"]))
        assert res["se_inflation_vs_iid"] == pytest.approx(0.99, abs=0.05)
        assert res["pairs_per_company"] == pytest.approx(1.63, abs=0.05)


@pytest.mark.data
class TestRateSeries:
    def test_rate_series_covers_the_analysis_window(self):
        rates = t5.load_rates()
        assert rates["year"].min() <= 1995
        assert rates["year"].max() >= 2015
        assert rates["gs10"].between(0.5, 20).all()
