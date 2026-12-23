"""Panel construction tests. Synthetic fixtures where possible, real data where
the point is that the real data has a specific property."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from quietexits.company import Company, Round
from quietexits.panel import PanelConfig, cohort, companies_frame, rounds_frame


def mk(cid, outcome, rounds, founding_year=2008, region="SF Bay Area", acq_date=None, value=None):
    return Company(
        company_id=cid, name=cid, source="crunchbase2015", founding_year=founding_year,
        sector="software_other", hq_country="USA", hq_region=region, hq_city="X",
        outcome=outcome, outcome_date=acq_date, outcome_value_usd=value,
        outcome_value_source="disclosed_acq_price" if value else None,
        funding_rounds=[
            Round(company_id=cid, round_id=f"{cid}-{i}", stage=s, funded_at=d, amount_usd=a)
            for i, (s, d, a) in enumerate(rounds)
        ],
    )


@pytest.fixture
def synthetic():
    return [
        # fast raiser, still alive
        mk("fast", "active", [("seed", date(2008, 1, 1), 1e6), ("series_a", date(2008, 7, 1), 5e6)]),
        # slow raiser, shut down
        mk("slow", "shutdown", [("seed", date(2008, 1, 1), 1e6), ("series_a", date(2011, 1, 1), 5e6)]),
        # single round only
        mk("single", "active", [("seed", date(2009, 1, 1), 5e5)]),
        # acquired with a disclosed price
        mk("acq", "acquired", [("seed", date(2008, 1, 1), 1e6)],
           acq_date=date(2012, 6, 1), value=5e7),
        # debt only: no equity rounds at all
        mk("debt", "active", [("debt", date(2010, 1, 1), 2e6)]),
    ]


class TestCompaniesFrame:
    def test_months_to_second_round(self, synthetic):
        df = companies_frame(synthetic).set_index("company_id")
        assert df.loc["fast", "months_to_second_round"] == pytest.approx(6.0, abs=0.3)
        assert df.loc["slow", "months_to_second_round"] == pytest.approx(36.0, abs=0.5)
        assert pd.isna(df.loc["single", "months_to_second_round"])

    def test_debt_only_company_has_no_first_round(self, synthetic):
        df = companies_frame(synthetic).set_index("company_id")
        assert pd.isna(df.loc["debt", "first_round_date"])
        assert df.loc["debt", "n_equity_rounds"] == 0

    def test_shutdown_duration_uses_assumed_lag(self, synthetic):
        cfg = PanelConfig(shutdown_lag_months=18)
        df = companies_frame(synthetic, cfg).set_index("company_id")
        # last equity round 2011-01-01 plus 18 months, measured from 2008-01-01
        assert df.loc["slow", "duration_months"] == pytest.approx(36 + 18, abs=1.0)
        assert df.loc["slow", "event_shutdown"] == 1

    def test_lag_changes_shutdown_duration_but_not_censored_ones(self, synthetic):
        a = companies_frame(synthetic, PanelConfig(shutdown_lag_months=0)).set_index("company_id")
        b = companies_frame(synthetic, PanelConfig(shutdown_lag_months=36)).set_index("company_id")
        assert b.loc["slow", "duration_months"] > a.loc["slow", "duration_months"]
        assert a.loc["fast", "duration_months"] == pytest.approx(b.loc["fast", "duration_months"])

    def test_acquisition_uses_real_date_not_snapshot(self, synthetic):
        df = companies_frame(synthetic).set_index("company_id")
        # 2008-01-01 to 2012-06-01 is about 53 months, well short of the snapshot
        assert df.loc["acq", "duration_months"] == pytest.approx(53, abs=1.5)
        assert df.loc["acq", "event_shutdown"] == 0

    def test_censored_companies_run_to_snapshot(self, synthetic):
        df = companies_frame(synthetic).set_index("company_id")
        expected = (pd.Timestamp(PanelConfig().snapshot) - pd.Timestamp("2008-01-01")).days / 30.4375
        assert df.loc["fast", "duration_months"] == pytest.approx(expected, abs=0.5)

    def test_shutdown_never_extends_past_snapshot(self, synthetic):
        late = mk("late", "shutdown", [("seed", date(2015, 1, 1), 1e6)])
        df = companies_frame(synthetic + [late]).set_index("company_id")
        snap = pd.Timestamp(PanelConfig().snapshot)
        assert df.loc["late", "assumed_shutdown_date"] <= snap


class TestCohort:
    def test_window_filters(self, synthetic):
        df = companies_frame(synthetic)
        c = cohort(df, PanelConfig(cohort_start=2009, cohort_end=2012))
        assert set(c["company_id"]) == {"single"}

    def test_requires_a_dated_first_round(self, synthetic):
        c = cohort(companies_frame(synthetic))
        assert "debt" not in set(c["company_id"])

    def test_all_durations_positive(self, synthetic):
        c = cohort(companies_frame(synthetic))
        assert (c["duration_months"] > 0).all()


class TestRoundsFrame:
    def test_sorted_within_company(self, synthetic):
        r = rounds_frame(synthetic)
        for _, g in r.groupby("company_id"):
            d = g["funded_at"].dropna()
            assert list(d) == sorted(d)

    def test_stage_order_present_for_ladder_stages(self, synthetic):
        r = rounds_frame(synthetic)
        assert r.loc[r["stage"] == "series_a", "stage_order"].notna().all()
        assert r.loc[r["stage"] == "debt", "stage_order"].isna().all()


@pytest.mark.data
class TestRealPanel:
    def test_shape_is_stable(self, panel):
        # Pinned. If a source is re-pinned these move, and every headline number
        # in FINDINGS.md must be re-derived rather than edited.
        assert len(panel["companies"]) == 66368
        assert len(panel["rounds"]) == 114949
        assert len(panel["cohort"]) == 32314
        assert len(panel["yc"]) == 6144

    def test_no_round_after_snapshot(self, panel):
        assert panel["rounds"]["funded_at"].max() <= pd.Timestamp(PanelConfig().snapshot)

    def test_exit_value_only_on_acquisitions(self, panel):
        c = panel["companies"]
        assert c.loc[c["outcome"] != "acquired", "outcome_value_usd"].isna().all()

    def test_yc_carries_no_funding(self, panel):
        assert (panel["yc"]["n_rounds"] == 0).all()
        assert panel["yc"]["total_raised_usd"].isna().all() or (panel["yc"]["total_raised_usd"] == 0).all()

    def test_cohort_is_a_subset_of_companies(self, panel):
        assert set(panel["cohort"]["company_id"]) <= set(panel["companies"]["company_id"])
