"""Headline pins.

Every number quoted in README.md or FINDINGS.md is asserted here. The tolerances
are tight on purpose: these tests exist to fail when a refactor, a dependency
bump or a re-pinned source moves a published number, so that the documents get
re-derived rather than quietly drifting away from the code.

If one of these fails, the fix is to re-run `python -m quietexits.run_all`, update the
documents, and change the pin in the same commit. Never loosen a tolerance to
make a failure go away.
"""

from __future__ import annotations

import pytest

from quietexits.tracks import (
    t02_power_law,
    t03_survival,
    t04_geography,
    t05_cycles,
    t06_track_record,
    t07_falsification,
    t08_coverage,
)

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def t2(panel):
    return t02_power_law.run(panel)


@pytest.fixture(scope="module")
def t3(panel):
    return t03_survival.run(panel, sensitivity=False)


@pytest.fixture(scope="module")
def t4(panel):
    return t04_geography.run(panel)


@pytest.fixture(scope="module")
def t5(panel):
    return t05_cycles.run(panel)


@pytest.fixture(scope="module")
def t6(panel):
    return t06_track_record.run(panel)


class TestTrack1:
    def test_all_validation_checks_pass(self, panel):
        from quietexits.validate import run_checks

        checks = run_checks(panel)
        failed = [c.name for c in checks if not c.passed]
        assert failed == [], f"validation failures: {failed}"
        assert len(checks) == 16

    def test_acquisition_price_disclosure_rate(self, panel):
        c = panel["companies"]
        rate = c.loc[c["outcome"] == "acquired", "outcome_value_usd"].notna().mean()
        assert rate == pytest.approx(0.279, abs=0.005)


class TestTrack2:
    def test_tail_exponent(self, t2):
        assert t2["power_law_fit"]["alpha"] == pytest.approx(2.02, abs=0.02)
        assert t2["power_law_fit"]["xmin"] == pytest.approx(2.6e8, rel=0.01)

    def test_lognormal_is_preferred_but_not_decisively(self, t2):
        ln = t2["lognormal_comparison"]
        assert ln["favours"] == "lognormal"
        assert not ln["decisive"], "verdict became decisive; the README claim must change"
        assert ln["p_value"] == pytest.approx(0.083, abs=0.01)

    def test_concentration_disclosed_only(self, t2):
        c = t2["concentration_disclosed_only"]
        assert c["top_1pct_share"] == pytest.approx(0.213, abs=0.005)
        assert c["top_5pct_share"] == pytest.approx(0.503, abs=0.005)
        assert c["mean_over_median"] == pytest.approx(3.37, abs=0.05)

    def test_concentration_rises_when_failures_are_counted(self, t2):
        disclosed = t2["concentration_disclosed_only"]["top_1pct_share"]
        floor = t2["portfolio_view"]["floor_assumption"]["top_1pct_share"]
        assert floor == pytest.approx(0.527, abs=0.01)
        assert floor > disclosed * 2

    def test_disclosure_is_not_random(self, t2):
        d = t2["disclosure_bias"]
        assert not d["disclosure_is_random"]
        assert d["median_ratio"] == pytest.approx(2.5, abs=0.1)
        assert d["mannwhitney_p"] < 1e-50


class TestTrack3:
    def test_sample_size(self, t3):
        assert t3["n_companies"] == 14658
        assert t3["n_shutdowns"] == 1112

    def test_primary_spec_finds_no_velocity_effect(self, t3):
        h = t3["headline_fixed_window"]
        slow = h["odds_ratios_vs_fast"]["slow_gt24m"]
        assert h["n"] == 8241
        assert slow["odds_ratio"] == pytest.approx(1.228, abs=0.02)
        assert slow["ci"][0] < 1.0 < slow["ci"][1], "CI no longer crosses 1; the headline must change"
        assert slow["p"] > 0.05

    def test_raw_rates_lean_the_other_way_from_the_narrative(self, t3):
        raw = t3["headline_fixed_window"]["raw_shutdown_rate_by_group"]
        assert raw["fast_lt12m"]["rate"] == pytest.approx(0.116, abs=0.005)
        assert raw["slow_gt24m"]["rate"] == pytest.approx(0.092, abs=0.005)
        assert raw["fast_lt12m"]["rate"] > raw["slow_gt24m"]["rate"]

    def test_primary_spec_is_stable_across_windows(self, t3):
        s = t3["window_sensitivity"]["_summary"]
        assert s["all_cis_cross_one"]
        assert s["or_range"][1] - s["or_range"][0] < 0.2

    def test_cox_is_labelled_unidentified(self, t3):
        assert "NOT IDENTIFIED" in t3["cox_status"]
        h = t3["cox_headline_slow_vs_fast_shutdown_hr"]
        assert h["hazard_ratio"] == pytest.approx(0.878, abs=0.01)

    def test_naive_specification_is_badly_biased(self, t3):
        naive = t3["naive_specification_no_left_truncation"]["slow_vs_fast_hazard_ratio"]
        truncated = t3["cox_headline_slow_vs_fast_shutdown_hr"]["hazard_ratio"]
        assert naive == pytest.approx(0.564, abs=0.01)
        assert truncated - naive > 0.25, "the immortal-time gap is real even though the Cox level is not"

    def test_slow_raisers_exit_more_not_less(self, t3):
        exit_hr = t3["cox_exit_competing"]["coefficients"]["velocity_group_slow_gt24m"]
        assert exit_hr["hazard_ratio"] == pytest.approx(1.221, abs=0.02)
        assert exit_hr["ci_low"] > 1.0


class TestTrack4:
    def test_hub_premium(self, t4):
        p = t4["first_round_premium"]
        assert p["pct_premium"] == pytest.approx(30.6, abs=1.0)
        assert p["ci_pct"][0] > 0

    def test_premium_grew_rather_than_shrank(self, t4):
        e = t4["era_interaction_2008"]
        assert e["hub_premium_pre2008_pct"] == pytest.approx(1.4, abs=1.5)
        assert e["hub_premium_post2008_pct"] == pytest.approx(51.2, abs=2.0)
        assert e["interaction_log_coef"] > 0
        assert not e["shrank"]

    def test_hub_companies_reach_round_two_faster(self, t4):
        v = t4["velocity_premium"]
        assert v["hub_months_faster"] == pytest.approx(1.57, abs=0.15)
        assert v["ci_months"][0] > 0

    def test_yc_bay_share_v_shape(self, t4):
        yc = t4["yc_modern_view"]
        by_year = {int(k): v for k, v in yc["bay_share_by_batch_year"].items()}
        assert by_year[2021] == pytest.approx(0.274, abs=0.02)
        assert by_year[2026] == pytest.approx(0.747, abs=0.03)
        assert by_year[2026] > by_year[2021] * 2, "the rebound is the finding"

    def test_linear_trend_is_the_wrong_summary(self, t4):
        # Deliberate pin. The linear trend is near zero because the series is a
        # V, not a line. The README says so; this stops anyone quoting the slope.
        assert abs(t4["yc_modern_view"]["linear_trend_per_year"]) < 0.005


class TestTrack5:
    def test_scope_is_stepdowns_not_down_rounds(self, t5):
        assert "not down-round rate" in t5["scope_note"]

    def test_overall_stepdown_rate(self, t5):
        assert t5["overall_step_down_rate"] == pytest.approx(0.2595, abs=0.005)
        assert t5["n_ladder_pairs"] == 19012

    def test_no_detectable_rate_level_relationship(self, t5):
        c = t5["corr_rate_level"]
        assert c["p"] > 0.05
        assert c["ci"][0] < 0 < c["ci"][1], "CI no longer spans zero; the headline must change"
        assert c["n_years"] == 13

    def test_crisis_years_spike(self, t5):
        e = t5["event_windows"]
        assert e["gfc_2008_2009"] == pytest.approx(0.339, abs=0.01)
        assert e["gfc_2008_2009"] > e["zirp_2010_2015"]


class TestTrack6:
    def test_founder_question_is_unbuildable(self, t6):
        f = t6["founder_question"]
        assert f["founder_identity_available"] is False
        assert all(v == [] for v in f["per_source"].values())

    def test_investor_experience_predicts_round_size(self, t6):
        s = t6["first_round_size"]
        assert s["coef"] == pytest.approx(0.121, abs=0.01)
        assert s["ci"][0] > 0

    def test_investor_experience_predicts_faster_follow_on(self, t6):
        v = t6["months_to_second_round"]
        assert v["coef"] == pytest.approx(-0.83, abs=0.08)
        assert v["ci"][1] < 0

    def test_sector_tails_are_not_distinguishable(self, t2):
        st = t2["sector_tails"]
        g = st["widest_alpha_gap"]
        assert g["n_pairwise_comparisons"] == 15
        assert not g["distinguishable"], "a sector difference appeared; the README claim must change"
        assert g["ci_family_wise"][0] < 0 < g["ci_family_wise"][1]

    def test_sectors_differ_in_level_not_shape(self, t2):
        st = t2["sector_tails"]
        by = st["by_sector"]
        assert by["biotech_health"]["median_exit_usd"] == pytest.approx(2.3e8, rel=0.01)
        assert by["consumer_media"]["median_exit_usd"] == pytest.approx(6.0e7, rel=0.01)
        assert st["level_gap"]["median_exit_ratio"] == pytest.approx(3.83, abs=0.02)
        # Every sector's alpha sits in a narrow band around 2.
        alphas = [v["alpha"] for v in by.values()]
        assert 1.8 < min(alphas) and max(alphas) < 2.3

    def test_sector_disclosure_rates_differ(self, t2):
        by = t2["sector_tails"]["by_sector"]
        assert by["biotech_health"]["acq_price_disclosure_rate"] == pytest.approx(0.442, abs=0.005)
        assert by["enterprise_software"]["acq_price_disclosure_rate"] == pytest.approx(0.238, abs=0.005)

    def test_investor_experience_predicts_lower_shutdown_odds(self, t6):
        s = t6["shutdown_logit"]
        assert s["coef"] == pytest.approx(-0.082, abs=0.01)
        assert s["ci"][1] < 0

    def test_network_breadth_beats_deal_count_on_round_size(self, t6):
        nv = t6["network_vs_volume"]
        assert nv["first_round_size"]["deals_only_adj_r2"] == pytest.approx(0.584, abs=0.005)
        assert nv["first_round_size"]["degree_only_adj_r2"] == pytest.approx(0.614, abs=0.005)
        assert nv["first_round_size"]["degree_beats_deals"]

    def test_deal_count_flips_negative_conditional_on_breadth(self, t6):
        # Holding network breadth fixed, more deals predicts smaller cheques.
        j = t6["network_vs_volume"]["first_round_size"]["joint_model"]
        assert j["log_prior_deals_coef"] < 0
        assert j["log_degree_coef"] > 0

    def test_network_adds_nothing_to_shutdown_prediction(self, t6):
        sh = t6["network_vs_volume"]["shutdown"]
        assert sh["degree_only_odds_ratio"] < 1.0
        assert sh["degree_adds_nothing"], "degree became significant; the verdict must change"

    def test_dollar_weighting_adds_nothing(self, t6):
        w = t6["weighted_network_check"]
        assert w["spearman_degree_vs_weighted_strength"] == pytest.approx(0.998, abs=0.003)
        assert not w["weighting_helps"]
        assert w["adj_r2"]["degree_only"] > w["adj_r2"]["weighted_strength_only"]

    def test_the_collinearity_trap_is_labelled_not_reported_as_a_finding(self, t6):
        # The joint model looks publishable and is meaningless. If this ever stops
        # being true the warning text must change with it.
        warn = t6["weighted_network_check"]["collinearity_warning"]
        assert warn["both_significant"]
        assert warn["opposite_signs"]
        assert "Do not interpret" in warn["note"]

    def test_the_two_measures_are_highly_correlated(self, t6):
        nv = t6["network_vs_volume"]
        assert nv["spearman_deals_vs_degree"] == pytest.approx(0.85, abs=0.02)


@pytest.fixture(scope="module")
def t8(panel):
    return t08_coverage.run(panel)


@pytest.mark.slow
class TestTrack7:
    def test_cross_source_agreement_is_poor(self, panel):
        cs = t07_falsification.cross_source_outcome_agreement(panel)
        assert cs["n_matched"] == 449
        assert cs["exact_agreement_rate"] == pytest.approx(0.512, abs=0.01)
        # The asymmetry is the point: Crunchbase's 2015 snapshot misses later
        # deaths, so its shutdown label is a floor rather than a count.
        assert cs["yc_says_dead_cb_says_alive"] > 10 * cs["cb_says_dead_yc_says_alive"]

    def test_2008_break_is_not_special(self, panel):
        pb = t07_falsification.placebo_break_years(panel["cohort"])
        assert pb["n_significant"] >= 7
        assert "not a uniquely good break" in pb["verdict"]

    def test_bootstrap_never_favours_the_power_law(self, panel):
        b = t07_falsification.bootstrap_tail_verdict(panel, n_boot=50)
        assert b["share_favouring_power_law"] < 0.05
        assert b["alpha_ci"][0] < 2.02 < b["alpha_ci"][1]

    def test_null_calibration_shows_the_lr_test_is_weak(self, panel):
        # Under a true power law the sign of the likelihood ratio is a coin flip
        # and a decisive lognormal verdict essentially never happens. That is
        # what makes the observed non-decisive p interpretable.
        cal = t07_falsification.power_law_null_calibration(panel, n_sim=100)
        assert 0.35 < cal["null_share_favouring_lognormal"] < 0.65
        assert cal["null_share_decisively_lognormal"] < 0.05
        assert "not distinguishable" in cal["verdict"]

    def test_permutation_confirms_no_rate_relationship(self, panel):
        r = t07_falsification.permutation_rate_correlation(panel, n_perm=2000)
        assert r["permutation_p"] > 0.05

    @pytest.mark.slow
    def test_lag_sweep_breaks_the_cox_specification(self, panel):
        # This is the check that demoted the Cox model in track 3. If it ever
        # stops failing the Cox model, track 3's primary specification can be
        # revisited; until then the Cox estimate must not be quoted.
        sweep = t07_falsification.shutdown_lag_sweep()
        lo, hi = sweep["hr_range"]
        assert lo < 1.0 < hi, "the hazard ratio no longer changes sign across the lag"
        assert hi - lo > 0.4
        assert "depends materially" in sweep["verdict"]


class TestTrack8:
    def test_known_universe_size(self, t8):
        c = t8["coverage_vs_known_universe"]
        assert c["n_universe"] == 559
        assert c["overall_coverage"] == pytest.approx(0.803, abs=0.01)

    def test_two_matching_methods_broadly_agree(self, t8):
        # If domain and name matching disagreed often, the coverage estimate
        # would be a matching artefact rather than a measurement.
        c = t8["coverage_vs_known_universe"]
        assert c["both_methods_agree_share"] == pytest.approx(0.676, abs=0.01)
        assert c["conflict_share"] < 0.02

    def test_bay_area_companies_are_recorded_more_often(self, t8):
        c = t8["coverage_vs_known_universe"]
        assert c["coverage_bay_area"] == pytest.approx(0.844, abs=0.01)
        assert c["coverage_elsewhere"] == pytest.approx(0.714, abs=0.01)
        assert c["logit_bay_odds_ratio"] == pytest.approx(2.30, abs=0.05)
        assert c["logit_bay_ci"][0] > 1.0, "the coverage gap is the finding of this track"

    def test_dead_companies_are_recorded_less_often(self, t8):
        c = t8["coverage_vs_known_universe"]
        assert c["logit_dead_odds_ratio"] < 1.0
        assert c["logit_dead_ci"][1] < 1.0
        # Every shutdown rate in the repo is therefore a floor.
        assert c["coverage_by_yc_status"]["Acquired"]["rate"] > c["coverage_by_yc_status"]["Inactive"]["rate"]

    def test_orphan_rate_collapses_after_crunchbase_existed(self, t8):
        o = t8["orphan_first_rounds"]
        assert o["rate_pre_2008"] == pytest.approx(0.271, abs=0.01)
        assert o["rate_2008_onward"] == pytest.approx(0.070, abs=0.005)
        assert o["rate_pre_2008"] > 3 * o["rate_2008_onward"]

    def test_amounts_are_recorded_less_often_for_small_rounds(self, t8):
        a = t8["amount_missingness"]
        assert a["recorded_rate_by_stage"]["seed"] < a["recorded_rate_by_stage"]["series_c"]
        assert a["overall_recorded_rate"] == pytest.approx(0.875, abs=0.005)

    def test_ipw_raises_the_shutdown_rate_and_spares_track4(self, t8):
        ipw = t8["ipw_reweighted_headlines"]
        assert ipw["shutdown_rate"]["unweighted"] == pytest.approx(0.129, abs=0.005)
        assert ipw["shutdown_rate"]["ipw"] == pytest.approx(0.148, abs=0.005)
        assert ipw["hub_premium_pct"]["ipw"] == pytest.approx(31.5, abs=1.0)
        assert abs(ipw["hub_premium_pct"]["ipw"] - ipw["hub_premium_pct"]["unweighted"]) < 3.0

    def test_recording_model_signs_are_as_measured(self, t8):
        c = t8["ipw_reweighted_headlines"]["model_coefficients"]
        assert c["bay"] > 0, "hub companies are recorded more often"
        assert c["dead"] < 0, "dead companies are recorded less often"

    def test_track4_survives_the_coverage_control(self, t8):
        # This is the point of the track: a coverage problem that is real but
        # does not overturn the finding it threatens.
        t4 = t8["track4_under_coverage_control"]
        assert t4["complete_histories_only"]["premium_pct"] == pytest.approx(32.5, abs=1.0)
        assert t4["complete_histories_only"]["premium_post2008_pct"] > 45
        assert "survives" in t4["verdict"]
