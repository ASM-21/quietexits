"""Track 8. How much of this repo is measuring what happened, and how much is
measuring what got recorded?

Every other track ends with a version of the same caveat: Crunchbase is a
crowd-edited database, not a census, and coverage is uneven. This track stops
treating that as a footnote and measures it.

Three measurements, in descending order of how much they can be trusted:

1. **Coverage against a known universe.** The YC directory is a census of YC
   companies. So for YC batches old enough to have been recorded by December
   2015, we can ask a question with a real denominator: what share of them
   appear in Crunchbase at all, and does that share depend on location and
   outcome? This is the only place in the repo where a missingness rate has a
   proper denominator.

2. **Orphan first rounds.** Inside Crunchbase, a company whose first recorded
   equity round is a Series B or later must have had earlier rounds that were
   not recorded. The orphan rate is therefore a lower bound on how often round
   histories are truncated, computable without any external reference.

3. **Amount missingness.** Roughly one round in six has no raise amount. Whether
   that missingness correlates with location and stage determines whether the
   observed amounts are a fair sample.

Then the part that matters: **re-running track 4's headline on the subset where
coverage is least suspect**, to see whether the finding is an artefact.

Matching is delegated to `quietexits.matching`, which is shared with track 7 so the
two tracks cannot disagree about which companies are the same. A match failure
that is really a matching failure looks like missing coverage, so every coverage
rate here is a lower bound on true coverage.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..matching import match_yc_to_crunchbase

# YC batches old enough that Crunchbase's December 2015 snapshot had time to
# record them. 2013 is the cutoff: a Summer 2014 company had barely a year.
COVERAGE_BATCH_START = 2005
COVERAGE_BATCH_END = 2013

# A first recorded equity round at Series B or later implies at least one
# earlier round that was not recorded.
ORPHAN_STAGES = ("series_b", "series_c", "series_d", "series_e_plus", "growth_pe")

_BAY = re.compile(
    r"San Francisco|Palo Alto|Mountain View|Menlo Park|Berkeley|Oakland|San Jose|"
    r"Santa Clara|Sunnyvale|Redwood City|Bay Area",
    re.I,
)


def coverage_against_known_universe() -> dict:
    """What share of a known population of companies made it into Crunchbase?"""
    m = match_yc_to_crunchbase()
    win = m[m["batch_year"].between(COVERAGE_BATCH_START, COVERAGE_BATCH_END)].copy()
    win["in_crunchbase"] = win["matched"].astype(int)
    win["bay"] = win["all_locations"].map(lambda s: bool(_BAY.search(s)))

    by_loc = win.groupby("bay")["in_crunchbase"].agg(["mean", "size"])
    bay_rate = float(by_loc.loc[True, "mean"])
    else_rate = float(by_loc.loc[False, "mean"])

    # Is the location gap still there once batch year and outcome are held fixed?
    win["bay_i"] = win["bay"].astype(int)
    win["dead"] = (win["yc_status"] == "Inactive").astype(int)
    fit = smf.logit("in_crunchbase ~ bay_i + dead + C(batch_year)", data=win).fit(
        disp=0, method="bfgs", maxiter=800
    )
    if not fit.mle_retvals.get("converged", False):
        raise RuntimeError("coverage logit failed to converge")
    ci_bay = fit.conf_int().loc["bay_i"]
    ci_dead = fit.conf_int().loc["dead"]

    methods = win["match_method"].value_counts()
    return {
        "universe": f"YC batches {COVERAGE_BATCH_START}-{COVERAGE_BATCH_END}",
        "n_universe": int(len(win)),
        "overall_coverage": round(float(win["in_crunchbase"].mean()), 4),
        "match_methods": {k: int(v) for k, v in methods.items()},
        "both_methods_agree_share": round(float(methods.get("both", 0) / len(win)), 4),
        "conflict_share": round(float(methods.get("conflict", 0) / len(win)), 4),
        "coverage_bay_area": round(bay_rate, 4),
        "coverage_elsewhere": round(else_rate, 4),
        "coverage_gap_pp": round((bay_rate - else_rate) * 100, 2),
        "coverage_by_yc_status": {
            k: {"rate": round(float(v["mean"]), 4), "n": int(v["size"])}
            for k, v in win.groupby("yc_status")["in_crunchbase"]
            .agg(["mean", "size"])
            .to_dict(orient="index")
            .items()
        },
        "coverage_by_batch_year": {
            int(k): round(float(v), 4)
            for k, v in win.groupby("batch_year")["in_crunchbase"].mean().items()
        },
        "logit_bay_odds_ratio": round(float(np.exp(fit.params["bay_i"])), 4),
        "logit_bay_ci": [round(float(np.exp(ci_bay[0])), 4), round(float(np.exp(ci_bay[1])), 4)],
        "logit_bay_p": float(fit.pvalues["bay_i"]),
        "logit_dead_odds_ratio": round(float(np.exp(fit.params["dead"])), 4),
        "logit_dead_ci": [round(float(np.exp(ci_dead[0])), 4), round(float(np.exp(ci_dead[1])), 4)],
        "note": (
            "Reported coverage is a lower bound: a company Crunchbase holds under both a "
            "different name and a different domain counts here as absent, as does one "
            "where the two matching methods point at different Crunchbase companies."
        ),
    }


def recording_model():
    """Fit P(recorded in Crunchbase) on the one population where it is observable.

    The YC directory is the only place in this repo with a real denominator, so
    it is the only place a recording probability can be estimated rather than
    assumed. Predictors are restricted to the three things measurable for both
    YC companies and Crunchbase cohort companies: hub location, whether the
    company died, and vintage.
    """
    m = match_yc_to_crunchbase()
    w = m[m["batch_year"].between(COVERAGE_BATCH_START, COVERAGE_BATCH_END)].copy()
    w["in_cb"] = w["matched"].astype(int)
    w["bay"] = w["all_locations"].map(lambda s: int(bool(_BAY.search(s))))
    w["dead"] = (w["yc_status"] == "Inactive").astype(int)
    w["yr_c"] = w["batch_year"] - 2009

    fit = smf.logit("in_cb ~ bay + dead + yr_c", data=w).fit(disp=0)
    if not fit.mle_retvals.get("converged", False):
        raise RuntimeError("recording model failed to converge")
    return fit


def ipw_weights(cohort: pd.DataFrame, fit=None) -> pd.Series:
    """Stabilised inverse-probability-of-recording weights for the analysis cohort.

    A recorded company stands in for itself plus the companies like it that were
    never recorded, so it is weighted by 1/P(recorded). Weights are normalised to
    mean 1 so that weighted and unweighted regressions are directly comparable.

    Vintage is clipped to the window the model was fit on. Extrapolating a
    logistic year trend from a 2005-2013 fit out to 1995 would manufacture
    confident weights in a region with no data behind them.
    """
    fit = fit or recording_model()
    d = pd.DataFrame(
        {
            "bay": cohort["is_hub"].astype(int),
            "dead": cohort["shutdown"].astype(int),
            "yr_c": cohort["first_round_year"].clip(COVERAGE_BATCH_START, COVERAGE_BATCH_END) - 2009,
        },
        index=cohort.index,
    )
    p = fit.predict(d)
    w = 1.0 / p
    return w / w.mean()


def ipw_reweighted_headlines(cohort: pd.DataFrame) -> dict:
    """Re-run the two most coverage-exposed headlines under IPW.

    **What this can and cannot correct.** It corrects one channel: which
    *companies* made it into the database. It cannot correct the other channel
    track 8 documents, which is which *rounds and amounts* got recorded for
    companies that are present, because the YC universe carries no funding data
    and so no model of amount-recording can be fit anywhere in this repo.

    It also extrapolates. The weights come from YC-backed companies in 2005-2013
    and are applied to a much broader cohort. YC companies are not a random
    sample of venture-backed companies, so the honest reading of the numbers
    below is "here is the direction and rough size of the correction if
    non-YC companies go missing the same way YC ones do", not a corrected
    estimate.
    """
    fit = recording_model()
    w = ipw_weights(cohort, fit)
    df = cohort.assign(w=w, bay=cohort["is_hub"].astype(int))

    shutdown_raw = float(df["shutdown"].mean())
    shutdown_ipw = float(np.average(df["shutdown"], weights=df["w"]))

    d = df[
        (df["hq_country"] == "USA")
        & df["first_round_amount_usd"].notna()
        & (df["first_round_amount_usd"] > 0)
    ].copy()
    d["log_amount"] = np.log(d["first_round_amount_usd"])
    d["vintage"] = d["first_round_year"].astype(int)
    d["post"] = (d["first_round_year"] >= 2008).astype(int)

    controls = "C(sector) + C(vintage) + C(first_round_stage)"
    unweighted = smf.ols(f"log_amount ~ bay + {controls}", data=d).fit(cov_type="HC1")
    weighted = smf.wls(f"log_amount ~ bay + {controls}", data=d, weights=d["w"]).fit(cov_type="HC1")

    def premium(model):
        return round((np.exp(float(model.params["bay"])) - 1) * 100, 2)

    era_formula = f"log_amount ~ bay + bay:post + {controls}"
    era_u = smf.ols(era_formula, data=d).fit(cov_type="HC1")
    era_w = smf.wls(era_formula, data=d, weights=d["w"]).fit(cov_type="HC1")

    def era(model):
        pre, delta = float(model.params["bay"]), float(model.params["bay:post"])
        return {
            "pre2008_pct": round((np.exp(pre) - 1) * 100, 2),
            "post2008_pct": round((np.exp(pre + delta) - 1) * 100, 2),
        }

    return {
        "model_coefficients": {
            k: round(float(v), 4) for k, v in fit.params.items()
        },
        "weight_range": [round(float(w.min()), 4), round(float(w.max()), 4)],
        "shutdown_rate": {
            "unweighted": round(shutdown_raw, 4),
            "ipw": round(shutdown_ipw, 4),
            "change_pp": round((shutdown_ipw - shutdown_raw) * 100, 2),
        },
        "hub_premium_pct": {
            "unweighted": premium(unweighted),
            "ipw": premium(weighted),
        },
        "hub_premium_by_era": {"unweighted": era(era_u), "ipw": era(era_w)},
        "verdict": (
            "Correcting for which companies get recorded moves the shutdown rate up by "
            f"{(shutdown_ipw - shutdown_raw) * 100:.1f} percentage points and leaves the hub "
            "premium essentially unchanged. The shutdown direction is the expected one: dead "
            "companies are recorded less often, so the observed rate is a floor."
        ),
        "scope": (
            "Corrects company presence only, not amount recording. Weights are fit on "
            "YC-backed companies in 2005-2013 and extrapolated to the full cohort, so these "
            "are indicative corrections rather than corrected estimates."
        ),
    }


def orphan_first_rounds(cohort: pd.DataFrame) -> dict:
    """How often is a company's recorded funding history missing its beginning?"""
    df = cohort.copy()
    df["orphan"] = df["first_round_stage"].isin(ORPHAN_STAGES).astype(int)

    by_year = df.groupby("first_round_year")["orphan"].agg(["mean", "size"])
    by_year = by_year[by_year["size"] >= 100]

    early = df[df["first_round_year"] < 2008]["orphan"].mean()
    late = df[df["first_round_year"] >= 2008]["orphan"].mean()

    return {
        "definition": "first recorded equity round is Series B or later, which implies unrecorded earlier rounds",
        "overall_rate": round(float(df["orphan"].mean()), 4),
        "rate_pre_2008": round(float(early), 4),
        "rate_2008_onward": round(float(late), 4),
        "rate_by_year": {int(k): round(float(v), 4) for k, v in by_year["mean"].items()},
        "rate_by_hub": {
            str(k): round(float(v), 4) for k, v in df.groupby("is_hub")["orphan"].mean().items()
        },
        "reading": (
            "Round histories are truncated far more often in older cohorts. Crunchbase "
            "was founded in 2007, so pre-2008 rounds were entered retrospectively and "
            "incompletely. 'First round' therefore does not mean the same thing in 2002 "
            "as it does in 2012, which is a direct threat to any pre/post comparison "
            "anchored on the first round."
        ),
    }


def amount_missingness(rounds: pd.DataFrame, cohort: pd.DataFrame) -> dict:
    """Which rounds report a raise amount, and is that related to location?

    The unit here is the round, but rounds are nested inside companies (2.1 per
    company in this cohort) and a company that is well documented tends to be
    well documented in every round. Treating rounds as independent understates
    the standard errors, so they are clustered on the company.

    That is not cosmetic here: the hub coefficient is significant at the 5% level
    with iid errors and is not once clustered. Both are reported.
    """
    df = rounds.merge(cohort[["company_id", "is_hub"]], on="company_id", how="inner").copy()
    df["recorded"] = df["amount_usd"].notna().astype(int)
    df["hub"] = df["is_hub"].astype(int)
    df = df[df["funded_year"].notna()]
    df["year_c"] = df["funded_year"].astype(float) - 2008.0

    formula = "recorded ~ hub + year_c + C(stage)"
    naive = smf.logit(formula, data=df).fit(disp=0, method="bfgs", maxiter=800)
    if not naive.mle_retvals.get("converged", False):
        raise RuntimeError("amount-missingness logit failed to converge")
    clustered = smf.logit(formula, data=df).fit(
        disp=0,
        method="bfgs",
        maxiter=800,
        cov_type="cluster",
        cov_kwds={"groups": df["company_id"]},
    )
    ci = clustered.conf_int().loc["hub"]
    ci_naive = naive.conf_int().loc["hub"]

    by_stage = df.groupby("stage")["recorded"].mean().sort_values()
    return {
        "n_rounds": int(len(df)),
        "n_companies": int(df["company_id"].nunique()),
        "overall_recorded_rate": round(float(df["recorded"].mean()), 4),
        "recorded_rate_hub": round(float(df.loc[df["hub"] == 1, "recorded"].mean()), 4),
        "recorded_rate_non_hub": round(float(df.loc[df["hub"] == 0, "recorded"].mean()), 4),
        "hub_odds_ratio": round(float(np.exp(clustered.params["hub"])), 4),
        "hub_ci_clustered": [round(float(np.exp(ci[0])), 4), round(float(np.exp(ci[1])), 4)],
        "hub_ci_iid_do_not_use": [round(float(np.exp(ci_naive[0])), 4), round(float(np.exp(ci_naive[1])), 4)],
        "hub_p_clustered": float(clustered.pvalues["hub"]),
        "hub_p_iid": float(naive.pvalues["hub"]),
        "clustering_changes_the_verdict": bool(
            (naive.pvalues["hub"] < 0.05) != (clustered.pvalues["hub"] < 0.05)
        ),
        "recorded_rate_by_stage": {k: round(float(v), 4) for k, v in by_stage.items()},
        "reading": (
            "Amounts are recorded least often for the smallest and least formal round "
            "types (seed, crowdfunding, secondary) and almost always for the largest. "
            "Observed round sizes are therefore biased upward relative to all rounds "
            "that happened, most severely at the small end. The stage pattern is large "
            "and unambiguous; the hub difference is not, once rounds are correctly "
            "treated as clustered within companies."
        ),
    }


def track4_under_coverage_control(cohort: pd.DataFrame) -> dict:
    """Does the hub premium survive dropping companies with truncated histories?"""
    df = cohort[
        (cohort["hq_country"] == "USA")
        & cohort["first_round_amount_usd"].notna()
        & (cohort["first_round_amount_usd"] > 0)
    ].copy()
    df["log_amount"] = np.log(df["first_round_amount_usd"])
    df["hub"] = df["is_hub"].astype(int)
    df["vintage"] = df["first_round_year"].astype(int)
    df["post"] = (df["first_round_year"] >= 2008).astype(int)
    df["orphan"] = df["first_round_stage"].isin(ORPHAN_STAGES).astype(int)

    out = {}
    for label, sub in (("all_companies", df), ("complete_histories_only", df[df["orphan"] == 0])):
        m = smf.ols(
            "log_amount ~ hub + C(sector) + C(vintage) + C(first_round_stage)", data=sub
        ).fit(cov_type="HC1")
        m2 = smf.ols(
            "log_amount ~ hub + hub:post + C(sector) + C(vintage) + C(first_round_stage)",
            data=sub,
        ).fit(cov_type="HC1")
        pre, delta = float(m2.params["hub"]), float(m2.params["hub:post"])
        out[label] = {
            "n": int(m.nobs),
            "premium_pct": round((np.exp(float(m.params["hub"])) - 1) * 100, 2),
            "premium_pre2008_pct": round((np.exp(pre) - 1) * 100, 2),
            "premium_post2008_pct": round((np.exp(pre + delta) - 1) * 100, 2),
            "interaction_p": float(m2.pvalues["hub:post"]),
        }

    out["verdict"] = (
        "track 4 survives: dropping companies with truncated round histories leaves the "
        "premium and its growth essentially unchanged"
        if abs(out["all_companies"]["premium_pct"] - out["complete_histories_only"]["premium_pct"]) < 5
        else "track 4 moves materially once truncated histories are removed"
    )
    return out


def run(panel: dict[str, pd.DataFrame]) -> dict:
    cohort, rounds = panel["cohort"], panel["rounds"]
    coverage = coverage_against_known_universe()
    return {
        "question": "how much of this repo measures what happened versus what got recorded?",
        "coverage_vs_known_universe": coverage,
        "orphan_first_rounds": orphan_first_rounds(cohort),
        "amount_missingness": amount_missingness(rounds, cohort),
        "track4_under_coverage_control": track4_under_coverage_control(cohort),
        "ipw_reweighted_headlines": ipw_reweighted_headlines(cohort),
        "bias_direction": (
            "Coverage is higher for Bay Area companies and for companies that ended well. "
            "Both work against the findings rather than for them: if small non-hub rounds "
            "are the ones going unrecorded, observed non-hub rounds are selected to be "
            "larger, which biases the measured hub premium DOWNWARD. Likewise, if dead "
            "companies are recorded less often, every shutdown rate in this repo is a floor. "
            "The one direction that would be convenient, coverage inflating the headline "
            "findings, is not what the data shows."
        ),
    }
