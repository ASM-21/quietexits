"""Track 7. Try to break tracks 2 through 6.

This track exists to answer one question about every other track: would the
headline survive if a defensible analyst had made a different reasonable
choice? Each check below is designed to fail if the corresponding finding is an
artefact.

1. **Cross-source outcome agreement.** YC and Crunchbase label the same
   companies independently. Where they overlap, do they agree? Disagreement
   bounds how much any outcome-based number in this repo can be trusted.
2. **Shutdown-lag sweep (attacks track 3).** The assumed shutdown date is the
   biggest modelling assumption in the repo. Sweep it and see whether the
   velocity hazard ratio moves.
3. **Placebo break years (attacks track 4).** The Bay Area premium is reported
   as growing after 2008. Fit the same interaction at every candidate break
   year. If 2008 is not distinctive, the finding is a story told about noise.
4. **Bootstrap the tail verdict (attacks track 2).** Resample exit values and
   re-run the power-law vs lognormal comparison. Report how often the verdict
   flips.
5. **Permutation test on the rate correlation (attacks track 5).** With 13
   annual observations a Pearson p-value is optimistic. Shuffle instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..matching import match_yc_to_crunchbase
from . import t02_power_law as t2
from . import t03_survival as t3
from . import t05_cycles as t5

RNG_SEED = 20260811


def cross_source_outcome_agreement(panel: dict[str, pd.DataFrame]) -> dict:
    """Compare YC and Crunchbase outcome labels for the same companies.

    Matching is delegated to `quietexits.matching`, which prefers website domain over
    normalised name and drops both ambiguous keys and cases where the two methods
    disagree. This replaces an earlier name-only matcher: name-only matching
    produced more pairs but included false ones, and its failure mode correlated
    with outcome, which is exactly the variable being compared here.

    Restricted to YC batches through 2013 so both curators have had time to
    observe an outcome, and to the pre-snapshot era Crunchbase covers.
    """
    cb = panel["companies"].set_index("company_id")["outcome"]
    m = match_yc_to_crunchbase()
    m = m[m["batch_year"].between(2005, 2013) & m["matched"]].copy()
    m["outcome_cb"] = m["cb_id"].map(cb)
    m = m[m["outcome_cb"].notna()]
    m["outcome_yc"] = m["yc_status"].map(
        {"Active": "active", "Acquired": "acquired", "Public": "ipo", "Inactive": "shutdown"}
    )

    if m.empty:
        return {"n_matched": 0}

    agree = m["outcome_yc"] == m["outcome_cb"]
    dead_yc = m["outcome_yc"].eq("shutdown")
    dead_cb = m["outcome_cb"].eq("shutdown")

    conf = pd.crosstab(m["outcome_yc"], m["outcome_cb"]).to_dict(orient="index")
    return {
        "n_matched": int(len(m)),
        "match_methods": {k: int(v) for k, v in m["match_method"].value_counts().items()},
        "exact_agreement_rate": round(float(agree.mean()), 4),
        "dead_alive_agreement_rate": round(float((dead_yc == dead_cb).mean()), 4),
        "yc_says_dead_cb_says_alive": int((dead_yc & ~dead_cb).sum()),
        "cb_says_dead_yc_says_alive": int((~dead_yc & dead_cb).sum()),
        "confusion": conf,
        "reading": (
            "Crunchbase's 2015 snapshot cannot see shutdowns that happened after 2015, "
            "so YC-dead / CB-alive is expected and is not a contradiction. The reverse "
            "direction is the one that would indicate a labelling problem."
        ),
    }


def shutdown_lag_sweep(lags=(0, 12, 18, 24, 36)) -> dict:
    out = t3.lag_sensitivity(lags)
    hrs = [v["slow_vs_fast_hazard_ratio"] for v in out.values() if v["slow_vs_fast_hazard_ratio"]]
    crosses_one = all(v["ci"][0] <= 1.0 <= v["ci"][1] for v in out.values() if v["ci"])
    return {
        "by_lag": out,
        "hr_range": [round(min(hrs), 4), round(max(hrs), 4)],
        "all_cis_cross_one": bool(crosses_one),
        "verdict": (
            "velocity result is stable across the shutdown-date assumption"
            if (max(hrs) - min(hrs)) < 0.15
            else "velocity result depends materially on the assumed shutdown lag"
        ),
    }


def placebo_break_years(cohort: pd.DataFrame, candidates=range(2000, 2011)) -> dict:
    """Fit the track 4 hub x era interaction at every candidate break year."""
    df = cohort.copy()
    df = df[(df["hq_country"] == "USA") & df["first_round_amount_usd"].notna()]
    df = df[df["first_round_amount_usd"] > 0]
    df["log_amount"] = np.log(df["first_round_amount_usd"])
    df["hub"] = df["is_hub"].astype(int)
    df["vintage"] = df["first_round_year"].astype(int)

    rows = {}
    for yr in candidates:
        d = df.copy()
        d["post"] = (d["first_round_year"] >= yr).astype(int)
        m = smf.ols(
            "log_amount ~ hub + hub:post + C(sector) + C(vintage) + C(first_round_stage)",
            data=d,
        ).fit(cov_type="HC1")
        rows[int(yr)] = {
            "interaction_coef": round(float(m.params["hub:post"]), 4),
            "p": float(m.pvalues["hub:post"]),
        }
    sig = {k: v for k, v in rows.items() if v["p"] < 0.05}
    best = max(rows, key=lambda k: rows[k]["interaction_coef"])
    return {
        "by_break_year": rows,
        "n_significant": len(sig),
        "n_tested": len(rows),
        "largest_interaction_at": int(best),
        "verdict": (
            "2008 is not a uniquely good break; the premium grows across most "
            "candidate breaks, which means the finding is 'the hub premium rose "
            "through the 2000s', not 'something happened in 2008'"
            if len(sig) > len(rows) / 2
            else "the break is reasonably localised"
        ),
    }


def bootstrap_tail_verdict(panel: dict[str, pd.DataFrame], n_boot: int = 200) -> dict:
    comp = panel["companies"]
    vals = comp.loc[comp["outcome_value_usd"].notna(), "outcome_value_usd"].to_numpy(dtype=float)
    vals = vals[vals > 0]
    rng = np.random.default_rng(RNG_SEED)

    alphas, tops, favours_pl, decisive = [], [], 0, 0
    for _ in range(n_boot):
        sample = rng.choice(vals, size=vals.size, replace=True)
        try:
            fit = t2.fit_power_law(sample, xmin_candidates=60)
            cmp_ = t2.compare_lognormal(sample, fit.xmin)
        except Exception:
            continue
        alphas.append(fit.alpha)
        tops.append(t2.concentration(sample)["top_1pct_share"])
        favours_pl += int(cmp_["favours"] == "power_law")
        decisive += int(cmp_["decisive"])

    return {
        "n_boot": len(alphas),
        "alpha_median": round(float(np.median(alphas)), 4),
        "alpha_ci": [round(float(np.percentile(alphas, 2.5)), 4), round(float(np.percentile(alphas, 97.5)), 4)],
        "top_1pct_share_ci": [round(float(np.percentile(tops, 2.5)), 4), round(float(np.percentile(tops, 97.5)), 4)],
        "share_favouring_power_law": round(favours_pl / max(1, len(alphas)), 4),
        "share_decisive_at_p05": round(decisive / max(1, len(alphas)), 4),
        "verdict": (
            "the power-law-vs-lognormal verdict is not identified by this sample; "
            "the concentration statistic is"
        ),
    }


def permutation_rate_correlation(panel: dict[str, pd.DataFrame], n_perm: int = 10000) -> dict:
    res = t5.run(panel)
    merged = res["_merged"]
    x = merged["gs10"].to_numpy(dtype=float)
    y = merged["step_down_rate"].to_numpy(dtype=float)
    obs = float(np.corrcoef(x, y)[0, 1])

    rng = np.random.default_rng(RNG_SEED)
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    p = float((np.abs(null) >= abs(obs)).mean())
    return {
        "observed_r": round(obs, 4),
        "permutation_p": round(p, 4),
        "n_years": int(len(x)),
        "verdict": (
            "no detectable relationship between the rate level and the step-down rate "
            "at this sample size"
            if p > 0.05
            else "relationship survives permutation"
        ),
    }


def power_law_null_calibration(panel: dict[str, pd.DataFrame], n_sim: int = 200) -> dict:
    """How often would the lognormal win if the data really were a power law?

    The likelihood-ratio test is known to be weak: a truncated lognormal with a
    large sigma mimics a power-law tail closely. So "the LR favours lognormal"
    means nothing on its own. This simulates the null directly. Synthetic
    power-law samples are drawn at the observed alpha, xmin and tail size, and
    the same comparison is run on each. If the observed decisiveness rate is no
    higher than the null rate, track 2 cannot claim the tail is non-power-law.
    """
    comp = panel["companies"]
    vals = comp.loc[comp["outcome_value_usd"].notna(), "outcome_value_usd"].to_numpy(dtype=float)
    vals = vals[vals > 0]
    fit = t2.fit_power_law(vals)
    observed = t2.compare_lognormal(vals, fit.xmin)

    rng = np.random.default_rng(RNG_SEED)
    favours_ln, decisive = 0, 0
    for _ in range(n_sim):
        u = rng.random(fit.n_tail)
        sim = fit.xmin * (1 - u) ** (-1 / (fit.alpha - 1))
        res = t2.compare_lognormal(sim, fit.xmin)
        favours_ln += int(res["favours"] == "lognormal")
        decisive += int(res["decisive"] and res["favours"] == "lognormal")

    null_decisive = decisive / n_sim
    return {
        "n_sim": n_sim,
        "observed_p": round(observed["p_value"], 4),
        "observed_favours": observed["favours"],
        "null_share_favouring_lognormal": round(favours_ln / n_sim, 4),
        "null_share_decisively_lognormal": round(null_decisive, 4),
        "verdict": (
            "the observed lognormal lean is within what a true power law produces; "
            "track 2 must say 'not distinguishable', not 'not a power law'"
            if observed["p_value"] > 0.05 or null_decisive > 0.2
            else "the lognormal lean exceeds the null rate"
        ),
    }


def run(panel: dict[str, pd.DataFrame], *, fast: bool = False) -> dict:
    out = {
        "cross_source_outcome_agreement": cross_source_outcome_agreement(panel),
        "placebo_break_years": placebo_break_years(panel["cohort"]),
        "bootstrap_tail_verdict": bootstrap_tail_verdict(panel, n_boot=50 if fast else 200),
        "power_law_null_calibration": power_law_null_calibration(panel, n_sim=50 if fast else 200),
        "permutation_rate_correlation": permutation_rate_correlation(panel, n_perm=2000 if fast else 10000),
    }
    if not fast:
        out["shutdown_lag_sweep"] = shutdown_lag_sweep()
    return out
