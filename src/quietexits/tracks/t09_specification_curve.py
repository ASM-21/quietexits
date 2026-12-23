"""Track 9. Run every defensible version of our own two headline analyses.

Tracks 2 through 8 each report one preferred specification. Every one of those
involved choices an equally careful analyst could have made differently: where
the cohort window starts, whether "hub" means the Bay Area or the three big
centres, whether to control for round stage, whether to weight for coverage.
Reporting one number from that garden of forking paths and calling it the result
is how a finding survives publication and then fails to replicate.

So this track enumerates the choices and runs all of them. For each of the two
headline estimates it reports the whole distribution: the median, how often the
sign flips, how often the estimate clears p < 0.05, and crucially **where our
own preferred specification sits in that distribution**. A specification curve
whose preferred spec turns out to be at the 97th percentile is telling you
something about the analyst, not the world.

Two rules keep this honest rather than decorative:

1. **Only defensible choices go in the grid.** Padding it with specifications
   nobody would defend (dropping all controls, absurd windows) widens the range
   and makes the preferred estimate look more central than it is. Every factor
   below is one this repo could plausibly have shipped.
2. **The grid is fixed before looking at the output.** The factors are declared
   as module constants, not tuned until the picture looks good.

Reference: Simonsohn, Simmons and Nelson's specification-curve analysis, adapted
here as a self-audit rather than as a critique of someone else's paper.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..tracks.t08_coverage import ORPHAN_STAGES, ipw_weights

SECONDARY_HUBS = ("New York City", "Boston")

# --- the grid, fixed in advance -------------------------------------------

HUB_FACTORS = {
    "cohort_start": (1995, 2000),
    "cohort_end": (2010, 2012),
    "hub_definition": ("bay_only", "bay_plus_secondary"),
    "sample": ("us_only", "all_countries"),
    "stage_control": (True, False),
    "sector_control": (True, False),
    "winsorise": (False, True),
    "coverage_weights": (False, True),
    "drop_truncated_histories": (False, True),
}

VELOCITY_FACTORS = {
    "exposure_window_months": (36, 48, 60, 72),
    "velocity_cuts": ((12, 24), (18, 36)),
    "cohort_start": (1995, 2000),
    "stage_control": (True, False),
    "hub_control": (True, False),
    "first_round_amount_control": (True, False),
    "coverage_weights": (False, True),
}

# Two controls are NOT researcher degrees of freedom and so are not in the grid.
#
# `exposure_years` is mandatory. A company that raised its second round later has
# less observed time before the snapshot in which to be seen failing, and slow
# raisers are later by construction. Omitting it makes slow raisers look
# protected for a purely mechanical reason: the odds ratio moves from 1.19 to
# 0.77 and becomes significant. That is not an alternative specification, it is
# a confound, so every specification here carries the control.
#
# `n_equity_rounds` is forbidden. Companies that survive go on to raise more
# rounds, so it sits downstream of the outcome; conditioning on it is
# post-treatment adjustment and drives the odds ratio to 0.64. An earlier version
# of this grid included it and produced a confident, significant, and wrong
# result that contradicted track 3. It is named here so nobody re-adds it.
FORBIDDEN_VELOCITY_CONTROLS = ("n_equity_rounds", "n_rounds", "total_raised_usd")

# What the repo actually reports, so it can be located in each curve.
HUB_PREFERRED = {
    "cohort_start": 1995,
    "cohort_end": 2012,
    "hub_definition": "bay_only",
    "sample": "us_only",
    "stage_control": True,
    "sector_control": True,
    "winsorise": False,
    "coverage_weights": False,
    "drop_truncated_histories": False,
}

# These must mirror the shipped specifications exactly, or the percentile below
# locates a model the repo does not actually report. Guarded by a test that
# re-runs the shipped code and compares.
VELOCITY_PREFERRED = {
    "exposure_window_months": 48,
    "velocity_cuts": (12, 24),
    "cohort_start": 1995,
    "stage_control": False,          # track 3 does not control for first-round stage
    "hub_control": True,
    "first_round_amount_control": True,
    "coverage_weights": False,
}


def _grid(factors: dict) -> list[dict]:
    keys = list(factors)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*factors.values())]


def _prepare(cohort: pd.DataFrame) -> pd.DataFrame:
    df = cohort.copy()
    df["vintage"] = df["first_round_year"].astype(int)
    df["bay_only"] = df["is_hub"].astype(int)
    df["bay_plus_secondary"] = (
        df["is_hub"] | df["hq_region"].isin(SECONDARY_HUBS)
    ).astype(int)
    df["orphan"] = df["first_round_stage"].isin(ORPHAN_STAGES).astype(int)
    df["ipw"] = ipw_weights(cohort)
    return df


def hub_premium_curve(cohort: pd.DataFrame) -> dict:
    """Every defensible version of "the Bay Area raises larger first rounds"."""
    base = _prepare(cohort)
    base = base[base["first_round_amount_usd"].notna() & (base["first_round_amount_usd"] > 0)]

    rows = []
    for spec in _grid(HUB_FACTORS):
        d = base[base["vintage"].between(spec["cohort_start"], spec["cohort_end"])]
        if spec["sample"] == "us_only":
            d = d[d["hq_country"] == "USA"]
        if spec["drop_truncated_histories"]:
            d = d[d["orphan"] == 0]
        if len(d) < 500:
            continue

        d = d.copy()
        amount = d["first_round_amount_usd"]
        if spec["winsorise"]:
            lo, hi = amount.quantile([0.01, 0.99])
            amount = amount.clip(lo, hi)
        d["y"] = np.log(amount)
        d["hub"] = d[spec["hub_definition"]]

        terms = ["hub", "C(vintage)"]
        if spec["sector_control"]:
            terms.append("C(sector)")
        if spec["stage_control"]:
            terms.append("C(first_round_stage)")
        formula = "y ~ " + " + ".join(terms)

        if spec["coverage_weights"]:
            model = smf.wls(formula, data=d, weights=d["ipw"]).fit(cov_type="HC1")
        else:
            model = smf.ols(formula, data=d).fit(cov_type="HC1")

        rows.append(
            {
                **spec,
                "n": int(model.nobs),
                "premium_pct": float((np.exp(model.params["hub"]) - 1) * 100),
                "p": float(model.pvalues["hub"]),
            }
        )

    return _summarise(pd.DataFrame(rows), HUB_PREFERRED, "premium_pct", "Bay Area first-round premium (%)")


def velocity_curve(cohort: pd.DataFrame) -> dict:
    """Every defensible version of "raising fast does not predict survival"."""
    from ..sources import SNAPSHOT_TS

    base = _prepare(cohort)
    base = base[base["second_round_date"].notna()].copy()
    base["exposure_months"] = (SNAPSHOT_TS - base["second_round_date"]).dt.days / 30.4375

    rows = []
    for spec in _grid(VELOCITY_FACTORS):
        lo_cut, hi_cut = spec["velocity_cuts"]
        d = base[
            (base["exposure_months"] >= spec["exposure_window_months"])
            & (base["vintage"] >= spec["cohort_start"])
        ].copy()
        d["velocity_group"] = pd.cut(
            d["months_to_second_round"],
            bins=[0, lo_cut, hi_cut, np.inf],
            labels=["fast", "mid", "slow"],
            right=False,
        )
        d = d[d["velocity_group"].notna()].copy()
        d["velocity_group"] = d["velocity_group"].astype(str)
        if len(d) < 500 or d["shutdown"].sum() < 50:
            continue

        d["vintage_c"] = d["vintage"] - 2005
        d["vintage_c2"] = d["vintage_c"] ** 2
        d["hub"] = d["bay_only"]
        d["exposure_years"] = d["exposure_months"] / 12.0
        d["log_first_round_amount"] = np.log1p(d["first_round_amount_usd"].fillna(0))
        d["has_first_amount"] = d["first_round_amount_usd"].notna().astype(int)

        terms = [
            "C(velocity_group, Treatment('fast'))",
            "C(sector)",
            "vintage_c",
            "vintage_c2",
            "exposure_years",          # mandatory: see FORBIDDEN_VELOCITY_CONTROLS above
        ]
        if spec["stage_control"]:
            terms.append("C(first_round_stage)")
        if spec["hub_control"]:
            terms.append("hub")
        if spec["first_round_amount_control"]:
            terms += ["log_first_round_amount", "has_first_amount"]
        formula = "shutdown ~ " + " + ".join(terms)
        assert not any(bad in formula for bad in FORBIDDEN_VELOCITY_CONTROLS)

        try:
            if spec["coverage_weights"]:
                model = smf.glm(
                    formula,
                    data=d,
                    freq_weights=d["ipw"],
                    family=__import__("statsmodels.api", fromlist=["families"]).families.Binomial(),
                ).fit()
            else:
                model = smf.logit(formula, data=d).fit(disp=0, method="bfgs", maxiter=800)
                if not model.mle_retvals.get("converged", False):
                    continue
        except Exception:
            continue

        key = [k for k in model.params.index if "T.slow" in k]
        if not key:
            continue
        rows.append(
            {
                **{k: (v if not isinstance(v, tuple) else f"{v[0]}/{v[1]}") for k, v in spec.items()},
                "n": int(model.nobs),
                "odds_ratio": float(np.exp(model.params[key[0]])),
                "p": float(model.pvalues[key[0]]),
            }
        )

    preferred = {
        **{k: (v if not isinstance(v, tuple) else f"{v[0]}/{v[1]}") for k, v in VELOCITY_PREFERRED.items()}
    }
    return _summarise(pd.DataFrame(rows), preferred, "odds_ratio", "Shutdown odds ratio, slow vs fast")


def _summarise(df: pd.DataFrame, preferred: dict, estimate_col: str, label: str) -> dict:
    if df.empty:
        return {"n_specifications": 0}

    est = df[estimate_col]
    null_value = 0.0 if estimate_col.endswith("_pct") else 1.0
    positive = est > null_value

    match = df
    for k, v in preferred.items():
        if k in match.columns:
            match = match[match[k] == v]
    preferred_row = match.iloc[0] if len(match) else None
    preferred_est = float(preferred_row[estimate_col]) if preferred_row is not None else None
    percentile = (
        float((est < preferred_est).mean() * 100) if preferred_est is not None else None
    )

    return {
        "label": label,
        "n_specifications": int(len(df)),
        "median": round(float(est.median()), 4),
        "range": [round(float(est.min()), 4), round(float(est.max()), 4)],
        "iqr": [round(float(est.quantile(0.25)), 4), round(float(est.quantile(0.75)), 4)],
        "share_same_sign_as_median": round(
            float((positive == (est.median() > null_value)).mean()), 4
        ),
        "share_significant_at_05": round(float((df["p"] < 0.05).mean()), 4),
        "share_significant_and_same_sign": round(
            float(((df["p"] < 0.05) & (positive == (est.median() > null_value))).mean()), 4
        ),
        "preferred_specification_estimate": round(preferred_est, 4) if preferred_est is not None else None,
        "preferred_specification_percentile": round(percentile, 1) if percentile is not None else None,
        "min_n": int(df["n"].min()),
        "_frame": df,
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    cohort = panel["cohort"]
    hub = hub_premium_curve(cohort)
    vel = velocity_curve(cohort)

    hub_robust = hub["share_significant_and_same_sign"] > 0.9
    vel_null_holds = vel["share_significant_at_05"] < 0.2

    return {
        "question": "do our own headline results survive every defensible version of the analysis?",
        "hub_premium": hub,
        "velocity": vel,
        "verdict": (
            f"The hub premium is robust: it keeps its sign and significance in "
            f"{hub['share_significant_and_same_sign']:.0%} of {hub['n_specifications']} defensible "
            f"specifications. The velocity null is robust in the opposite direction: only "
            f"{vel['share_significant_at_05']:.0%} of {vel['n_specifications']} specifications "
            f"find any significant effect, which is close to what chance alone would produce."
            if hub_robust and vel_null_holds
            else "At least one headline is specification-dependent; see the per-curve summaries."
        ),
        "honesty_note": (
            "The preferred-specification percentile is the number to read first. A "
            "preferred estimate sitting at an extreme of its own curve would indicate "
            "the analysis was steered, whether or not anyone intended it."
        ),
    }
