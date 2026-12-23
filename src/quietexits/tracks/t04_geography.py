"""Track 4. Does hub location still predict funding, and has the effect shrunk?

The original question asked about the post-2020 remote-work era. **The primary
dataset cannot answer that.** The Crunchbase export was cut in December 2015.
No amount of care makes it speak to 2020 onward, and nothing in this module
pretends otherwise.

What is actually done here:

1. Within the Crunchbase window, estimate the Bay Area premium on first-round
   size and on time to the second round, controlling for sector and vintage
   year, and test whether it shrank across the 2008 financial crisis. That is a
   real "did the hub effect shrink" test on a real regime break, just not the
   one originally asked for.

2. Use the YC directory, which runs to 2026, to answer the piece of the modern
   question it can support: the Bay Area share of each YC batch over time, and
   the outcome mix by location for batches old enough to have outcomes. YC has
   no funding amounts, so this speaks to *where companies are*, not to *how
   much they raise*.

Anything about dollars post-2020 is out of scope and is left unanswered rather
than extrapolated.

A caveat that applies to every number in this track and gets stated in the
README too: Crunchbase coverage is itself geographically uneven. A Bay Area
company is more likely to have its rounds recorded and more likely to have its
shutdown noticed and labelled. Some of the "hub effect" measured here is a
measurement effect, and this data cannot separate the two.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# The post/era main effect is perfectly absorbed by the vintage fixed effects, so
# it is written as an interaction-only term. Including it leaves an aliased column
# and a rank-deficiency warning. The reported coefficients are identical either
# way (hub and hub:post are not aliased with anything), but shipping a model that
# warns invites the reader to wonder which numbers it touched.

CRISIS_YEAR = 2008


def _prep(cohort: pd.DataFrame) -> pd.DataFrame:
    df = cohort.copy()
    df = df[df["hq_country"].notna()]
    df["era"] = np.where(df["first_round_year"] < CRISIS_YEAR, "pre2008", "post2008")
    df["hub"] = df["is_hub"].astype(int)
    df["us"] = (df["hq_country"] == "USA").astype(int)
    df["vintage"] = df["first_round_year"].astype(int)
    return df


def first_round_premium(cohort: pd.DataFrame) -> dict:
    """log first-round size on hub, sector and vintage fixed effects."""
    df = _prep(cohort)
    df = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)]
    df = df[df["us"] == 1]          # US-only: hub vs non-hub is a US comparison
    df["log_amount"] = np.log(df["first_round_amount_usd"])

    m = smf.ols("log_amount ~ hub + C(sector) + C(vintage) + C(first_round_stage)", data=df).fit(
        cov_type="HC1"
    )
    coef, ci = m.params["hub"], m.conf_int().loc["hub"]
    return {
        "n": int(m.nobs),
        "log_coef": round(float(coef), 4),
        "pct_premium": round(float(np.exp(coef) - 1) * 100, 2),
        "ci_pct": [round(float(np.exp(ci[0]) - 1) * 100, 2), round(float(np.exp(ci[1]) - 1) * 100, 2)],
        "p": float(m.pvalues["hub"]),
        "r2": round(float(m.rsquared), 4),
    }


def era_interaction(cohort: pd.DataFrame) -> dict:
    """Did the Bay Area premium shrink after 2008?"""
    df = _prep(cohort)
    df = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)]
    df = df[df["us"] == 1]
    df["log_amount"] = np.log(df["first_round_amount_usd"])

    m = smf.ols(
        "log_amount ~ hub + hub:C(era, Treatment('pre2008')) "
        "+ C(sector) + C(vintage) + C(first_round_stage)",
        data=df,
    ).fit(cov_type="HC1")

    inter = [k for k in m.params.index if k.startswith("hub:")]
    key = inter[0]
    pre = float(m.params["hub"])
    delta = float(m.params[key])
    ci = m.conf_int().loc[key]
    return {
        "n": int(m.nobs),
        "hub_premium_pre2008_pct": round((np.exp(pre) - 1) * 100, 2),
        "hub_premium_post2008_pct": round((np.exp(pre + delta) - 1) * 100, 2),
        "interaction_log_coef": round(delta, 4),
        "interaction_ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
        "interaction_p": float(m.pvalues[key]),
        "shrank": bool(delta < 0 and m.pvalues[key] < 0.05),
    }


def velocity_premium(cohort: pd.DataFrame) -> dict:
    """Do hub companies get to their second round faster?"""
    df = _prep(cohort)
    df = df[df["months_to_second_round"].notna() & (df["us"] == 1)]
    m = smf.ols(
        "months_to_second_round ~ hub + C(sector) + C(vintage) + C(first_round_stage)", data=df
    ).fit(cov_type="HC1")
    ci = m.conf_int().loc["hub"]
    return {
        "n": int(m.nobs),
        "hub_months_faster": round(-float(m.params["hub"]), 3),
        "ci_months": [round(-float(ci[1]), 3), round(-float(ci[0]), 3)],
        "p": float(m.pvalues["hub"]),
    }


def outcome_by_location(cohort: pd.DataFrame) -> dict:
    df = _prep(cohort)
    df = df[df["us"] == 1]
    tab = (
        df.assign(loc=np.where(df["hub"] == 1, "bay_area", "rest_of_us"))
        .groupby("loc")["outcome"]
        .value_counts(normalize=True)
        .unstack()
        .round(4)
    )
    return {"shares": tab.to_dict(orient="index"), "n": df.groupby(np.where(df["hub"] == 1, "bay_area", "rest_of_us")).size().to_dict()}


def yc_modern_view(yc: pd.DataFrame) -> dict:
    """The only part of this repo that reaches past 2015. Locations, not dollars."""
    df = yc[yc["founding_year"].notna()].copy()
    df["batch_year"] = df["founding_year"].astype(int)
    df["bay"] = (df["hq_region"] == "SF Bay Area").astype(int)

    by_year = (
        df[df["batch_year"].between(2007, 2026)]
        .groupby("batch_year")
        .agg(n=("company_id", "size"), bay_share=("bay", "mean"))
        .round(4)
    )

    # Trend test on the Bay Area share, weighted by batch size.
    x = by_year.index.to_numpy(dtype=float)
    y = by_year["bay_share"].to_numpy(dtype=float)
    w = by_year["n"].to_numpy(dtype=float)
    fit = np.polyfit(x, y, 1, w=np.sqrt(w))
    pre = by_year.loc[by_year.index <= 2019, "bay_share"]
    post = by_year.loc[by_year.index >= 2021, "bay_share"]

    mature = df[df["batch_year"].between(2007, 2019)]
    outcome_mix = (
        mature.assign(loc=np.where(mature["bay"] == 1, "bay_area", "elsewhere"))
        .groupby("loc")["outcome"]
        .value_counts(normalize=True)
        .unstack()
        .round(4)
    )

    return {
        "bay_share_by_batch_year": by_year["bay_share"].to_dict(),
        "batch_sizes": by_year["n"].astype(int).to_dict(),
        "linear_trend_per_year": round(float(fit[0]), 5),
        "bay_share_mean_2007_2019": round(float(pre.mean()), 4),
        "bay_share_mean_2021_2026": round(float(post.mean()), 4),
        "outcome_mix_mature_batches": outcome_mix.to_dict(orient="index"),
        "caveat": (
            "YC location is self-reported current HQ from the public directory, not "
            "location at batch time, and YC's own selection changed over the period. "
            "No funding amounts exist in this source."
        ),
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    cohort, yc = panel["cohort"], panel["yc"]
    return {
        "window": "Crunchbase portion covers first rounds 1995-2012 only; nothing here speaks to post-2015 dollars",
        "first_round_premium": first_round_premium(cohort),
        "era_interaction_2008": era_interaction(cohort),
        "velocity_premium": velocity_premium(cohort),
        "outcome_by_location": outcome_by_location(cohort),
        "yc_modern_view": yc_modern_view(yc),
    }
