"""Track 5. Financing-market cycles versus the interest-rate regime.

**This track does not measure down rounds, and the original question asking for
them cannot be answered with this data at all.** A down round is defined by
valuation: round n+1 priced below round n. The Crunchbase 2015 export contains
no valuations, pre-money or post-money, anywhere. Not sparsely, not noisily.
Not at all. Detecting down rounds from it is impossible, not merely imprecise.

The scoped-down substitute measured here is the **step-down rate**: the share
of consecutive equity round pairs where the company raises less money than it
did in its previous round, at the same or a higher point on the stage ladder.
That is a different quantity. A company can raise a smaller round at a higher
valuation, and frequently does. A step-down is a signal about financing
conditions and company momentum; it is not evidence of a markdown.

The question actually tested: does the step-down rate track the interest-rate
regime, and is that relationship as tight as the "cheap money, up rounds"
story implies?

Rate series: Shiller's long-term interest rate (10-year Treasury constant
maturity), from the ODC-PDDL mirror. Chosen over the fed funds rate because it
is in a source already pinned for this repo, and because the venture financing
story is usually told about the level of long rates and the discount rate on
future cash flows rather than about the overnight rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from ..sources import fetch

MIN_PAIRS_PER_YEAR = 100


def load_rates() -> pd.DataFrame:
    df = pd.read_csv(fetch("shiller"))
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[df["Long Interest Rate"] > 0][["Date", "Long Interest Rate"]]
    df = df.rename(columns={"Long Interest Rate": "gs10"})
    df["year"] = df["Date"].dt.year
    annual = df.groupby("year", as_index=False)["gs10"].mean()
    annual["gs10_change"] = annual["gs10"].diff()
    return annual


def round_pairs(rounds: pd.DataFrame) -> pd.DataFrame:
    """Consecutive equity round pairs with both amounts observed."""
    df = rounds[
        rounds["is_equity"]
        & rounds["funded_at"].notna()
        & rounds["amount_usd"].notna()
        & (rounds["amount_usd"] > 0)
    ].copy()
    df = df.sort_values(["company_id", "funded_at"], kind="stable")

    df["prev_amount"] = df.groupby("company_id")["amount_usd"].shift(1)
    df["prev_stage_order"] = df.groupby("company_id")["stage_order"].shift(1)
    df["prev_date"] = df.groupby("company_id")["funded_at"].shift(1)

    pairs = df[df["prev_amount"].notna()].copy()
    pairs["ratio"] = pairs["amount_usd"] / pairs["prev_amount"]
    pairs["gap_months"] = (pairs["funded_at"] - pairs["prev_date"]).dt.days / 30.4375

    # "Same or higher stage" filter: both rounds must sit on the ordered ladder
    # and the later round must not be a step backward. Unlettered "venture"
    # rounds have no ladder position and are excluded from the flag entirely
    # rather than assumed to progress.
    on_ladder = pairs["stage_order"].notna() & pairs["prev_stage_order"].notna()
    pairs["ladder_pair"] = on_ladder & (pairs["stage_order"] >= pairs["prev_stage_order"])
    pairs["step_down"] = (pairs["ratio"] < 1.0) & pairs["ladder_pair"]
    return pairs


def annual_step_down_rate(pairs: pd.DataFrame) -> pd.DataFrame:
    lad = pairs[pairs["ladder_pair"]].copy()
    out = (
        lad.groupby("funded_year")
        .agg(
            n_pairs=("step_down", "size"),
            step_down_rate=("step_down", "mean"),
            median_ratio=("ratio", "median"),
            median_gap_months=("gap_months", "median"),
        )
        .reset_index()
        .rename(columns={"funded_year": "year"})
    )
    return out[out["n_pairs"] >= MIN_PAIRS_PER_YEAR]


def _corr_with_ci(x: np.ndarray, y: np.ndarray) -> dict:
    r, p = stats.pearsonr(x, y)
    n = len(x)
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    return {"r": round(float(r), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            "p": float(p), "n_years": int(n)}


def step_down_rate_with_clustered_ci(pairs: pd.DataFrame) -> dict:
    """Overall step-down rate with a company-clustered interval.

    A company contributes 1.6 ladder pairs on average, and a company whose rounds
    shrink once may well shrink again, so treating pairs as independent would
    understate the interval. It turns out not to matter here (the inflation
    factor is about 1.0, meaning within-company correlation in step-downs is
    negligible), but that is a finding rather than an assumption, and the check
    is cheap.
    """
    lad = pairs[pairs["ladder_pair"]].copy()
    lad["y"] = lad["step_down"].astype(float)

    naive = smf.ols("y ~ 1", data=lad).fit()
    clustered = smf.ols("y ~ 1", data=lad).fit(
        cov_type="cluster", cov_kwds={"groups": lad["company_id"]}
    )
    ci = clustered.conf_int().loc["Intercept"]
    return {
        "rate": round(float(lad["y"].mean()), 4),
        "n_pairs": int(len(lad)),
        "n_companies": int(lad["company_id"].nunique()),
        "pairs_per_company": round(len(lad) / lad["company_id"].nunique(), 2),
        "ci_clustered": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
        "se_inflation_vs_iid": round(
            float(clustered.bse["Intercept"] / naive.bse["Intercept"]), 3
        ),
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    pairs = round_pairs(panel["rounds"])
    annual = annual_step_down_rate(pairs)
    rates = load_rates()
    merged = annual.merge(rates, on="year", how="inner").dropna(subset=["gs10"])

    res = {
        "scope_note": (
            "Step-down rate, not down-round rate. The source data contains no "
            "valuations of any kind, so down rounds are not detectable from it."
        ),
        "n_ladder_pairs": int(pairs["ladder_pair"].sum()),
        "n_all_pairs": int(len(pairs)),
        "years_covered": [int(merged["year"].min()), int(merged["year"].max())],
        "overall_step_down_rate": round(float(pairs.loc[pairs["ladder_pair"], "step_down"].mean()), 4),
        "overall_rate_clustered": step_down_rate_with_clustered_ci(pairs),
        "annual": merged[["year", "n_pairs", "step_down_rate", "median_ratio", "gs10", "gs10_change"]]
        .round(4)
        .to_dict(orient="records"),
        "corr_rate_level": _corr_with_ci(
            merged["gs10"].to_numpy(dtype=float), merged["step_down_rate"].to_numpy(dtype=float)
        ),
        "corr_rate_change": _corr_with_ci(
            merged.dropna(subset=["gs10_change"])["gs10_change"].to_numpy(dtype=float),
            merged.dropna(subset=["gs10_change"])["step_down_rate"].to_numpy(dtype=float),
        ),
        "corr_rate_level_vs_median_markup": _corr_with_ci(
            merged["gs10"].to_numpy(dtype=float), merged["median_ratio"].to_numpy(dtype=float)
        ),
    }

    # A one-year lag: financing conditions plausibly respond to rates with a delay.
    lagged = merged.copy()
    lagged["gs10_lag1"] = lagged["gs10"].shift(1)
    lagged = lagged.dropna(subset=["gs10_lag1"])
    res["corr_rate_level_lag1"] = _corr_with_ci(
        lagged["gs10_lag1"].to_numpy(dtype=float), lagged["step_down_rate"].to_numpy(dtype=float)
    )

    # Dotcom bust and GFC as named events, since with ~15 annual observations a
    # correlation is barely identified and the eyeball test carries real weight.
    res["event_windows"] = {
        w: round(float(merged.loc[merged["year"].between(*yrs), "step_down_rate"].mean()), 4)
        for w, yrs in {
            "dotcom_bust_2000_2002": (2000, 2002),
            "mid_cycle_2004_2007": (2004, 2007),
            "gfc_2008_2009": (2008, 2009),
            "zirp_2010_2015": (2010, 2015),
        }.items()
    }
    res["_merged"] = merged
    return res
