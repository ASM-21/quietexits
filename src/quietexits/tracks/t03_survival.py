"""Track 3. Does raising the next round quickly predict a lower shutdown rate?

Question: "move fast, raise fast, de-risk yourself" is standard advice. Is
round velocity actually associated with lower shutdown hazard once sector and
vintage are controlled?

**The primary specification is a fixed-exposure-window logit, not the Cox
model.** The Cox model was written first and then broken by track 7: sweeping
the assumed shutdown lag moves its hazard ratio from 0.66 to 1.21, which means
the survival estimate is reading the assumption rather than the data. It is
retained below, clearly labelled as not identified, because deleting it would
hide the most instructive result in this repo. The identified alternative asks
the same question with an outcome that is actually observed: among companies
whose second round closed at least four years before the snapshot, which ones
were dead by the snapshot?

Design of the Cox model, and the reasons it is shaped this way:

* **Clock starts at the second round, not the first.** Round velocity is
  measured as the gap between round 1 and round 2, so a company must survive
  long enough to raise round 2 before it can have a velocity at all. Starting
  the survival clock at round 1 would let that construction leak into the
  outcome: slow raisers accumulate exposure time before their covariate is even
  defined. Left truncation at round 2 removes that. This is the single most
  important choice in the track and it moves the answer.

* **Shutdown only.** Acquisitions and IPOs are censored, because the question
  is about failure. A competing-risks view (exit as the event) is reported
  alongside so the reader can see whether velocity is really predicting
  "doesn't die" or just "does something".

* **Shutdown dates are assumed, not observed.** See `panel.py`. Hazard ratios
  are reported as the headline because they are far more stable across the
  assumed lag than survival levels are; the lag sweep is part of the output.

Reverse causality is not addressed and cannot be with this data. Companies that
are doing well raise faster; that is almost certainly most of any effect found
here. Everything below is associational.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter, KaplanMeierFitter

VELOCITY_BINS = [0, 12, 24, np.inf]
VELOCITY_LABELS = ["fast_lt12m", "mid_12_24m", "slow_gt24m"]


def build_survival_frame(cohort: pd.DataFrame) -> pd.DataFrame:
    """Companies with at least two dated equity rounds, clock starting at round 2."""
    df = cohort[cohort["months_to_second_round"].notna()].copy()
    df["velocity_group"] = pd.cut(
        df["months_to_second_round"], bins=VELOCITY_BINS, labels=VELOCITY_LABELS, right=False
    )
    # Left truncation: exposure begins at the second round.
    df["duration_from_r2"] = df["duration_months"] - df["months_to_second_round"]
    df = df[df["duration_from_r2"] > 0]
    df = df[df["velocity_group"].notna()]
    df["log_first_round_amount"] = np.log1p(df["first_round_amount_usd"].fillna(0))
    df["has_first_amount"] = df["first_round_amount_usd"].notna().astype(int)
    return df


def kaplan_meier(df: pd.DataFrame, horizon_months: float = 60.0) -> dict:
    out = {}
    for group, sub in df.groupby("velocity_group", observed=True):
        kmf = KaplanMeierFitter()
        kmf.fit(sub["duration_from_r2"], sub["event_shutdown"], label=str(group))
        surv = float(kmf.predict(horizon_months))
        out[str(group)] = {
            "n": int(len(sub)),
            "n_shutdown": int(sub["event_shutdown"].sum()),
            f"survival_at_{int(horizon_months)}m": round(surv, 4),
            "median_months_to_second_round": round(float(sub["months_to_second_round"].median()), 2),
        }
    return out


def cox(df: pd.DataFrame, event_col: str = "event_shutdown") -> dict:
    d = df[[
        "duration_from_r2", event_col, "velocity_group", "sector",
        "vintage_year", "is_hub", "log_first_round_amount", "has_first_amount",
    ]].dropna().copy()

    design = pd.get_dummies(
        d[["velocity_group", "sector"]].astype(str), drop_first=True, dtype=float
    )
    design["vintage_year"] = d["vintage_year"].astype(float) - 2005.0
    design["is_hub"] = d["is_hub"].astype(float)
    design["log_first_round_amount"] = d["log_first_round_amount"].astype(float)
    design["has_first_amount"] = d["has_first_amount"].astype(float)
    design["T"] = d["duration_from_r2"].astype(float)
    design["E"] = d[event_col].astype(float)

    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(design, duration_col="T", event_col="E")
    summ = cph.summary

    rows = {}
    for name in summ.index:
        rows[name] = {
            "hazard_ratio": round(float(summ.loc[name, "exp(coef)"]), 4),
            "ci_low": round(float(summ.loc[name, "exp(coef) lower 95%"]), 4),
            "ci_high": round(float(summ.loc[name, "exp(coef) upper 95%"]), 4),
            "p": float(summ.loc[name, "p"]),
        }
    return {
        "n": int(len(design)),
        "n_events": int(design["E"].sum()),
        "concordance": round(float(cph.concordance_index_), 4),
        "coefficients": rows,
    }


def lag_sensitivity(lags=(0, 12, 18, 24, 36)) -> dict:
    """Re-run the headline hazard ratio under different assumed shutdown lags."""
    from ..panel import PanelConfig, build_panel

    out = {}
    for lag in lags:
        panel = build_panel(PanelConfig(shutdown_lag_months=lag))
        df = build_survival_frame(panel["cohort"])
        res = cox(df)
        key = [k for k in res["coefficients"] if k.startswith("velocity_group_slow")]
        out[f"lag_{lag}m"] = {
            "slow_vs_fast_hazard_ratio": res["coefficients"][key[0]]["hazard_ratio"] if key else None,
            "ci": [res["coefficients"][key[0]]["ci_low"], res["coefficients"][key[0]]["ci_high"]] if key else None,
            "n": res["n"],
            "n_events": res["n_events"],
        }
    return out


def naive_no_truncation(cohort: pd.DataFrame) -> dict:
    """The version of this analysis that does NOT left-truncate at round 2.

    Kept deliberately. It is the specification most people would write first,
    and comparing it to the truncated version is the point.
    """
    df = cohort[cohort["months_to_second_round"].notna()].copy()
    df["velocity_group"] = pd.cut(
        df["months_to_second_round"], bins=VELOCITY_BINS, labels=VELOCITY_LABELS, right=False
    )
    df = df[df["velocity_group"].notna()]
    df["duration_from_r2"] = df["duration_months"]           # clock from round 1
    df["log_first_round_amount"] = np.log1p(df["first_round_amount_usd"].fillna(0))
    df["has_first_amount"] = df["first_round_amount_usd"].notna().astype(int)
    res = cox(df)
    key = [k for k in res["coefficients"] if k.startswith("velocity_group_slow")]
    return {
        "slow_vs_fast_hazard_ratio": res["coefficients"][key[0]]["hazard_ratio"] if key else None,
        "ci": [res["coefficients"][key[0]]["ci_low"], res["coefficients"][key[0]]["ci_high"]] if key else None,
        "n": res["n"],
    }


def fixed_window_logit(cohort: pd.DataFrame, window_months: int = 48, snapshot=None) -> dict:
    """The specification that does not need a shutdown date at all.

    Every company whose second round closed at least `window_months` before the
    snapshot has had at least that long to fail, and the snapshot tells us
    whether it had. That turns the question into a binary outcome with a fixed
    minimum exposure, which is identified from observed data. The Cox model
    above is not: see `lag_sensitivity`.

    Exposure is still not exactly equal across companies (a company whose round
    2 closed in 2003 has more observed time than one from 2010), so vintage year
    enters as a control and the window is swept in `run`.
    """
    from ..panel import PanelConfig

    snap = pd.Timestamp(snapshot or PanelConfig().snapshot)
    df = cohort[cohort["second_round_date"].notna()].copy()
    df["exposure_months"] = (snap - df["second_round_date"]).dt.days / 30.4375
    df = df[df["exposure_months"] >= window_months]

    df["velocity_group"] = pd.cut(
        df["months_to_second_round"], bins=VELOCITY_BINS, labels=VELOCITY_LABELS, right=False
    )
    df = df[df["velocity_group"].notna()].copy()
    df["velocity_group"] = df["velocity_group"].astype(str)
    df["log_first_round_amount"] = np.log1p(df["first_round_amount_usd"].fillna(0))
    df["has_first_amount"] = df["first_round_amount_usd"].notna().astype(int)
    df["hub"] = df["is_hub"].astype(int)
    df["vintage_c"] = df["vintage_year"].astype(float) - 2005.0
    df["vintage_c2"] = df["vintage_c"] ** 2
    df["exposure_years"] = df["exposure_months"] / 12.0

    m = smf.logit(
        "shutdown ~ C(velocity_group, Treatment('fast_lt12m')) + C(sector) + vintage_c + vintage_c2 "
        "+ hub + log_first_round_amount + has_first_amount + exposure_years",
        data=df,
    ).fit(disp=0, method="bfgs", maxiter=800)
    if not m.mle_retvals.get("converged", False):
        raise RuntimeError("fixed-window logit failed to converge")

    coefs = {}
    for name in m.params.index:
        if "velocity_group" not in name:
            continue
        label = name.split("[T.")[-1].rstrip("]")
        ci = m.conf_int().loc[name]
        coefs[label] = {
            "odds_ratio": round(float(np.exp(m.params[name])), 4),
            "ci": [round(float(np.exp(ci[0])), 4), round(float(np.exp(ci[1])), 4)],
            "p": float(m.pvalues[name]),
        }

    raw = df.groupby("velocity_group")["shutdown"].agg(["mean", "size"]).round(4)
    return {
        "window_months": window_months,
        "n": int(m.nobs),
        "n_shutdown": int(df["shutdown"].sum()),
        "reference_group": "fast_lt12m",
        "odds_ratios_vs_fast": coefs,
        "raw_shutdown_rate_by_group": {
            k: {"rate": float(v["mean"]), "n": int(v["size"])} for k, v in raw.to_dict(orient="index").items()
        },
        "pseudo_r2": round(float(m.prsquared), 4),
    }


def window_sensitivity(cohort: pd.DataFrame, windows=(36, 48, 60, 72)) -> dict:
    out = {}
    for w in windows:
        r = fixed_window_logit(cohort, window_months=w)
        slow = r["odds_ratios_vs_fast"].get("slow_gt24m", {})
        out[f"window_{w}m"] = {
            "slow_vs_fast_odds_ratio": slow.get("odds_ratio"),
            "ci": slow.get("ci"),
            "n": r["n"],
            "n_shutdown": r["n_shutdown"],
        }
    ors = [v["slow_vs_fast_odds_ratio"] for v in out.values() if v["slow_vs_fast_odds_ratio"]]
    out["_summary"] = {
        "or_range": [round(min(ors), 4), round(max(ors), 4)],
        "all_cis_cross_one": all(v["ci"][0] <= 1.0 <= v["ci"][1] for v in out.values() if v.get("ci")),
    }
    return out


def run(panel: dict[str, pd.DataFrame], *, sensitivity: bool = True) -> dict:
    cohort = panel["cohort"]
    df = build_survival_frame(cohort)
    shutdown = cox(df, "event_shutdown")
    exitrisk = cox(df.assign(event_exit=df["exit"]), "event_exit")

    key = [k for k in shutdown["coefficients"] if k.startswith("velocity_group_slow")]
    cox_headline = shutdown["coefficients"][key[0]] if key else None
    primary = fixed_window_logit(cohort, window_months=48)

    out = {
        "primary_specification": "fixed 48-month exposure window logit; no shutdown date required",
        "headline_fixed_window": primary,
        "window_sensitivity": window_sensitivity(cohort),
        "n_companies": int(len(df)),
        "n_shutdowns": int(df["event_shutdown"].sum()),
        "kaplan_meier_60m": kaplan_meier(df),
        "cox_shutdown": shutdown,
        "cox_exit_competing": exitrisk,
        "cox_headline_slow_vs_fast_shutdown_hr": cox_headline,
        "cox_status": (
            "NOT IDENTIFIED. The Cox model is retained for transparency but its "
            "estimate is an artefact of the assumed shutdown lag: see track 7's "
            "lag sweep, where the hazard ratio moves from 0.66 to 1.21 and "
            "changes sign. Do not quote it."
        ),
        "naive_specification_no_left_truncation": naive_no_truncation(cohort),
        "_frame": df,
    }
    if sensitivity:
        out["lag_sensitivity"] = lag_sensitivity()
    return out
