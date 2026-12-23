"""Track 6. Does prior track record predict a bigger raise?

**The founder version of this question could not be built.** Neither source
carries founder identity:

* the Crunchbase 2015 export ships four tables (companies, rounds,
  acquisitions, investments) and none of them has a person, founder or team
  field;
* the YC directory publishes company records with no founder names.

Without founder identity there is no way to link a person across two companies,
so "does a second-time founder raise more" is not answerable here. That failure
is verified programmatically in `founder_linkage_attempt()` rather than merely
asserted, so it stays true if the sources are ever re-pinned.

The substitute below answers a **different question**: does *investor* track
record predict a bigger first round, a faster follow-on, and a lower shutdown
rate? It is in the same family (prior experience as a predictor of financing
outcomes) but it is not the founder question and is not presented as a proxy
for it. An investor's prior deal count is observable, a founder's prior company
is not, and the two are not substitutes for one another.

Leakage control: an investor's experience at a given round counts only deals
closed strictly before that round's date. Using lifetime deal counts would let
the future leak into the predictor and would inflate every estimate here.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from ..sources import fetch

FOUNDER_FIELD_PATTERN = ("founder", "founders", "person", "people", "team_members", "ceo")


def founder_linkage_attempt() -> dict:
    """Check every pinned source for a field that could identify a founder."""
    findings = {}

    for key in ("cb_companies", "cb_rounds", "cb_acquisitions", "cb_investments"):
        header = pd.read_csv(fetch(key), nrows=0).columns.tolist()
        hits = [c for c in header if any(p in c.lower() for p in FOUNDER_FIELD_PATTERN)]
        findings[key] = {"columns": header, "founder_fields": hits}

    with open(fetch("yc_all"), encoding="utf-8") as fh:
        yc = json.load(fh)
    yc_keys = sorted({k for rec in yc[:500] for k in rec})
    findings["yc_all"] = {
        "columns": yc_keys,
        "founder_fields": [k for k in yc_keys if any(p in k.lower() for p in FOUNDER_FIELD_PATTERN)],
    }

    any_hits = any(v["founder_fields"] for v in findings.values())
    return {
        "founder_identity_available": bool(any_hits),
        "conclusion": (
            "No founder or person identifier exists in any pinned source. The "
            "serial-founder question is not answerable from this data and is "
            "reported as unbuilt rather than approximated."
            if not any_hits
            else "A founder field appeared; the original track 6 question may now be buildable."
        ),
        "per_source": {k: v["founder_fields"] for k, v in findings.items()},
    }


def investor_experience(cohort: pd.DataFrame) -> pd.DataFrame:
    """Prior-deal count of the most experienced investor in each company's first round."""
    inv = pd.read_csv(fetch("cb_investments"), low_memory=False)
    inv = inv.dropna(subset=["investor_permalink", "funding_round_permalink", "funded_at"])
    inv["funded_at"] = pd.to_datetime(inv["funded_at"], errors="coerce")
    inv = inv.dropna(subset=["funded_at"])
    inv = inv.sort_values("funded_at", kind="stable")

    # Prior deals, strictly before the current one, per investor.
    inv["prior_deals"] = inv.groupby("investor_permalink").cumcount()

    first = cohort[["company_id", "first_round_date"]].dropna()
    inv = inv.merge(
        first.rename(columns={"company_id": "company_permalink"}),
        on="company_permalink",
        how="inner",
    )
    # Keep only investor rows attached to that company's first equity round date.
    inv = inv[inv["funded_at"] == inv["first_round_date"]]

    agg = (
        inv.groupby("company_permalink")
        .agg(
            max_investor_prior_deals=("prior_deals", "max"),
            n_investors_first_round=("investor_permalink", "nunique"),
        )
        .reset_index()
        .rename(columns={"company_permalink": "company_id"})
    )
    return agg


def network_vs_volume(cohort: pd.DataFrame) -> dict:
    """Does investor network position beat raw deal count as a predictor?

    Deal count is a volume measure and track 6's own figure shows it misbehaving
    at the top of the range: the busiest investors write smaller first cheques
    than the merely-busy ones. Co-investment degree is the natural alternative,
    and both are computed with the same strict leakage control (only deals closed
    before the round in question).

    Three nested comparisons, because "which measure is better" and "does the
    second add anything to the first" are different questions:

    1. Each predictor alone, compared on fit. This comparison is free of the
       collinearity problem below.
    2. Both together. They correlate at Spearman 0.85, so the individual
       coefficients here are not stably identified and are reported with that
       stated rather than interpreted as independent effects.
    3. The same for follow-on speed and shutdown, where the story turns out to
       be different from round size.
    """
    from ..network import first_round_investor_position

    pos = first_round_investor_position(cohort)
    exp = investor_experience(cohort)
    df = cohort.merge(exp, on="company_id", how="inner").merge(
        pos[["company_id", "max_investor_degree", "max_investor_eigen"]],
        on="company_id",
        how="inner",
    )
    df = df[df["hq_country"].notna()].copy()
    df["log_prior_deals"] = np.log1p(df["max_investor_prior_deals"])
    df["log_degree"] = np.log1p(df["max_investor_degree"])
    df["eigen"] = df["max_investor_eigen"]
    df["vintage"] = df["first_round_year"].astype(int)
    df["vintage_c"] = df["first_round_year"].astype(float) - 2005.0
    df["vintage_c2"] = df["vintage_c"] ** 2

    spearman = df[["max_investor_prior_deals", "max_investor_degree", "max_investor_eigen"]].corr(
        method="spearman"
    )

    size = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)].copy()
    size["log_amount"] = np.log(size["first_round_amount_usd"])
    controls = "C(sector) + C(vintage) + C(first_round_stage) + n_investors_first_round"

    def ols(formula):
        return smf.ols(formula, data=size).fit(cov_type="HC1")

    m_deals = ols(f"log_amount ~ log_prior_deals + {controls}")
    m_degree = ols(f"log_amount ~ log_degree + {controls}")
    m_both = ols(f"log_amount ~ log_prior_deals + log_degree + {controls}")

    def logit(formula):
        fit = smf.logit(formula, data=df).fit(disp=0, method="bfgs", maxiter=800)
        if not fit.mle_retvals.get("converged", False):
            raise RuntimeError(f"logit failed to converge: {formula}")
        return fit

    shut_controls = "C(sector) + vintage_c + vintage_c2 + n_investors_first_round"
    s_deals = logit(f"shutdown ~ log_prior_deals + {shut_controls}")
    s_degree = logit(f"shutdown ~ log_degree + {shut_controls}")
    s_both = logit(f"shutdown ~ log_prior_deals + log_degree + {shut_controls}")

    return {
        "n": int(len(df)),
        "spearman_deals_vs_degree": round(float(spearman.loc["max_investor_prior_deals", "max_investor_degree"]), 4),
        "spearman_degree_vs_eigen": round(float(spearman.loc["max_investor_degree", "max_investor_eigen"]), 4),
        "first_round_size": {
            "deals_only_adj_r2": round(float(m_deals.rsquared_adj), 4),
            "degree_only_adj_r2": round(float(m_degree.rsquared_adj), 4),
            "both_adj_r2": round(float(m_both.rsquared_adj), 4),
            "degree_beats_deals": bool(m_degree.rsquared_adj > m_deals.rsquared_adj),
            "joint_model": {
                "log_prior_deals_coef": round(float(m_both.params["log_prior_deals"]), 4),
                "log_degree_coef": round(float(m_both.params["log_degree"]), 4),
                "note": (
                    "The deal-count coefficient turns negative here. Read as: holding "
                    "network breadth fixed, doing more deals predicts SMALLER first "
                    "cheques, which is the high-volume seed fund showing up. At Spearman "
                    "0.85 the two coefficients are not separately well identified, so "
                    "this is a direction, not a magnitude."
                ),
            },
        },
        "shutdown": {
            "deals_only_odds_ratio": round(float(np.exp(s_deals.params["log_prior_deals"])), 4),
            "degree_only_odds_ratio": round(float(np.exp(s_degree.params["log_degree"])), 4),
            "joint_degree_odds_ratio": round(float(np.exp(s_both.params["log_degree"])), 4),
            "joint_degree_p": float(s_both.pvalues["log_degree"]),
            "degree_adds_nothing": bool(s_both.pvalues["log_degree"] > 0.05),
        },
        "verdict": (
            "For round size, network breadth is the better measure and largely "
            "supersedes deal count. For shutdown, it is the reverse: degree predicts "
            "on its own but adds nothing once deal count is included. Neither is a "
            "measure of investor skill, and the network is built only from "
            "co-investments Crunchbase recorded, which track 8 shows is uneven."
        ),
    }


def weighted_network_check(cohort: pd.DataFrame) -> dict:
    """Does weighting co-investment edges by round size add anything?

    The motivating idea: co-investment degree counts partners without regard to
    what those deals were worth, so "co-invests widely" and "co-invests widely in
    large rounds" are conflated. Weighting each edge by log round size should
    separate them, and an investor's own past cheque size is the control that
    makes the separation interpretable.

    **It does not work, and the reason is worth recording.** At the investor
    level the two measures are the same variable: unweighted degree and
    dollar-weighted strength rank-correlate at Spearman 0.998. An investor with
    many partners has a large weighted neighbourhood almost by construction,
    because the weight varies far less across rounds than the neighbourhood size
    varies across investors.

    The joint model is included **only as a warning**. With two predictors
    correlated at 0.998 it returns large, individually significant,
    opposite-signed coefficients, which is the classic collinearity artefact and
    not a finding about venture capital. It is reported here with that label
    rather than omitted, because the same specification would look publishable to
    anyone who did not check the correlation first.
    """
    from ..network import first_round_investor_position

    pos = first_round_investor_position(cohort)
    df = cohort.merge(pos, on="company_id", how="inner")
    df = df[df["hq_country"].notna()].copy()
    df["log_degree"] = np.log1p(df["max_investor_degree"])
    df["log_strength"] = np.log1p(df["max_investor_strength"])
    df["cheque"] = df["max_investor_prior_cheque"]
    df["vintage"] = df["first_round_year"].astype(int)

    size = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)].copy()
    size["log_amount"] = np.log(size["first_round_amount_usd"])
    controls = "C(sector) + C(vintage) + C(first_round_stage) + n_investors_first_round"

    def fit(rhs):
        return smf.ols(f"log_amount ~ {rhs} + {controls}", data=size).fit(cov_type="HC1")

    degree = fit("log_degree")
    strength = fit("log_strength")
    cheque = fit("cheque")
    joint = fit("log_degree + log_strength + cheque")

    rho = float(
        size[["log_degree", "log_strength"]].corr(method="spearman").iloc[0, 1]
    )

    return {
        "spearman_degree_vs_weighted_strength": round(rho, 4),
        "adj_r2": {
            "degree_only": round(float(degree.rsquared_adj), 4),
            "weighted_strength_only": round(float(strength.rsquared_adj), 4),
            "prior_cheque_only": round(float(cheque.rsquared_adj), 4),
            "all_three": round(float(joint.rsquared_adj), 4),
        },
        "weighting_helps": bool(strength.rsquared_adj > degree.rsquared_adj),
        "collinearity_warning": {
            "log_degree_coef": round(float(joint.params["log_degree"]), 4),
            "log_strength_coef": round(float(joint.params["log_strength"]), 4),
            "both_significant": bool(
                joint.pvalues["log_degree"] < 0.01 and joint.pvalues["log_strength"] < 0.01
            ),
            "opposite_signs": bool(
                joint.params["log_degree"] * joint.params["log_strength"] < 0
            ),
            "note": (
                "Do not interpret these. Two predictors correlated at 0.998 will "
                "produce exactly this pattern regardless of the underlying truth."
            ),
        },
        "verdict": (
            "Weighting co-investment edges by round size does not separate breadth "
            "from capitalisation: the weighted and unweighted measures are the same "
            "variable at rank 0.998, and weighting does not improve fit."
        ),
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    attempt = founder_linkage_attempt()
    cohort = panel["cohort"]
    exp = investor_experience(cohort)
    df = cohort.merge(exp, on="company_id", how="inner")

    df = df[df["hq_country"].notna()].copy()
    df["log_prior_deals"] = np.log1p(df["max_investor_prior_deals"])
    df["experienced"] = (df["max_investor_prior_deals"] >= 50).astype(int)
    df["vintage"] = df["first_round_year"].astype(int)

    size = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)].copy()
    size["log_amount"] = np.log(size["first_round_amount_usd"])
    m_size = smf.ols(
        "log_amount ~ log_prior_deals + n_investors_first_round + C(sector) + C(vintage) + C(first_round_stage)",
        data=size,
    ).fit(cov_type="HC1")

    vel = df[df["months_to_second_round"].notna()]
    m_vel = smf.ols(
        "months_to_second_round ~ log_prior_deals + n_investors_first_round + C(sector) + C(vintage) + C(first_round_stage)",
        data=vel,
    ).fit(cov_type="HC1")

    # Vintage enters as a quadratic rather than a fixed effect here: with 18
    # year dummies plus sector the logit hits quasi-separation in the thin early
    # vintages and does not converge. The quadratic keeps the time control
    # without the sparse cells.
    df["vintage_c"] = df["vintage"] - 2005
    df["vintage_c2"] = df["vintage_c"] ** 2
    m_shut = smf.logit(
        "shutdown ~ log_prior_deals + n_investors_first_round + C(sector) + vintage_c + vintage_c2",
        data=df,
    ).fit(disp=0, method="bfgs", maxiter=500)
    if not m_shut.mle_retvals.get("converged", False):
        raise RuntimeError("track 6 shutdown logit failed to converge")

    def pack(model, name, transform=None):
        coef = float(model.params[name])
        ci = model.conf_int().loc[name]
        return {
            "coef": round(coef, 4),
            "ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
            "p": float(model.pvalues[name]),
            "n": int(model.nobs),
            **({"interpreted": transform(coef, ci)} if transform else {}),
        }

    return {
        "founder_question": attempt,
        "substitute_question": (
            "Does INVESTOR prior-deal count predict first-round size, follow-on speed and "
            "shutdown? This is not the founder question and is not a proxy for it."
        ),
        "n_companies_with_investor_data": int(len(df)),
        "median_max_investor_prior_deals": float(df["max_investor_prior_deals"].median()),
        "first_round_size": pack(
            m_size, "log_prior_deals",
            lambda c, ci: f"{(np.exp(c) - 1) * 100:.1f}% larger first round per e-fold in prior deals "
                          f"[{(np.exp(ci[0]) - 1) * 100:.1f}%, {(np.exp(ci[1]) - 1) * 100:.1f}%]",
        ),
        "months_to_second_round": pack(
            m_vel, "log_prior_deals",
            lambda c, ci: f"{c:+.2f} months per e-fold in prior deals",
        ),
        "shutdown_logit": pack(
            m_shut, "log_prior_deals",
            lambda c, ci: f"odds ratio {np.exp(c):.3f} [{np.exp(ci[0]):.3f}, {np.exp(ci[1]):.3f}]",
        ),
        "network_vs_volume": network_vs_volume(cohort),
        "weighted_network_check": weighted_network_check(cohort),
        "caveat": (
            "Investor experience is measured by deal count, which rewards high-volume "
            "seed funds as much as high-performing ones. It is a measure of activity, "
            "not of quality, and the association with round size is at least partly "
            "the mechanical fact that large funds write large cheques."
        ),
    }
