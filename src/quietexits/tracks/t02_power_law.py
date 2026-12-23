"""Track 2. Does the exit-value distribution actually look like a power law?

Question: venture culture says outcomes follow a power law and a handful of
winners carry the fund. The dataset has 5,000-odd disclosed acquisition prices.
Does the tail actually fit a power law better than a lognormal, and how far
apart are the mean and the median?

The honest headline of this track is not the tail exponent. It is that only
about 28% of acquisitions disclose a price, disclosure is strongly skewed
toward large deals, and every distributional statistic computed on the
disclosed subset is conditioned on that. The tail *shape* survives this
reasonably well (selection on size mostly truncates from below, which is what
the xmin machinery already handles). The *mean* does not survive it at all.

Implementation note: the power-law fit is a from-scratch Clauset-Shalizi-Newman
continuous MLE with xmin chosen by KS distance, and the lognormal comparison is
a Vuong-style normalised log-likelihood-ratio test restricted to x >= xmin so
both models see the same data. It is written out rather than imported so the
estimator itself is testable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PowerLawFit:
    alpha: float
    xmin: float
    n_tail: int
    ks_distance: float


def fit_power_law(x: np.ndarray, xmin_candidates: int = 200) -> PowerLawFit:
    """Continuous power-law MLE with xmin chosen to minimise the KS distance."""
    x = np.sort(np.asarray(x, dtype=float))
    x = x[x > 0]
    if x.size < 20:
        raise ValueError("need at least 20 positive observations")

    # Candidate xmins: unique values, thinned so this stays fast on large n.
    uniq = np.unique(x)
    uniq = uniq[: max(1, len(uniq) - 10)]          # need tail mass above xmin
    if len(uniq) > xmin_candidates:
        idx = np.linspace(0, len(uniq) - 1, xmin_candidates).astype(int)
        uniq = uniq[idx]

    best = None
    for xmin in uniq:
        tail = x[x >= xmin]
        n = tail.size
        if n < 20:
            continue
        alpha = 1.0 + n / np.sum(np.log(tail / xmin))
        # KS distance between empirical and theoretical CDF on the tail.
        emp = np.arange(n) / n
        theo = 1.0 - (tail / xmin) ** (1.0 - alpha)
        d = np.max(np.abs(np.concatenate([emp, np.arange(1, n + 1) / n]) -
                          np.concatenate([theo, theo])))
        if best is None or d < best.ks_distance:
            best = PowerLawFit(alpha=float(alpha), xmin=float(xmin), n_tail=int(n), ks_distance=float(d))
    assert best is not None
    return best


def compare_lognormal(x: np.ndarray, xmin: float) -> dict:
    """Vuong-style comparison of power law vs lognormal above xmin.

    Returns R (positive favours the power law) and a two-sided p-value. Both
    models are fit to the same truncated sample and compared via per-point
    log-likelihood differences, which is the standard Clauset et al. procedure.
    """
    tail = np.sort(np.asarray(x, dtype=float))
    tail = tail[tail >= xmin]
    n = tail.size

    alpha = 1.0 + n / np.sum(np.log(tail / xmin))
    ll_pl = np.log((alpha - 1.0) / xmin) - alpha * np.log(tail / xmin)

    # Lognormal truncated at xmin, fit by MLE on the truncated sample.
    logt = np.log(tail)

    def nll(params):
        mu, sigma = params
        if sigma <= 0:
            return np.inf
        z = (np.log(xmin) - mu) / sigma
        log_surv = stats.norm.logsf(z)
        return -np.sum(stats.norm.logpdf((logt - mu) / sigma) - np.log(sigma) - logt - log_surv)

    from scipy.optimize import minimize

    start = np.array([logt.mean(), max(logt.std(), 1e-3)])
    res = minimize(nll, start, method="Nelder-Mead")
    mu, sigma = res.x
    z = (np.log(xmin) - mu) / sigma
    ll_ln = (stats.norm.logpdf((logt - mu) / sigma) - np.log(sigma) - logt - stats.norm.logsf(z))

    diff = ll_pl - ll_ln
    R = float(np.sum(diff))
    sd = float(np.std(diff, ddof=1))
    p = float(2 * stats.norm.sf(abs(R) / (np.sqrt(n) * sd))) if sd > 0 else float("nan")
    return {
        "loglik_ratio_R": R,
        "p_value": p,
        "favours": "power_law" if R > 0 else "lognormal",
        "decisive": bool(p < 0.05),
        "lognormal_mu": float(mu),
        "lognormal_sigma": float(sigma),
        "n_tail": int(n),
    }


def concentration(values: np.ndarray) -> dict:
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    total = v.sum()
    n = len(v)
    out = {}
    for pct in (1, 5, 10):
        k = max(1, int(round(n * pct / 100)))
        out[f"top_{pct}pct_share"] = float(v[:k].sum() / total)
    out["mean"] = float(v.mean())
    out["median"] = float(np.median(v))
    out["mean_over_median"] = float(v.mean() / np.median(v))
    out["gini"] = float(_gini(v))
    return out


def _gini(v: np.ndarray) -> float:
    v = np.sort(np.asarray(v, dtype=float))
    n = len(v)
    cum = np.cumsum(v)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


MIN_SECTOR_N = 80


def sector_tails(companies: pd.DataFrame, n_boot: int = 300, seed: int = 20260812) -> dict:
    """Does the tail exponent differ by sector, or only the level?

    The pooled fit in `run()` mixes biotech acquisitions with consumer app
    acquisitions, which have visibly different typical sizes. Two things could
    be going on: the sectors could have genuinely different tail *shapes*, or the
    same shape at different *levels*. Those have different implications, and the
    pooled number hides which one it is.

    Alpha is bootstrapped per sector so the comparison carries an interval rather
    than a point. Sectors with fewer than 80 disclosed exits are skipped, since
    the xmin search needs tail mass to work with.

    Worth knowing before reading the output: the naive 95% interval on the widest
    gap straddles zero unstably, landing just above it for some bootstrap seeds
    and just below for others. The family-wise interval says "not
    distinguishable" for every seed and bootstrap size tried. That instability is
    the reason the verdict is based on the corrected interval, and it is a
    concrete example of why the extreme of fifteen comparisons should not be read
    at a nominal 95%.
    """
    rng = np.random.default_rng(seed)
    v = companies[companies["outcome_value_usd"].notna() & (companies["outcome_value_usd"] > 0)]

    # Disclosure is not uniform across sectors either, which limits what any
    # cross-sector comparison can mean. Quantified rather than hand-waved.
    acq = companies[companies["outcome"] == "acquired"]
    disclosure = acq.groupby("sector")["outcome_value_usd"].apply(lambda s: float(s.notna().mean()))

    out: dict[str, dict] = {}
    draws: dict[str, np.ndarray] = {}
    for sector, grp in v.groupby("sector"):
        x = grp["outcome_value_usd"].to_numpy(dtype=float)
        if len(x) < MIN_SECTOR_N:
            continue
        fit = fit_power_law(x, xmin_candidates=80)
        boot = []
        for _ in range(n_boot):
            try:
                boot.append(fit_power_law(rng.choice(x, len(x), replace=True), xmin_candidates=40).alpha)
            except ValueError:
                continue
        boot_arr = np.asarray(boot, dtype=float)
        draws[sector] = boot_arr
        conc = concentration(x)
        out[sector] = {
            "n_disclosed_exits": int(len(x)),
            "alpha": round(fit.alpha, 4),
            "alpha_ci": [round(float(np.percentile(boot_arr, 2.5)), 4),
                         round(float(np.percentile(boot_arr, 97.5)), 4)],
            "xmin_usd": float(fit.xmin),
            "n_tail": int(fit.n_tail),
            "median_exit_usd": round(conc["median"], 1),
            "mean_over_median": round(conc["mean_over_median"], 3),
            "top_1pct_share": round(conc["top_1pct_share"], 4),
            "acq_price_disclosure_rate": round(float(disclosure.get(sector, np.nan)), 4),
        }

    # The comparison below is the largest of every pairwise gap, so testing it at
    # a nominal 95% would be the classic "maximum of k differences" fallacy: with
    # six sectors there are fifteen pairs, and the extreme one looks significant
    # by construction. The interval is therefore widened by Bonferroni to the
    # family-wise level. Both intervals are reported so the difference is visible.
    sectors = sorted(out, key=lambda s: out[s]["alpha"])
    lowest, highest = sectors[0], sectors[-1]
    k = min(len(draws[lowest]), len(draws[highest]))
    diff = draws[highest][:k] - draws[lowest][:k]
    n_pairs = len(sectors) * (len(sectors) - 1) // 2
    alpha_fw = 0.05 / n_pairs
    naive_lo, naive_hi = np.percentile(diff, [2.5, 97.5])
    adj_lo, adj_hi = np.percentile(diff, [100 * alpha_fw / 2, 100 * (1 - alpha_fw / 2)])

    medians = {s: out[s]["median_exit_usd"] for s in out}
    lowest_median = min(medians, key=medians.get)
    highest_median = max(medians, key=medians.get)
    level_ratio = medians[highest_median] / medians[lowest_median]

    return {
        "by_sector": out,
        "widest_alpha_gap": {
            "sectors": [lowest, highest],
            "alpha_difference": round(float(np.mean(diff)), 4),
            "ci_naive_95": [round(float(naive_lo), 4), round(float(naive_hi), 4)],
            "n_pairwise_comparisons": int(n_pairs),
            "ci_family_wise": [round(float(adj_lo), 4), round(float(adj_hi), 4)],
            "distinguishable": bool(adj_lo > 0),
        },
        "level_gap": {
            "sectors": [lowest_median, highest_median],
            "median_exit_ratio": round(level_ratio, 2),
        },
        "verdict": (
            "sectors differ in level, not in tail shape: once the comparison is corrected "
            "for having picked the widest of fifteen pairs, no two sectors have "
            f"distinguishable exponents, while median exit values differ by {level_ratio:.1f}x"
            if not bool(adj_lo > 0)
            else "at least two sectors have distinguishable tail exponents even after correction"
        ),
        "caveat": (
            "Disclosure rates differ by sector too (biotech discloses a price for 44% of "
            "acquisitions versus 24% for enterprise software), so cross-sector comparisons "
            "are between differently-selected samples, not between sectors as such."
        ),
    }


def disclosure_bias(companies: pd.DataFrame, rounds: pd.DataFrame) -> dict:
    """Is price disclosure random? Test it against total raised, which is observed
    for disclosed and undisclosed acquisitions alike."""
    acq = companies[companies["outcome"] == "acquired"].copy()
    raised = rounds.groupby("company_id")["amount_usd"].sum(min_count=1)
    acq["raised"] = acq["company_id"].map(raised)
    acq = acq[acq["raised"].notna() & (acq["raised"] > 0)]
    disclosed = acq["outcome_value_usd"].notna()
    a = np.log(acq.loc[disclosed, "raised"].to_numpy())
    b = np.log(acq.loc[~disclosed, "raised"].to_numpy())
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "n_disclosed": int(disclosed.sum()),
        "n_undisclosed": int((~disclosed).sum()),
        "disclosure_rate": float(disclosed.mean()),
        "median_raised_disclosed": float(np.exp(np.median(a))),
        "median_raised_undisclosed": float(np.exp(np.median(b))),
        "median_ratio": float(np.exp(np.median(a) - np.median(b))),
        "mannwhitney_p": float(u.pvalue),
        "disclosure_is_random": bool(u.pvalue > 0.05),
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    comp, rounds = panel["companies"], panel["rounds"]
    vals = comp.loc[comp["outcome_value_usd"].notna(), "outcome_value_usd"].to_numpy(dtype=float)
    vals = vals[vals > 0]

    fit = fit_power_law(vals)
    cmp_ln = compare_lognormal(vals, fit.xmin)
    conc_disclosed = concentration(vals)

    # The portfolio view. A fund does not only hold companies that exited with a
    # disclosed price. Two bounding assumptions on the unobserved outcomes:
    #   floor: every shutdown is worth 0 and every undisclosed exit is worth 0
    #   proxy: undisclosed exits are worth the median disclosed exit
    # Neither is right. The point is the spread between them.
    cohort = panel["cohort"]
    n_shutdown = int((cohort["outcome"] == "shutdown").sum())
    n_acq_undisclosed = int(((cohort["outcome"] == "acquired") & cohort["outcome_value_usd"].isna()).sum())
    cohort_vals = cohort.loc[cohort["outcome_value_usd"].notna(), "outcome_value_usd"].to_numpy(dtype=float)

    floor = np.concatenate([cohort_vals, np.zeros(n_shutdown + n_acq_undisclosed)])
    med = float(np.median(cohort_vals))
    proxy = np.concatenate([cohort_vals, np.full(n_acq_undisclosed, med), np.zeros(n_shutdown)])

    return {
        "n_disclosed_exit_values": int(vals.size),
        "power_law_fit": asdict(fit),
        "lognormal_comparison": cmp_ln,
        "concentration_disclosed_only": conc_disclosed,
        "disclosure_bias": disclosure_bias(comp, rounds),
        "sector_tails": sector_tails(comp),
        "portfolio_view": {
            "n_cohort_shutdowns": n_shutdown,
            "n_cohort_undisclosed_acquisitions": n_acq_undisclosed,
            "floor_assumption": concentration(floor + 1e-9),
            "median_proxy_assumption": concentration(proxy + 1e-9),
        },
        "values_for_figure": vals,
    }
