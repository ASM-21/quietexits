"""Figures. One per track, written to results/figures/.

Style choices: colourblind-safe palette, no chart junk, titles state the finding
rather than naming the axes, and every panel carries its n and its source note.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

from .sources import PROJECT_ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

FIG_DIR = PROJECT_ROOT / "results" / "figures"
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#8C8C8C"
INK = "#131A2B"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.autolayout": False,
    }
)

SOURCE_NOTE = "Source: Crunchbase Dec-2015 export (CC-BY-NC) unless noted; YC public directory for post-2015 panels."


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.045, 1, 1), w_pad=2.5)
    fig.text(0.005, 0.008, SOURCE_NOTE, fontsize=6.5, color=GREY)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _money(x, _pos=None):
    if x >= 1e9:
        return f"${x/1e9:.0f}B"
    if x >= 1e7:
        return f"${x/1e6:.0f}M"
    if x >= 1e6:
        return f"${x/1e6:.1f}M"
    return f"${x:,.0f}"


def fig_t02(res: dict) -> Path:
    vals = np.sort(np.asarray(res["values_for_figure"], dtype=float))
    fit = res["power_law_fit"]
    ln = res["lognormal_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    ccdf = 1.0 - np.arange(len(vals)) / len(vals)
    ax.loglog(vals, ccdf, ".", ms=3, color=GREY, label=f"observed exits (n={len(vals):,})")

    tail = vals[vals >= fit["xmin"]]
    alpha, xmin = fit["alpha"], fit["xmin"]
    ax.loglog(tail, (len(tail) / len(vals)) * (tail / xmin) ** (1 - alpha),
              color=BLUE, lw=2, label=f"power law fit, alpha={alpha:.2f}")

    from scipy import stats as _st

    mu, sigma = ln["lognormal_mu"], ln["lognormal_sigma"]
    surv = _st.norm.sf((np.log(tail) - mu) / sigma) / _st.norm.sf((np.log(xmin) - mu) / sigma)
    ax.loglog(tail, (len(tail) / len(vals)) * surv, color=ORANGE, lw=2, ls="--",
              label="lognormal fit")
    ax.axvline(xmin, color=GREEN, lw=1, ls=":", label=f"x_min = {_money(xmin)}")

    ax.set_title("Heavy tail, but not distinguishably\na power law", fontsize=11)
    ax.set_xlabel("Disclosed acquisition price (USD, log)")
    ax.set_ylabel("P(X > x)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_money))
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=7))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.legend(fontsize=8, frameon=False)
    ax.text(0.02, 0.06, f"likelihood ratio favours lognormal, p={ln['p_value']:.2f}\n(not decisive at 5%)",
            transform=ax.transAxes, fontsize=8, color=RED)

    ax = axes[1]
    conc = res["concentration_disclosed_only"]
    floor = res["portfolio_view"]["floor_assumption"]
    labels = ["Top 1%", "Top 5%", "Top 10%"]
    a = [conc["top_1pct_share"], conc["top_5pct_share"], conc["top_10pct_share"]]
    b = [floor["top_1pct_share"], floor["top_5pct_share"], floor["top_10pct_share"]]
    y = np.arange(len(labels))
    ax.barh(y - 0.2, a, height=0.38, color=BLUE, label="disclosed exits only")
    ax.barh(y + 0.2, b, height=0.38, color=ORANGE, label="whole cohort, failures counted as zero")
    for yy, v in zip(y - 0.2, a, strict=True):
        ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=9)
    for yy, v in zip(y + 0.2, b, strict=True):
        ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Share of total exit value")
    ax.set_title("Concentration is real, and depends\non who you count", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return _save(fig, "t02_exit_value_distribution.png")


def fig_t03(res: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: the observed quantity, no survival assumptions anywhere in it.
    ax = axes[0]
    raw = res["headline_fixed_window"]["raw_shutdown_rate_by_group"]
    order = ["fast_lt12m", "mid_12_24m", "slow_gt24m"]
    labels = ["< 12 months", "12-24 months", "> 24 months"]
    rates = [raw[k]["rate"] for k in order]
    ns = [raw[k]["n"] for k in order]
    err = [1.96 * np.sqrt(r * (1 - r) / n) for r, n in zip(rates, ns, strict=True)]
    ax.bar(labels, rates, yerr=err, capsize=5, color=[BLUE, GREY, ORANGE], width=0.55)
    for i, (r, n) in enumerate(zip(rates, ns, strict=True)):
        ax.text(i, r + err[i] + 0.004, f"{r:.1%}\nn={n:,}", ha="center", fontsize=9)
    ax.set_ylim(0, max(rates) * 1.45)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Gap between first and second equity round")
    ax.set_ylabel("Share dead by the snapshot")
    ax.set_title("Fast raisers do not survive more\n(48-month exposure window)", fontsize=11)
    ax.text(0.02, 0.95, "raw rates, no imputed shutdown dates;\nafter controls the gap is not significant either",
            transform=ax.transAxes, fontsize=8, color=GREY, va="top")

    # Right: the specification curve. This is the actual finding of the track.
    ax = axes[1]
    ws = {k: v for k, v in res["window_sensitivity"].items() if not k.startswith("_")}
    rows, colours = [], []
    for k, v in ws.items():
        rows.append((f"logit, {k.replace('window_', '').replace('m', 'mo')} window", v["slow_vs_fast_odds_ratio"], v["ci"]))
        colours.append(BLUE)
    lag = res.get("lag_sensitivity")
    if lag:
        for k, v in lag.items():
            rows.append((f"Cox, {k.replace('lag_', '').replace('m', 'mo')} assumed lag",
                         v["slow_vs_fast_hazard_ratio"], v["ci"]))
            colours.append(RED)
    else:
        h = res["cox_headline_slow_vs_fast_shutdown_hr"]
        rows.append(("Cox, 18mo assumed lag", h["hazard_ratio"], [h["ci_low"], h["ci_high"]]))
        colours.append(RED)

    y = np.arange(len(rows))
    est = np.array([r[1] for r in rows], dtype=float)
    lo = np.array([r[2][0] for r in rows], dtype=float)
    hi = np.array([r[2][1] for r in rows], dtype=float)
    for yi, (lo_i, hi_i, colour) in enumerate(zip(lo, hi, colours, strict=True)):
        ax.plot([lo_i, hi_i], [yi, yi], color=colour, lw=2, solid_capstyle="butt")
        ax.plot([lo_i, lo_i], [yi - 0.14, yi + 0.14], color=colour, lw=1.5)
        ax.plot([hi_i, hi_i], [yi - 0.14, yi + 0.14], color=colour, lw=1.5)
    ax.scatter(est, y, color=colours, s=55, zorder=5)
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Slow vs fast raisers: effect on death (odds or hazard ratio)")
    ax.set_title("Blue is identified from observed data;\nred reads the assumption", fontsize=11)
    ax.set_xlim(0.4, 2.1)
    ax.set_ylim(len(rows) - 0.3, -1.3)
    ax.text(0.5, 0.985, "red estimates change sign across a defensible range of the assumed shutdown lag",
            transform=ax.transAxes, fontsize=8, color=RED, ha="center", va="top")
    return _save(fig, "t03_survival_by_round_velocity.png")


def fig_t04(res: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    era = res["era_interaction_2008"]
    vals = [era["hub_premium_pre2008_pct"], era["hub_premium_post2008_pct"]]
    ax.bar(["First rounds\nbefore 2008", "First rounds\n2008 and after"], vals,
           color=[GREY, BLUE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:+.0f}%", ha="center", fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Bay Area first-round size premium")
    ax.set_title("The hub premium grew, it did not shrink", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.text(0.02, 0.93, "controls: sector, vintage year, round stage; US only\n"
                        "track 7 shows 2008 is not a special break: the premium\nrose steadily through the 2000s",
            transform=ax.transAxes, fontsize=7.5, color=GREY, va="top")

    ax = axes[1]
    yc = res["yc_modern_view"]
    years = sorted(int(y) for y in yc["bay_share_by_batch_year"])
    share = [yc["bay_share_by_batch_year"][y if y in yc["bay_share_by_batch_year"] else str(y)] for y in years]
    ax.plot(years, share, "-o", color=ORANGE, ms=4, lw=2)
    lo = years[int(np.argmin(share))]
    ax.annotate(f"trough {min(share):.0%} in {lo}", (lo, min(share)),
                textcoords="offset points", xytext=(10, -18), fontsize=8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED, lw=1))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=8))
    ax.set_xlabel("YC batch year")
    ax.set_ylabel("Share of batch headquartered in the Bay Area")
    ax.set_title("Dispersion peaked around 2021,\nthen reversed", fontsize=11)
    ax.text(0.02, 0.06, "Source: YC public directory. Location is current HQ, not batch-time HQ.",
            transform=ax.transAxes, fontsize=7.5, color=GREY)
    return _save(fig, "t04_geography.png")


def fig_t05(res: dict) -> Path:
    m = res["_merged"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(m["year"], m["step_down_rate"], "-o", color=BLUE, lw=2, ms=5, label="step-down rate (left)")
    ax.set_ylabel("Share of consecutive rounds that step down in size", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("Year of the later round")

    ax2 = ax.twinx()
    ax2.plot(m["year"], m["gs10"], "--s", color=ORANGE, lw=2, ms=4, label="10y Treasury yield (right)")
    ax2.set_ylabel("10-year Treasury yield, annual mean (%)", color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE)
    ax2.grid(False)

    r = res["corr_rate_level"]
    ax.set_title("Step-downs spike in crises, not with the rate level")
    ax.text(0.02, 0.06, f"Pearson r = {r['r']:.2f}, 95% CI [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}], n = {r['n_years']} years\n"
                        f"Dual axis shown deliberately; the two series are not visually correlated.",
            transform=ax.transAxes, fontsize=8, color=GREY)
    peak = m.loc[m["step_down_rate"].idxmax()]
    ax.annotate(f"{peak['step_down_rate']:.0%} in {int(peak['year'])}", (peak["year"], peak["step_down_rate"]),
                textcoords="offset points", xytext=(12, 6), fontsize=8, color=RED)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=8, frameon=False, loc="upper right")
    return _save(fig, "t05_stepdown_vs_rates.png")


def fig_t06(res: dict, panel: dict[str, pd.DataFrame]) -> Path:
    from .tracks import t06_track_record as t6

    df = panel["cohort"].merge(t6.investor_experience(panel["cohort"]), on="company_id", how="inner")
    df = df[df["first_round_amount_usd"].notna() & (df["first_round_amount_usd"] > 0)]
    bins = [0, 1, 5, 20, 50, 150, np.inf]
    labels = ["0", "1-4", "5-19", "20-49", "50-149", "150+"]
    df["bucket"] = pd.cut(df["max_investor_prior_deals"], bins=bins, labels=labels, right=False)
    g = df.groupby("bucket", observed=True)["first_round_amount_usd"].agg(["median", "size"])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ax = axes[0]
    ax.bar(g.index.astype(str), g["median"], color=BLUE, width=0.6)
    for i, (v, n) in enumerate(zip(g["median"], g["size"], strict=True)):
        ax.text(i, v * 1.05, f"{_money(v)}\nn={n:,}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(top=float(g["median"].max()) * 2.4)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_money))
    ax.set_xlabel("Prior deals of the most experienced first-round investor")
    ax.set_ylabel("Median first-round size (log scale)")
    ax.set_title("Deal count tracks round size, then reverses", fontsize=11)
    ax.annotate("the busiest investors write\nsmaller cheques than the merely busy",
                xy=(5, float(g["median"].iloc[-1])), xytext=(2.6, float(g["median"].max()) * 1.5),
                fontsize=8, color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1))

    ax = axes[1]
    nv = res["network_vs_volume"]
    fits = [
        ("Deal count\n(volume)", nv["first_round_size"]["deals_only_adj_r2"], GREY),
        ("Co-investment degree\n(network breadth)", nv["first_round_size"]["degree_only_adj_r2"], BLUE),
        ("Both", nv["first_round_size"]["both_adj_r2"], GREEN),
    ]
    x = np.arange(len(fits))
    vals = [f[1] for f in fits]
    ax.bar(x, vals, color=[f[2] for f in fits], width=0.55)
    for xi, v in zip(x, vals, strict=True):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x, [f[0] for f in fits], fontsize=9)
    ax.set_ylim(0.55, max(vals) + 0.055)
    ax.set_ylabel("Adjusted R-squared, log first-round size")
    ax.set_title("Network breadth predicts round size better\nthan volume does", fontsize=11)
    ax.text(0.02, 0.99,
            "same controls throughout; centrality uses only deals\n"
            "closed before the round being predicted.\n"
            f"For shutdown the ranking reverses: degree adds nothing "
            f"(OR {nv['shutdown']['joint_degree_odds_ratio']:.2f}, p = {nv['shutdown']['joint_degree_p']:.2f}).",
            transform=ax.transAxes, fontsize=8, color=GREY, va="top")
    fig.suptitle("The founder version of this question is not buildable: no pinned source carries founder identity.",
                 fontsize=8.5, color=RED, y=1.02)
    return _save(fig, "t06_investor_experience.png")


def fig_t08(res: dict) -> Path:
    cov = res["coverage_vs_known_universe"]
    orph = res["orphan_first_rounds"]
    ipw = res["ipw_reweighted_headlines"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Left: recording probability against a population we can actually count.
    ax = axes[0]
    status = cov["coverage_by_yc_status"]
    bars = [
        ("Bay Area", cov["coverage_bay_area"], None, BLUE),
        ("Elsewhere", cov["coverage_elsewhere"], None, ORANGE),
        ("Acquired", status["Acquired"]["rate"], status["Acquired"]["n"], BLUE),
        ("Shut down", status["Inactive"]["rate"], status["Inactive"]["n"], ORANGE),
    ]
    x = np.arange(len(bars))
    vals = [b[1] for b in bars]
    ax.bar(x, vals, color=[b[3] for b in bars], width=0.6)
    for xi, v in zip(x, vals, strict=True):
        ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", fontsize=10, fontweight="bold")
    ax.axvline(1.5, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(x, [b[0] for b in bars], fontsize=9)
    ax.set_ylim(0, 1.30)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylabel("Share appearing in Crunchbase at all")
    ax.set_title(f"Recording is not random\n(known universe: {cov['n_universe']} YC companies, 2005-2013)", fontsize=11)
    ax.text(0.25, 0.03, "by location", transform=ax.transAxes, ha="center", fontsize=9, color=GREY)
    ax.text(0.75, 0.03, "by outcome", transform=ax.transAxes, ha="center", fontsize=9, color=GREY)
    ax.text(0.5, 0.97,
            f"holding batch year and outcome fixed, Bay Area odds of being\nrecorded are {cov['logit_bay_odds_ratio']:.1f}x "
            f"(CI {cov['logit_bay_ci'][0]:.1f}-{cov['logit_bay_ci'][1]:.1f})",
            transform=ax.transAxes, fontsize=8, color=RED, va="top", ha="center")

    # Right: how far back the recorded funding history actually goes.
    ax = axes[1]
    years = sorted(int(y) for y in orph["rate_by_year"])
    rates = [orph["rate_by_year"][y if y in orph["rate_by_year"] else str(y)] for y in years]
    ax.plot(years, rates, "-o", color=BLUE, lw=2, ms=4)
    ax.axvline(2007, color=RED, ls="--", lw=1)
    ax.annotate("Crunchbase founded 2007;\nearlier rounds were entered\nretrospectively, and often not at all",
                xy=(2007, max(rates) * 0.55), xytext=(2007.4, max(rates) * 0.62),
                fontsize=8, color=RED)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_ylim(0, max(rates) * 1.15)
    ax.set_xlabel("Year of the company's first recorded equity round")
    ax.set_ylabel("Share whose first recorded round is Series B or later")
    ax.set_title("Older cohorts are missing the start\nof their funding histories", fontsize=11)
    ax.text(0.98, 0.90, f"{orph['rate_pre_2008']:.0%} pre-2008 vs {orph['rate_2008_onward']:.0%} after",
            transform=ax.transAxes, ha="right", fontsize=9, color=GREY)

    # Third: what changes once the measurement is turned into weights.
    ax = axes[2]
    pairs = [
        ("Cohort\nshutdown rate", ipw["shutdown_rate"]["unweighted"] * 100, ipw["shutdown_rate"]["ipw"] * 100),
        ("Bay Area\nfirst-round premium", ipw["hub_premium_pct"]["unweighted"], ipw["hub_premium_pct"]["ipw"]),
    ]
    x = np.arange(len(pairs))
    obs = [p[1] for p in pairs]
    wtd = [p[2] for p in pairs]
    ax.bar(x - 0.19, obs, width=0.36, color=GREY, label="as observed")
    ax.bar(x + 0.19, wtd, width=0.36, color=BLUE, label="reweighted by 1/P(recorded)")
    for xi, v in zip(x - 0.19, obs, strict=True):
        ax.text(xi, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9)
    for xi, v in zip(x + 0.19, wtd, strict=True):
        ax.text(xi, v + 1.2, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x, [p[0] for p in pairs], fontsize=9)
    ax.set_ylim(0, max(wtd) * 1.5)
    ax.set_ylabel("Percent")
    ax.set_title("Correcting for recording moves the\nshutdown rate, not the premium", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.text(0.98, 0.97, "corrects which companies got recorded,\nnot which amounts did",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=RED)
    return _save(fig, "t08_coverage.png")


def fig_t09(res: dict) -> Path:
    """Two specification curves: every defensible version of two headlines."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    panels = [
        (res["hub_premium"], 0.0, "Bay Area first-round premium (%)",
         "Robust: 512 of 512 specifications\nagree in sign and significance"),
        (res["velocity"], 1.0, "Shutdown odds ratio, slow vs fast raisers",
         "Robustly null: 0 of 256 specifications\nfind a significant effect"),
    ]

    for ax, (curve, null, xlabel, title) in zip(axes, panels, strict=True):
        df = curve["_frame"].copy()
        col = "premium_pct" if "premium_pct" in df.columns else "odds_ratio"
        df = df.sort_values(col).reset_index(drop=True)
        sig = df["p"] < 0.05
        ax.scatter(df.index[sig], df.loc[sig, col], s=9, color=BLUE, label="p < 0.05")
        ax.scatter(df.index[~sig], df.loc[~sig, col], s=9, color=GREY, label="not significant")
        ax.axhline(null, color=RED, ls="--", lw=1)

        pref = curve["preferred_specification_estimate"]
        idx = int((df[col] < pref).sum())
        ax.scatter([idx], [pref], s=120, facecolor="none", edgecolor=INK, lw=2, zorder=5)
        ax.annotate(
            f"shipped estimate\n{pref:.2f} ({curve['preferred_specification_percentile']:.0f}th pct)",
            xy=(idx, pref), xytext=(0.06, 0.86), textcoords="axes fraction", fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=INK, lw=1),
        )
        ax.set_xlabel("specifications, ordered by estimate")
        ax.set_ylabel(xlabel)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.72))
        lo, hi = df[col].min(), df[col].max()
        pad = (hi - lo) * 0.12
        ax.set_ylim(min(lo, null) - pad, hi + pad)
    return _save(fig, "t09_specification_curve.png")


def fig_t10(res: dict, panel: dict[str, pd.DataFrame]) -> Path:
    """Label lag, and the batch years whose shutdown rates it censors."""
    lag = res["label_lag"]["to_inactive"]
    cens = res["censoring_implication"]
    df = res["_frame"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    ax = axes[0]
    dead = df[df["status_after"] == "Inactive"]["years_batch_to_label"].dropna()
    ax.hist(dead, bins=np.arange(0, 15, 1), color=BLUE, edgecolor="white")
    ax.axvline(lag["median_years_batch_to_label"], color=RED, lw=2, ls="--")
    ax.text(lag["median_years_batch_to_label"] + 0.25, ax.get_ylim()[1] * 0.88,
            f"median {lag['median_years_batch_to_label']:.1f} yrs", color=RED, fontsize=9)
    ax.set_xlabel("Years from YC batch to the day the label moved to Inactive")
    ax.set_ylabel("Companies")
    ax.set_title(f"Death labels arrive years late\n(n={lag['n']} observed over "
                 f"{res['relabelling_rate']['observation_window']['span_days']} days)", fontsize=11)
    ax.text(0.97, 0.62, f"{lag['share_over_5_years']:.0%} land more than\n5 years after the batch",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=GREY)

    ax = axes[1]
    yc = panel["yc"]
    yc = yc[yc["founding_year"].between(2007, 2026)]
    rate = yc.groupby("founding_year")["outcome"].apply(lambda s: (s == "shutdown").mean())
    years = rate.index.astype(int)
    cutoff = cens["youngest_batch_year_past_median_label_age"]
    colours = [BLUE if y <= cutoff else GREY for y in years]
    ax.bar(years, rate.to_numpy(), color=colours, width=0.75)
    ax.axvline(cutoff + 0.5, color=RED, lw=1.5, ls="--")
    ax.text(cutoff + 0.7, ax.get_ylim()[1] * 0.9,
            "younger than the median\nlabel age: censored, not safe",
            color=RED, fontsize=8.5, va="top")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=8))
    ax.set_xlabel("YC batch year")
    ax.set_ylabel("Share currently labelled Inactive")
    ax.set_title("The decline in recent batches is an artefact\nof how long labels take", fontsize=11)
    return _save(fig, "t10_label_dynamics.png")


def fig_t07(res: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    pb = res["placebo_break_years"]["by_break_year"]
    years = sorted(int(y) for y in pb)
    coefs = [pb[y if y in pb else str(y)]["interaction_coef"] for y in years]
    ps = [pb[y if y in pb else str(y)]["p"] for y in years]
    colours = [BLUE if p < 0.05 else GREY for p in ps]
    ax.bar(years, coefs, color=colours, width=0.7)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Assumed break year")
    ax.set_ylabel("hub x post interaction coefficient")
    ax.set_title("2008 is not a special break;\nthe premium rose throughout", fontsize=11)
    ax.text(0.98, 0.94, "blue = significant at 5%", transform=ax.transAxes, fontsize=8,
            color=GREY, ha="right")
    ax.set_ylim(0, max(coefs) * 1.22)

    ax = axes[1]
    cs = res["cross_source_outcome_agreement"]
    conf = pd.DataFrame(cs["confusion"]).fillna(0).T
    conf = conf.reindex(index=["active", "acquired", "ipo", "shutdown"],
                        columns=["active", "acquired", "shutdown"]).fillna(0)
    im = ax.imshow(conf.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(conf.shape[1]), conf.columns, rotation=20)
    ax.set_yticks(range(conf.shape[0]), conf.index)
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            v = conf.iat[i, j]
            ax.text(j, i, f"{int(v)}", ha="center", va="center",
                    color="black" if v < conf.to_numpy().max() * 0.6 else "white", fontsize=10)
    ax.set_xlabel("Crunchbase label (as of Dec 2015)")
    ax.set_ylabel("YC label (as of 2026)")
    ax.set_title(f"Two curators agree on only {cs['exact_agreement_rate']:.0%}\nof {cs['n_matched']} matched companies", fontsize=11)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="companies")
    return _save(fig, "t07_falsification.png")
