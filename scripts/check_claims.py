#!/usr/bin/env python3
"""Verify that every number quoted in README.md and FINDINGS.md is still true.

The documents are the product of this repo; the code is the evidence. This
script re-runs the pipeline and checks the documents against fresh output, so
that a stale claim fails CI rather than sitting in the README indefinitely.

Each claim below names the document string to look for and the value it must
match. A claim whose text has been edited away from the document is also a
failure: the check is bidirectional.

    python scripts/check_claims.py            # uses cached results/findings.json
    python scripts/check_claims.py --rerun    # regenerate first
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "FINDINGS.md", "PAPER.md"]


def get(d: dict, path: str):
    cur = d
    for part in path.split("."):
        cur = cur[part]
    return cur


# (document phrase that must appear, findings.json path, tolerance, formatter)
CLAIMS: list[tuple[str, str, float, str]] = [
    # track 1
    ("66,368 companies, 114,949 funding rounds", "meta.n_companies", 0, "{:,.0f}"),
    ("114,949 funding rounds", "meta.n_rounds", 0, "{:,.0f}"),
    ("32,314 companies in the analysis cohort", "meta.n_cohort", 0, "{:,.0f}"),
    ("6,144 YC companies with outcome labels", "meta.n_yc_companies", 0, "{:,.0f}"),
    ("16 validation checks", "track1_validation.n_checks", 0, "{:.0f}"),
    ("28% of acquisitions disclose a price", "meta.acq_price_disclosure_rate", 0.006, "{:.0%}"),
    ("168,647 investor-round edges", "meta.n_investor_edges_raw", 0, "{:,.0f}"),
    ("168,522 usable by the co-investment network", "meta.n_investor_edges_usable", 0, "{:,.0f}"),
    # track 2
    ("alpha of 2.02", "track2_power_law.power_law_fit.alpha", 0.005, "{:.2f}"),
    ("21% of disclosed exit value", "track2_power_law.concentration_disclosed_only.top_1pct_share", 0.005, "{:.0%}"),
    ("53% once failures are counted", "track2_power_law.portfolio_view.floor_assumption.top_1pct_share", 0.005, "{:.0%}"),
    ("2.5x more capital", "track2_power_law.disclosure_bias.median_ratio", 0.05, "{:.1f}x"),
    ("1.87 (enterprise", "track2_power_law.sector_tails.by_sector.enterprise_software.alpha", 0.005, "{:.2f}"),
    ("2.21 (biotech", "track2_power_law.sector_tails.by_sector.biotech_health.alpha", 0.005, "{:.2f}"),
    ("median disclosed exits run 3.8x", "track2_power_law.sector_tails.level_gap.median_exit_ratio", 0.05, "{:.1f}x"),
    # track 3
    ("odds ratio 1.23", "track3_survival.headline_fixed_window.odds_ratios_vs_fast.slow_gt24m.odds_ratio", 0.006, "{:.2f}"),
    ("11.6% of fast raisers", "track3_survival.headline_fixed_window.raw_shutdown_rate_by_group.fast_lt12m.rate", 0.0006, "{:.1%}"),
    ("9.2% of slow raisers", "track3_survival.headline_fixed_window.raw_shutdown_rate_by_group.slow_gt24m.rate", 0.0006, "{:.1%}"),
    # track 4
    ("31% larger first rounds", "track4_geography.first_round_premium.pct_premium", 0.6, "{:.0f}%"),
    ("51% after 2008", "track4_geography.era_interaction_2008.hub_premium_post2008_pct", 0.6, "{:.0f}%"),
    # track 5
    ("26% of consecutive rounds", "track5_cycles.overall_step_down_rate", 0.005, "{:.0%}"),
    ("34% during 2008-09", "track5_cycles.event_windows.gfc_2008_2009", 0.005, "{:.0%}"),
    # track 6
    ("12.9% larger first round", "track6_track_record.first_round_size.interpreted", 0, "raw"),
    ("adjusted R-squared 0.614", "track6_track_record.network_vs_volume.first_round_size.degree_only_adj_r2", 0.002, "{:.3f}"),
    ("2.30 | [1.47, 3.61]", "track8_coverage.coverage_vs_known_universe.logit_bay_odds_ratio", 0.02, "{:.2f}"),
    ("0.45 | [0.29, 0.70]", "track8_coverage.coverage_vs_known_universe.logit_dead_odds_ratio", 0.02, "{:.2f}"),
    ("468 observations in the tail", "track2_power_law.power_law_fit.n_tail", 0, "{:.0f}"),
    ("1,548 disclosed acquisition prices", "track2_power_law.n_disclosed_exit_values", 0, "{:.0f}"),
    ("Across 19,012 pairs", "track5_cycles.n_ladder_pairs", 0, "{:.0f}"),
    ("rank-correlate at **0.998**", "track6_track_record.weighted_network_check.spearman_degree_vs_weighted_strength", 0.003, "{:.3f}"),
    ("weighted measure explains 0.606", "track6_track_record.weighted_network_check.adj_r2.weighted_strength_only", 0.002, "{:.3f}"),
    # track 10
    ("recorded 45 status transitions", "track10_label_dynamics.n_transitions", 0, "{:.0f}"),
    ("median 4.6 years after the batch", "track10_label_dynamics.label_lag.to_inactive.median_years_batch_to_label", 0.05, "{:.1f}"),
    ("| 4.3% (265 changes/yr", "track10_label_dynamics.relabelling_rate.annualised_share_of_directory_pct", 0.05, "{:.1f}"),
    # track 9
    ("Median estimate | +32.6%", "track9_specification_curve.hub_premium.median", 0.15, "{:.1f}"),
    ("| Its percentile in the curve | 41st", "track9_specification_curve.hub_premium.preferred_specification_percentile", 1.0, "{:.0f}"),
    ("87th percentile of its own curve", "track9_specification_curve.velocity.preferred_specification_percentile", 1.0, "{:.0f}"),
    # track 7
    ("52% of the time", "track7_falsification.cross_source_outcome_agreement.exact_agreement_rate", 0.005, "{:.0%}"),
    ("449 matched companies", "track7_falsification.cross_source_outcome_agreement.n_matched", 0, "{:.0f}"),
    ("117 dead that Crunchbase calls alive", "track7_falsification.cross_source_outcome_agreement.yc_says_dead_cb_says_alive", 0, "{:.0f}"),
    ("8 dead that YC calls alive", "track7_falsification.cross_source_outcome_agreement.cb_says_dead_yc_says_alive", 0, "{:.0f}"),
    ("Cohort shutdown rate | 12.9%", "track8_coverage.ipw_reweighted_headlines.shutdown_rate.unweighted", 0.005, "{:.1%}"),
    ("weighted shutdown rate is 14.8%", "track8_coverage.ipw_reweighted_headlines.shutdown_rate.ipw", 0.005, "{:.1%}"),
    ("a rise of 1.9 points", "track8_coverage.ipw_reweighted_headlines.shutdown_rate.change_pp", 0.15, "{:.1f}"),
    ("clustered on the company (p = 0.08", "track8_coverage.amount_missingness.hub_p_clustered", 0.005, "{:.2f}"),
    ("iid errors (p = 0.03", "track8_coverage.amount_missingness.hub_p_iid", 0.005, "{:.2f}"),
    # track 8
    ("559 YC companies from", "track8_coverage.coverage_vs_known_universe.n_universe", 0, "{:.0f}"),
    ("2.4x more likely to be recorded", "track8_coverage.coverage_vs_known_universe.logit_bay_odds_ratio", 0.05, "{:.1f}x"),
    ("27% pre-2008", "track8_coverage.orphan_first_rounds.rate_pre_2008", 0.005, "{:.0%}"),
    ("versus 7% after", "track8_coverage.orphan_first_rounds.rate_2008_onward", 0.005, "{:.0%}"),
]


NUM = r"[-+]?\d[\d,]*\.?\d*"


def check_pin_hygiene() -> list[str]:
    """Pinned phrases must survive a paragraph reflow.

    A phrase containing a newline only matches while the document happens to wrap
    at that exact point, so a harmless reformat would report a missing claim and
    train people to ignore this script.
    """
    return [p for p, _, _, _ in CLAIMS if "\n" in p]


def claim_pattern(phrase: str) -> tuple[re.Pattern[str], float]:
    """Turn a claim phrase into a regex with the number as a capture group.

    The number is what varies; the surrounding words anchor the match. Matching
    on the stem rather than the literal phrase is what lets the checker catch a
    document whose number has drifted, instead of only one whose sentence was
    deleted.
    """
    m = re.search(NUM, phrase)
    if not m:
        raise ValueError(f"claim has no number: {phrase!r}")
    want = float(m.group().replace(",", ""))
    stem = re.escape(phrase[: m.start()]) + f"({NUM})" + re.escape(phrase[m.end():])
    return re.compile(stem), want


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()

    if args.rerun:
        sys.path.insert(0, str(ROOT / "src"))
        from quietexits.run_all import main as run_all

        run_all(["--no-figures"])

    findings_path = ROOT / "results" / "findings.json"
    if not findings_path.exists():
        print("results/findings.json missing; run with --rerun", file=sys.stderr)
        return 2
    findings = json.loads(findings_path.read_text())

    docs = {d: (ROOT / d).read_text() for d in DOCS if (ROOT / d).exists()}
    failures: list[str] = [
        f"pinned phrase spans a line break and will break on reflow: {p!r}"
        for p in check_pin_hygiene()
    ]
    checked = 0

    for phrase, path, tol, fmt in CLAIMS:
        try:
            value = get(findings, path)
        except KeyError:
            failures.append(f"findings.json has no path {path!r} for claim {phrase!r}")
            continue

        if fmt == "raw":
            # Generated prose: the phrase must appear verbatim in both the docs
            # and the generated string.
            if not any(phrase in t for t in docs.values()):
                failures.append(f"claim text missing from docs: {phrase!r}")
            elif phrase.split()[0] not in str(value):
                failures.append(f"{phrase!r} not reflected in generated text {value!r}")
            else:
                checked += 1
            continue

        pattern, _ = claim_pattern(phrase)
        # Percentages are stored as fractions when the formatter says so.
        as_pct = "%" in fmt and abs(value) <= 1
        code_value = value * 100 if as_pct else value
        effective_tol = max(tol * (100 if as_pct else 1), 1e-9)

        occurrences = 0
        for name, text in docs.items():
            for m in pattern.finditer(text):
                occurrences += 1
                doc_value = float(m.group(1).replace(",", ""))
                if abs(doc_value - code_value) > effective_tol:
                    failures.append(
                        f"{name}: {m.group(0)!r} disagrees with {path} "
                        f"(doc says {doc_value}, code says {code_value:.4f})"
                    )

        if occurrences == 0:
            failures.append(f"claim text missing from docs: {phrase!r} (was pinned to {path})")
        else:
            checked += occurrences

    if failures:
        print(f"{len(failures)} claim check(s) failed:\n", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"all {len(CLAIMS)} pinned claims match results/findings.json ({checked} occurrences checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
