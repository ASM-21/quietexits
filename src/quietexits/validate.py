"""Track 1 validation. Structural checks plus external sanity checks.

The distinction matters. Structural checks are things that must be true of any
correct parse (no negative amounts, no rounds dated after the snapshot, every
company id unique). External checks compare the parsed data against published
industry figures. Those are sanity checks only: if a check fails it means the
sample differs from the industry population, which is usually informative
rather than wrong. Nothing here is treated as ground truth.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .panel import PanelConfig, build_panel
from .sources import SNAPSHOT_TS  # noqa: F401  (re-exported for tests)


@dataclass
class Check:
    name: str
    kind: str          # "structural" | "external"
    passed: bool
    detail: str
    value: float | None = None
    expected: str | None = None


def run_checks(panel: dict[str, pd.DataFrame] | None = None) -> list[Check]:
    p = panel or build_panel()
    comp, rnd, coh, yc = p["companies"], p["rounds"], p["cohort"], p["yc"]
    snapshot = pd.Timestamp(PanelConfig().snapshot)
    checks: list[Check] = []

    def add(name, kind, passed, detail, value=None, expected=None):
        checks.append(Check(name, kind, bool(passed), detail, value, expected))

    # ---------------------------------------------------------- structural
    add("company_id_unique", "structural", comp["company_id"].is_unique,
        f"{comp['company_id'].duplicated().sum()} duplicate company ids")
    add("round_id_unique", "structural", rnd["round_id"].is_unique,
        f"{rnd['round_id'].duplicated().sum()} duplicate round ids")
    add("rounds_map_to_companies", "structural",
        rnd["company_id"].isin(set(comp["company_id"])).all(),
        "every round belongs to a company in the company frame")
    add("no_future_rounds", "structural",
        bool((rnd["funded_at"].dropna() <= snapshot).all()),
        f"latest round date {rnd['funded_at'].max()} vs snapshot {snapshot.date()}")
    add("no_negative_amounts", "structural",
        bool((rnd["amount_usd"].dropna() >= 0).all()),
        "no negative raise amounts")
    add("outcome_labels_closed", "structural",
        set(comp["outcome"]) <= {"active", "acquired", "ipo", "shutdown"},
        f"outcome values: {sorted(set(comp['outcome']))}")
    add("cohort_durations_positive", "structural",
        bool((coh["duration_months"] > 0).all()),
        "all cohort durations are strictly positive")
    add("acq_value_only_on_acquired", "structural",
        bool(comp.loc[comp["outcome"] != "acquired", "outcome_value_usd"].isna().all()),
        "exit value attached only to acquisitions")
    add("second_round_after_first", "structural",
        bool((coh["months_to_second_round"].dropna() >= 0).all()),
        "no company raises its second round before its first")
    add("yc_no_rounds", "structural", bool((yc["n_rounds"] == 0).all()),
        "YC source carries no round data, as documented")

    # --------------------------------------------------------- coverage
    n_founded = int(comp["founding_year"].notna().sum())
    add("founding_year_coverage", "structural", n_founded / len(comp) > 0.6,
        f"{n_founded}/{len(comp)} companies have a usable founding year",
        value=round(n_founded / len(comp), 4))

    disclosed = comp.loc[comp["outcome"] == "acquired", "outcome_value_usd"].notna().mean()
    add("acq_price_disclosure_rate", "structural", 0.05 < disclosed < 0.6,
        f"acquisition price disclosed for {disclosed:.1%} of acquisitions "
        f"(this is the sample-selection problem track 2 is built around)",
        value=round(float(disclosed), 4))

    amt_cov = rnd["amount_usd"].notna().mean()
    add("round_amount_coverage", "structural", amt_cov > 0.7,
        f"{amt_cov:.1%} of rounds report a raise amount", value=round(float(amt_cov), 4))

    # ---------------------------------------------------------- external
    # Seed-to-A conversion. Widely published industry figures for the 2010s put
    # this in the high-teens to low-30s percent depending on cohort definition
    # and follow-up window. A parsed value far outside that range would suggest
    # the stage normaliser is wrong, not that the industry figures are.
    seed_first = coh[coh["first_round_stage"].isin(["seed", "pre_seed"])]
    got_a = seed_first["company_id"].isin(
        set(rnd.loc[rnd["stage"] == "series_a", "company_id"])
    ).mean()
    add("seed_to_series_a_rate", "external", 0.10 <= got_a <= 0.45,
        f"{got_a:.1%} of seed-first cohort companies later record a Series A; "
        f"published industry estimates for the era sit roughly in the 15-30% band",
        value=round(float(got_a), 4), expected="0.15-0.30 (order of magnitude only)")

    # Bay Area share of US venture dollars. Commonly cited as roughly 35-45%
    # over this period.
    us_rounds = rnd.merge(comp[["company_id", "hq_country", "is_hub"]], on="company_id", how="left")
    us_rounds = us_rounds[(us_rounds["hq_country"] == "USA") & us_rounds["amount_usd"].notna()]
    bay_share = us_rounds.loc[us_rounds["is_hub"], "amount_usd"].sum() / us_rounds["amount_usd"].sum()
    add("bay_area_dollar_share_us", "external", 0.25 <= bay_share <= 0.55,
        f"Bay Area captures {bay_share:.1%} of US venture dollars in the parsed data; "
        f"industry reporting for the period puts it around 35-45%",
        value=round(float(bay_share), 4), expected="0.35-0.45")

    # YC outcome rates. YC's own directory is the reference here.
    yc_mature = yc[yc["founding_year"].between(2005, 2019)]
    yc_shut = (yc_mature["outcome"] == "shutdown").mean()
    add("yc_shutdown_rate_mature_batches", "external", 0.10 <= yc_shut <= 0.55,
        f"{yc_shut:.1%} of YC companies from 2005-2019 batches are labelled Inactive",
        value=round(float(yc_shut), 4), expected="broad plausibility band only")

    return checks


def report(panel: dict[str, pd.DataFrame] | None = None, out_path: Path | None = None) -> dict:
    checks = run_checks(panel)
    payload = {
        "n_checks": len(checks),
        "n_failed": sum(not c.passed for c in checks),
        "checks": [asdict(c) for c in checks],
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
    return payload
