"""Flatten `Company` records into the two frames every track consumes.

The one genuinely load-bearing modelling choice in this repo lives here, so it
is stated in one place instead of five.

**The shutdown date is not observed.** The Crunchbase export records that a
company is closed but never when it closed. Survival analysis needs a date, so
this module constructs one:

    assumed_shutdown_date = last_equity_round_date + shutdown_lag_months

with `shutdown_lag_months` defaulting to 18. That is a guess. It is a guess in
a defensible direction (a company that stops raising and later dies must die
after its last round), but the level of any survival curve produced from it is
an artefact of the guess. Track 3 therefore reports hazard ratios, which are
comparatively stable across lags, alongside an explicit lag sensitivity sweep,
and track 7 re-runs the headline under lags of 0, 12, 24 and 36 months.

Anything reported as an absolute survival probability from this panel should be
read as "under an 18-month assumption", never as measured.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .company import STAGE_ORDER, Company
from .ingest_crunchbase import HUB_REGIONS, SECONDARY_HUBS, SNAPSHOT

DEFAULT_SHUTDOWN_LAG_MONTHS = 18

# Cohort window. The lower bound keeps the panel inside the era Crunchbase
# actually covers well (coverage before the mid-90s is thin and survivor-biased).
# The upper bound leaves at least three years of observation before the snapshot
# so that a company has had a chance to raise a follow-on or fail.
COHORT_START_YEAR = 1995
COHORT_END_YEAR = 2012


@dataclass(frozen=True)
class PanelConfig:
    shutdown_lag_months: int = DEFAULT_SHUTDOWN_LAG_MONTHS
    cohort_start: int = COHORT_START_YEAR
    cohort_end: int = COHORT_END_YEAR
    snapshot: date = SNAPSHOT


def _months_between(a: date, b: date) -> float:
    return (b - a).days / 30.4375


def _add_months(d: date, months: int) -> date:
    return d + timedelta(days=int(round(months * 30.4375)))


def rounds_frame(companies: Iterable[Company]) -> pd.DataFrame:
    rows = []
    for c in companies:
        for r in c.funding_rounds:
            rows.append(
                {
                    "company_id": c.company_id,
                    "round_id": r.round_id,
                    "stage": r.stage,
                    "stage_order": STAGE_ORDER.get(r.stage),
                    "is_equity": r.is_equity,
                    "funded_at": r.funded_at,
                    "amount_usd": r.amount_usd,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["funded_at"] = pd.to_datetime(df["funded_at"])
    df["funded_year"] = df["funded_at"].dt.year
    return df.sort_values(["company_id", "funded_at"], kind="stable").reset_index(drop=True)


def companies_frame(companies: Iterable[Company], config: PanelConfig | None = None) -> pd.DataFrame:
    cfg = config or PanelConfig()
    rows = []
    for c in companies:
        eq = c.equity_rounds
        first = eq[0] if eq else None
        second = eq[1] if len(eq) > 1 else None
        last = eq[-1] if eq else None

        gap = (
            _months_between(first.funded_at, second.funded_at)
            if first and second and first.funded_at and second.funded_at
            else np.nan
        )

        rows.append(
            {
                "company_id": c.company_id,
                "name": c.name,
                "source": c.source,
                "founding_year": c.founding_year,
                "sector": c.sector,
                "hq_country": c.hq_country,
                "hq_region": c.hq_region,
                "hq_city": c.hq_city,
                "is_hub": (c.hq_region in HUB_REGIONS) if c.hq_region else False,
                "is_secondary_hub": (c.hq_region in SECONDARY_HUBS) if c.hq_region else False,
                "outcome": c.outcome,
                "outcome_date": c.outcome_date,
                "outcome_value_usd": c.outcome_value_usd,
                "outcome_value_source": c.outcome_value_source,
                "n_rounds": c.n_rounds,
                "n_equity_rounds": len(eq),
                "total_raised_usd": c.total_raised_usd or np.nan,
                "first_round_date": first.funded_at if first else None,
                "first_round_stage": first.stage if first else None,
                "first_round_amount_usd": first.amount_usd if first else np.nan,
                "second_round_date": second.funded_at if second else None,
                "last_round_date": last.funded_at if last else None,
                "months_to_second_round": gap,
            }
        )

    df = pd.DataFrame(rows)
    for col in ("outcome_date", "first_round_date", "second_round_date", "last_round_date"):
        df[col] = pd.to_datetime(df[col])
    df["first_round_year"] = df["first_round_date"].dt.year
    df["vintage_year"] = df["first_round_year"].fillna(df["founding_year"])
    df["shutdown"] = (df["outcome"] == "shutdown").astype(int)
    df["exit"] = df["outcome"].isin(["acquired", "ipo"]).astype(int)

    df = _attach_survival(df, cfg)
    return df


def _attach_survival(df: pd.DataFrame, cfg: PanelConfig) -> pd.DataFrame:
    """Attach (duration_months, event_observed) measured from the first equity round.

    event_observed = 1 for shutdown only. Acquisitions and IPOs are treated as
    competing exits and censored here, because the question track 3 asks is
    about failure, and folding a good exit into the same event as a shutdown
    would make the hazard uninterpretable. Track 3 also reports a
    competing-risks view.
    """
    snapshot = pd.Timestamp(cfg.snapshot)
    # to_timedelta with an explicit unit: pd.Timedelta(days=int) routes through a
    # NumPy 'generic' timedelta unit that NumPy 2.5 deprecates and a future release
    # will turn into an error. Caught by installing into a fresh venv.
    lag = pd.to_timedelta(int(round(cfg.shutdown_lag_months * 30.4375)), unit="D")

    start = df["first_round_date"]
    assumed_shutdown = df["last_round_date"] + lag

    end = pd.Series(snapshot, index=df.index, dtype="datetime64[ns]")
    is_shutdown = df["outcome"].eq("shutdown")
    assumed_shutdown = assumed_shutdown.clip(upper=snapshot)
    end = end.where(~is_shutdown, assumed_shutdown)
    has_acq_date = df["outcome"].eq("acquired") & df["outcome_date"].notna()
    end = end.where(~has_acq_date, df["outcome_date"])

    duration = (end - start).dt.days / 30.4375
    df["duration_months"] = duration.where(duration > 0)
    df["event_shutdown"] = is_shutdown.astype(int)
    df["assumed_shutdown_date"] = assumed_shutdown.where(is_shutdown)
    return df


def cohort(df: pd.DataFrame, config: PanelConfig | None = None) -> pd.DataFrame:
    """The analysis cohort: companies with a dated first equity round in-window."""
    cfg = config or PanelConfig()
    m = (
        df["first_round_date"].notna()
        & df["first_round_year"].between(cfg.cohort_start, cfg.cohort_end)
        & df["duration_months"].notna()
    )
    return df.loc[m].copy()


def _build_uncached(cfg: PanelConfig) -> dict[str, pd.DataFrame]:
    from . import ingest_crunchbase, ingest_yc

    cb = ingest_crunchbase.load_companies()
    yc = ingest_yc.load_companies()
    comp = companies_frame(cb, cfg)
    return {
        "companies": comp,
        "rounds": rounds_frame(cb),
        "cohort": cohort(comp, cfg),
        "yc": companies_frame(yc, cfg),
    }


def build_panel(config: PanelConfig | None = None, *, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Full panel from both sources. Crunchbase drives everything money-related.

    Parsing 75MB of CSV into dataclasses takes about a minute, so the result is
    cached to parquet keyed on the config. The cache is derived data and is
    gitignored, exactly like the source files.
    """
    from .sources import CACHE_DIR

    cfg = config or PanelConfig()
    tag = f"lag{cfg.shutdown_lag_months}_{cfg.cohort_start}_{cfg.cohort_end}"
    paths = {k: CACHE_DIR / f"panel_{k}_{tag}.parquet" for k in ("companies", "rounds", "cohort", "yc")}

    if use_cache and all(p.exists() for p in paths.values()):
        return {k: pd.read_parquet(p) for k, p in paths.items()}

    out = _build_uncached(cfg)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for k, p in paths.items():
            out[k].to_parquet(p, index=False)
    return out
