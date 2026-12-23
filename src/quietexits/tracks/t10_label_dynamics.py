"""Track 10. Watching one curator change its mind.

Every other track reads outcome labels as if they were facts about companies.
Tracks 7 and 8 argue they are not: two curators agree on only about half the
companies they both describe, and a shutdown rate computed from a snapshot is a
floor rather than a count. Both of those arguments were made from *snapshots*,
which can show the residue of the labelling process but never the process
itself.

This track can, because the YC directory mirror publishes a **daily diff of its
own records**, including status changes with the date the label moved. That feed
did not exist when this repository was built.

**What this measures, precisely.** The date a label changed, not the date
anything happened to the company. A company marked Inactive in July 2026 did not
die in July 2026; YC recorded it then. That gap is the entire point, and it is
invisible in any snapshot.

**The binding limit.** The feed begins on 2026-06-30, so the window is about two
months. Everything here is a rate estimated from a short observation window,
reported with that window stated and annualised only where the annualisation is
labelled as such, with a Poisson interval because it rests on 45 events. Two
months is enough to measure how fast labels move. It is nowhere near enough to
build a survival curve, and this track does not try.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date

import pandas as pd

from ..ingest_yc import batch_to_date
from ..sources import fetch_yc_changes

DEAD = "Inactive"
ACQUIRED = "Acquired"


def load_transitions() -> pd.DataFrame:
    """Every dated status transition in the pinned window, one row each."""
    rows = []
    for path in fetch_yc_changes():
        observed = date.fromisoformat(path.stem)
        payload = json.loads(path.read_text())
        for entry in payload.get("updated", []):
            change = entry.get("changes", {}).get("status")
            if not change:
                continue
            batch = batch_to_date(entry.get("batch"))
            rows.append(
                {
                    "observed_on": observed,
                    "slug": entry["slug"],
                    "name": entry.get("name"),
                    "batch": entry.get("batch"),
                    "batch_date": batch,
                    "status_before": change["before"],
                    "status_after": change["after"],
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["observed_on"] = pd.to_datetime(df["observed_on"])
    df["batch_date"] = pd.to_datetime(df["batch_date"])
    df["years_batch_to_label"] = (df["observed_on"] - df["batch_date"]).dt.days / 365.25
    return df


def window_summary() -> dict:
    days = [date.fromisoformat(p.stem) for p in fetch_yc_changes()]
    return {
        "first_day": min(days).isoformat(),
        "last_day": max(days).isoformat(),
        "n_days_observed": len(days),
        "span_days": (max(days) - min(days)).days + 1,
    }


def _poisson_ci(count: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Garwood) Poisson interval for an observed count."""
    from scipy import stats

    lo = 0.0 if count == 0 else stats.chi2.ppf(alpha / 2, 2 * count) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (count + 1)) / 2
    return lo, hi


def relabelling_rate(transitions: pd.DataFrame, directory_size: int) -> dict:
    """How much of a downloaded snapshot goes stale, per year?"""
    window = window_summary()
    span_years = window["span_days"] / 365.25
    n = len(transitions)
    lo, hi = _poisson_ci(n)
    return {
        "observation_window": window,
        "directory_size": int(directory_size),
        "status_changes_observed": n,
        "to_inactive": int((transitions["status_after"] == DEAD).sum()),
        "to_acquired": int((transitions["status_after"] == ACQUIRED).sum()),
        "annualised_changes": round(n / span_years, 1),
        "annualised_changes_ci": [round(lo / span_years, 1), round(hi / span_years, 1)],
        "annualised_share_of_directory_pct": round(100 * (n / span_years) / directory_size, 2),
        "reading": (
            "A snapshot of this directory goes out of date at roughly this rate. Any "
            "outcome rate computed from a single download measures the labelling "
            "process as much as it measures the companies."
        ),
    }


def label_lag(transitions: pd.DataFrame) -> dict:
    """How old is a company when its outcome label finally moves?"""

    def describe(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"n": 0}
        years = sub["years_batch_to_label"]
        return {
            "n": int(len(sub)),
            "median_years_batch_to_label": round(float(years.median()), 2),
            "iqr_years": [
                round(float(years.quantile(0.25)), 2),
                round(float(years.quantile(0.75)), 2),
            ],
            "min_years": round(float(years.min()), 2),
            "max_years": round(float(years.max()), 2),
            "share_over_5_years": round(float((years > 5).mean()), 3),
        }

    dated = transitions[transitions["years_batch_to_label"].notna()]
    return {
        "to_inactive": describe(dated[dated["status_after"] == DEAD]),
        "to_acquired": describe(dated[dated["status_after"] == ACQUIRED]),
        "reading": (
            "This is the age of the company when the label moved, not how long it took "
            "to die. It bounds the problem from one side: a batch younger than the "
            "typical labelling age cannot yet have accumulated its shutdowns, so a "
            "cross-sectional shutdown rate for recent batches is censored by "
            "construction rather than low."
        ),
    }


def censoring_implication(transitions: pd.DataFrame) -> dict:
    """Which batch years are too young for their shutdown rate to mean anything?"""
    dead = transitions[
        (transitions["status_after"] == DEAD) & transitions["years_batch_to_label"].notna()
    ]
    if dead.empty:
        return {"n_death_labels": 0}

    median_age = float(dead["years_batch_to_label"].median())
    q1 = float(dead["years_batch_to_label"].quantile(0.25))
    today = pd.Timestamp(window_summary()["last_day"])

    rows = []
    for year in range(2005, today.year + 1):
        age = (today - pd.Timestamp(date(year, 6, 1))).days / 365.25
        rows.append(
            {
                "batch_year": year,
                "age_years": round(age, 1),
                "past_median_label_age": bool(age >= median_age),
            }
        )
    frame = pd.DataFrame(rows)
    youngest_mature = int(frame.loc[frame["past_median_label_age"], "batch_year"].max())

    return {
        "n_death_labels": int(len(dead)),
        "median_age_at_death_label_years": round(median_age, 2),
        "first_quartile_age_years": round(q1, 2),
        "youngest_batch_year_past_median_label_age": youngest_mature,
        "batches_still_accumulating": [
            int(y) for y in frame.loc[~frame["past_median_label_age"], "batch_year"]
        ],
        "reading": (
            f"Batches from {youngest_mature + 1} onward are younger than the median age "
            "at which a death label lands, so their observed shutdown rates are censored "
            "rather than low. Track 8's coverage window (2005-2013) sits entirely on the "
            "mature side of this line, which is why that analysis is unaffected."
        ),
    }


def run(panel: dict[str, pd.DataFrame]) -> dict:
    transitions = load_transitions()
    if transitions.empty:
        return {"n_transitions": 0, "note": "no status transitions in the pinned window"}

    counts = Counter(zip(transitions["status_before"], transitions["status_after"], strict=True))
    return {
        "question": "how much of an outcome label is the company, and how much is the curator?",
        "what_this_measures": (
            "The date a label changed, never the date something happened to the company."
        ),
        "n_transitions": int(len(transitions)),
        "transition_counts": {f"{a} -> {b}": int(n) for (a, b), n in sorted(counts.items())},
        "relabelling_rate": relabelling_rate(transitions, int(len(panel["yc"]))),
        "label_lag": label_lag(transitions),
        "censoring_implication": censoring_implication(transitions),
        "resurrections": int(
            ((transitions["status_before"] == DEAD) & (transitions["status_after"] != DEAD)).sum()
        ),
        "_frame": transitions,
    }
