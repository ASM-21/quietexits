"""Parse the December 2015 Crunchbase export into the shared schema.

What this source does and does not give us, stated once here so no track has to
rediscover it:

* `status` is the company's state as of the export date (2015-12-04). It is a
  snapshot, not an event log.
* There is no shutdown date and no IPO date anywhere in the export. Acquisition
  dates exist. Everything else has to be censored or proxied, and the proxy is
  made explicit in `panel.py` rather than buried here.
* Acquisition price is disclosed for roughly a quarter of acquisitions, and
  disclosure is not random. See track 2.
* There is no founder or person table at all.
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from .company import Company, Round, normalise_outcome, normalise_stage
from .sources import CRUNCHBASE_SNAPSHOT, fetch

SNAPSHOT = date.fromisoformat(CRUNCHBASE_SNAPSHOT)

# Metro areas treated as venture hubs in track 4. "Hub" here means
# concentration of capital, which is the thing the geography narrative is
# actually about; it is not a claim about company quality.
HUB_REGIONS: frozenset[str] = frozenset({"SF Bay Area"})
SECONDARY_HUBS: frozenset[str] = frozenset({"New York City", "Boston"})

# Coarse sector buckets built from Crunchbase's free-text category_list. The
# raw list has thousands of tags; regressions need something with enough mass
# per level. First match wins, so ordering matters.
_SECTOR_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("biotech_health", re.compile(r"biotech|health|medical|pharma|clinical|therapeut|diagnost|hospital|biotechnology", re.I)),
    ("hardware_deeptech", re.compile(r"hardware|semiconductor|robot|nanotech|electronics|manufacturing|3d printing|clean ?tech|energy|automotive|aerospace|drone", re.I)),
    ("fintech", re.compile(r"finance|financial|payment|banking|insurance|lending|bitcoin|trading|fintech", re.I)),
    ("enterprise_software", re.compile(r"enterprise|saas|analytics|developer|database|cloud|security|b2b|infrastructure|big data", re.I)),
    ("commerce", re.compile(r"e-?commerce|retail|marketplace|shopping|fashion|food|restaurant|travel|real estate", re.I)),
    ("consumer_media", re.compile(r"social|media|games|music|video|photo|news|entertainment|sports|dating|curated web", re.I)),
    ("software_other", re.compile(r"software|mobile|apps|internet|web|platform|technology", re.I)),
]


def _sector(category_list: str | None) -> str:
    if not isinstance(category_list, str) or not category_list.strip():
        return "unknown"
    for label, pattern in _SECTOR_RULES:
        if pattern.search(category_list):
            return label
    return "other"


def _to_date(value) -> date | None:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    d = ts.date()
    # A handful of rows carry impossible dates (year 2105 etc). Treat as absent
    # rather than clamping, so they cannot quietly enter a regression.
    if not (date(1900, 1, 1) <= d <= SNAPSHOT):
        return None
    return d


def load_frames() -> dict[str, pd.DataFrame]:
    return {
        "companies": pd.read_csv(fetch("cb_companies"), low_memory=False),
        "rounds": pd.read_csv(fetch("cb_rounds"), low_memory=False),
        "acquisitions": pd.read_csv(fetch("cb_acquisitions"), low_memory=False),
    }


def load_companies() -> list[Company]:
    frames = load_frames()
    comp = frames["companies"]
    rnds = frames["rounds"]
    acq = frames["acquisitions"]

    # Acquisition dates and prices, keyed by the acquired company.
    acq = acq.dropna(subset=["company_permalink"]).copy()
    acq["acquired_date"] = acq["acquired_at"].map(_to_date)
    # Non-USD prices are dropped rather than converted: the export gives no FX
    # date basis, and they are ~2% of disclosed prices.
    acq.loc[acq["price_currency_code"].ne("USD"), "price_amount"] = pd.NA
    acq = acq.sort_values("acquired_date")
    acq_by_company = {}
    for permalink, grp in acq.groupby("company_permalink", sort=False):
        # If a company appears twice, keep the first acquisition.
        row = grp.iloc[0]
        price = row["price_amount"]
        acq_by_company[permalink] = (
            row["acquired_date"],
            float(price) if pd.notna(price) and float(price) > 0 else None,
        )

    # Rounds, grouped by company.
    rnds = rnds.dropna(subset=["company_permalink", "funding_round_permalink"]).copy()
    rnds["stage"] = [
        normalise_stage(t, c)
        for t, c in zip(rnds["funding_round_type"], rnds["funding_round_code"], strict=True)
    ]
    rnds["date"] = rnds["funded_at"].map(_to_date)
    rounds_by_company: dict[str, list[Round]] = {}
    for permalink, grp in rnds.groupby("company_permalink", sort=False):
        bucket = []
        for _, r in grp.iterrows():
            amount = r["raised_amount_usd"]
            bucket.append(
                Round(
                    company_id=permalink,
                    round_id=r["funding_round_permalink"],
                    stage=r["stage"],
                    funded_at=r["date"],
                    amount_usd=float(amount) if pd.notna(amount) and float(amount) >= 0 else None,
                    raw_type=str(r["funding_round_type"]),
                    raw_code="" if pd.isna(r["funding_round_code"]) else str(r["funding_round_code"]),
                )
            )
        rounds_by_company[permalink] = bucket

    comp = comp.dropna(subset=["permalink", "status"]).copy()
    comp = comp.drop_duplicates(subset=["permalink"], keep="first")
    comp["founded"] = comp["founded_at"].map(_to_date)

    out: list[Company] = []
    for _, r in comp.iterrows():
        permalink = r["permalink"]
        outcome = normalise_outcome(r["status"], "crunchbase2015")
        acq_date, acq_price = acq_by_company.get(permalink, (None, None))
        outcome_date = acq_date if outcome == "acquired" else None
        founded = r["founded"]
        out.append(
            Company(
                company_id=permalink,
                name=str(r["name"]),
                source="crunchbase2015",
                founding_year=founded.year if founded else None,
                sector=_sector(r["category_list"]),
                hq_country=None if pd.isna(r["country_code"]) else str(r["country_code"]),
                hq_region=None if pd.isna(r["region"]) else str(r["region"]),
                hq_city=None if pd.isna(r["city"]) else str(r["city"]),
                outcome=outcome,
                outcome_date=outcome_date,
                outcome_value_usd=acq_price if outcome == "acquired" else None,
                outcome_value_source="disclosed_acq_price" if (outcome == "acquired" and acq_price) else None,
                funding_rounds=rounds_by_company.get(permalink, []),
            )
        )
    return out
