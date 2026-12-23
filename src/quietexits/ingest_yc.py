"""Parse the public YC company directory into the shared schema.

This is the second, independent source. It buys two things the Crunchbase
export cannot give:

* coverage through 2026, which is the only way anything in this repo can speak
  to the post-2020 period at all;
* an outcome label produced by a different organisation with different
  incentives, which makes it usable as a cross-check on Crunchbase outcome
  rates (track 7).

It buys nothing on funding: there are no round records, no amounts, no
valuations, and no founder identities. Any track that needs money uses
Crunchbase.

One caveat that matters for every use of this source: YC statuses are also a
current-state snapshot, and "Inactive" is a curated label. A dead company that
YC never relabelled stays "Active" forever. Recent batches therefore have a
mechanically low shutdown rate that says more about label lag than survival.
"""

from __future__ import annotations

import json
import re
from datetime import date

from .company import Company, normalise_outcome
from .sources import fetch

_BATCH_RE = re.compile(r"^(Winter|Spring|Summer|Fall)\s+(\d{4})$", re.I)

_SEASON_MONTH = {"winter": 1, "spring": 4, "summer": 6, "fall": 9}

# YC's own industry labels mapped onto the same coarse buckets the Crunchbase
# side uses, so the two sources can be compared without re-cutting sectors.
_YC_SECTOR = {
    "B2B": "enterprise_software",
    "Fintech": "fintech",
    "Healthcare": "biotech_health",
    "Consumer": "consumer_media",
    "Real Estate and Construction": "commerce",
    "Industrials": "hardware_deeptech",
    "Government": "other",
    "Education": "other",
    "Unspecified": "unknown",
}

# YC's `all_locations` is free text. Only the Bay Area flag is used downstream.
_BAY = re.compile(r"San Francisco|Palo Alto|Mountain View|Menlo Park|Berkeley|Oakland|San Jose|Santa Clara|Sunnyvale|Redwood City|Bay Area", re.I)


def batch_to_date(batch: str | None) -> date | None:
    """Approximate batch start date. Used as the vintage anchor, not as a founding date."""
    if not isinstance(batch, str):
        return None
    m = _BATCH_RE.match(batch.strip())
    if not m:
        return None
    season, year = m.group(1).lower(), int(m.group(2))
    return date(year, _SEASON_MONTH[season], 1)


def load_companies() -> list[Company]:
    with open(fetch("yc_all"), encoding="utf-8") as fh:
        raw = json.load(fh)

    out: list[Company] = []
    for c in raw:
        batch_date = batch_to_date(c.get("batch"))
        locations = c.get("all_locations") or ""
        out.append(
            Company(
                company_id=f"yc/{c['slug']}",
                name=str(c.get("name") or c["slug"]),
                source="yc",
                # Batch year, not founding year. YC does not publish founding
                # dates, and for most companies the batch is within a year or
                # two of founding. Named `founding_year` only because it is the
                # vintage anchor the shared schema expects; treated as
                # `batch_year` everywhere it matters.
                founding_year=batch_date.year if batch_date else None,
                sector=_YC_SECTOR.get(c.get("industry") or "Unspecified", "other"),
                hq_country="USA" if "USA" in locations or "United States" in locations else None,
                hq_region="SF Bay Area" if _BAY.search(locations) else ("other" if locations else None),
                hq_city=locations.split(",")[0].strip() or None if locations else None,
                outcome=normalise_outcome(c.get("status"), "yc"),
                outcome_date=None,   # YC publishes no outcome dates
                funding_rounds=[],   # no round data in this source
            )
        )
    return out


def batch_years(companies: list[Company]) -> dict[str, int | None]:
    return {c.company_id: c.founding_year for c in companies}
