"""Matching companies across the two sources.

Tracks 7 and 8 both need to decide whether a YC company is the same company as a
Crunchbase row. They used to do it differently: track 7 matched on normalised
name only, track 8 on domain-or-name. That was a defect, not a design. Two tracks
answering related questions about the same pair of sources should not disagree
about which companies are the same, so the logic lives here and both call it.

The matcher is deliberately conservative:

* **Domain first.** A company changes its name more often than its domain, and
  Crunchbase's name spellings are inconsistent ("Foo, Inc." / "Foo Inc" / "foo").
* **Name as a fallback**, because a dead company's domain may have lapsed or been
  sold, and Crunchbase's homepage field is missing for about 8% of rows.
* **Ambiguity is dropped, not guessed.** A key that resolves to more than one
  Crunchbase company is discarded on both sides. This removes the aggregator
  domains several hundred companies list as their homepage (facebook.com,
  itunes.apple.com, angel.co and similar), which would otherwise merge unrelated
  companies into one match.
* **A domain/name conflict is also dropped.** When the two methods point at
  different Crunchbase companies, neither is trusted. Inspecting these showed
  why an obvious "domain wins" rule would be wrong: an acquired company's
  website usually redirects to its acquirer, so YC's website field for
  1000Memories resolves to Ancestry and Paribus resolves to Ramp. Name matching
  has the mirror-image failure (two unrelated companies called "Wave"). Since
  the two failure modes correlate with outcome and would bias exactly the
  comparisons tracks 7 and 8 make, conflicts are excluded rather than
  arbitrated. There are 9 of them out of roughly 1,030 matches.

What this still gets wrong: a company Crunchbase holds under both a different
name and a different domain counts as unmatched. So a coverage rate computed
from this is a lower bound on coverage, and an agreement rate computed from it
includes some false pairs. Both are stated wherever the matcher is used.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd

from .ingest_yc import batch_to_date
from .sources import fetch

_NORM = re.compile(r"[^a-z0-9]+")

# Hosts that appear as a "homepage" for many unrelated companies. They are
# already excluded by the ambiguity rule; listing them makes the intent explicit
# and protects against a host that happens to be used by exactly one company in
# some future re-pin.
AGGREGATOR_HOSTS: frozenset[str] = frozenset(
    {
        "facebook.com",
        "twitter.com",
        "linkedin.com",
        "angel.co",
        "angellist.com",
        "itunes.apple.com",
        "play.google.com",
        "techcrunch.com",
        "crunchbase.com",
        "github.com",
        "medium.com",
        "wordpress.com",
        "blogspot.com",
        "rocketpun.ch",
        "sites.google.com",
        "tumblr.com",
    }
)


def domain_of(url) -> str | None:
    """Bare host for a URL, lowercased, without scheme, www or path."""
    if not isinstance(url, str) or not url.strip():
        return None
    host = re.sub(r"^https?://", "", url.strip().lower()).split("/")[0]
    host = re.sub(r"^www\.", "", host)
    if not host or host in AGGREGATOR_HOSTS:
        return None
    return host


def name_key(name) -> str:
    """Normalised name: lowercase, alphanumerics only."""
    return _NORM.sub("", str(name).lower())


def _unambiguous(frame: pd.DataFrame, key: str, id_col: str) -> pd.DataFrame:
    """Keep only rows whose key resolves to exactly one company within this frame."""
    sub = frame[frame[key].notna() & (frame[key] != "")]
    counts = sub.groupby(key)[id_col].nunique()
    return sub[sub[key].isin(set(counts[counts == 1].index))]


def _unique_index(frame: pd.DataFrame, key: str) -> dict[str, str]:
    """Map key -> company_id, keeping only keys that resolve to exactly one company."""
    sub = _unambiguous(frame, key, "company_id")
    return dict(zip(sub[key], sub["company_id"], strict=True))


@lru_cache(maxsize=1)
def _crunchbase_keys() -> tuple[dict[str, str], dict[str, str]]:
    cb = pd.read_csv(fetch("cb_companies"), low_memory=False)
    cb = cb.dropna(subset=["permalink"]).drop_duplicates(subset=["permalink"])
    cb = cb.rename(columns={"permalink": "company_id"})
    cb["dom"] = cb["homepage_url"].map(domain_of)
    cb["nkey"] = cb["name"].map(name_key)
    return _unique_index(cb, "dom"), _unique_index(cb, "nkey")


@lru_cache(maxsize=1)
def _yc_records() -> pd.DataFrame:
    with open(fetch("yc_all"), encoding="utf-8") as fh:
        raw = json.load(fh)
    rows = []
    for c in raw:
        batch = batch_to_date(c.get("batch"))
        rows.append(
            {
                "yc_id": f"yc/{c['slug']}",
                "yc_name": c.get("name") or c["slug"],
                "batch_year": batch.year if batch else None,
                "yc_status": c.get("status"),
                "top_company": bool(c.get("top_company")),
                "all_locations": c.get("all_locations") or "",
                "dom": domain_of(c.get("website")),
                "nkey": name_key(c.get("name") or c["slug"]),
            }
        )
    return pd.DataFrame(rows)


def match_yc_to_crunchbase() -> pd.DataFrame:
    """One row per YC company, with the Crunchbase id it matched and how.

    Columns: yc_id, yc_name, batch_year, yc_status, top_company, all_locations,
    cb_id (None when unmatched or conflicting), match_method in
    {both, domain, name, conflict, none}, and matched (bool).
    """
    by_domain, by_name = _crunchbase_keys()
    yc = _yc_records().copy()

    # Ambiguity is symmetric. YC has run many companies with the same short name
    # (three separate "Bloom" batches, two "Assembly", and so on), and a name key
    # shared by several YC companies is no more identifying than one shared by
    # several Crunchbase rows. Without this, every YC company called Bloom
    # matches the same Crunchbase row and the false pairs concentrate in exactly
    # the generic-name, hard-to-track companies whose outcomes are least certain.
    yc_domain_ok = set(_unambiguous(yc, "dom", "yc_id")["dom"])
    yc_name_ok = set(_unambiguous(yc, "nkey", "yc_id")["nkey"])

    yc["cb_by_domain"] = [
        by_domain.get(d) if (d and d in yc_domain_ok) else None for d in yc["dom"]
    ]
    yc["cb_by_name"] = [
        by_name.get(k) if k in yc_name_ok else None for k in yc["nkey"]
    ]

    def method(row):
        d, n = row["cb_by_domain"], row["cb_by_name"]
        if d and n:
            return "both" if d == n else "conflict"
        if d:
            return "domain"
        if n:
            return "name"
        return "none"

    yc["match_method"] = yc.apply(method, axis=1)
    cb_id = yc["cb_by_domain"].where(yc["cb_by_domain"].notna(), yc["cb_by_name"])
    yc["cb_id"] = cb_id.where(yc["match_method"] != "conflict")
    yc["matched"] = yc["cb_id"].notna()
    return yc.drop(columns=["dom", "nkey"])
