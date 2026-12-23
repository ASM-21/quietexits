"""Shared data model. Every track reads this and nothing else.

Two levels exist:

* record level (`Company`, `Round`) is the contract, used for validation and
  for anything that needs to reason about one company at a time.
* frame level (`companies` / `rounds` DataFrames from `panel.build_panel`) is
  what the analysis tracks actually consume.

The frames are the record objects flattened, not a parallel definition. The
tests assert the two agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

Outcome = Literal["active", "acquired", "ipo", "shutdown"]

OUTCOMES: tuple[str, ...] = ("active", "acquired", "ipo", "shutdown")

# Canonical stage ladder. `venture_unspecified` exists because Crunchbase
# records a large number of rounds as type "venture" with no series letter;
# collapsing those into "series_a" would invent information.
STAGES: tuple[str, ...] = (
    "pre_seed",
    "seed",
    "series_a",
    "series_b",
    "series_c",
    "series_d",
    "series_e_plus",
    "venture_unspecified",
    "growth_pe",
    "debt",
    "grant",
    "crowdfunding",
    "post_ipo",
    "secondary",
    "other",
)

# Stages that represent priced-or-near-priced primary equity into the company.
# Debt, grants, crowdfunding and post-IPO instruments are excluded from
# round-sequence analysis because they do not sit on the same ladder.
EQUITY_STAGES: frozenset[str] = frozenset(
    {
        "pre_seed",
        "seed",
        "series_a",
        "series_b",
        "series_c",
        "series_d",
        "series_e_plus",
        "venture_unspecified",
        "growth_pe",
    }
)

# Ordinal position on the ladder, for detecting stage progression. None means
# "not on the ladder" (debt, grants, etc.).
STAGE_ORDER: dict[str, int | None] = {
    "pre_seed": 0,
    "seed": 1,
    "series_a": 2,
    "series_b": 3,
    "series_c": 4,
    "series_d": 5,
    "series_e_plus": 6,
    "growth_pe": 7,
    "venture_unspecified": None,
    "debt": None,
    "grant": None,
    "crowdfunding": None,
    "post_ipo": None,
    "secondary": None,
    "other": None,
}


@dataclass(frozen=True)
class Round:
    company_id: str
    round_id: str
    stage: str
    funded_at: date | None
    amount_usd: float | None
    raw_type: str = ""
    raw_code: str = ""

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"unknown stage {self.stage!r}")
        if self.amount_usd is not None and self.amount_usd < 0:
            raise ValueError(f"negative amount for {self.round_id}")

    @property
    def is_equity(self) -> bool:
        return self.stage in EQUITY_STAGES


@dataclass(frozen=True)
class Company:
    company_id: str
    name: str
    source: str                       # "crunchbase2015" | "yc"
    founding_year: int | None
    sector: str | None
    hq_country: str | None
    hq_region: str | None
    hq_city: str | None
    outcome: str
    outcome_date: date | None
    outcome_value_usd: float | None = None
    outcome_value_source: str | None = None   # "disclosed_acq_price" | None
    funding_rounds: list[Round] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome {self.outcome!r}")
        if self.founding_year is not None and not (1800 <= self.founding_year <= 2030):
            # Upper bound is loose because YC publishes forthcoming batches
            # (a Winter 2027 batch is already listed). Crunchbase rows with
            # nonsense years like 2105 are dropped upstream in ingest.

            raise ValueError(f"implausible founding year {self.founding_year}")
        for r in self.funding_rounds:
            if r.company_id != self.company_id:
                raise ValueError(f"round {r.round_id} attached to wrong company")

    @property
    def n_rounds(self) -> int:
        return len(self.funding_rounds)

    @property
    def equity_rounds(self) -> list[Round]:
        dated = [r for r in self.funding_rounds if r.is_equity and r.funded_at is not None]
        return sorted(dated, key=lambda r: r.funded_at)  # type: ignore[arg-type]

    @property
    def total_raised_usd(self) -> float:
        return float(sum(r.amount_usd or 0.0 for r in self.funding_rounds))


# ---------------------------------------------------------------- normalisers

_TYPE_TO_STAGE = {
    "seed": "seed",
    "angel": "pre_seed",
    "convertible_note": "pre_seed",
    "equity_crowdfunding": "crowdfunding",
    "product_crowdfunding": "crowdfunding",
    "debt_financing": "debt",
    "grant": "grant",
    "non_equity_assistance": "grant",
    "private_equity": "growth_pe",
    "post_ipo_equity": "post_ipo",
    "post_ipo_debt": "post_ipo",
    "secondary_market": "secondary",
    "undisclosed": "other",
}

_CODE_TO_STAGE = {
    "A": "series_a",
    "B": "series_b",
    "C": "series_c",
    "D": "series_d",
    "E": "series_e_plus",
    "F": "series_e_plus",
    "G": "series_e_plus",
    "H": "series_e_plus",
}


def normalise_stage(raw_type: str | None, raw_code: str | None) -> str:
    """Map a Crunchbase (funding_round_type, funding_round_code) pair to a stage.

    The series letter wins when present, because Crunchbase files every lettered
    round under type "venture". A "venture" round with no letter stays
    `venture_unspecified` rather than being guessed at.
    """
    code = (raw_code if isinstance(raw_code, str) else "").strip().upper()
    rtype = (raw_type if isinstance(raw_type, str) else "").strip().lower()
    if code in _CODE_TO_STAGE and rtype in ("venture", "private_equity", "", "undisclosed"):
        return _CODE_TO_STAGE[code]
    if rtype in _TYPE_TO_STAGE:
        return _TYPE_TO_STAGE[rtype]
    if rtype == "venture":
        return "venture_unspecified"
    return "other"


_CB_STATUS_TO_OUTCOME = {
    "operating": "active",
    "acquired": "acquired",
    "ipo": "ipo",
    "closed": "shutdown",
}

_YC_STATUS_TO_OUTCOME = {
    "Active": "active",
    "Acquired": "acquired",
    "Public": "ipo",
    "Inactive": "shutdown",
}


def normalise_outcome(raw: str | None, source: str) -> str:
    table = _CB_STATUS_TO_OUTCOME if source == "crunchbase2015" else _YC_STATUS_TO_OUTCOME
    key = (raw or "").strip()
    if key not in table:
        raise ValueError(f"unmapped {source} status {raw!r}")
    return table[key]
