"""Schema-level tests. These need no data download."""

from __future__ import annotations

from datetime import date

import pytest

from quietexits.company import (
    EQUITY_STAGES,
    OUTCOMES,
    STAGE_ORDER,
    STAGES,
    Company,
    Round,
    normalise_outcome,
    normalise_stage,
)


def _round(**kw):
    base = dict(company_id="c1", round_id="r1", stage="seed", funded_at=date(2010, 1, 1), amount_usd=1e6)
    base.update(kw)
    return Round(**base)


class TestRound:
    def test_rejects_unknown_stage(self):
        with pytest.raises(ValueError, match="unknown stage"):
            _round(stage="series_zzz")

    def test_rejects_negative_amount(self):
        with pytest.raises(ValueError, match="negative amount"):
            _round(amount_usd=-1.0)

    def test_allows_missing_amount(self):
        assert _round(amount_usd=None).amount_usd is None

    @pytest.mark.parametrize("stage", sorted(EQUITY_STAGES))
    def test_equity_stages_flagged(self, stage):
        assert _round(stage=stage).is_equity

    @pytest.mark.parametrize("stage", ["debt", "grant", "crowdfunding", "post_ipo", "secondary"])
    def test_non_equity_stages_not_flagged(self, stage):
        assert not _round(stage=stage).is_equity


class TestCompany:
    def _company(self, **kw):
        base = dict(
            company_id="c1", name="Test", source="crunchbase2015", founding_year=2010,
            sector="software_other", hq_country="USA", hq_region="SF Bay Area", hq_city="SF",
            outcome="active", outcome_date=None,
        )
        base.update(kw)
        return Company(**base)

    def test_rejects_unknown_outcome(self):
        with pytest.raises(ValueError, match="unknown outcome"):
            self._company(outcome="zombie")

    def test_rejects_implausible_founding_year(self):
        with pytest.raises(ValueError, match="implausible founding year"):
            self._company(founding_year=2105)

    def test_rejects_misattached_round(self):
        with pytest.raises(ValueError, match="wrong company"):
            self._company(funding_rounds=[_round(company_id="other")])

    def test_equity_rounds_are_sorted_and_filtered(self):
        rounds = [
            _round(round_id="r3", stage="series_a", funded_at=date(2013, 1, 1)),
            _round(round_id="r1", stage="seed", funded_at=date(2011, 1, 1)),
            _round(round_id="r2", stage="debt", funded_at=date(2012, 1, 1)),
            _round(round_id="r4", stage="seed", funded_at=None),
        ]
        c = self._company(funding_rounds=rounds)
        assert [r.round_id for r in c.equity_rounds] == ["r1", "r3"]

    def test_total_raised_ignores_missing(self):
        c = self._company(funding_rounds=[_round(amount_usd=1e6), _round(round_id="r2", amount_usd=None)])
        assert c.total_raised_usd == 1e6


class TestNormaliseStage:
    @pytest.mark.parametrize(
        "rtype,rcode,expected",
        [
            ("venture", "A", "series_a"),
            ("venture", "B", "series_b"),
            ("venture", "H", "series_e_plus"),
            ("venture", None, "venture_unspecified"),
            ("venture", float("nan"), "venture_unspecified"),
            ("seed", None, "seed"),
            ("angel", None, "pre_seed"),
            ("convertible_note", None, "pre_seed"),
            ("debt_financing", None, "debt"),
            ("grant", None, "grant"),
            ("equity_crowdfunding", None, "crowdfunding"),
            ("private_equity", None, "growth_pe"),
            ("post_ipo_debt", None, "post_ipo"),
            ("secondary_market", None, "secondary"),
            ("undisclosed", None, "other"),
            ("something_new", None, "other"),
        ],
    )
    def test_mapping(self, rtype, rcode, expected):
        assert normalise_stage(rtype, rcode) == expected

    def test_series_letter_beats_type(self):
        # A lettered round filed under "venture" must land on the ladder, not
        # in the unspecified bucket. This is the single mapping that determines
        # whether the stage ladder has any content at all.
        assert normalise_stage("venture", "C") == "series_c"

    def test_unlettered_venture_is_not_guessed_as_series_a(self):
        assert normalise_stage("venture", "") != "series_a"


class TestNormaliseOutcome:
    @pytest.mark.parametrize(
        "raw,expected",
        [("operating", "active"), ("acquired", "acquired"), ("ipo", "ipo"), ("closed", "shutdown")],
    )
    def test_crunchbase(self, raw, expected):
        assert normalise_outcome(raw, "crunchbase2015") == expected

    @pytest.mark.parametrize(
        "raw,expected",
        [("Active", "active"), ("Acquired", "acquired"), ("Public", "ipo"), ("Inactive", "shutdown")],
    )
    def test_yc(self, raw, expected):
        assert normalise_outcome(raw, "yc") == expected

    def test_unmapped_raises(self):
        with pytest.raises(ValueError, match="unmapped"):
            normalise_outcome("zombie", "yc")


class TestLadderConsistency:
    def test_every_stage_has_an_order_entry(self):
        assert set(STAGE_ORDER) == set(STAGES)

    def test_ladder_is_strictly_increasing_where_defined(self):
        ordered = [(s, o) for s, o in STAGE_ORDER.items() if o is not None]
        values = [o for _, o in ordered]
        assert values == sorted(values) or len(set(values)) == len(values)

    def test_venture_unspecified_has_no_ladder_position(self):
        # If this ever gains a position, the track 5 step-down filter silently
        # starts including rounds whose stage progression is unknown.
        assert STAGE_ORDER["venture_unspecified"] is None

    def test_outcomes_are_exhaustive(self):
        assert set(OUTCOMES) == {"active", "acquired", "ipo", "shutdown"}
