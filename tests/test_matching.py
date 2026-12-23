"""Tests for the cross-source matcher.

The matcher decides which companies tracks 7 and 8 treat as the same company, so
a bug here would silently change both an agreement rate and a coverage rate. It
is tested on its own rather than through either track.
"""

from __future__ import annotations

import pytest

from quietexits import matching


class TestDomainNormalisation:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://www.example.com", "example.com"),
            ("http://example.com/", "example.com"),
            ("https://example.com/path/to/thing?q=1", "example.com"),
            ("HTTPS://WWW.Example.COM", "example.com"),
            ("https://sub.example.com", "sub.example.com"),
            ("  https://example.com  ", "example.com"),
        ],
    )
    def test_extracts_host(self, url, expected):
        assert matching.domain_of(url) == expected

    @pytest.mark.parametrize("bad", [None, "", "   ", float("nan"), 42])
    def test_handles_missing(self, bad):
        assert matching.domain_of(bad) is None

    def test_distinguishes_different_companies(self):
        assert matching.domain_of("https://stripe.com") != matching.domain_of("https://stripes.com")

    @pytest.mark.parametrize("host", ["facebook.com", "angel.co", "itunes.apple.com", "github.com"])
    def test_aggregator_hosts_are_not_match_keys(self, host):
        # Several hundred companies list one of these as their homepage. Treating
        # them as identifiers would merge unrelated companies into one match.
        assert matching.domain_of(f"https://www.{host}/some-company") is None


class TestNameKey:
    def test_ignores_punctuation_and_case(self):
        assert matching.name_key("Foo-Bar, Inc.") == matching.name_key("foo bar inc")

    def test_does_not_collapse_distinct_names(self):
        assert matching.name_key("Acme") != matching.name_key("Acme Labs")

    def test_handles_non_strings(self):
        assert matching.name_key(None) == "none"  # documented: coerced, never raises


@pytest.fixture(scope="module")
def matches():
    return matching.match_yc_to_crunchbase()


@pytest.mark.data
class TestMatchYcToCrunchbase:
    def test_one_row_per_yc_company(self, matches):
        assert len(matches) == 6144
        assert matches["yc_id"].is_unique

    def test_match_methods_are_exhaustive(self, matches):
        assert set(matches["match_method"]) <= {"both", "domain", "name", "conflict", "none"}

    def test_matched_flag_agrees_with_cb_id(self, matches):
        assert (matches["matched"] == matches["cb_id"].notna()).all()

    def test_conflicts_are_dropped_not_arbitrated(self, matches):
        conflicts = matches[matches["match_method"] == "conflict"]
        assert len(conflicts) > 0, "no conflicts at all would suggest the check is not running"
        assert conflicts["cb_id"].isna().all()
        assert not conflicts["matched"].any()

    def test_conflicts_are_rare(self, matches):
        # If this grows, the domain-versus-name disagreement has become a real
        # source of bias rather than a handful of acquisition redirects.
        assert (matches["match_method"] == "conflict").mean() < 0.01

    def test_no_crunchbase_company_is_claimed_twice(self, matches):
        # A Crunchbase row matching two YC companies would mean the keys are not
        # identifying, and both tracks would double-count it.
        assigned = matches.loc[matches["matched"], "cb_id"]
        assert assigned.is_unique

    def test_domain_matching_carries_most_of_the_weight(self, matches):
        methods = matches["match_method"].value_counts()
        assert methods["both"] > methods["name"]
        assert methods["both"] > methods["domain"]
