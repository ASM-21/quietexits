"""Track 10 tests: the label-dynamics feed and what is inferred from it.

The feed is a new source pinned by a committed manifest of per-file hashes
rather than by a single sha256, so the pinning itself is tested, including that
a tampered file is rejected.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from quietexits import sources
from quietexits.tracks import t10_label_dynamics as t10

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def transitions():
    return t10.load_transitions()


@pytest.fixture(scope="module")
def result(panel):
    return t10.run(panel)


class TestPinnedFeed:
    def test_manifest_is_complete_and_hashed(self):
        manifest = json.loads(sources.YC_CHANGES_MANIFEST.read_text())
        assert len(manifest["commit"]) == 40
        assert len(manifest["files"]) == 62
        assert all(len(h) == 64 for h in manifest["files"].values())

    def test_every_file_verifies_against_its_hash(self):
        assert len(sources.fetch_yc_changes(verify=True)) == 62

    def test_a_tampered_file_is_rejected(self):
        manifest = json.loads(sources.YC_CHANGES_MANIFEST.read_text())
        name = sorted(manifest["files"])[0]
        target = sources.CACHE_DIR / "yc_changes" / name
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"\n")
            with pytest.raises(RuntimeError, match="sha256 mismatch"):
                sources.fetch_yc_changes(verify=True)
        finally:
            target.write_bytes(original)


class TestTransitions:
    def test_shape_and_columns(self, transitions):
        assert len(transitions) == 45
        for col in ("observed_on", "slug", "status_before", "status_after"):
            assert col in transitions.columns

    def test_no_self_transitions(self, transitions):
        assert (transitions["status_before"] != transitions["status_after"]).all()

    def test_observed_dates_are_inside_the_pinned_window(self, transitions):
        assert transitions["observed_on"].min() >= pd.Timestamp("2026-06-30")
        assert transitions["observed_on"].max() <= pd.Timestamp("2026-08-30")

    def test_counts(self, result):
        counts = result["transition_counts"]
        assert counts["Active -> Inactive"] == 29
        assert counts["Active -> Acquired"] == 15
        # One company moved Inactive -> Acquired, which is why labels *arriving*
        # at Acquired (16) exceeds the Active -> Acquired flow.
        assert counts["Inactive -> Acquired"] == 1
        assert result["relabelling_rate"]["to_acquired"] == 16

    def test_labels_are_not_monotone(self, result):
        # "Dead" is not an absorbing state in this directory. Worth knowing
        # before treating it as one.
        assert result["resurrections"] >= 1


class TestLabelLag:
    def test_death_labels_lag_years(self, result):
        lag = result["label_lag"]["to_inactive"]
        assert lag["n"] == 29
        assert lag["median_years_batch_to_label"] == pytest.approx(4.57, abs=0.05)
        assert lag["max_years"] > 10

    def test_lag_is_measured_from_the_batch_not_from_death(self, result):
        assert "not how long it took to die" in result["label_lag"]["reading"]

    def test_censoring_line_leaves_track_8_unaffected(self, result):
        cens = result["censoring_implication"]
        assert cens["youngest_batch_year_past_median_label_age"] == 2021
        assert cens["youngest_batch_year_past_median_label_age"] > 2013

    def test_annualised_rate_carries_an_interval(self, result):
        rate = result["relabelling_rate"]
        lo, hi = rate["annualised_changes_ci"]
        assert lo < rate["annualised_changes"] < hi
        assert rate["annualised_share_of_directory_pct"] == pytest.approx(4.3, abs=0.3)
