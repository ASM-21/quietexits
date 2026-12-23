"""Prose guards: the caveats are part of the result.

`scripts/check_claims.py` keeps the numbers in the documents honest. It cannot
notice a deleted caveat, and a number with its scope condition removed is a
different and usually false claim. These tests fail the build if a load-bearing
caveat disappears, or if overclaiming language appears outside a quoted block
(a `>` blockquote is where a document may quote a claim it is about to test).
"""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

# Each caveat, the document that must carry it, and why removing it would change
# what the document claims.
REQUIRED_CAVEATS = [
    ("README.md", "Nothing speaks to venture funding after December 2015",
     "every money result is bounded by the snapshot date"),
    ("README.md", "No valuations exist in any source used here",
     "without it, track 5 reads as a down-round result"),
    ("README.md", "No public source carries founder identity",
     "without it, track 6's substitute reads as the founder result"),
    ("FINDINGS.md", "Read the [scope limits]",
     "the instruction to read limits before quoting"),
    ("FINDINGS.md", "Nothing in this track is causal",
     "track 3 is associational"),
    ("FINDINGS.md", "What this measures is the label, not the company",
     "track 10 measures label timing, not death timing"),
    ("FINDINGS.md", "Down rounds are not measurable here",
     "track 5 measures step-downs, not down rounds"),
    ("FINDINGS.md", "Quote the condition with the number",
     "the numbered argument is only true with its scope conditions"),
    ("PAPER.md", "Nothing is causal",
     "the paper's limitations section"),
]

# Words that assert more than a descriptive analysis of recorded data can
# support. Matched as whole words, case-insensitive.
OVERCLAIM = re.compile(
    r"\b(proves?|proven|definitively|conclusively|demonstrates? that|causes|caused by)\b",
    re.I,
)

DOCS = ["README.md", "FINDINGS.md", "PAPER.md", "docs/index.html"]


def read(name: str) -> str:
    return (ROOT / name).read_text()


def flat(text: str) -> str:
    """Collapse all whitespace, so a paragraph reflow cannot break a match."""
    return " ".join(text.split())


@pytest.mark.parametrize("path,phrase,why", REQUIRED_CAVEATS)
def test_caveat_is_present(path, phrase, why):
    assert flat(phrase) in flat(read(path)), (
        f"{path} lost a load-bearing caveat ({why}): {phrase!r}"
    )


@pytest.mark.parametrize("path", DOCS)
def test_no_overclaiming_outside_quoted_blocks(path):
    offending = []
    for n, line in enumerate(read(path).splitlines(), 1):
        if line.lstrip().startswith(">"):
            continue
        for m in OVERCLAIM.finditer(line):
            offending.append(f"line {n}: {m.group(0)!r} in {line.strip()[:90]!r}")
    assert not offending, f"{path} overclaims: {offending}"


def test_guard_actually_fires():
    # A guard that never fails is decoration. Confirm both checks bite.
    assert OVERCLAIM.search("this proves the power law")
    assert OVERCLAIM.search("Raising fast causes survival")
    assert not OVERCLAIM.search("Nothing here is causal")
    assert not OVERCLAIM.search("a permutation test confirms the null")
