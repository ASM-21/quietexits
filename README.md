# quietexits

**Five things venture capital believes about itself, tested against public data.
Four of them do not survive.**

*A quiet exit is a company that leaves the record without anyone writing down
how. This repository measures how often that happens, and what it does to the
claims built on top of the record.*

Rule tested: five venture-capital rules of thumb (power-law exits, fast follow-on
as a survival signal, a shrinking Bay Area edge, rate-driven down rounds and a
serial-founder advantage). Verdict: four fail and one cannot be tested on public
data. Part of the *Rules of thumb, tested* series.

[![CI](https://github.com/ASM-21/quietexits/actions/workflows/ci.yml/badge.svg)](https://github.com/ASM-21/quietexits/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/paper-PAPER.md-b31b1b.svg)](PAPER.md)
[![Site](https://img.shields.io/badge/site-quietexits-1F5673.svg)](https://ASM-21.github.io/quietexits/)

```bash
pip install -e ".[dev]"        # 1. install
python -m quietexits.run_all   # 2. regenerate every number (~10 min cold)
pytest                         # 3. 274 tests; each published figure is pinned
```

Nothing needs an API key or a login. All inputs are fetched at run time from
pinned commits and checked against recorded hashes. If you only want the
numbers, `results/findings.json` is committed and readable without running
anything.

**Sharpest single result:** whether a startup appears in the venture record at
all depends on where it was and how it ended. Against a population with a real
denominator, Bay Area companies have 2.3x the odds of being recorded and
companies that shut down have 0.45x. Outcome labels then arrive a median 4.6
years late, so recent-cohort shutdown rates are censored rather than low.

---

Does startup exit value follow a power law? Does raising your next round quickly
make you less likely to die? Is the Bay Area premium shrinking? Do down rounds
track interest rates? Do second-time founders raise more?

Those questions get answered constantly, and almost never with a sample size.
This repository answers each one against 66,368 companies and 114,949 funding
rounds of public record, and shows its work: every number below is regenerated
by one command and pinned by a test that fails if the number moves.

**The headline is not any single result. It is that the venture record is not a
census.** Whether a company appears in it at all depends on where it was
(2.3x odds for the Bay Area) and how it ended (0.45x odds if it died). Two
respected data curators disagree about the outcome of half the companies they
both describe. Most of what looks like a finding about company quality in this
area is partly a finding about who bothered to write it down.

## Findings

| Track | Claim under test | Verdict | Headline |
|---|---|---|---|
| 1 | A clean funding-and-outcome panel can be built from public sources | Yes, with limits | 66,368 companies, 114,949 funding rounds, 16 validation checks |
| 2 | Exit values follow a power law | Not distinguishable | alpha of 2.02; a lognormal fits as well, and sector tails are indistinguishable from each other too |
| 3 | Fast follow-on funding de-risks a company | No support | odds ratio 1.23 slow vs fast, CI [0.89, 1.69] |
| 4 | The Bay Area advantage is shrinking | Backwards, in-window | 31% larger first rounds, rising to 51% after 2008 |
| 5 | Down-round frequency tracks the rate regime | No detectable link | r = 0.12 over 13 years, CI [-0.46, 0.63] |
| 6 | Second-time founders raise more | Unbuildable | no public source has founder identity; investor network breadth beats deal count as a substitute |
| 7 | Do tracks 2-6 survive attack? | One did not | two curators agree on outcomes 51% of the time |
| 8 | Is this measuring outcomes or measuring what got recorded? | Both, measurably | Bay Area companies are 2.3x more likely to be recorded at all; reweighting raises the shutdown rate 1.9pp |
| 9 | Do these results survive every defensible specification? | Yes, both headlines | hub premium significant in 512 of 512; velocity effect significant in 0 of 256 |
| 10 | How much of an outcome label is the company, and how much the curator? | Labels lag by years | death labels land a median 4.6 years after the batch; 4.3% of the directory is relabelled per year |

Full write-up with methods and caveats: **[FINDINGS.md](FINDINGS.md)**.
Paper-style version with related work and references: **[PAPER.md](PAPER.md)**.
One-page summary of the whole thing: **[quietexits site](https://ASM-21.github.io/quietexits/)**.

## Why you can trust the numbers

**Sources are pinned, not fetched.** Every input is downloaded from a specific
git commit and verified against a recorded sha256 before use. An upstream change
raises an error rather than silently moving a result.

**Nothing is committed that cannot be.** The Crunchbase export is CC-BY-NC and
the YC mirror carries no licence, so no source data lives in this repo. The code
is Apache-2.0 and fetches what it needs at run time.

**Every headline number is pinned by a test.** `tests/test_headline_numbers.py`
asserts each figure quoted in the README and FINDINGS to a tight tolerance. A
refactor that moves a number fails CI. `scripts/check_claims.py` closes the loop
from the other direction: it fails if a documented claim no longer matches
`results/findings.json`, if a pinned claim has been quietly deleted from the
documents, or if a pin is written in a way that would break on a harmless
paragraph reflow.

**Estimators are tested against known answers.** The power-law MLE recovers a
planted alpha to within 0.08 on synthetic data, including with a contaminated
body. The eigenvector centrality is checked against a numpy eigendecomposition
and against a star graph with a known answer. The step-down detector has seven
unit tests covering ladder ordering, debt rounds and missing amounts.

**Anything that could leak the future is tested for it.** Investor network
position is computed only from deals closed before the round being predicted,
and a test compares the shipped path against a deliberately leaky one to confirm
they differ. Track 3's round-velocity analysis is left-truncated for the same
reason, and the naive alternative is kept in the repo to show what the leak is
worth (a hazard ratio of 0.56 that is entirely immortal-time bias).

**Three tracks exist to undermine the others.** Track 7 attacks tracks 2
through 6. It broke track 3: the survival specification turned out to be reading
an assumed shutdown date rather than the data, so track 3 was rebuilt around an
outcome that is actually observed. Both the broken and the rebuilt version are
kept in the repo, clearly labelled. Details in
[FINDINGS.md](FINDINGS.md#track-3-no-support-for-raise-fast-to-de-risk-and-a-specification-that-had-to-be-thrown-out).
Track 9 runs every defensible version of the two headline analyses (512 and 256
specifications) and reports where the shipped estimate sits in its own
distribution, so a result that depends on analyst choices cannot hide. It found
two errors in its own first draft, both documented rather than quietly fixed.
Track 8 goes after the whole repo from a different angle: it measures how much of
every result is a recording artefact, using the YC directory as a known universe
with a real denominator. The coverage bias is real (Bay Area companies are 2.4x
more likely to be recorded at all) and it runs against the findings rather than
manufacturing them.

**Limits are load-bearing, not footnotes.** There are no valuations in this data,
so down rounds are not measured. There are no shutdown dates, so survival levels
are not identified. There is no founder identity, so track 6's original question
is dead. Each of those is stated in the module that would otherwise have papered
over it.

## Quick start

```bash
git clone https://github.com/ASM-21/quietexits
cd quietexits
pip install -e ".[dev]"

python -m quietexits.run_all              # everything; ~10 min cold, ~2 min warm
python -m quietexits.run_all --fast       # skip the expensive falsification sweeps
python -m quietexits.run_all --tracks 2,3 # single tracks

pytest                               # 274 tests
pytest -m "not data"                 # schema and estimator tests only, no download
python scripts/check_claims.py       # docs versus code
```

First run downloads about 75MB of source data into `data/cache/` and parses it
into a parquet panel. Subsequent runs read the cache.

Outputs land in `results/`: `findings.json` (every number), `validation_report.json`
(track 1 checks), and `figures/` (one figure per track).

## Data

| Source | What it provides | Licence | Redistributed |
|---|---|---|---|
| [Crunchbase Dec-2015 export](https://github.com/notpeter/crunchbase-data) | companies, rounds, acquisitions, investor edges | CC-BY-NC-4.0 | No |
| [YC company directory](https://github.com/yc-oss/api) | 6,144 YC companies with outcome labels through 2026 | none stated | No |
| [Shiller long-run series](https://github.com/datasets/s-and-p-500) | 10-year Treasury yield | ODC-PDDL-1.0 | No |

`results/findings.json` **is** committed, so every number in this repository is
readable without running anything or fetching any source data. It contains
derived aggregate statistics only, not records from any source database. Results
derived from the Crunchbase data remain subject to its non-commercial terms; see
[NOTICE](NOTICE).

The Crunchbase export is the only public source of company-level funding history
at this scale that can be redistributed at all, and it stops in December 2015.
That date is the binding constraint on this entire repo: nothing here speaks to
venture funding after 2015. The YC directory is what lets tracks 4 and 7 reach
the present, and it contains no money.

## Repository layout

```
src/quietexits/
  sources.py            pinned URLs, sha256 verification, cache
  company.py            shared schema: Company, Round, stage ladder, normalisers
  ingest_crunchbase.py  2015 export into the schema
  ingest_yc.py          YC directory into the schema
  panel.py              analysis frames, cohort definition, survival variables
  matching.py           cross-source company matcher, shared by tracks 7 and 8
  network.py            co-investment graph with point-in-time leakage control
  validate.py           track 1: 16 structural and external checks
  figures.py            one figure per track
  run_all.py            CLI, writes results/findings.json
  tracks/
    t02_power_law.py    exit distribution, tail fit, disclosure bias
    t03_survival.py     round velocity and shutdown
    t04_geography.py    hub premium and its trend
    t05_cycles.py       step-down rate versus rate regime
    t06_track_record.py founder linkage attempt, investor-experience substitute
    t07_falsification.py attacks on tracks 2-6
    t08_coverage.py     what gets recorded versus what happened
    t09_specification_curve.py  every defensible version of the headlines
    t10_label_dynamics.py  outcome labels observed changing day by day
tests/                  274 tests, headline numbers pinned
scripts/check_claims.py docs-versus-code consistency
PAPER.md                paper-style write-up with related work
docs/index.html         landing page (GitHub Pages, /docs)
docs/RELEASING.md       DOI, topics, social preview, release checklist
scripts/make_social_preview.py  regenerates the 1280x640 share card
```

## Scope

**Answered here:** how concentrated exit outcomes are and how much of that is a
disclosure artefact; whether round velocity predicts failure; whether the Bay
Area funding premium moved; whether financing conditions track rates; how far two
reputable outcome sources agree; and how much of all of the above is a function
of which companies get recorded in the first place.

**Not answerable with this data:** anything involving valuations, dilution or
returns; anything about venture funding after 2015; anything requiring founder
identity; causal claims of any kind. See
[what this data cannot do](FINDINGS.md#what-this-data-cannot-do).

## Open blockers

Three things this repository cannot do, stated once rather than discovered in
footnotes:

1. **Nothing speaks to venture funding after December 2015.** The Crunchbase
   export ends there, and as of August 2026 no post-2015 structured funding
   dataset is reachable from a build environment limited to GitHub and package
   registries. SEC Form D would fix this and is public record, but sec.gov is
   not reachable here and no parsed mirror exists: searched by subject and, in
   September 2026, by the dataset's own file names (`FORMDSUBMISSION`,
   `OFFERING.tsv`), which is how vendored copies usually surface. This is the
   binding constraint on tracks 2 through 5.
2. **No valuations exist in any source used here**, so down rounds are not
   measurable and track 5 measures round-size step-downs instead. Form D would
   not fix this either.
3. **No public source carries founder identity**, so the serial-founder question
   in track 6 is unbuildable rather than weakly estimated. Re-checked against
   the current YC mirror in August 2026; still absent.

## Releasing and findability

Steps that cannot be automated from inside the repo (minting a DOI, setting
topics, choosing where to post) are in [docs/RELEASING.md](docs/RELEASING.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The one rule that matters: if a change
moves a headline number, update the number, the document and the pinned test in
the same commit. Loosening a tolerance to make a test pass is not a fix.

## Citing this work

If you use the code, the findings, or the coverage estimates, please cite it.
See [CITATION.cff](https://github.com/ASM-21/quietexits/blob/main/CITATION.cff).
Author: Andrew Morrissey ([ORCID 0009-0004-8758-2687](https://orcid.org/0009-0004-8758-2687)).
GitHub renders a "Cite this repository" button from
[CITATION.cff](CITATION.cff); the same metadata drives a Zenodo DOI on release
via [.zenodo.json](.zenodo.json).

```bibtex
@software{quietexits_2026,
  author  = {Morrissey, Andrew},
  title   = {quietexits: what the venture record leaves out, and five
             venture-capital claims tested against it},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ASM-21/quietexits}
}
```

The specific results most likely to be worth citing are the coverage estimates
in [track 8](FINDINGS.md#track-8-how-much-of-this-is-a-recording-artefact),
since they put numbers on a measurement problem that most work using this kind
of data acknowledges only qualitatively.

## Independence

This is independent personal work, done on my own time. It is not connected to
my employer and uses no employer data, information or resources. Every input is
public and fetched from the pinned sources listed under [Data](#data).

## Licence

Code is Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Source data is not
included and is governed by its own licences, listed above and in
`src/quietexits/sources.py`. The Crunchbase data is non-commercial use only.
