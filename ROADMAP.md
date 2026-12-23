# Roadmap

Ordered by how much they would change the conclusions, not by effort.

## 1. A post-2015 funding source

The binding constraint on this entire repo. **Searched and not found:** as of
August 2026 there is no GitHub-mirrored parsed Form D dataset, no post-2015
Crunchbase-equivalent export, and no comparable structured funding dataset
reachable from a build environment limited to GitHub and package registries. The
routes below all require access this repo does not currently have. The Crunchbase export stops in
December 2015, so nothing here speaks to venture funding in the era most people
care about. Candidates:

* **SEC Form D filings.** Public record, covers private placements, includes
  amount raised and date. Not reachable from the current build environment
  (sec.gov is blocked here), so this needs either a GitHub-mirrored parsed
  dataset or a build run somewhere with access. This would extend the funding
  panel to the present and make the original track 4 question answerable.
* **Regulation A and Reg CF filings** for the small-raise end.

Adding this changes tracks 2 through 5.

## 2. Anything with valuations

Track 5 currently measures round-size step-downs because no public source in
this repo has a valuation. Form D does not carry valuations either. Without a
valuation source, down rounds stay unmeasurable and the "cheap money, up rounds"
claim stays untested. This is the largest genuine gap.

## 3. Outcome dates, or a second outcome curator

The assumed-shutdown-lag problem that broke track 3 would disappear given real
shutdown dates. Partial substitutes:

* state business-registration dissolution records, which are public in most US
  states but scattered across 50 systems;
* a third curator to triangulate against, since track 7 shows two curators agree
  on outcomes only about half the time.

## 4. Founder identity

Track 6's original question needs a person-level table. YC's per-company pages
list founders in HTML but the JSON mirror does not carry them. A scrape would be
one route; whether it is licensable is a separate question and should be settled
before writing the code.

## 5. Extensions that need no new data

* **An amount-recording model.** The IPW in track 8 corrects which companies got
  recorded, but not which rounds and amounts got recorded for companies that are
  present. Fitting the second channel needs a population with known funding
  history, which no source in this repo provides. A hand-checked sample of a few
  hundred companies against press archives would be one way in.
## Done

* ~~**Weighted co-investment centrality.**~~ Built and answered negatively:
  dollar-weighted strength and unweighted degree rank-correlate at 0.998, so the
  weighting does not separate breadth from capitalisation and slightly reduces
  fit. Retained in track 6 along with the collinearity trap it produces. A
  lead-investor flag would be a genuinely different measure, but no public source
  in this repo carries one.

* ~~**Rename for findability.**~~ Renamed from `venture-outcomes-lab` to
  `venture-priors` in August 2026, then renamed to `quietexits` in October 2026,
  before anything was published or a DOI minted (the DOI record embeds the name).
  The final name follows the one-coined-word pattern so citations attach to the
  project rather than to the phenomenon. Import package and distribution are both
  `quietexits`. Covered by `tests/test_docs.py`, so a half-finished rename fails CI.
* ~~**Landing page and share card.**~~ `docs/index.html` serves from GitHub Pages
  and `scripts/make_social_preview.py` regenerates the Open Graph card. Both are
  tested for structure, alt text, reduced-motion support and asset presence.

* ~~**Recording-probability weights.**~~ Built into track 8. P(recorded) is fit on
  the YC universe and applied as stabilised inverse-probability weights; the
  cohort shutdown rate rises from 12.9% to 14.8% and the hub premium is
  unchanged. Corrects company presence only, and extrapolates from YC to the
  wider cohort, both stated in the output.
* ~~**Sector-specific tail fits.**~~ Built into track 2. Every sector's alpha
  sits between 1.87 and 2.21 and the widest gap is not distinguishable once
  corrected for being the largest of fifteen comparisons. Sectors differ in
  level (3.8x on median exit), not in tail shape.
* ~~**Investor network position.**~~ Built as `quietexits.network` and wired into
  track 6, with centrality computed only from deals closed before each company's
  first round. Co-investment degree beats deal count for predicting round size
  and is redundant for predicting shutdown.
* ~~**Unify the two cross-source matchers.**~~ Tracks 7 and 8 now share
  `quietexits.matching`. Fixing it changed track 7's headline from 430 pairs at 52%
  agreement to 449 at 51%, and surfaced two real matching bugs: acquired
  companies' websites redirect to their acquirers (so domain matching resolved
  1000Memories to Ancestry), and several YC companies share generic names (three
  separate "Bloom" batches all matched one Crunchbase row).
* ~~**Coverage modelling.**~~ Built as track 8. Uses the YC directory as a known
  universe to measure Crunchbase's recording probability with a real
  denominator, plus two internal measures (orphan first rounds, amount
  missingness). Found a 2.4x location gap in recording odds and re-ran track 4
  under a coverage control, which it survived.

## Known issues

* Sector assignment is regex-based over Crunchbase's free-text category list.
  It is coarse and first-match-wins. A trained classifier would be better, but
  the coarse buckets are deliberate: regressions need mass per level.
* Matching is still string-based. `quietexits.matching` prefers domain over name,
  drops ambiguous keys on both sides and drops domain/name conflicts, but a
  company Crunchbase holds under both a different name and a different domain is
  invisible to it. Coverage rates are therefore lower bounds, and the 449 matched
  pairs still include some false ones.
* The YC panel's `founding_year` is really the batch year. It is named for the
  shared schema field it fills, and treated as a vintage anchor everywhere.
