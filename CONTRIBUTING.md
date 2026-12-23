# Contributing

Contributions welcome, particularly new tracks, better data sources, and attacks
on existing findings. The bar is the same for all of them: a result has to
survive someone trying to break it.

## Good first contributions

Each of these is self-contained, has an obvious definition of done, and would
change a number in FINDINGS.md rather than just the code around it.

1. **Extend the YC change feed.** `data/yc_changes_manifest.json` pins 62 days
   (2026-06-30 to 2026-08-30). The upstream mirror keeps publishing daily diffs.
   Add the newer files to the manifest at a newer pinned commit, rerun track 10,
   and update its numbers. More days means a tighter interval on the 4.3%
   annual relabelling rate.
2. **Hand-check 100 matched companies.** Track 7's 51% agreement rests on
   string matching between YC and Crunchbase. Draw a random 100 of the 449
   pairs, check each by hand, and report the false-match rate. That turns
   "some false pairs" into a number and would let the agreement rate carry an
   honest correction.
3. **Find a parsed SEC Form D mirror.** This is the repository's binding
   constraint (see the README's Open blockers). If you know of a GitHub-hosted
   copy of the Form D data sets, open an issue with the URL and its licence;
   searching by the dataset's own file names (`FORMDSUBMISSION`,
   `OFFERING.tsv`) is how vendored copies usually surface.
4. **Add a third outcome curator.** Two curators agree half the time. A third
   independent source of startup outcome labels, even a small one, would show
   whether the disagreement is noise or structure.

## The rule that matters

**If a change moves a headline number, update the number, the documents, and the
pinned test in the same commit.**

```bash
python -m quietexits.run_all      # regenerate results/findings.json and figures
pytest                       # headline pins will fail if a number moved
python scripts/check_claims.py   # docs versus code
```

Loosening a tolerance in `tests/test_headline_numbers.py` to make a failure go
away is not a fix. Those tests exist precisely to force a number change to be
deliberate and visible in the diff.

## Adding a track

A track answers one falsifiable question, reads only `panel.build_panel()`, and
returns a plain dict of results. Follow the shape of `tracks/t04_geography.py`:

1. **Module docstring states the question and the data limits first.** If the
   originally posed question cannot be answered with the available data, say so
   at the top and describe what you are answering instead. Do not quietly
   substitute a near-miss question. Tracks 4, 5 and 6 all do this.
2. **`run(panel) -> dict`** is the entry point. Private keys prefixed with `_`
   are stripped before serialisation and are the place for DataFrames the figure
   needs.
3. **Register it** in `run_all.py` and add a figure in `figures.py`.
4. **Pin the headline** in `tests/test_headline_numbers.py` and add the claim to
   `scripts/check_claims.py` when you write it into a document.
5. **Try to break it in track 7.** A track that has not been attacked is not
   finished. If your finding depends on a modelling choice, sweep that choice and
   report the range.
6. **Ask what track 8 asks.** If your result could be explained by which
   companies happened to get recorded rather than by what happened to them, say
   so, and where possible measure it against a population with a real
   denominator instead of asserting a caveat.

## Adding a data source

Add it to `SOURCES` in `sources.py` with a pinned commit, a sha256 and its
licence. Never commit source data: the current sources are CC-BY-NC or
unlicensed, and the code is Apache-2.0. If a source is redistributable and you
want it committed, say so explicitly in the PR.

Recording a new sha256 means the pipeline output may change. Re-run everything
and update the pins.

## Standards for claims

* State N next to any headline number, and say what the unit is. If the unit is
  a round, a deal or a pair rather than a company, cluster the standard errors on
  the company. Two round-level models in this repo were pooled without clustering
  at first, and in one of them the correction removed the finding.
* Report a CI or an equivalent uncertainty measure. A point estimate alone is
  not a finding.
* Say "associational" when it is associational. Nothing in this repo is causal.
* Distinguish measured from imputed. If a quantity depends on an assumption,
  sweep the assumption and report the range, not the midpoint.
* A negative result, a null, or an honest "this cannot be built from public
  data" is a complete and publishable outcome. Track 6 is the example.

## Documentation and branding

The landing page (`docs/index.html`), the share card
(`scripts/make_social_preview.py`) and the citation metadata are part of the
deliverable and are covered by `tests/test_docs.py`. If you rename the package,
change the palette or add a figure to the page, that suite is what catches the
half-done version.

Two numbers in the documentation are maintained by hand rather than generated:
the test count quoted in `README.md` and on the landing page (the tests check the
two agree with each other, not that either is current), and any figure quoted in
`docs/RELEASING.md`. Everything else flows from `run_all` and is enforced by
`scripts/check_claims.py`.

## Style

Ruff with the config in `pyproject.toml`. Comments explain why a choice was made,
not what the line does. The reason a control, filter or truncation exists is
worth a sentence; `# increment counter` is not.
