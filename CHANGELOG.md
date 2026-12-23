# Changelog

All notable changes to this project. Dates are when the work landed; nothing
before 1.0.0 was published.

## 1.0.0, October 2026

First public release.

### Changed

- **Renamed from `venture-priors` to `quietexits`** (import package, distribution
  and console command). Done before the first public push and the first DOI. The
  name follows a one-coined-word pattern so that citations attach to this project
  rather than to the phenomenon it studies.

## 0.3.0, September 2026 (tagged, never published)

### Added

- **Track 10: outcome labels observed changing in real time.** The YC mirror
  began publishing a daily diff of its own records, including dated status
  changes. Pinned 62 days of it by commit with a per-file sha256 manifest
  (`data/yc_changes_manifest.json`). Death labels land a median 4.6 years after
  the batch, and 4.3% of the directory is relabelled per year, which turns track
  8's assertion that recent-batch shutdown rates are censored into a measurement.

### Fixed

- Removed an aliased column from the era interaction models in tracks 4, 7, 8
  and 9. The post/era main effect was absorbed by the vintage fixed effects,
  producing rank-deficiency warnings. Every reported coefficient was verified
  identical before and after, so no published number changed.
- Replaced `pd.Timedelta(days=int)` with `pd.to_timedelta(n, unit="D")` in the
  survival panel. The old form routes through a NumPy timedelta unit that NumPy
  2.5 deprecates and a future release will make an error, so the pipeline would
  have stopped running on a routine dependency upgrade. Found by installing into
  a fresh virtual environment, which pulled a newer NumPy than the build had.

- **Track 9: specification-curve analysis.** Runs every defensible version of the
  two headline analyses (512 specifications for the hub premium, 256 for the
  velocity null) and reports where the shipped estimate sits in its own
  distribution. The hub premium keeps sign and significance in 512 of 512; no
  velocity specification is significant. Building it surfaced two errors in its
  own grid: a post-treatment control (number of equity rounds, downstream of
  survival) that produced a confident result contradicting track 3, and a missing
  exposure control worth 0.4 in the odds ratio. Both are now named in the module
  as non-negotiable, and the shipped specification is verified against the
  released code by test.

- **Track 6: dollar-weighted co-investment centrality**, and a negative result.
  Weighting each co-investment edge by log round size does not separate
  "co-invests widely" from "co-invests widely in large rounds": the weighted and
  unweighted measures rank-correlate at 0.998 and weighting slightly reduces fit.
  The joint model's opposite-signed significant coefficients are reported under a
  `collinearity_warning` key rather than as a finding.

## 0.2.0, August 2026

### Changed

- Renamed from `venture-outcomes-lab` to `venture-priors` (import package
  `vpriors`, formerly `volab`).
- Data and results paths resolve to the repository root for a source checkout or
  editable install, and to the working directory for a wheel install.
  `VPRIORS_HOME` overrides both.

### Added

- GitHub Pages landing page (`docs/index.html`) listing every pinned claim, a
  reproducible social preview card, and tests that keep docs and code in step.
- PAPER.md, CITATION.cff, .zenodo.json and docs/RELEASING.md.

## 0.1.0, August 2026

### Added

- Eight research tracks on venture folk claims, built on the Crunchbase 2015
  export and the YC directory mirror, both pinned by commit and sha256.
- FINDINGS.md, scripts/check_claims.py and the pinned-number test suite.
