# Releasing, DOIs and findability

Everything here is a one-time or per-release manual step that cannot be done
from inside the repository. Ordered by how much each one is worth.

## 1. Mint a DOI (do this first)

A DOI is what turns "a GitHub repo" into something a paper can cite in a
reference list. It costs one afternoon and is the single highest-leverage step.

1. Sign in to https://zenodo.org with the GitHub account.
2. Under **GitHub** in the Zenodo settings, flip the switch on this repository.
3. Cut a release on GitHub from tag `v1.0.0`, which is pushed with the code
   (`gh release create v1.0.0 --verify-tag`). Zenodo archives the tarball and mints
   a DOI automatically, reading `.zenodo.json` for the metadata.
4. Copy the **concept DOI** (the one that always resolves to the latest version,
   not the version-specific one) into:
   - a DOI badge at the top of `README.md`:
     `[![DOI](https://zenodo.org/badge/DOI/<concept-doi>.svg)](https://doi.org/<concept-doi>)`
   - `CITATION.cff` as a `doi:` field
   - the BibTeX block in `README.md`

Re-releasing later updates the DOI record; the concept DOI keeps working.

## 2. Upload the social preview and turn on Pages

`docs/assets/social-preview.png` is a 1280x640 card sized for GitHub's Open Graph
slot. It is what renders when the repo is pasted into Slack, X, or Hacker News,
and a repo without one shows a generic avatar tile.

1. **Settings → General → Social preview → Upload an image**, pick that file.
2. **Settings → Pages → Source: deploy from branch, `main`, `/docs`.** The
   landing page at `docs/index.html` then serves from
   `https://ASM-21.github.io/quietexits/`.
3. Put that URL in the repository's **Website** field, top right of the repo page.

Regenerate the card after any headline number changes:
`python scripts/make_social_preview.py`.

## 3. Set the repository description and topics

The one-line description and the topic tags are what GitHub search actually
matches on. Description (applied at first push):

> What the venture record leaves out: dead startups are recorded at 0.45x the
> odds and their death labels arrive 4.6 years late. Five VC claims tested on
> public data, every number pinned by a test.

Topics (GitHub allows 20). `causal-inference` is deliberately absent: nothing in
this repository is causal, and tagging it that way would misdescribe it.

```
venture-capital  startups  startup-failure  entrepreneurial-finance
survivorship-bias  selection-bias  missing-data  survival-analysis
immortal-time-bias  power-law  heavy-tails  specification-curve
reproducible-research  open-science  crunchbase  ycombinator
data-analysis  econometrics  python  statsmodels
```

## 4. Where this is worth posting

The findings that travel are the counterintuitive ones, not the summary. In
rough order of likely reception:

- **The immortal-time bias result** (track 3). "The obvious way to test whether
  raising fast helps you survive gives a confident wrong answer" is a
  methods story that generalises well beyond venture, and the repo contains both
  specifications side by side.
- **The two-curators-disagree result** (track 7). Anyone who works with startup
  data has suspected this; almost nobody has put a number on it.
- **The coverage gradient** (track 8). Directly useful to other researchers, who
  can cite it rather than re-deriving it.

The power-law result is the one people will click on and the one most likely to
start an argument, so it needs the "not distinguishable, and here is the
calibration proving the test cannot tell" framing front and centre, not buried.

## 5. Make the results usable without running anything

`results/findings.json` is committed and is a complete machine-readable record of
every number. Point people at it directly. Consider also publishing the figures
to a GitHub Pages branch so they can be hot-linked from posts and slides.

## 6. Naming (done)

The project is **quietexits**: a quiet exit is a company that leaves the record
without anyone writing down how. That covers the repository's main thread
(acquisition prices go undisclosed 72% of the time, shut-down companies are
recorded at 0.45x the odds, and death labels arrive a median 4.6 years late),
and it is a coined proper noun, so citations attach to this project rather than
to the general idea of venture outcomes.

It was renamed from `venture-outcomes-lab` to `venture-priors` and then to
`quietexits`, all before the first public push and the first DOI. Candidates
checked in October 2026, all free on PyPI and with no project of that name found
on GitHub:

| Name | Note |
|---|---|
| `quietexits` | chosen; VC's own word for an outcome, covers the recording thread |
| `obitlag` | precise for track 10's label-lag finding, narrower than the repo |
| `ghostcohort` | strong for track 8's coverage result, weaker for the claim tests |
| `venture-priors` | descriptive, but breaks the one-coined-word naming pattern |

The import package, the distribution name and the console command are all
`quietexits`.

## 7. If this becomes a preprint

`PAPER.md` is already structured for it (abstract, method, results, related work,
limitations, references). The natural venue is arXiv `econ.GN` or SSRN. Before
submitting, the two things a referee will go after first are the extrapolation in
the inverse-probability weights and the string-based cross-source matching; both
are documented, but both would be stronger with a hand-checked validation sample.
