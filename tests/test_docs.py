"""Documentation and branding assets are part of the deliverable, so they get tests.

These are cheap structural checks, not style opinions: a broken landing page or a
stale package reference is the kind of thing nobody notices until someone else
opens the repo.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def read(name: str) -> str:
    return (ROOT / name).read_text()


class TestRenameIsComplete:
    @pytest.mark.parametrize(
        "path",
        [
            "README.md",
            "FINDINGS.md",
            "PAPER.md",
            "CONTRIBUTING.md",
            "ROADMAP.md",
            "CITATION.cff",
            "pyproject.toml",
            ".zenodo.json",
            ".github/workflows/ci.yml",
            "docs/RELEASING.md",
            "docs/index.html",
        ],
    )
    def test_no_stale_package_or_repo_name(self, path):
        # CHANGELOG.md is deliberately not in this list: each entry describes a
        # past release using the module paths and names of its time, and
        # rewriting those would falsify the record. The test below checks that
        # it at least records the current name.
        #
        # The repository has had three names. Old names may appear only in a
        # paragraph that is recording a rename, so CHANGELOG, ROADMAP and the
        # release notes can stay truthful without letting a missed reference slip
        # through anywhere else. Checked per paragraph rather than per line,
        # because a rename sentence wraps.
        old_names = ("volab", "vpriors", "venture-priors", "venture-outcomes-lab")
        history = ("renamed", "became", "rename", "formerly", "candidates checked", "| `")
        stale = []
        # shields.io escapes a hyphen as "--", which is how a stale badge
        # survived one rename; collapse it before matching.
        text = read(path).replace("--", "-")
        for para in re.split(r"\n\s*\n", text):
            if not any(n in para for n in old_names):
                continue
            if any(marker in para.lower() for marker in history):
                continue
            stale.append(para.strip()[:120])
        assert not stale, f"{path} has stale name references: {stale}"

    def test_changelog_records_the_current_name(self):
        head = read("CHANGELOG.md").split("\n## ")[1]
        assert "quietexits" in head, "the newest CHANGELOG entry should name the release"

    def test_package_directory_is_renamed(self):
        assert (ROOT / "src" / "quietexits").is_dir()
        assert not (ROOT / "src" / "volab").exists()
        assert not (ROOT / "src" / "vpriors").exists()

    def test_entry_point_matches_package(self):
        assert 'quietexits = "quietexits.run_all:main"' in read("pyproject.toml")


@pytest.fixture(scope="module")
def page():
    return read("docs/index.html")


class TestLandingPage:
    def test_tags_are_balanced(self, page):
        for tag in ("html", "head", "body", "main", "footer", "style", "script", "section"):
            opens = len(re.findall(rf"<{tag}(?=[\s>])", page))
            closes = len(re.findall(rf"</{tag}>", page))
            assert opens == closes, f"<{tag}> unbalanced: {opens} open, {closes} close"

    def test_referenced_images_exist(self, page):
        for src in re.findall(r'src="(assets/[^"]+)"', page):
            assert (ROOT / "docs" / src).exists(), f"missing {src}"

    def test_every_image_has_alt_text(self, page):
        for img in re.findall(r"<img[^>]*>", page):
            assert "alt=" in img, f"image without alt text: {img[:80]}"

    def test_reduced_motion_is_respected(self, page):
        assert "prefers-reduced-motion" in page
        # Both the CSS guard and the JS guard must be present: the animation is
        # what carries the page's argument, so it has to degrade to the final
        # state rather than to nothing.
        assert page.count("prefers-reduced-motion") >= 2

    def test_no_placeholder_css_survived_editing(self, page):
        styles = page.split("</style>")[0]
        for decl in re.findall(r"--[\w-]+:\s*([^;]+);", styles):
            assert re.match(r"^(#[0-9A-Fa-f]{3,8}|\d+px|[\d.]+(rem|em|%)?)$", decl.strip()), (
                f"custom property has a non-value: {decl!r}"
            )

    def test_social_preview_is_declared_and_present(self, page):
        assert 'property="og:image"' in page
        assert (ROOT / "docs" / "assets" / "social-preview.png").exists()


class TestCitationMetadata:
    def test_zenodo_json_is_valid(self):
        meta = json.loads(read(".zenodo.json"))
        assert meta["license"] == "Apache-2.0"
        assert len(meta["keywords"]) >= 8
        assert meta["title"].startswith("quietexits")

    def test_citation_cff_declares_the_same_license(self):
        cff = read("CITATION.cff")
        assert "cff-version: 1.2.0" in cff
        assert "license: Apache-2.0" in cff
        assert "quietexits" in cff

    def test_versions_agree_across_metadata(self):
        pyproject = re.search(r'^version = "([^"]+)"', read("pyproject.toml"), re.M).group(1)
        cff = re.search(r"^version: ([\d.]+)", read("CITATION.cff"), re.M).group(1)
        init = re.search(r'__version__ = "([^"]+)"', read("src/quietexits/__init__.py")).group(1)
        zenodo = json.loads(read(".zenodo.json"))["version"]
        assert pyproject == cff == init == zenodo, (
            f"version drift: {pyproject}, {cff}, {init}, {zenodo}"
        )
        # The release instructions name the tag the DOI is minted from. A stale
        # tag there sends the DOI to the wrong tree, so it must match too.
        tags = re.findall(r"tag `v([\d.]+)`", read("docs/RELEASING.md"))
        assert tags and set(tags) == {pyproject}, f"RELEASING.md names tags {tags}"


class TestQuotedTestCount:
    """The test count is quoted in two places and produced by neither.

    An earlier version of this test compared the quoted number to the live
    collected count. That was circular: adding a test changed the count, so the
    test that guarded the number was the reason the number was wrong, and it also
    failed whenever anyone ran a subset of the suite. What is actually worth
    enforcing is that the documents agree with each other; the absolute number is
    refreshed by hand, and CONTRIBUTING says so.
    """

    def test_all_documents_quote_the_same_count(self):
        quoted = {}
        for doc in ("README.md", "docs/index.html"):
            found = {int(n) for n in re.findall(r"(\d{2,4}) tests", read(doc))}
            assert found, f"{doc} no longer states a test count"
            assert len(found) == 1, f"{doc} states conflicting counts: {found}"
            quoted[doc] = found.pop()
        assert len(set(quoted.values())) == 1, f"documents disagree: {quoted}"


class TestStatedTrackCount:
    """The total number of tracks is quoted in prose and has drifted twice.

    FINDINGS said "Seven tracks" and the citation abstract said "Eight" after
    tracks 8, 9 and 10 had been built. Tie both to the modules that exist.
    """

    WORDS = {"seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

    def actual(self):
        # Track 1 is the validation module; tracks 2+ live in tracks/tNN_*.py.
        return 1 + len(list((ROOT / "src" / "quietexits" / "tracks").glob("t[0-9][0-9]_*.py")))

    @pytest.mark.parametrize(
        "path,pattern",
        [
            ("FINDINGS.md", r"^(\w+) tracks testing"),
            ("CITATION.cff", r"^\s*(\w+) research tracks"),
        ],
    )
    def test_stated_total_matches_modules(self, path, pattern):
        m = re.search(pattern, read(path), re.M | re.I)
        assert m, f"{path} no longer states a total track count"
        word = m.group(1).lower()
        stated = self.WORDS.get(word, int(word) if word.isdigit() else -1)
        assert stated == self.actual(), f"{path} says {word}, repo has {self.actual()} tracks"


class TestBrandingIsConsistent:
    """One name, one title, one author, everywhere a reader or indexer looks."""

    NAME = "quietexits"
    ORCID = "0009-0004-8758-2687"

    def test_titles_agree(self):
        import yaml

        cff = yaml.safe_load(read("CITATION.cff"))
        zen = json.loads(read(".zenodo.json"))
        paper_title = read("PAPER.md").splitlines()[0].lstrip("# ").strip()
        assert cff["title"] == zen["title"], "CITATION.cff and .zenodo.json titles differ"
        assert cff["title"].lower() == paper_title.lower(), "PAPER.md title differs from the citation"
        assert cff["title"].startswith(f"{self.NAME}:")

    def test_name_leads_every_entry_point(self):
        assert read("README.md").startswith(f"# {self.NAME}\n")
        assert f'name = "{self.NAME}"' in read("pyproject.toml")
        assert read("NOTICE").splitlines()[0] == self.NAME
        assert f'<meta property="og:title" content="{self.NAME}">' in read("docs/index.html")

    def test_author_identity_is_complete(self):
        assert 'authors = [{ name = "Andrew Morrissey" }]' in read("pyproject.toml")
        assert f"orcid.org/{self.ORCID}" in read("CITATION.cff")
        assert json.loads(read(".zenodo.json"))["creators"][0]["orcid"] == self.ORCID
        assert "Copyright 2026 Andrew Morrissey" in read("LICENSE")
        assert "Copyright 2026 Andrew Morrissey" in read("NOTICE")

    def test_share_card_url_is_absolute(self):
        # Link unfurlers ignore relative og:image paths.
        m = re.search(r'property="og:image" content="([^"]+)"', read("docs/index.html"))
        assert m and m.group(1).startswith("https://"), "og:image must be an absolute URL"
