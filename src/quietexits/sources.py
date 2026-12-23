"""Pinned external data sources.

None of the source data is committed to this repository. Every file is fetched
at run time from a pinned git commit and verified against a recorded sha256.
Rationale:

* The Crunchbase 2015 export is CC-BY-NC. Redistribution inside an Apache-2.0
  code repo would be a licence mismatch.
* The YC directory mirror (yc-oss/api) carries no licence file at all and is
  regenerated daily, so it is pinned to a commit rather than a branch.
* Pinning by commit + sha256 means a silent upstream change breaks loudly
  instead of quietly moving a headline number.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    """Where data/ and results/ live.

    An editable install or a source checkout resolves to the repository root.
    A plain wheel install has no repository around it, so it falls back to the
    current directory. QUIETEXITS_HOME overrides both.
    """
    env = os.environ.get("QUIETEXITS_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parents[2]
    if (here / "pyproject.toml").exists():
        return here
    return Path.cwd()


PROJECT_ROOT = _project_root()
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

CRUNCHBASE_COMMIT = "be8711fd4ee6b81110d243eb887ccc6bc8513601"
YC_COMMIT = "71f7ca06cb32aaed75dd7b2fbbb410d55a00a42c"
SHILLER_COMMIT = "6dd5b39e29b08ee94e1ba708634563f35c834889"

# The date the Crunchbase export was cut. Everything in that dataset is
# right-censored here; nothing after this date is observed.
CRUNCHBASE_SNAPSHOT = "2015-12-04"


@dataclass(frozen=True)
class Source:
    key: str
    url: str
    sha256: str
    filename: str
    licence: str
    redistributable: bool
    note: str


SOURCES: dict[str, Source] = {
    "cb_companies": Source(
        key="cb_companies",
        url=f"https://raw.githubusercontent.com/notpeter/crunchbase-data/{CRUNCHBASE_COMMIT}/companies.csv",
        sha256="3d3a8f386f1cd64e65b6f7a4cb57b464d5ed448202c0df45d9f80645d70e2354",
        filename="companies.csv",
        licence="CC-BY-NC-4.0 (Crunchbase)",
        redistributable=False,
        note="Crunchbase Data Export, 2015-12-04. Mirror by notpeter.",
    ),
    "cb_rounds": Source(
        key="cb_rounds",
        url=f"https://raw.githubusercontent.com/notpeter/crunchbase-data/{CRUNCHBASE_COMMIT}/rounds.csv",
        sha256="89f575ed0d850e2890e903cde0bca8bdf66b028cac6fa298d534a252d6517315",
        filename="rounds.csv",
        licence="CC-BY-NC-4.0 (Crunchbase)",
        redistributable=False,
        note="One row per funding round.",
    ),
    "cb_acquisitions": Source(
        key="cb_acquisitions",
        url=f"https://raw.githubusercontent.com/notpeter/crunchbase-data/{CRUNCHBASE_COMMIT}/acquisitions.csv",
        sha256="5bef083fa9b47089ee084a5a1a24f7cda0d7bf6b873bfa7cd31db5d8f4f50330",
        filename="acquisitions.csv",
        licence="CC-BY-NC-4.0 (Crunchbase)",
        redistributable=False,
        note="Acquisition events; price disclosed for a minority of rows.",
    ),
    "cb_investments": Source(
        key="cb_investments",
        url=f"https://raw.githubusercontent.com/notpeter/crunchbase-data/{CRUNCHBASE_COMMIT}/investments.csv",
        sha256="9980cc2c62e22021b2c32b04ee71e5b76db8f27f47f0f7bd7f519f07789b3ca7",
        filename="investments.csv",
        licence="CC-BY-NC-4.0 (Crunchbase)",
        redistributable=False,
        note="Investor-to-round edges. Used for track 6 only.",
    ),
    "yc_all": Source(
        key="yc_all",
        url=f"https://raw.githubusercontent.com/yc-oss/api/{YC_COMMIT}/companies/all.json",
        sha256="1a9e6c3ca2192c6724c03a8510dfcdc5f94ca4e44ccf9788bd54bcd37975cb87",
        filename="yc_all.json",
        licence="none stated (upstream repo has no LICENSE file)",
        redistributable=False,
        note="YC public company directory mirror. Regenerated daily upstream, so pinned by commit.",
    ),
    "shiller": Source(
        key="shiller",
        url=f"https://raw.githubusercontent.com/datasets/s-and-p-500/{SHILLER_COMMIT}/data/data.csv",
        sha256="c46d7d5b379c681a7cad842821ea2cab8c58e8c0702d1319a9d09df5ab118876",
        filename="shiller_sp500.csv",
        licence="ODC-PDDL-1.0",
        redistributable=True,
        note="Shiller long-run series. Only the Long Interest Rate (GS10) column is used.",
    ),
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str, *, verify: bool = True) -> Path:
    """Return a local path to the source file, downloading it if absent.

    Raises if the on-disk bytes do not match the pinned sha256.
    """
    src = SOURCES[key]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / src.filename
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(src.url, timeout=180) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.rename(path)
    if verify:
        got = sha256_of(path)
        if got != src.sha256:
            raise RuntimeError(
                f"sha256 mismatch for {src.key}: expected {src.sha256}, got {got}. "
                f"Upstream may have changed; do not silently re-pin without re-running validation."
            )
    return path


# --------------------------------------------------------- YC changes feed

YC_CHANGES_MANIFEST = PROJECT_ROOT / "data" / "yc_changes_manifest.json"


def fetch_yc_changes(*, verify: bool = True) -> list[Path]:
    """Fetch the pinned daily change files from the YC directory mirror.

    Unlike the other sources this is many small files rather than one, so the
    pins live in a committed manifest (`data/yc_changes_manifest.json`) mapping
    each filename to its sha256 at a fixed commit. The upstream repository
    regenerates this feed daily and rewrites `latest.json`, so pinning by commit
    is the only way a rerun months from now reproduces these numbers.

    A file whose bytes do not match the manifest raises rather than being used.
    """
    import json as _json

    manifest = _json.loads(YC_CHANGES_MANIFEST.read_text())
    commit, prefix = manifest["commit"], manifest["path_prefix"]
    out_dir = CACHE_DIR / "yc_changes"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for name, expected in sorted(manifest["files"].items()):
        path = out_dir / name
        if not path.exists():
            url = f"https://raw.githubusercontent.com/yc-oss/api/{commit}/{prefix}{name}"
            with urllib.request.urlopen(url, timeout=120) as resp:
                path.write_bytes(resp.read())
        if verify:
            got = sha256_of(path)
            if got != expected:
                raise RuntimeError(
                    f"sha256 mismatch for changes/{name}: expected {expected}, got {got}"
                )
        paths.append(path)
    return paths


def fetch_all() -> dict[str, Path]:
    return {k: fetch(k) for k in SOURCES}


# Convenience for modules that want the snapshot as a pandas Timestamp.
try:  # pragma: no cover - pandas is a hard dep everywhere it is used
    import pandas as _pd

    SNAPSHOT_TS = _pd.Timestamp(CRUNCHBASE_SNAPSHOT)
except Exception:  # pragma: no cover
    SNAPSHOT_TS = None
