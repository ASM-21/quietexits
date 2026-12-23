"""Run every track and write results/findings.json plus the figures.

    python -m quietexits.run_all            # everything
    python -m quietexits.run_all --fast     # skip the expensive falsification sweeps
    python -m quietexits.run_all --tracks 2,3
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd

from . import figures, validate
from .panel import build_panel
from .sources import CRUNCHBASE_SNAPSHOT, PROJECT_ROOT, SOURCES
from .tracks import (
    t02_power_law,
    t03_survival,
    t04_geography,
    t05_cycles,
    t06_track_record,
    t07_falsification,
    t08_coverage,
    t09_specification_curve,
    t10_label_dynamics,
)

RESULTS = PROJECT_ROOT / "results"


def _clean(obj: Any) -> Any:
    """Strip private keys and make everything JSON serialisable."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.ndarray, pd.Series)):
        return _clean(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict(orient="records"))
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def _investor_edge_counts() -> dict:
    from .network import investor_edges
    from .sources import fetch

    raw = pd.read_csv(fetch("cb_investments"), low_memory=False)
    return {
        "n_investor_edges_raw": int(len(raw)),
        "n_investor_edges_usable": int(len(investor_edges())),
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip expensive falsification sweeps")
    ap.add_argument("--tracks", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    want = {int(t) for t in args.tracks.split(",") if t.strip()}

    RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()

    out: dict[str, Any] = {
        "meta": {
            "crunchbase_snapshot": CRUNCHBASE_SNAPSHOT,
            "n_companies": int(len(panel["companies"])),
            "n_rounds": int(len(panel["rounds"])),
            "n_cohort": int(len(panel["cohort"])),
            "n_yc_companies": int(len(panel["yc"])),
            # Two counts for the investor edges, because the documents once quoted
            # both without saying which: every row in the export, and the rows
            # with an investor, a round and a parseable date, which is what the
            # co-investment network actually uses.
            **_investor_edge_counts(),
            "acq_price_disclosure_rate": round(
                float(
                    panel["companies"]
                    .loc[panel["companies"]["outcome"] == "acquired", "outcome_value_usd"]
                    .notna()
                    .mean()
                ),
                4,
            ),
            "sources": {k: {"url": s.url, "sha256": s.sha256, "licence": s.licence} for k, s in SOURCES.items()},
        }
    }

    if 1 in want:
        out["track1_validation"] = validate.report(panel, RESULTS / "validation_report.json")
    if 2 in want:
        r = t02_power_law.run(panel)
        out["track2_power_law"] = _clean({k: v for k, v in r.items() if k != "values_for_figure"})
        if not args.no_figures:
            figures.fig_t02(r)
    if 3 in want:
        r = t03_survival.run(panel, sensitivity=not args.fast)
        out["track3_survival"] = _clean(r)
        if not args.no_figures:
            figures.fig_t03(r)
    if 4 in want:
        r = t04_geography.run(panel)
        out["track4_geography"] = _clean(r)
        if not args.no_figures:
            figures.fig_t04(r)
    if 5 in want:
        r = t05_cycles.run(panel)
        out["track5_cycles"] = _clean(r)
        if not args.no_figures:
            figures.fig_t05(r)
    if 6 in want:
        r = t06_track_record.run(panel)
        out["track6_track_record"] = _clean(r)
        if not args.no_figures:
            figures.fig_t06(r, panel)
    if 7 in want:
        r = t07_falsification.run(panel, fast=args.fast)
        out["track7_falsification"] = _clean(r)
        if not args.no_figures:
            figures.fig_t07(r)
    if 8 in want:
        r = t08_coverage.run(panel)
        out["track8_coverage"] = _clean(r)
        if not args.no_figures:
            figures.fig_t08(r)
    if 10 in want:
        r = t10_label_dynamics.run(panel)
        out["track10_label_dynamics"] = _clean(r)
        if not args.no_figures and r.get("n_transitions"):
            figures.fig_t10(r, panel)
    if 9 in want and not args.fast:
        r = t09_specification_curve.run(panel)
        out["track9_specification_curve"] = _clean(r)
        if not args.no_figures:
            figures.fig_t09(r)

    (RESULTS / "findings.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: "ok" for k in out}, indent=1))
    return out


if __name__ == "__main__":
    main()
