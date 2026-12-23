"""Investor co-investment network, built as of a point in time.

Track 6 uses an investor's prior deal count as its measure of experience. Deal
count is a volume measure: it rewards a fund that writes 300 small cheques
exactly as much as one that writes 30 good ones, and track 6's own figure shows
the relationship reversing at the top of the range. Network position is the
obvious alternative. An investor who repeatedly co-invests with many distinct
other investors sits somewhere different in the market than one with the same
deal count and a closed circle of partners.

**Leakage control is the whole design.** Centrality computed from the full
dataset would encode the future: an investor looks central partly because of
deals they did after the round being predicted, and those later deals are
correlated with how the round turned out. Every graph here is therefore built
from deals closed strictly before a cutoff date, and each company is scored
against the graph as of its own first-round year. That makes the predictor
knowable at the time, which is the only version of it that means anything.

Two measures are computed:

* **Degree**: the number of distinct investors this investor has previously
  co-invested with. Local, easy to interpret, hard to game.
* **Eigenvector centrality**: the leading eigenvector of the co-investment
  adjacency matrix, so an investor scores highly for partnering with
  well-connected investors rather than merely many of them. Computed by power
  iteration on a sparse matrix; no graph library is needed and none is added as
  a dependency.

Both are severely limited by what the source data is: an edge exists only where
Crunchbase recorded both investors on the same round, and track 8 shows that
recording is uneven. A sparse graph makes everyone look peripheral, and it makes
the least-recorded investors look most peripheral of all.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse

from .sources import fetch

MIN_YEAR = 1995
POWER_ITER_MAX = 200
POWER_ITER_TOL = 1e-10


@lru_cache(maxsize=1)
def investor_edges() -> pd.DataFrame:
    """Investor-to-round edges with a usable year, one row per investor per round."""
    inv = pd.read_csv(fetch("cb_investments"), low_memory=False)
    inv = inv.dropna(subset=["investor_permalink", "funding_round_permalink", "funded_at"])
    inv["funded_at"] = pd.to_datetime(inv["funded_at"], errors="coerce")
    inv = inv.dropna(subset=["funded_at"])
    inv["year"] = inv["funded_at"].dt.year
    inv = inv[inv["year"].between(MIN_YEAR, 2015)]
    return inv[
        [
            "investor_permalink",
            "company_permalink",
            "funding_round_permalink",
            "funded_at",
            "year",
            "raised_amount_usd",
        ]
    ].drop_duplicates(subset=["investor_permalink", "funding_round_permalink"])


def _coinvestment_matrix(
    edges: pd.DataFrame, *, weight_by_amount: bool = False
) -> tuple[sparse.csr_matrix, list[str]]:
    """Investor-by-investor co-investment matrix from an investor-round incidence matrix.

    With `weight_by_amount`, each investor-round incidence carries log1p of the
    round size rather than 1, so two investors who repeatedly share large rounds
    score above two who share small ones. Log dollars rather than dollars: raw
    amounts let a single mega-round dominate an investor's entire position, which
    measures one deal rather than a position in the market.

    Rounds with no recorded amount get the median log amount of the rounds that
    do. Dropping them instead would silently delete the small end, which track 8
    shows is exactly where recording fails.
    """
    investors = sorted(edges["investor_permalink"].unique())
    rounds = sorted(edges["funding_round_permalink"].unique())
    i_index = {v: i for i, v in enumerate(investors)}
    r_index = {v: i for i, v in enumerate(rounds)}

    rows = edges["investor_permalink"].map(i_index).to_numpy()
    cols = edges["funding_round_permalink"].map(r_index).to_numpy()

    if weight_by_amount:
        amt = pd.to_numeric(edges["raised_amount_usd"], errors="coerce")
        logamt = np.log1p(amt.where(amt > 0))
        values = logamt.fillna(logamt.median()).to_numpy()
        if not np.isfinite(values).all():
            values = np.ones(len(rows))
    else:
        values = np.ones(len(rows))

    incidence = sparse.csr_matrix(
        (values, (rows, cols)), shape=(len(investors), len(rounds))
    )

    adj = (incidence @ incidence.T).tocsr()
    adj.setdiag(0)          # co-investing with yourself is not an edge
    adj.eliminate_zeros()
    return adj, investors


def _eigenvector_centrality(adj: sparse.csr_matrix) -> np.ndarray:
    """Leading eigenvector by power iteration, normalised to a maximum of 1.

    Written out rather than imported so the leakage-controlled graph does not
    require adding a graph library, and so the convergence behaviour is visible.
    """
    n = adj.shape[0]
    if n == 0:
        return np.zeros(0)
    x = np.ones(n) / np.sqrt(n)
    for _ in range(POWER_ITER_MAX):
        y = adj @ x
        norm = np.linalg.norm(y)
        if norm == 0:
            return np.zeros(n)
        y /= norm
        if np.abs(y - x).max() < POWER_ITER_TOL:
            x = y
            break
        x = y
    x = np.abs(x)
    return x / x.max() if x.max() > 0 else x


def centrality_as_of(year: int) -> pd.DataFrame:
    """Investor network position computed only from rounds closed strictly before `year`.

    Returns four measures with deliberately different content:

    * `degree` - how many distinct investors this one has co-invested with.
    * `eigen_centrality` - unweighted eigenvector: partners with well-connected
      partners.
    * `weighted_strength` - the same neighbourhood, weighted by log round size.
    * `prior_median_log_amount` - the investor's own past cheque size. Not a
      network measure at all; it is the control that makes the weighted ones
      interpretable, because "invests in big rounds" would otherwise be
      indistinguishable from "sits in a well-capitalised part of the network".
    """
    edges = investor_edges()
    past = edges[edges["year"] < year]
    cols = [
        "investor_permalink",
        "degree",
        "eigen_centrality",
        "weighted_strength",
        "prior_median_log_amount",
    ]
    if past.empty:
        return pd.DataFrame(columns=cols)

    adj, investors = _coinvestment_matrix(past)
    degree = np.asarray((adj > 0).sum(axis=1)).ravel()
    eigen = _eigenvector_centrality(adj)

    wadj, winvestors = _coinvestment_matrix(past, weight_by_amount=True)
    assert winvestors == investors, "weighted and unweighted graphs must share an index"
    strength = np.asarray(wadj.sum(axis=1)).ravel()

    amt = pd.to_numeric(past["raised_amount_usd"], errors="coerce")
    own = (
        past.assign(log_amt=np.log1p(amt.where(amt > 0)))
        .groupby("investor_permalink")["log_amt"]
        .median()
    )

    out = pd.DataFrame(
        {
            "investor_permalink": investors,
            "degree": degree,
            "eigen_centrality": eigen,
            "weighted_strength": strength,
        }
    )
    out["prior_median_log_amount"] = out["investor_permalink"].map(own).fillna(0.0)
    return out[cols]


def first_round_investor_position(cohort: pd.DataFrame) -> pd.DataFrame:
    """For each company, the network position of its best-connected first-round investor.

    Scored against the graph as of the company's own first-round year, so no
    company is ever evaluated using information from its own round or later.
    """
    edges = investor_edges()
    first = cohort[["company_id", "first_round_date", "first_round_year"]].dropna(
        subset=["first_round_date", "first_round_year"]
    )
    joined = edges.merge(
        first.rename(columns={"company_id": "company_permalink"}),
        on="company_permalink",
        how="inner",
    )
    joined = joined[joined["funded_at"] == joined["first_round_date"]]

    out = []
    measures = ("degree", "eigen_centrality", "weighted_strength", "prior_median_log_amount")
    for year, grp in joined.groupby("first_round_year"):
        cent = centrality_as_of(int(year))
        merged = grp.merge(cent, on="investor_permalink", how="left")
        for col in measures:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
        agg = (
            merged.groupby("company_permalink")
            .agg(
                max_investor_degree=("degree", "max"),
                max_investor_eigen=("eigen_centrality", "max"),
                max_investor_strength=("weighted_strength", "max"),
                max_investor_prior_cheque=("prior_median_log_amount", "max"),
                mean_investor_degree=("degree", "mean"),
                n_investors_first_round=("investor_permalink", "nunique"),
            )
            .reset_index()
        )
        out.append(agg)

    if not out:
        return pd.DataFrame(
            columns=[
                "company_id",
                "max_investor_degree",
                "max_investor_eigen",
                "max_investor_strength",
                "max_investor_prior_cheque",
                "mean_investor_degree",
                "n_investors_first_round",
            ]
        )
    return pd.concat(out, ignore_index=True).rename(columns={"company_permalink": "company_id"})
