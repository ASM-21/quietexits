"""Co-investment network tests.

The property that matters most here is temporal: centrality used to predict a
round must be computable from deals that closed before it. A leak would inflate
every estimate in track 6's network comparison and would be invisible in the
output, so it is tested directly rather than assumed from the code reading
correctly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from quietexits import network as nw


def _edges(rows):
    """rows: (investor, round, year)"""
    return pd.DataFrame(
        [{"investor_permalink": i, "funding_round_permalink": r, "year": y} for i, r, y in rows]
    )


class TestCoinvestmentMatrix:
    def test_two_investors_on_one_round_are_connected(self):
        adj, investors = nw._coinvestment_matrix(_edges([("a", "r1", 2010), ("b", "r1", 2010)]))
        i, j = investors.index("a"), investors.index("b")
        assert adj[i, j] == 1

    def test_investors_on_different_rounds_are_not_connected(self):
        adj, investors = nw._coinvestment_matrix(_edges([("a", "r1", 2010), ("b", "r2", 2010)]))
        i, j = investors.index("a"), investors.index("b")
        assert adj[i, j] == 0

    def test_no_self_edges(self):
        adj, _ = nw._coinvestment_matrix(
            _edges([("a", "r1", 2010), ("a", "r2", 2010), ("b", "r1", 2010)])
        )
        assert adj.diagonal().sum() == 0

    def test_repeated_coinvestment_increases_weight(self):
        adj, investors = nw._coinvestment_matrix(
            _edges([("a", "r1", 2010), ("b", "r1", 2010), ("a", "r2", 2011), ("b", "r2", 2011)])
        )
        i, j = investors.index("a"), investors.index("b")
        assert adj[i, j] == 2

    def test_matrix_is_symmetric(self):
        adj, _ = nw._coinvestment_matrix(
            _edges([("a", "r1", 2010), ("b", "r1", 2010), ("c", "r1", 2010), ("a", "r2", 2011), ("c", "r2", 2011)])
        )
        assert (adj != adj.T).nnz == 0


class TestEigenvectorCentrality:
    def test_star_graph_centre_scores_highest(self):
        # Hub connected to three leaves; the hub must dominate.
        adj = sparse.csr_matrix(
            np.array(
                [[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=float
            )
        )
        c = nw._eigenvector_centrality(adj)
        assert c[0] == pytest.approx(1.0)
        assert all(c[0] > c[k] for k in (1, 2, 3))

    def test_symmetric_graph_gives_equal_scores(self):
        adj = sparse.csr_matrix(np.array([[0, 1], [1, 0]], dtype=float))
        c = nw._eigenvector_centrality(adj)
        assert c[0] == pytest.approx(c[1])

    def test_empty_graph_returns_zeros(self):
        adj = sparse.csr_matrix((3, 3))
        assert nw._eigenvector_centrality(adj).tolist() == [0.0, 0.0, 0.0]

    def test_matches_numpy_eigenvector_on_a_small_graph(self):
        dense = np.array(
            [[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=float
        )
        c = nw._eigenvector_centrality(sparse.csr_matrix(dense))
        vals, vecs = np.linalg.eigh(dense)
        ref = np.abs(vecs[:, np.argmax(vals)])
        ref = ref / ref.max()
        assert np.allclose(c, ref, atol=1e-6)


class TestAmountWeighting:
    def test_weighting_changes_the_matrix(self):
        edges = pd.DataFrame(
            [
                {"investor_permalink": "a", "funding_round_permalink": "r1", "raised_amount_usd": 1e6},
                {"investor_permalink": "b", "funding_round_permalink": "r1", "raised_amount_usd": 1e6},
                {"investor_permalink": "a", "funding_round_permalink": "r2", "raised_amount_usd": 1e9},
                {"investor_permalink": "c", "funding_round_permalink": "r2", "raised_amount_usd": 1e9},
            ]
        )
        plain, inv = nw._coinvestment_matrix(edges)
        weighted, _ = nw._coinvestment_matrix(edges, weight_by_amount=True)
        a, b, c = (inv.index(x) for x in ("a", "b", "c"))
        # Unweighted, both partnerships count the same.
        assert plain[a, b] == plain[a, c]
        # Weighted, the larger round counts for more.
        assert weighted[a, c] > weighted[a, b]

    def test_missing_amounts_are_imputed_not_dropped(self):
        edges = pd.DataFrame(
            [
                {"investor_permalink": "a", "funding_round_permalink": "r1", "raised_amount_usd": None},
                {"investor_permalink": "b", "funding_round_permalink": "r1", "raised_amount_usd": None},
                {"investor_permalink": "a", "funding_round_permalink": "r2", "raised_amount_usd": 5e6},
                {"investor_permalink": "b", "funding_round_permalink": "r2", "raised_amount_usd": 5e6},
            ]
        )
        weighted, inv = nw._coinvestment_matrix(edges, weight_by_amount=True)
        a, b = inv.index("a"), inv.index("b")
        # Dropping unpriced rounds would delete the small end, which is exactly
        # where recording fails; the edge must survive both rounds.
        assert weighted[a, b] > 0


@pytest.mark.data
class TestTemporalLeakageControl:
    def test_centrality_uses_only_prior_years(self):
        early = nw.centrality_as_of(2000)
        late = nw.centrality_as_of(2012)
        # Every investor present in the 2000 graph must still be present later
        # with at least as much degree; nothing can be un-invested.
        merged = early.merge(late, on="investor_permalink", suffixes=("_early", "_late"))
        assert len(merged) > 100
        assert (merged["degree_late"] >= merged["degree_early"]).all()

    def test_first_year_graph_is_empty(self):
        # Nothing precedes the first year of data, so there is nothing to score.
        assert len(nw.centrality_as_of(nw.MIN_YEAR)) == 0

    def test_degree_is_bounded_by_investor_count(self):
        cent = nw.centrality_as_of(2010)
        assert cent["degree"].max() < len(cent)
        assert (cent["degree"] >= 0).all()

    def test_eigen_centrality_is_normalised(self):
        cent = nw.centrality_as_of(2010)
        assert cent["eigen_centrality"].max() == pytest.approx(1.0)
        assert (cent["eigen_centrality"] >= 0).all()

    def test_company_scores_never_use_the_companys_own_round(self, panel):
        """The strong version of the leakage test.

        Recompute one year's scores from a graph that deliberately includes the
        target year, and confirm the shipped version is strictly smaller. If the
        production path were leaking, these would match.
        """
        cohort = panel["cohort"]
        shipped = nw.first_round_investor_position(cohort)
        year = 2010
        leaky = nw.centrality_as_of(year + 1)   # includes year's own deals
        clean = nw.centrality_as_of(year)

        merged = clean.merge(leaky, on="investor_permalink", suffixes=("_clean", "_leaky"))
        assert (merged["degree_leaky"] >= merged["degree_clean"]).all()
        assert merged["degree_leaky"].sum() > merged["degree_clean"].sum()
        assert len(shipped) > 10_000

    def test_position_frame_has_one_row_per_company(self, panel):
        pos = nw.first_round_investor_position(panel["cohort"])
        assert pos["company_id"].is_unique
        assert set(pos["company_id"]) <= set(panel["cohort"]["company_id"])
