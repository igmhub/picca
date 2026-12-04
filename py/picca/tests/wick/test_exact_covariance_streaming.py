"""Streaming of the estimator graph and MPI ownership in the exact auto covariance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import (
    Binning,
    Forest,
    SkyNeighbours,
    auto_covariance,
    projection_matrix,
)
from picca.wick.estimator_geometry import estimator_edges


def sample():
    """Construct three projected forests with exactly two allowed pair edges.

    Returns
    -------
    forests, blocks, binning : tuple
        Sightline geometry, projected within-forest covariances, and bin grid.
    """
    forests = [
        Forest(
            i,
            ra,
            0.0,
            np.array([1000.0, 1004.0, 1008.0]),
            np.array([1000.0, 1004.0, 1008.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([3.5, 3.51, 3.52]),
        )
        for i, ra in enumerate([0.0, 0.01, -0.01])
    ]
    blocks = []
    for forest in forests:
        projection = projection_matrix(forest.log_lambda, forest.weight, order=1)
        blocks.append(projection @ np.diag([0.5, 0.8, 1.2]) @ projection.T)
    return forests, blocks, Binning([0, 5, 20], [0, 5, 15])


def test_contracts_before_consuming_next_pair():
    """Contract the first pair before requesting the next generator element."""
    forests, blocks, grid = sample()
    calls = []

    def covariance(first, second):
        """Return a same-forest block and record its use by a contraction."""
        assert first == second
        calls.append(first)
        return blocks[first]

    def pairs():
        """Yield candidate pairs, requiring contraction between successive yields."""
        yield 0, 1
        assert calls, "The estimator graph was consumed before any contraction"
        yield 0, 2

    expected = auto_covariance(forests, covariance, grid)
    calls.clear()
    actual = auto_covariance(forests, covariance, grid, neighbours=pairs())
    assert_allclose(actual["weights"], expected["weights"], rtol=1e-13, atol=1e-13)
    for term in actual["terms"]:
        assert_allclose(
            actual["terms"][term], expected["terms"][term], rtol=2e-12, atol=1e-13
        )


@pytest.mark.parametrize("mode", ["all_pairs", "sky_index", "explicit"])
def test_owned_geometry(mode):
    """Partition populated pair geometry exactly once, including idle ranks."""
    forests, _, grid = sample()
    neighbours = {
        "all_pairs": None,
        "sky_index": SkyNeighbours(forests, 15.0),
        "explicit": [(0, 1), (0, 2), (1, 2)],
    }[mode]
    ownership = []
    for rank in range(4):
        ownership.extend(
            (edge.first, edge.second)
            for edge in estimator_edges(forests, grid, neighbours, rank=rank, size=4)
        )
    assert sorted(ownership) == [(0, 1), (0, 2)]


@pytest.mark.parametrize(
    "pairs, message",
    [([(0, 1), (0, 1)], "Duplicate neighbour edge"),
     ([(0, 1), (0, 3)], "Neighbour edges must have")],
)
def test_invalid_candidates_on_idle_rank(pairs, message):
    """Reject invalid candidates even when this rank owns neither candidate.

    Parameters
    ----------
    pairs : list of tuple of int
        A valid candidate followed by a duplicate or out-of-range candidate.
    message : str
        Expected validation error before the MPI ownership filter.
    """
    forests, _, grid = sample()
    with pytest.raises(ValueError, match=message):
        list(estimator_edges(forests, grid, pairs, rank=3, size=4))
