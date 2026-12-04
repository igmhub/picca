"""Projected leading-term validation independent of the deferred Wick terms."""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from picca.tests.wick.brute_force_references import auto_pairs, direct_bin, normalize
from picca.tests.wick.synthetic_catalogues import example
from picca.wick import (
    AUTO_TERMS,
    CROSS_TERMS,
    Binning,
    auto_covariance,
    cross_covariance,
    projection_matrix,
)


def test_projected_leading_terms():
    """Validate auto T1–T3 and cross T1–T4 with direct projected pixel sums."""
    forests, quasars, raw_covariance, offsets = example()
    blocks = []
    for f, forest in enumerate(forests):
        raw = raw_covariance[offsets[f] : offsets[f + 1], offsets[f] : offsets[f + 1]]
        projection = projection_matrix(forest.log_lambda, forest.weight, order=0)
        blocks.append(projection @ raw @ projection.T)

    def covariance(first, second):
        """Return a projected intraforest block and reject interforest requests."""
        assert first == second
        return blocks[first]

    grid = Binning([0, 5, 15, 50], [0, 3, 10, 20])
    pairs = auto_pairs(forests, offsets, grid)
    weights = np.zeros(grid.size)
    expected = {name: np.zeros((grid.size, grid.size)) for name in AUTO_TERMS}
    for *_, bin_id, weight in pairs:
        weights[bin_id] += weight
    for left, right in product(pairs, repeat=2):
        i, j, f, g, bin1, weight1 = left
        k, l, h, m, bin2, weight2 = right
        if (f, g) != (h, m):
            continue
        term = "T1" if i == k and j == l else ("T2" if i == k or j == l else "T3")
        expected[term][bin1, bin2] += (
            weight1
            * weight2
            * blocks[f][i - offsets[f], k - offsets[f]]
            * blocks[g][j - offsets[g], l - offsets[g]]
        )
    expected = normalize(expected, weights)
    actual = auto_covariance(forests, covariance, grid)
    for term in AUTO_TERMS:
        assert_allclose(actual["terms"][term], expected[term], rtol=2e-12, atol=1e-13)
        single = auto_covariance(forests, covariance, grid, (term,))
        assert_allclose(single["covariance"], expected[term], rtol=2e-12, atol=1e-13)

    grid = Binning([-50, -5, 5, 50], [0, 3, 10, 20], folded=False)
    pairs = []
    weights = np.zeros(grid.size)
    for f, forest in enumerate(forests):
        for quasar in quasars:
            if forest.targetid == quasar.targetid:
                continue
            for i, distance in enumerate(forest.distance):
                bin_id = direct_bin(forest, quasar, distance, quasar.distance, grid)
                if bin_id >= 0:
                    weight = forest.weight[i] * quasar.weight
                    pairs.append((f, i, quasar.targetid, bin_id, weight))
                    weights[bin_id] += weight
    expected = {name: np.zeros((grid.size, grid.size)) for name in CROSS_TERMS}
    for left, right in product(pairs, repeat=2):
        f, i, q, bin1, weight1 = left
        g, j, r, bin2, weight2 = right
        if f != g:
            continue
        term = ("T1" if i == j else "T2") if q == r else ("T3" if i == j else "T4")
        expected[term][bin1, bin2] += weight1 * weight2 * blocks[f][i, j]
    expected = normalize(expected, weights)
    actual = cross_covariance(forests, quasars, covariance, grid)
    for term in CROSS_TERMS:
        assert_allclose(actual["terms"][term], expected[term], rtol=2e-12, atol=1e-13)
        single = cross_covariance(forests, quasars, covariance, grid, (term,))
        assert_allclose(single["covariance"], expected[term], rtol=2e-12, atol=1e-13)
