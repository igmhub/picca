"""Cross-Wick contractions restricted to occupied covariance bins."""

import tracemalloc

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick.exact_covariance import contract_same_quasar


@pytest.mark.parametrize("diagonal", [False, True])
def test_occupied_bin_contraction(diagonal):
    """Match pixel sums without allocating another full bin-by-bin matrix."""
    bins = np.array([2, 800, 2])
    pixels = np.arange(3)
    weights = np.array([1.0, 2.0, 3.0])
    block = np.array([[3.0, 0.2, 0.1], [0.2, 2.0, -0.4], [0.1, -0.4, 4.0]])
    objects = bins, pixels, weights
    actual = np.full((1000, 1000), 0.25)
    expected = actual.copy()
    for i in range(3):
        for j in range(3):
            if not diagonal or i == j:
                expected[bins[i], bins[j]] += weights[i] * weights[j] * block[i, j]
    # Compilation/cache-loading allocations are not contraction scratch memory.
    contract_same_quasar(objects, objects, block, 1000, diagonal=diagonal)
    tracemalloc.start()
    try:
        result = contract_same_quasar(
            objects, objects, block, 1000, diagonal=diagonal, out=actual
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result is actual
    # A full temporary would need 8 MB; compiled accumulation avoids that array.
    assert peak < 1_000_000
    assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
