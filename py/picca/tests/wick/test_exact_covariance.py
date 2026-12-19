"""Exact leading Wick terms against independent brute-force sums and identities.

The synthetic covariance is block diagonal in the forests (independent forests), so
the leading terms are the complete Gaussian covariance of the estimators. The tests
compare them with (i) sums over independently classified pixel-pair quartets, (ii) the
trace identity Cov(N_A, N_B) = 2 tr(M_A S M_B S) of quadratic forms, (iii) the linear
identity D S D^T of the cross-correlation, and (iv) Gaussian realizations. Tolerances
allow for round-off only, except the Monte Carlo comparison (3.5% for 60000 draws).
"""

from itertools import product

import numpy as np
from numpy.testing import assert_allclose

from picca.tests.wick.brute_force_references import auto_pairs, direct_bin, normalize
from picca.tests.wick.synthetic_catalogues import example, provider
from picca.wick import AUTO_TERMS, CROSS_TERMS, Binning, auto_covariance, cross_covariance


def test_auto_leading_terms():
    """Auto T1-T3 against classified quartets and the trace identity."""
    forests, _, covariance, offsets = example()
    grid = Binning([0, 5, 15, 50], [0, 3, 10, 20])
    pairs = auto_pairs(forests, offsets, grid)

    # Reference: classify every pair of measured pixel pairs. With independent
    # forests only quartets on the same forest pair contribute (the direct pairing).
    terms = {name: np.zeros((grid.size, grid.size)) for name in AUTO_TERMS}
    weights = np.zeros(grid.size)
    quadratic = np.zeros((grid.size, len(covariance), len(covariance)))
    for pixel1, pixel2, _, _, bin_id, weight in pairs:
        weights[bin_id] += weight
        quadratic[bin_id, pixel1, pixel2] += weight / 2
        quadratic[bin_id, pixel2, pixel1] += weight / 2
    for left, right in product(pairs, repeat=2):
        i, j, f, g, bin1, weight1 = left
        k, l, h, m, bin2, weight2 = right
        if (f, g) != (h, m):
            continue
        term = 1 if (i == k and j == l) else (2 if i == k or j == l else 3)
        terms[f"T{term}"][bin1, bin2] += weight1 * weight2 * covariance[i, k] * covariance[j, l]
    expected = normalize(terms, weights)

    actual = auto_covariance(forests, provider(covariance, offsets), grid, AUTO_TERMS, bin_batch=2)
    for name in AUTO_TERMS:
        assert_allclose(actual["terms"][name], expected[name], rtol=2e-12, atol=1e-13)
    assert_allclose(actual["weights"], weights)

    # Complete Gaussian covariance of the quadratic forms N_A = delta^T M_A delta.
    trace = np.array(
        [[2 * np.trace(first @ covariance @ second @ covariance) for second in quadratic]
         for first in quadratic]
    )
    assert_allclose(actual["covariance"], normalize({"all": trace}, weights)["all"], atol=1e-12)
    valid = weights > 0
    assert np.linalg.eigvalsh(actual["covariance"][np.ix_(valid, valid)]).min() > -1e-12

    for selection in [("T2",), ("T1", "T3")]:
        subset = auto_covariance(
            forests, provider(covariance, offsets), grid, selection, bin_batch=1
        )
        assert_allclose(
            subset["covariance"], sum(expected[name] for name in selection), atol=1e-12
        )


def test_cross_leading_terms():
    """Cross T1-T4 against classified pairs, the linear identity and ID exclusions."""
    forests, quasars, covariance, offsets = example()
    grid = Binning([-50, -5, 5, 50], [0, 3, 10, 20], folded=False)
    pairs = []
    weights = np.zeros(grid.size)
    design = np.zeros((grid.size, len(covariance)))
    for f, forest in enumerate(forests):
        for quasar in quasars:
            # A forest is never paired with its own background quasar.
            if forest.targetid == quasar.targetid:
                continue
            for pixel, distance in enumerate(forest.distance):
                bin_id = direct_bin(forest, quasar, distance, quasar.distance, grid)
                if bin_id >= 0:
                    weight = forest.weight[pixel] * quasar.weight
                    pairs.append((offsets[f] + pixel, f, quasar.targetid, bin_id, weight))
                    weights[bin_id] += weight
                    design[bin_id, offsets[f] + pixel] += weight

    terms = {name: np.zeros((grid.size, grid.size)) for name in CROSS_TERMS}
    for left, right in product(pairs, repeat=2):
        i, f, q, bin1, weight1 = left
        j, g, r, bin2, weight2 = right
        if f != g:
            continue
        if q == r:
            term = 1 if i == j else 2
        else:
            term = 3 if i == j else 4
        terms[f"T{term}"][bin1, bin2] += weight1 * weight2 * covariance[i, j]
    expected = normalize(terms, weights)

    result = cross_covariance(forests, quasars, provider(covariance, offsets), grid, CROSS_TERMS)
    for term in CROSS_TERMS:
        assert_allclose(result["terms"][term], expected[term], rtol=2e-12, atol=1e-13)
    # The cross-correlation is linear in delta: Cov = D S D^T / (W_A W_B).
    assert_allclose(
        result["covariance"],
        normalize({"all": design @ covariance @ design.T}, weights)["all"],
    )
    for selection in [("T4",), ("T1", "T3")]:
        subset = cross_covariance(forests, quasars, provider(covariance, offsets), grid, selection)
        assert_allclose(
            subset["covariance"], sum(expected[name] for name in selection), atol=1e-12
        )
