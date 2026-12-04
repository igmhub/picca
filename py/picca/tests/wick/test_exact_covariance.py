"""Exact leading Wick terms against independent brute-force sums and identities.

The synthetic covariance is block diagonal in the forests (independent forests), so
the leading terms are the complete Gaussian covariance of the estimators. The tests
compare them with (i) sums over independently classified pixel-pair quartets, (ii) the
trace identity Cov(N_A, N_B) = 2 tr(M_A S M_B S) of quadratic forms, (iii) the linear
identity D S D^T of the cross-correlation, and (iv) Gaussian realizations. Tolerances
allow for round-off only, except the Monte Carlo comparison (3.5% for 60000 draws).
"""

from itertools import combinations, product

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.tests.wick.synthetic_catalogues import example, provider
from picca.wick import (
    AUTO_TERMS,
    CROSS_TERMS,
    Binning,
    Forest,
    auto_covariance,
    cross_covariance,
    projection_matrix,
)


def direct_bin(first, second, first_distance, second_distance, grid):
    """Return the separation bin of one pixel pair from sky vectors and interval scans.

    Parameters
    ----------
    first, second : Forest or Quasar
        Objects with ra and dec in radians.
    first_distance, second_distance : float
        Comoving distances of the two pixels, in h^-1 Mpc.
    grid : Binning
        Separation grid.

    Returns
    -------
    int
        Flattened bin index, or -1 outside the grid.
    """
    vector1 = np.array(
        [
            np.cos(first.dec) * np.cos(first.ra),
            np.cos(first.dec) * np.sin(first.ra),
            np.sin(first.dec),
        ]
    )
    vector2 = np.array(
        [
            np.cos(second.dec) * np.cos(second.ra),
            np.cos(second.dec) * np.sin(second.ra),
            np.sin(second.dec),
        ]
    )
    angle = np.arccos(np.clip(vector1 @ vector2, -1, 1))
    parallel = (first_distance - second_distance) * np.cos(angle / 2)
    if grid.folded:
        parallel = abs(parallel)
    transverse = (first_distance + second_distance) * np.sin(angle / 2)
    for radial in range(len(grid.parallel_edges) - 1):
        for angular in range(len(grid.transverse_edges) - 1):
            if (
                grid.parallel_edges[radial] <= parallel < grid.parallel_edges[radial + 1]
                and grid.transverse_edges[angular]
                <= transverse
                < grid.transverse_edges[angular + 1]
            ):
                return radial * (len(grid.transverse_edges) - 1) + angular
    return -1


def auto_pairs(forests, offsets, grid):
    """Enumerate the measured pixel pairs of the autocorrelation independently.

    Returns
    -------
    pairs : list of tuple
        (global pixel i, global pixel j, forest f, forest g, bin, weight w_i w_j)
        for every pixel pair of every forest pair f < g inside the grid.
    """
    pairs = []
    for first, second in combinations(range(len(forests)), 2):
        for pixel1, pixel2 in product(
            range(len(forests[first].weight)), range(len(forests[second].weight))
        ):
            bin_id = direct_bin(
                forests[first],
                forests[second],
                forests[first].distance[pixel1],
                forests[second].distance[pixel2],
                grid,
            )
            if bin_id >= 0:
                pairs.append(
                    (
                        offsets[first] + pixel1,
                        offsets[second] + pixel2,
                        first,
                        second,
                        bin_id,
                        forests[first].weight[pixel1] * forests[second].weight[pixel2],
                    )
                )
    return pairs


def normalize(terms, weights):
    """Normalize reference sums by W_A W_B; empty-bin rows and columns are NaN."""
    denominator = np.outer(weights, weights)
    return {
        name: np.divide(
            value, denominator, out=np.full_like(value, np.nan), where=denominator > 0
        )
        for name, value in terms.items()
    }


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


def test_projection_and_gaussian_draws():
    """Projected auto and cross covariances against Gaussian realizations."""
    forests, quasars, covariance, offsets = example()
    projection = np.zeros_like(covariance)
    for index, forest in enumerate(forests):
        block = projection_matrix(forest.log_lambda, forest.weight, order=0)
        assert_allclose(block @ block, block, atol=1e-14)
        assert_allclose(forest.weight @ block, 0, atol=1e-14)
        projection[offsets[index] : offsets[index + 1], offsets[index] : offsets[index + 1]] = block
    projected = projection @ covariance @ projection.T

    grid = Binning([0, 12], [0, 20])
    result = auto_covariance(forests, provider(projected, offsets), grid, AUTO_TERMS)
    pairs = auto_pairs(forests, offsets, grid)
    rng = np.random.default_rng(72)
    samples = (
        rng.normal(size=(60000, len(covariance))) @ np.linalg.cholesky(covariance).T
    ) @ projection.T
    estimates = sum(weight * samples[:, i] * samples[:, j] for i, j, _, _, _, weight in pairs)
    estimates /= sum(pair[-1] for pair in pairs)
    assert_allclose(np.var(estimates, ddof=1), result["covariance"][0, 0], rtol=0.035)

    cross_grid = Binning([-50, 50], [0, 20], folded=False)
    cross = cross_covariance(
        forests, quasars, provider(projected, offsets), cross_grid, CROSS_TERMS
    )
    design = np.zeros(len(covariance))
    for f, forest in enumerate(forests):
        for quasar in quasars:
            if forest.targetid != quasar.targetid:
                design[offsets[f] : offsets[f + 1]] += forest.weight * quasar.weight
    empirical = np.var(samples @ design / design.sum(), ddof=1)
    # This all-pixel bin is annihilated by the weighted constant projection.
    assert abs(empirical - cross["covariance"][0, 0]) < 1e-13
    slope = projection_matrix(forests[0].log_lambda, forests[0].weight)
    assert_allclose(slope @ np.column_stack([np.ones(3), forests[0].log_lambda]), 0, atol=1e-13)


def test_validation_and_boundaries():
    """Unsupported inputs, unavailable bins and exact half-open bin edges."""
    forests, quasars, covariance, offsets = example()
    grid = Binning([0, 5, 10], [0, 5, 10])
    assert_allclose(grid.indices([0, 5, 10, -5], [0, 5, 0, 5]), [0, 3, -1, 3])
    for terms in [("T4",), ("E1",), (), ("T1", "T1")]:
        with pytest.raises(ValueError):
            auto_covariance(forests, provider(covariance, offsets), grid, terms)
    with pytest.raises(ValueError):
        cross_covariance(forests, quasars, provider(covariance, offsets), grid, ("T5",))
    # A folded grid is rejected by the cross-correlation.
    with pytest.raises(ValueError):
        cross_covariance(forests, quasars, provider(covariance, offsets), grid)
    with pytest.raises(ValueError):
        projection_matrix([3, 3], [1, 1])
    with pytest.raises(MemoryError):
        auto_covariance(forests, provider(covariance, offsets), grid, memory_limit_mb=0)
    with pytest.raises(ValueError):
        auto_covariance(forests, lambda f, g: np.zeros((1, 1)), grid)
    empty = auto_covariance(forests[:1], provider(covariance, offsets), grid)
    assert np.isnan(empty["covariance"]).all()


def test_neighbours_and_wrap():
    """Explicit complete neighbour graphs and invariance under an RA wrap."""
    forests, _, covariance, offsets = example()
    grid = Binning([0, 50], [0, 20])
    reference = auto_covariance(forests, provider(covariance, offsets), grid)
    wrapped = [
        Forest(
            f.targetid,
            f.ra + 2 * np.pi,
            f.dec,
            f.distance,
            f.transverse_distance,
            f.weight,
            f.log_lambda,
        )
        for f in forests
    ]
    actual = auto_covariance(
        wrapped,
        provider(covariance, offsets),
        grid,
        neighbours=list(combinations(range(4), 2)),
    )
    assert_allclose(actual["covariance"], reference["covariance"])
