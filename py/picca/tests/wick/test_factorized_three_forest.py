"""Tests of the factorized 3-forest Wick term (picca.wick.factorized_three_forest)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Binning, Forest, SkyNeighbours
from picca.wick.factorized_auto import PixelGrid, ThetaGrid, WeightModel
from picca.wick.factorized_three_forest import (
    MeasuredXi,
    RingAverage,
    exact_three_forest_numerator,
    factorized_three_forest_numerator,
    neighbour_moments,
    three_forest_kernel,
)

from .test_factorized_auto import LYA, ORIGIN, STEP, distances, shape, pixel_table

SPACING = 1e-3  # lattice spacing of the synthetic forests, radians


def test_kernel_matches_naive_sum():
    rng = np.random.default_rng(1)
    n_i, n_j, n_l, n_bin = 7, 9, 8, 6
    bins_a = rng.integers(-1, n_bin, size=(n_i, n_j))
    bins_b = rng.integers(-1, n_bin, size=(n_i, n_l))
    weights_a = rng.uniform(0.5, 2, size=(n_i, n_j))
    weights_b = rng.uniform(0.5, 2, size=(n_i, n_l))
    root = rng.normal(size=(n_i, n_i))
    block = root @ root.T
    cross = rng.normal(size=(n_j, n_l))

    expected = np.zeros((n_bin, n_bin))
    for i in range(n_i):
        for j in range(n_j):
            if bins_a[i, j] < 0:
                continue
            for k in range(n_i):
                for l in range(n_l):
                    if bins_b[k, l] < 0:
                        continue
                    expected[bins_a[i, j], bins_b[k, l]] += (
                        weights_a[i, j] * block[i, k] * weights_b[k, l] * cross[j, l])
    for chunk in (64.0, 1e-6):  # one chunk of right bins, and one bin per chunk
        active_a, active_b, kernel = three_forest_kernel(bins_a, weights_a, bins_b, weights_b,
                                                         block, cross, chunk_memory_mb=chunk)
        result = np.zeros((n_bin, n_bin))
        result[np.ix_(active_a, active_b)] = kernel
        assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def toy_xi(gamma=0.0, transverse_dependence=True):
    """10 x 10 bins of 10 h^-1 Mpc; ξ falls with r∥ (and with r⊥ if requested)."""
    r_par = (np.arange(10) + 0.5) * 10
    r_perp = (np.arange(10) + 0.5) * 10
    table = np.exp(-r_par[:, None] / 30) * (np.exp(-r_perp[None, :] / 40)
                                             if transverse_dependence else np.ones((1, 10)))
    return MeasuredXi(table, 100.0, 100.0, gamma)


def test_ring_average():
    xi = toy_xi()
    ring = RingAverage(xi, ring_max=60.0, ring_step=1.0, phi_resolution=0.05)
    # One ring of radius 0: ξ at the other radius
    for r_par, b in [(5.0, 20.0), (23.0, 37.5)]:
        assert ring(r_par, 0.0, b) == pytest.approx(xi(r_par, b, 0.0), rel=1e-9)
    # General case against a direct average over φ
    phi = (np.arange(20000) + 0.5) * np.pi / 20000
    for r_par, a, b in [(15.0, 20.0, 30.0), (42.0, 33.0, 33.0)]:
        direct = np.mean(xi(r_par, np.sqrt(a**2 + b**2 - 2 * a * b * np.cos(phi)), 0.0))
        assert ring(r_par, a, b) == pytest.approx(direct, rel=2e-3)
    # Constant in r⊥: the average is ξ(r∥) whatever the radii
    flat = toy_xi(transverse_dependence=False)
    flat_ring = RingAverage(flat, ring_max=40.0, ring_step=1.0)
    assert flat_ring(25.0, 12.3, 30.7) == pytest.approx(flat(25.0, 1.0, 0.0), rel=1e-12)


def lattice_forest(index, ix, iy, amplitude, first=0, last=40):
    """Forest at lattice position (ix, iy) on the common grid pixels first..last."""
    grid = np.arange(first, last + 1)
    lam = ORIGIN + STEP * grid
    z = lam / LYA - 1
    r, d = distances(z)
    return Forest(index, ix * SPACING, iy * SPACING, r, d, amplitude * shape(lam),
                  np.log10(lam), z_qso=2.5)


def lattice(n_side=4):
    """n_side² identical forests on a square lattice with alternating amplitudes."""
    forests = []
    for ix in range(n_side):
        for iy in range(n_side):
            index = len(forests)
            forests.append(lattice_forest(index, ix, iy, 0.5 + (index % 3) * 0.5))
    return forests


def centred_grid(forests):
    """θ grid whose bin centres are exactly the separations of the lattice."""
    from picca.wick.factorized_auto import _angles

    ra = np.array([f.ra for f in forests])
    dec = np.array([f.dec for f in forests])
    angles = np.unique(np.concatenate([_angles(f, ra, dec) for f in forests]))
    angles = angles[angles > 1e-9]
    angles = angles[np.concatenate([[True], np.diff(angles) > 1e-12])]  # round-off copies
    half = 0.25 * min(np.diff(angles).min(), angles[0])
    # One narrow bin centred on every separation, empty bins in between
    edges = np.concatenate([[0.0], np.ravel(np.column_stack([angles - half, angles + half]))])
    grid = ThetaGrid(edges)
    assert_allclose(grid.centres[grid.index(angles)], angles, rtol=1e-6)
    return grid


def test_neighbour_moments_match_triple_count():
    forests = lattice(3)
    amplitudes = np.array([0.5 + (i % 3) * 0.5 for i in range(len(forests))])
    labels = np.array([i % 2 for i in range(len(forests))])
    central = np.linspace(1, 2, len(forests))
    grid = ThetaGrid(np.linspace(0, 4 * SPACING, 9))
    neighbours = SkyNeighbours(forests, 1000.0)
    moments, n_triples = neighbour_moments(forests, labels, central, amplitudes, grid,
                                           neighbours, 2)
    from picca.wick.factorized_auto import _angles

    ra = np.array([f.ra for f in forests])
    dec = np.array([f.dec for f in forests])
    expected = np.zeros_like(moments)
    count = 0
    for c, forest in enumerate(forests):
        theta = grid.index(_angles(forest, ra, dec))
        for a in range(len(forests)):
            for b in range(len(forests)):
                if len({a, b, c}) < 3 or theta[a] < 0 or theta[b] < 0:
                    continue
                expected[labels[c], theta[a], theta[b]] += central[c] * amplitudes[a] * amplitudes[b]
                count += 1
    assert_allclose(moments, expected, rtol=1e-12)
    assert n_triples == count


@pytest.mark.parametrize("gamma", [0.0, 3.8])
def test_exact_when_xi_has_no_transverse_dependence(gamma):
    """Identical forests, θ at the bin centres, ξ(r∥) only: the factorization is exact."""
    forests = lattice(4)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(gamma, transverse_dependence=False)
    neighbours = SkyNeighbours(forests, 40.0)
    xi1d_forests = pixel_table(forests)
    exact = exact_three_forest_numerator(forests, lambda i: xi1d_forests(i, i), xi, binning,
                                         LYA, neighbours)
    assert np.abs(exact).max() > 0

    grid = PixelGrid.from_forests(forests)
    weight_model = WeightModel(forests, grid)
    factorized, diagnostics = factorized_three_forest_numerator(
        forests, orders, pixel_table(), xi, binning, distances, LYA, neighbours=neighbours,
        grid=grid, weight_model=weight_model, theta_grid=centred_grid(forests),
        ring_step=0.5)
    assert diagnostics["n_classes"] == 1
    # Only difference: the factorized X omits the cos(s/2) factor of r∥ between the two
    # neighbours (s < 0.3 deg here, relative effect ~1e-6); without it they agree to 1e-12.
    assert_allclose(factorized, exact, rtol=0, atol=1e-6 * np.abs(exact).max())


def masked_lattice(n_side, missing):
    """lattice(n_side) without the grid pixels ``missing`` in every forest."""
    forests = []
    for forest in lattice(n_side):
        keep = ~np.isin(np.arange(len(forest.weight)), missing)
        forests.append(Forest(forest.targetid, forest.ra, forest.dec,
                              forest.distance[keep], forest.transverse_distance[keep],
                              forest.weight[keep], forest.log_lambda[keep],
                              z_qso=forest.z_qso))
    return forests


@pytest.mark.parametrize("gamma", [0.0, 3.8])
def test_mean_coverage_exact_with_common_masks(gamma):
    """Identical masked forests, ξ(r∥) only: the mean coverage is exact."""
    missing = (12, 13, 14, 30)
    forests = masked_lattice(4, missing)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(gamma, transverse_dependence=False)
    neighbours = SkyNeighbours(forests, 40.0)
    table = pixel_table()
    blocks = pixel_table(forests)
    exact = exact_three_forest_numerator(forests, lambda i: blocks(i, i), xi, binning, LYA,
                                         neighbours)
    grid = PixelGrid.from_forests(forests)
    numerator, diagnostics = factorized_three_forest_numerator(
        forests, orders, table, xi, binning, distances, LYA, neighbours=neighbours,
        grid=grid, weight_model=WeightModel(forests, grid),
        theta_grid=centred_grid(forests), ring_step=0.5)
    assert diagnostics["n_classes"] == 1
    # cos(s/2) of r∥ omitted, as test_exact_when_xi_has_no_transverse_dependence
    assert_allclose(numerator, exact, rtol=0, atol=1e-6 * np.abs(exact).max())


def test_mean_coverage_with_central_subset():
    """Mean coverage with central forests restricted by ``assigned``, a z_qso class left
    without central forests: exact for ξ(r∥) only (it raised before)."""
    from dataclasses import replace

    forests = masked_lattice(4, (12, 13, 14, 30))
    forests[8:] = [replace(f, z_qso=3.05) for f in forests[8:]]  # second class, same pixels
    assigned = np.zeros(len(forests), dtype=bool)
    assigned[:8] = True
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(3.8, transverse_dependence=False)
    neighbours = SkyNeighbours(forests, 40.0)
    table = pixel_table()
    blocks = pixel_table(forests)
    exact = exact_three_forest_numerator(forests, lambda i: blocks(i, i), xi, binning, LYA,
                                         neighbours, centres=np.flatnonzero(assigned))
    grid = PixelGrid.from_forests(forests)
    numerator, diagnostics = factorized_three_forest_numerator(
        forests, orders, table, xi, binning, distances, LYA, neighbours=neighbours,
        grid=grid, weight_model=WeightModel(forests, grid),
        theta_grid=centred_grid(forests), ring_step=0.5, assigned=assigned)
    assert diagnostics["n_classes"] == 2
    assert np.any(exact != 0)
    assert_allclose(numerator, exact, rtol=0, atol=1e-6 * np.abs(exact).max())
