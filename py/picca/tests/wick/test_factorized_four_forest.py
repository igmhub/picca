"""Tests of the factorized ξ x ξ (4-forest) Wick term."""

import numpy as np
import pytest

from picca.wick.estimator_geometry import Binning
from picca.wick.factorized_four_forest import (RedshiftSlices, XiSelfConvolution,
                                               bin_average, effective_solid_angle,
                                               four_forest_numerator, slice_volumes)
from picca.wick.factorized_three_forest import MeasuredXi


def gaussian_xi(sigma, step, extent, amplitude=1.0, gamma=0.0):
    """Gaussian ξ tabulated on bin centres."""
    centres = (np.arange(int(extent / step)) + 0.5) * step
    r_par, r_perp = np.meshgrid(centres, centres, indexing="ij")
    table = amplitude * np.exp(-(r_par**2 + r_perp**2) / (2 * sigma**2))
    return MeasuredXi(table, extent, extent, gamma=gamma)


def test_self_convolution_gaussian():
    sigma = 12.0
    z = XiSelfConvolution(gaussian_xi(sigma, 4.0, 200.0), grid_step=4.0)
    for d_par, d_perp in [(0, 0), (8, 0), (0, 8), (12, 12), (20, 5)]:
        expected = np.pi**1.5 * sigma**3 * np.exp(-(d_par**2 + d_perp**2) / (4 * sigma**2))
        assert z(d_par, d_perp) == pytest.approx(expected, rel=1e-2)


def test_bin_average_monte_carlo():
    z = XiSelfConvolution(gaussian_xi(6.0, 2.0, 60.0), grid_step=2.0)
    binning = Binning(np.linspace(0, 20, 6), np.linspace(0, 12, 4), folded=True)
    g = bin_average(z, binning, sub_step=1.0, phi_resolution=0.5)
    assert np.allclose(g, g.T)
    rng = np.random.default_rng(3)
    n_perp = 3

    def sample(index, n):
        p, t = divmod(index, n_perp)
        par = rng.uniform(binning.parallel_edges[p], binning.parallel_edges[p + 1], n)
        par *= rng.choice([-1, 1], n)
        low, high = binning.transverse_edges[t], binning.transverse_edges[t + 1]
        radius = np.sqrt(rng.uniform(low**2, high**2, n))
        phi = rng.uniform(0, 2 * np.pi, n)
        return par, radius * np.cos(phi), radius * np.sin(phi)

    for a, b in [(0, 0), (0, 4), (7, 7), (3, 12)]:
        s, t = sample(a, 20000), sample(b, 20000)
        d_par = s[0] - t[0]
        d_perp = np.hypot(s[1] - t[1], s[2] - t[2])
        mc = 2 * np.mean([z(x, y) for x, y in zip(d_par, d_perp)])
        assert g[a, b] == pytest.approx(mc, rel=0.03)


def test_poisson_box():
    """Continuum formula against the sum over distinct quadruples of Poisson points."""
    sigma, size, n_point = 3.0, 40.0, 900
    xi = gaussian_xi(sigma, 1.0, 20.0, amplitude=0.5)
    rng = np.random.default_rng(5)
    points = rng.uniform(0, size, (n_point, 3))
    binning = Binning(np.array([0.0, 3.0, 6.0]), np.array([0.0, 3.0, 6.0]), folded=True)

    def separation(a, b):
        d = a - b
        return d - size * np.round(d / size)  # periodic

    first, second = np.triu_indices(n_point, 1)
    d = separation(points[first], points[second])
    bins = binning.indices(np.abs(d[:, 2]), np.hypot(d[:, 0], d[:, 1]))
    keep = bins >= 0
    first, second, bins = first[keep], second[keep], bins[keep]
    weights = np.bincount(bins, minlength=binning.size).astype(float)

    def xi_points(a, b):
        d = separation(points[a], points[b])
        return 0.5 * np.exp(-np.sum(d**2, axis=-1) / (2 * sigma**2))

    numerator = np.zeros((binning.size, binning.size))
    for a in range(binning.size):
        i, j = first[bins == a], second[bins == a]
        for b in range(binning.size):
            k, l = first[bins == b], second[bins == b]
            i_, j_ = i[:, None], j[:, None]
            k_, l_ = k[None, :], l[None, :]
            value = (xi_points(i_, k_) * xi_points(j_, l_)
                     + xi_points(i_, l_) * xi_points(j_, k_))
            distinct = (i_ != k_) & (i_ != l_) & (j_ != k_) & (j_ != l_)
            numerator[a, b] = np.sum(value * distinct)

    z = XiSelfConvolution(xi, grid_step=1.0)
    g = bin_average(z, binning, sub_step=0.5, phi_resolution=0.25)
    expected = g * np.outer(weights, weights) / size**3
    assert np.allclose(numerator / expected, 1, atol=0.08)


def test_effective_solid_angle():
    from types import SimpleNamespace

    rng = np.random.default_rng(1)
    n = 200000
    # uniform cap of dec > 60 deg: area 2π (1 - sin 60°)
    dec = np.arcsin(rng.uniform(np.sin(np.radians(60)), 1, n))
    ra = rng.uniform(0, 2 * np.pi, n)
    forests = [SimpleNamespace(ra=r, dec=d, weight=np.ones(3)) for r, d in zip(ra, dec)]
    area = 2 * np.pi * (1 - np.sin(np.radians(60)))
    assert effective_solid_angle(forests, nside=16) == pytest.approx(area, rel=0.05)


def test_slice_volumes_and_numerator():
    def distances(z):
        z = np.asarray(z, float)
        return 1000.0 * z, 2000.0 + 0 * z  # constant transverse distance

    slices = RedshiftSlices(2.0, 2.2, 0.1)
    volumes = slice_volumes(slices.edges, distances, 0.5)
    assert np.allclose(volumes, 0.5 * 2000.0**2 * 1000.0 * 0.1)
    xi = gaussian_xi(6.0, 4.0, 100.0, gamma=2.0)
    binning = Binning(np.linspace(0, 40, 6), np.linspace(0, 20, 3), folded=True)
    slice_weights = np.zeros((binning.size, slices.size))
    slice_weights[:, 1] = np.arange(1, binning.size + 1)
    numerator, diagnostics = four_forest_numerator(xi, binning, slice_weights, slices,
                                                   distances, 0.5)
    g = bin_average(XiSelfConvolution(xi, 4.0), binning)
    w = slice_weights[:, 1]
    factor = (1 + slices.centres[1]) ** 4 / volumes[1]
    assert np.allclose(numerator, g * np.outer(w, w) * factor)
    assert diagnostics["n_slices"] == slices.size


def test_driver_adds_the_four_forest_term():
    """With a single redshift slice T_XX = G (1 + z)^(2γ) / dV, whatever the weights."""
    from picca.wick import SkyNeighbours
    from picca.wick.factorized_auto import factorized_auto_covariance

    from .test_factorized_auto import LYA, distances, pixel_table
    from .test_factorized_three_forest import centred_grid, lattice, toy_xi

    forests = lattice(4)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(3.8)
    neighbours = SkyNeighbours(forests, 40.0)
    theta = centred_grid(forests)
    options = {"xi": xi, "z_step": 10.0, "nside": 4}
    full = factorized_auto_covariance(forests, orders, pixel_table(), binning, distances, LYA,
                                      neighbours=neighbours, theta_grid=theta,
                                      terms=("T1", "TXX"), four_forest=options)
    only = factorized_auto_covariance(forests, orders, pixel_table(), binning, distances, LYA,
                                      neighbours=neighbours, theta_grid=theta,
                                      terms=("TXX",), four_forest=options)
    assert set(full["terms"]) == {"T1", "TXX"}
    np.testing.assert_allclose(only["weights"], full["weights"])
    valid = np.outer(full["valid_bins"], full["valid_bins"])
    np.testing.assert_allclose(only["terms"]["TXX"][valid], full["terms"]["TXX"][valid])

    slices = RedshiftSlices(1.0, 2.0, 10.0)
    omega = effective_solid_angle(forests, nside=4)
    volume = slice_volumes(slices.edges, distances, omega)[0]
    g = bin_average(XiSelfConvolution(xi, 4.0), binning)
    expected = g * (1 + slices.centres[0]) ** (2 * xi.gamma) / volume
    np.testing.assert_allclose(only["terms"]["TXX"][valid], expected[valid], rtol=1e-10)
    assert full["diagnostics"]["four_forest"]["omega_eff"] == pytest.approx(omega)
    with pytest.raises(ValueError):
        factorized_auto_covariance(forests, orders, pixel_table(), binning, distances, LYA,
                                   neighbours=neighbours, terms=("TXX",))
