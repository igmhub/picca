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
