"""Tests of the factorized 3-forest Wick term (picca.wick.factorized_three_forest)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Binning, Forest, SkyNeighbours
from picca.wick.factorized_auto import (
    ForestClasses,
    PixelGrid,
    RepresentativeForests,
    ThetaGrid,
    WeightModel,
)
from picca.wick.factorized_three_forest import (
    MeasuredXi,
    RingAverage,
    exact_three_forest_numerator,
    factorized_three_forest_numerator,
    neighbour_moments,
    three_forest_kernel,
)

from .test_factorized_auto import LYA, ORIGIN, STEP, distances, shape, xi1d_table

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


def test_measured_xi_interpolation_and_range():
    xi = toy_xi()
    assert xi(5.0, 5.0, 0.0) == pytest.approx(xi.table[0, 0])
    assert xi(-5.0, 5.0, 0.0) == pytest.approx(xi.table[0, 0])  # folded
    assert xi(10.0, 5.0, 0.0) == pytest.approx(0.5 * (xi.table[0, 0] + xi.table[1, 0]))
    assert xi(1.0, 1.0, 0.0) == pytest.approx(xi.table[0, 0])  # below the first centre
    assert xi(100.0, 5.0, 0.0) == 0.0 and xi(5.0, 100.0, 0.0) == 0.0
    evolving = MeasuredXi(xi.table, 100.0, 100.0, 3.8)
    assert evolving(5.0, 5.0, 1.5) == pytest.approx(xi.table[0, 0] * 2.5**3.8)


def test_measured_xi_from_fits(tmp_path):
    import fitsio

    n_par, n_perp = 4, 3
    da = np.arange(n_par * n_perp, dtype=float) + 1
    z = np.full(n_par * n_perp, 2.0)
    filename = tmp_path / "cf_exp.fits"
    header = [{"name": "RPMIN", "value": 0.0}, {"name": "RPMAX", "value": 40.0},
              {"name": "RTMAX", "value": 30.0}, {"name": "NP", "value": n_par},
              {"name": "NT", "value": n_perp}]
    with fitsio.FITS(str(filename), "rw", clobber=True) as hdul:
        hdul.write([da, z], names=["DA_BLIND", "Z"], header=header, extname="COR")
    xi = MeasuredXi.from_fits(filename, gamma=2.0)
    assert xi.table.shape == (n_par, n_perp)
    assert xi(15.0, 25.0, 2.0) == pytest.approx(da.reshape(n_par, n_perp)[1, 2])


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
    xi1d_forests = xi1d_table(forests)
    exact = exact_three_forest_numerator(forests, lambda i: xi1d_forests(i, i), xi, binning,
                                         LYA, neighbours)
    assert np.abs(exact).max() > 0

    grid = PixelGrid.from_forests(forests)
    weight_model = WeightModel(forests, grid)
    factorized, diagnostics = factorized_three_forest_numerator(
        forests, orders, xi1d_table(), xi, binning, distances, LYA, neighbours=neighbours,
        grid=grid, weight_model=weight_model, theta_grid=centred_grid(forests),
        ring_step=0.5)
    assert diagnostics["n_classes"] == 1
    # Only difference: the factorized X omits the cos(s/2) factor of r∥ between the two
    # neighbours (s < 0.3 deg here, relative effect ~1e-6); without it they agree to 1e-12.
    assert_allclose(factorized, exact, rtol=0, atol=1e-6 * np.abs(exact).max())


def test_azimuthal_average_is_close_on_a_lattice():
    """With r⊥ dependence the lattice azimuths are not uniform: close, not exact."""
    forests = lattice(5)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(0.0)
    neighbours = SkyNeighbours(forests, 40.0)
    xi1d_forests = xi1d_table(forests)
    exact = exact_three_forest_numerator(forests, lambda i: xi1d_forests(i, i), xi, binning,
                                         LYA, neighbours)
    grid = PixelGrid.from_forests(forests)
    factorized, _ = factorized_three_forest_numerator(
        forests, orders, xi1d_table(), xi, binning, distances, LYA, neighbours=neighbours,
        grid=grid, weight_model=WeightModel(forests, grid), theta_grid=centred_grid(forests),
        ring_step=0.5)
    ratio = np.sum(factorized) / np.sum(exact)
    assert 0.8 < ratio < 1.2


def test_driver_adds_the_three_forest_term():
    from picca.wick.factorized_auto import factorized_auto_covariance

    forests = lattice(4)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    xi = toy_xi(3.8)
    neighbours = SkyNeighbours(forests, 40.0)
    theta = centred_grid(forests)
    options = {"xi": xi, "theta_grid": theta, "ring_step": 0.5}
    full = factorized_auto_covariance(forests, orders, xi1d_table(), binning, distances, LYA,
                                      neighbours=neighbours, theta_grid=theta,
                                      terms=("T1", "T2", "T3", "TSX"), three_forest=options)
    only = factorized_auto_covariance(forests, orders, xi1d_table(), binning, distances, LYA,
                                      neighbours=neighbours, theta_grid=theta,
                                      terms=("TSX",), three_forest=options)
    assert set(full["terms"]) == {"T1", "T2", "T3", "TSX"}
    assert set(only["terms"]) == {"TSX"}
    assert_allclose(only["weights"], full["weights"])
    valid = np.outer(full["valid_bins"], full["valid_bins"])
    assert_allclose(only["terms"]["TSX"][valid], full["terms"]["TSX"][valid])
    assert np.any(full["terms"]["TSX"][valid] != 0)
    with pytest.raises(ValueError):
        factorized_auto_covariance(forests, orders, xi1d_table(), binning, distances, LYA,
                                   neighbours=neighbours, terms=("TSX",))


def test_three_forest_term_with_mean_coverage():
    """With the mean-coverage 2-forest model, TSX keeps the kept-fraction model: same
    numerator, normalized by the mean-coverage estimator weights."""
    from picca.wick.factorized_auto import factorized_auto_covariance

    forests = lattice(4)
    orders = [1] * len(forests)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 40, 11), folded=True)
    neighbours = SkyNeighbours(forests, 40.0)
    theta = centred_grid(forests)
    options = {"xi": toy_xi(3.8), "theta_grid": theta, "ring_step": 0.5}
    results = [factorized_auto_covariance(forests, orders, xi1d_table(), binning, distances,
                                          LYA, neighbours=neighbours, theta_grid=theta,
                                          terms=("T1", "TSX"), three_forest=options,
                                          kept_fraction=not mc, mean_coverage=mc)
               for mc in (False, True)]
    valid = np.outer(results[0]["valid_bins"], results[0]["valid_bins"])
    numerators = [r["terms"]["TSX"] * np.outer(r["weights"], r["weights"]) for r in results]
    assert np.any(numerators[0][valid] != 0)
    assert_allclose(numerators[1][valid], numerators[0][valid], rtol=1e-10, atol=1e-300)
