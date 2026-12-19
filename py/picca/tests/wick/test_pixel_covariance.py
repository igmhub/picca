"""Tests of the pixel-grid same-forest covariance table (picca.wick.pixel_covariance)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Binning, Forest, SkyNeighbours
from picca.wick.factorized_auto import PixelGrid, factorized_auto_covariance
from picca.wick.leading_terms.auto_pair_kernels import auto_covariance_leading
from picca.wick.pixel_covariance import (PixelGridCovariance, measure_pixel_grid_covariance,
                                         same_forest_table, write_pixel_grid_covariance)

from .test_factorized_auto import (GAPS, LYA, ORIGIN, STEP, catalogue, centred_grid,
                                   distances)

GRID = PixelGrid(False, ORIGIN, STEP)
N_GRID = 120


def table(forests=(), reproject=False):
    """Pixel-grid table on the grid of the synthetic catalogue."""
    n = np.arange(N_GRID)
    variance = 0.3 + 0.1 * np.cos(n / 20.0)
    correlation = np.exp(-n / 3.0) * np.cos(n / 7.0)
    counts = np.ones(N_GRID, dtype=int)
    return PixelGridCovariance(forests, GRID, variance, correlation, counts, counts,
                               input_projected=True, reproject=reproject,
                               projection_orders=[1] * len(forests) if reproject else None,
                               cache_size=64)


def gapped_forest():
    """Forest on grid pixels 3-9 and 12-14 (one gap)."""
    index = np.r_[3:10, 12:15]
    lam = ORIGIN + STEP * index
    return Forest(1, 0, 0, lam, lam, np.linspace(1, 2, len(index)), np.log10(lam)), index


def test_block_uses_grid_lags():
    """Blocks are sqrt(V V) R at the grid lags, gaps included; support checks."""
    forest, index = gapped_forest()
    provider = table([forest])
    expected = (np.sqrt(provider.variance[index][:, None] * provider.variance[index])
                * provider.correlation[np.abs(index[:, None] - index)])
    assert_allclose(provider(0, 0), expected)
    assert not provider(0, 0).flags.writeable
    assert provider.supported(forest.log_lambda).all()
    with pytest.raises(ValueError, match="same-forest"):
        provider(0, 1)
    outside = Forest(2, 0, 0, forest.distance, forest.distance, forest.weight,
                     forest.log_lambda + 0.1)
    with pytest.raises(ValueError, match="outside"):
        provider.block(outside)
    # an unmeasured lag is an error, or 0 on request
    counts = np.ones(N_GRID, dtype=int)
    counts_lag = counts.copy()
    counts_lag[11] = 0
    missing = PixelGridCovariance([forest], GRID, provider.variance, provider.correlation,
                                  counts, counts_lag, input_projected=True)
    with pytest.raises(ValueError, match="lags"):
        missing(0, 0)
    zeroed = missing.block(forest, zero_unmeasured_lags=True)
    lag = np.abs(index[:, None] - index)
    assert np.all(zeroed[lag == 11] == 0)
    assert_allclose(zeroed[lag != 11], expected[lag != 11])


def test_measurement_reproduces_the_lag_sums(tmp_path):
    """Σ w w S at every grid lag equals Σ w w δ δ, summed over the forests; R[0] = 1;
    write, read and format dispatch."""
    rng = np.random.default_rng(3)
    forests, deltas = [], []
    for f in range(30):
        first = rng.integers(0, 40)
        index = np.arange(first, first + rng.integers(20, 60))
        index = index[rng.random(len(index)) > 0.1]  # masked pixels
        lam = ORIGIN + STEP * index
        forests.append(Forest(f, 0, 0, lam, lam, rng.uniform(0.5, 2, len(index)),
                              np.log10(lam), rebin_factor=3))
        deltas.append(rng.normal(size=len(index)) + 0.3 * np.sin(index))
    measured = measure_pixel_grid_covariance(forests, deltas, GRID, n_grid=N_GRID)
    assert measured["CORR"][0] == 1.0
    provider = PixelGridCovariance(forests, GRID, measured["VAR"], measured["CORR"],
                                   measured["NVAR"], measured["NCORR"], input_projected=True)
    data = np.zeros(N_GRID)
    model = np.zeros(N_GRID)
    for f, (forest, delta) in enumerate(zip(forests, deltas)):
        index = GRID.index(forest.log_lambda)
        lag = np.abs(index[:, None] - index)
        ww = forest.weight[:, None] * forest.weight
        upper = np.triu(np.ones_like(lag, dtype=bool))
        data += np.bincount(lag[upper], (ww * np.outer(delta, delta))[upper], N_GRID)
        model += np.bincount(lag[upper], (ww * provider(f, f))[upper], N_GRID)
    assert_allclose(model, data, rtol=1e-10, atol=1e-12 * np.abs(data).max())

    filename = tmp_path / "pixcov.fits"
    write_pixel_grid_covariance(filename, measured, GRID, projected=True, rebin_factor=3,
                                z_evol=2.9)
    read = same_forest_table(filename, forests)
    assert isinstance(read, PixelGridCovariance)
    assert read.grid == GRID
    assert_allclose(read(5, 5), provider(5, 5))
    with pytest.raises(ValueError, match="rebin"):
        wrong = [Forest(0, 0, 0, forests[0].distance, forests[0].distance,
                        forests[0].weight, forests[0].log_lambda, rebin_factor=1)]
        same_forest_table(filename, wrong)


@pytest.mark.parametrize("missing", [(), (30, 31)])
def test_factorized_with_pixel_table(missing):
    """Forests that are their own representatives reproduce the exact leading terms with a
    pixel-grid table (as test_exact_for_representative_catalogue with Xi1D)."""
    forests = catalogue(missing)
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    reference = auto_covariance_leading(forests, table(forests, reproject=True), binning,
                                        return_numerators=False)
    result = factorized_auto_covariance(
        forests, [1] * len(forests), table(), binning, distances, LYA,
        neighbours=SkyNeighbours(forests, 40.0), reproject=True,
        theta_grid=centred_grid(len(forests)), pair_rule="index", lambda_class_step=10.0,
        **GAPS)
    assert_allclose(result["weights"], reference["weights"], rtol=1e-10)
    valid = reference["valid_bins"]
    for term in ("T1", "T2", "T3"):
        ref = reference["terms"][term][np.ix_(valid, valid)]
        assert_allclose(result["terms"][term][np.ix_(valid, valid)], ref, rtol=1e-8,
                        atol=1e-12 * np.abs(ref).max())


def test_driver_measures_the_table_by_default(tmp_path):
    """Without --xi1d the factorized driver measures the pixel-grid table on the deltas it
    reads, writes it to <out>-cf1d-pixel.fits, and gives the same covariance as with
    --xi1d of that file; the table equals picca_wick_cf1d_pixel.py."""
    import fitsio

    from picca.wick.pixel_covariance import main as measure_main
    from picca.wick.pixel_covariance import measured_table_path
    from picca.wick.run_factorized import compute, parse_arguments

    from .test_run_leading_terms import ATTRIBUTES, DELTAS

    common = ["--in-dir", str(DELTAS / "Delta_LYA_image"), "--in-attributes", ATTRIBUTES,
              "--rebin-factor", "3", "--rp-min", "0", "--rp-max", "60", "--rt-max", "60",
              "--np", "15", "--nt", "15", "--nproc", "1", "--nforest", "2"]
    default = tmp_path / "default.fits"
    compute(parse_arguments(common + ["--out", str(default)]), None)
    table = measured_table_path(default)
    assert table == str(tmp_path / "default-cf1d-pixel.fits")
    explicit = tmp_path / "explicit.fits"
    compute(parse_arguments(common + ["--out", str(explicit), "--xi1d", table]), None)
    for name in ("CO", "WE"):
        assert_allclose(fitsio.read(default, "COV")[name], fitsio.read(explicit, "COV")[name],
                        rtol=1e-12)
    assert fitsio.read_header(default, "COV")["XI1D"] == "default-cf1d-pixel.fits"

    cli = tmp_path / "cli.fits"
    measure_main([arg for arg in common if arg not in ("--nforest", "2")] + ["--out", str(cli)])
    for name in ("VAR", "CORR", "NCORR"):
        assert_allclose(fitsio.read(cli, "PIXCOV")[name], fitsio.read(table, "PIXCOV")[name],
                        rtol=1e-12)


@pytest.mark.parametrize("order", [0, 1])
def test_reprojection(order):
    """reproject=True gives P_f S_f P_fᵀ with the forest's own weights and order."""
    from picca.wick import projection_matrix

    forest, _ = gapped_forest()
    plain = table([forest])(0, 0)
    projected = PixelGridCovariance(
        [forest], GRID, table().variance, table().correlation, np.ones(N_GRID, dtype=int),
        np.ones(N_GRID, dtype=int), input_projected=True, reproject=True,
        projection_orders=[order])(0, 0)
    projection = projection_matrix(forest.log_lambda, forest.weight, order)
    assert_allclose(projected, projection @ plain @ projection.T, rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError, match="projection order"):
        PixelGridCovariance([forest], GRID, table().variance, table().correlation,
                            np.ones(N_GRID), np.ones(N_GRID), input_projected=True,
                            reproject=True)


def test_rejects_picca_cf1d_tables(tmp_path):
    """A picca_cf1d table (HDU 1DCOR) is refused with a message naming the replacement."""
    import fitsio

    filename = tmp_path / "xi1d.fits"
    fitsio.write(str(filename), np.zeros(3, dtype=[("v1d", "f8"), ("c1d", "f8")]),
                 extname="1DCOR", header={"PROJ": True})
    with pytest.raises(ValueError, match="picca_wick_cf1d_pixel.py"):
        same_forest_table(filename, [])
