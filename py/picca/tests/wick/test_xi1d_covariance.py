"""Xi1D same-forest provider: table reconstruction, support checks and reprojection.

Tolerances allow for round-off only.
"""

import fitsio
import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Forest, Xi1DCovariance, projection_matrix

# Four Xi1D wavelength bins of width 0.001 starting at log10(lambda) = 3.5.
LOG_LAMBDA_MIN = 3.5
DELTA_LOG_LAMBDA = 0.001
VARIANCE = np.array([1.0, 4.0, 9.0, 16.0])
CORRELATION = np.array([1.0, 0.2, -0.1, -0.05])
COUNTS = np.ones(4, dtype=int)


def three_pixel_forest(weight=(1.0, 1.0, 1.0), targetid=1):
    """Return a forest whose pixels fall in Xi1D bins 0, 1 and 2.

    Parameters
    ----------
    weight : sequence of float, default=(1, 1, 1)
        Pixel weights.
    targetid : int, default=1
        Forest identifier.

    Returns
    -------
    Forest
        Three pixels at bin offsets 0, 0.6 and 2.3 (rounded to bins 0, 1 and 2).
    """
    log_lambda = LOG_LAMBDA_MIN + np.array([0.0, 0.6, 2.3]) * DELTA_LOG_LAMBDA
    distance = np.arange(3.0) + 100
    return Forest(targetid, 0, 0, distance, distance, np.asarray(weight), log_lambda)


def table_block(bins):
    """Direct reconstruction sqrt(V_i V_j) R(|b_i - b_j|) for given Xi1D bins.

    Parameters
    ----------
    bins : ndarray of int, shape (n_pixel,)
        Xi1D bin of every pixel.

    Returns
    -------
    ndarray, shape (n_pixel, n_pixel)
        Reconstructed pixel covariance.
    """
    return (
        np.sqrt(VARIANCE[bins, None] * VARIANCE[bins][None, :])
        * CORRELATION[np.abs(bins[:, None] - bins)]
    )


def write_table(filename, projected):
    """Write a minimal picca_cf1d-like 1DCOR table.

    Parameters
    ----------
    filename : path-like
        Output FITS file.
    projected : bool
        Value of the PROJ header key.
    """
    with fitsio.FITS(str(filename), "rw", clobber=True) as hdul:
        hdul.write(
            [VARIANCE, CORRELATION, COUNTS, COUNTS],
            names=["v1d", "c1d", "nv1d", "nb1d"],
            extname="1DCOR",
            header={
                "LLMIN": LOG_LAMBDA_MIN,
                "LLMAX": LOG_LAMBDA_MIN + 4 * DELTA_LOG_LAMBDA,
                "DLL": DELTA_LOG_LAMBDA,
                "PROJ": projected,
                "XCORR": False,
                "REBIN": 3,
            },
        )


def test_xi1d_provider(tmp_path):
    """Table reconstruction, read-only blocks, metadata and support checks."""
    forest = three_pixel_forest()
    filename = tmp_path / "xi1d.fits"
    write_table(filename, projected=True)

    covariance = Xi1DCovariance.from_fits(filename, [forest], input_projected=True)
    assert_allclose(covariance(0, 0), table_block(np.array([0, 1, 2])))
    assert not covariance(0, 0).flags.writeable
    with pytest.raises(ValueError, match="same-forest"):
        covariance(0, 1)
    with pytest.raises(IndexError):
        covariance(1, 1)
    with pytest.raises(ValueError, match="metadata"):
        Xi1DCovariance.from_fits(filename, [forest], input_projected=False)
    with pytest.raises(ValueError, match="rebin"):
        rebinned = Forest(
            1, 0, 0, forest.distance, forest.distance, forest.weight, forest.log_lambda,
            rebin_factor=1,
        )
        Xi1DCovariance.from_fits(filename, [rebinned], input_projected=True)

    # Unmeasured lag 1 is rejected, not interpolated.
    missing = Xi1DCovariance(
        [forest], LOG_LAMBDA_MIN, DELTA_LOG_LAMBDA, VARIANCE, CORRELATION, COUNTS,
        [1, 0, 1, 1], input_projected=True,
    )
    with pytest.raises(ValueError, match="Missing"):
        missing(0, 0)

    # Two pixels in one Xi1D bin are rejected.
    collision = Forest(
        2, 0, 0, np.array([100.0, 101.0]), np.array([100.0, 101.0]), np.ones(2),
        np.array([3.5, 3.5001]),
    )
    same_bin = Xi1DCovariance(
        [collision], LOG_LAMBDA_MIN, DELTA_LOG_LAMBDA, VARIANCE, CORRELATION, COUNTS,
        COUNTS, input_projected=True,
    )
    with pytest.raises(ValueError, match="Multiple native pixels"):
        same_bin(0, 0)


@pytest.mark.parametrize("input_projected", [True, False])
@pytest.mark.parametrize("order", [0, 1])
def test_reprojection(tmp_path, input_projected, order):
    """reproject=True applies P_f S P_f^T with each forest's own weights and order.

    The reprojected blocks satisfy the projection constraints of each forest: the
    weighted mean (order 0) and, for order 1, the weighted log-wavelength slope of
    the projected deltas vanish, i.e. w^T S = 0 and (w log lambda)^T S = 0.
    """
    forests = [
        three_pixel_forest((1.0, 2.0, 0.5), targetid=1),
        three_pixel_forest((3.0, 0.2, 1.0), targetid=2),
    ]
    filename = tmp_path / "xi1d.fits"
    write_table(filename, projected=input_projected)
    plain = Xi1DCovariance.from_fits(filename, forests, input_projected=input_projected)
    reprojected = Xi1DCovariance.from_fits(
        filename, forests, input_projected=input_projected, reproject=True,
        projection_orders=[order, order],
    )
    for index, forest in enumerate(forests):
        projection = projection_matrix(forest.log_lambda, forest.weight, order)
        expected = projection @ plain(index, index) @ projection.T
        block = reprojected(index, index)
        assert_allclose(block, expected, atol=1e-14)
        assert not block.flags.writeable

        # Projection constraints of this forest; violated by the plain table block.
        constraints = [forest.weight]
        if order == 1:
            mean = np.average(forest.log_lambda, weights=forest.weight)
            constraints.append(forest.weight * (forest.log_lambda - mean))
        for constraint in constraints:
            assert_allclose(constraint @ block, 0, atol=1e-12)
        assert np.abs(forest.weight @ plain(index, index)).max() > 1e-3

        # P_f is idempotent: reprojecting an exactly projected block changes nothing.
        assert_allclose(projection @ block @ projection.T, block, atol=1e-13)


def test_reprojection_validation():
    """Projection orders are required and checked when reproject=True."""
    forest = three_pixel_forest()
    arguments = ([forest], LOG_LAMBDA_MIN, DELTA_LOG_LAMBDA, VARIANCE, CORRELATION, COUNTS,
                 COUNTS)
    for orders in (None, [2], [1, 1]):
        with pytest.raises(ValueError, match="projection order"):
            Xi1DCovariance(*arguments, input_projected=True, reproject=True,
                           projection_orders=orders)
    with pytest.raises(ValueError, match="Boolean"):
        Xi1DCovariance(*arguments, input_projected=None)
    with pytest.raises(ValueError, match="R\\(0\\)=1"):
        Xi1DCovariance([forest], LOG_LAMBDA_MIN, DELTA_LOG_LAMBDA, VARIANCE,
                       2 * CORRELATION, COUNTS, COUNTS, input_projected=True)
