"""Numba pixel-pair geometry and accumulation kernels against direct NumPy sums."""

import numpy as np
import pytest

from picca.wick import Binning
from picca.wick.pixel_pair_kernels import (
    accumulate_auto_columns,
    accumulate_cross,
    pixel_bins,
)


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("angle", [0.0, 0.7, np.pi])
def test_pixel_bins(folded, angle):
    """Match broadcast geometry including half-open boundaries.

    Parameters
    ----------
    folded : bool
        Fold the parallel separation.
    angle : float
        Sightline angular separation in radians.

    Returns
    -------
    None
        Assert exact equality of compiled and independent bin assignments.
    """
    first = np.array([10.0, 20.0, 30.0])
    second = np.array([0.0, 10.0, 20.0, 40.0])
    transverse1, transverse2 = first + 2, second + 3
    parallel_edges = np.array([0.0, 10.0, 20.0, 40.0])
    if not folded:
        parallel_edges = np.array([-40.0, -10.0, 0.0, 10.0, 40.0])
    grid = Binning(parallel_edges, [0.0, 10.0, 20.0, 80.0], folded=folded)
    cosine, sine = np.cos(angle / 2), np.sin(angle / 2)
    expected = grid.indices(
        (first[:, None] - second[None, :]) * cosine,
        (transverse1[:, None] + transverse2[None, :]) * sine,
    )
    actual = pixel_bins(
        first,
        transverse1,
        second,
        transverse2,
        cosine,
        sine,
        grid.parallel_edges,
        grid.transverse_edges,
        folded,
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_auto_columns(transpose):
    """Match histogram accumulation with exclusions and repeated bin IDs.

    Parameters
    ----------
    transpose : bool
        Add the transposed configuration contribution too.

    Returns
    -------
    None
        Assert agreement with independent NumPy histogram columns.
    """
    rng = np.random.default_rng(8392)
    bins = np.array([[1, 2, -1], [2, 0, 1]])
    weights = rng.uniform(size=bins.shape)
    tensors = rng.normal(size=(2, *bins.shape))
    bin_ids = np.array([0, 2])
    actual = np.full((3, 3), 0.2)
    expected = actual.copy()
    mask = bins >= 0
    for index, bin_id in enumerate(bin_ids):
        column = np.bincount(
            bins[mask], weights=(weights * tensors[index])[mask], minlength=3
        )
        expected[:, bin_id] += column
        if transpose:
            expected[bin_id, :] += column
    accumulate_auto_columns(bins, weights, tensors, bin_ids, actual, transpose)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_cross_unsorted(diagonal, empty):
    """Match explicit sums for unequal, unsorted and empty quasar designs.

    Parameters
    ----------
    diagonal : bool
        Keep only identical pixel indices.
    empty : bool
        Use an empty second design.

    Returns
    -------
    None
        Assert agreement including repeated output-bin accumulation.
    """
    pixels1 = np.array([4, 0, 2])
    pixels2 = np.array([], dtype=int) if empty else np.array([2, 4])
    bins1, bins2 = np.array([1, 1, 2]), np.zeros(len(pixels2), dtype=int)
    weights1, weights2 = np.array([0.3, 0.0, 1.2]), np.ones(len(pixels2))
    covariance = np.arange(25, dtype=float).reshape(5, 5) / 10 - 1
    covariance += covariance.T.copy()
    actual = np.full((3, 3), 0.2)
    expected = actual.copy()
    for first, pixel1 in enumerate(pixels1):
        for second, pixel2 in enumerate(pixels2):
            if not diagonal or pixel1 == pixel2:
                expected[bins1[first], bins2[second]] += (
                    covariance[pixel1, pixel2] * weights1[first] * weights2[second]
                )
    accumulate_cross(
        bins1,
        pixels1,
        weights1,
        bins2,
        pixels2,
        weights2,
        covariance,
        diagonal,
        actual,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
