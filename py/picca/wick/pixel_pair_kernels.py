"""Numba kernels of the pixel-pair geometry and of the exact Wick contractions.

``pixel_bins`` assigns every pixel pair of two sightlines to a separation bin
(r_par, r_perp) along the bisector line of sight, as the Picca correlation estimators
do. ``accumulate_auto_columns`` and ``accumulate_cross`` histogram contracted Wick
tensors into the (n_bin, n_bin) covariance numerators of the exact implementation
(``picca.wick.exact_covariance``).

Inputs are validated by the Python callers. No fastmath or parallel reduction is
used: MPI distributes independent work, and each kernel preserves the pixel order,
so that results do not depend on the number of processes.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def pixel_bins(
    distance1,
    transverse1,
    distance2,
    transverse2,
    cosine,
    sine,
    parallel_edges,
    transverse_edges,
    folded,
):
    """Bin pixel pairs with the bisector line of sight.

    Parameters
    ----------
    distance1, transverse1, distance2, transverse2 : ndarray of float
        Radial and transverse comoving distances for the two sightlines, in
        h^-1 Mpc. Each sightline's two arrays have identical lengths.
    cosine, sine : float
        Cosine and sine of half the angular separation.
    parallel_edges, transverse_edges : ndarray of float
        Strictly increasing half-open bin edges, in h^-1 Mpc.
    folded : bool
        Fold the parallel separation about zero.

    Returns
    -------
    bins : ndarray of int64, shape (n_first, n_second)
        Parallel-major bin IDs, with -1 for excluded pairs.
    """
    bins = np.full((len(distance1), len(distance2)), -1, dtype=np.int64)
    n_parallel = len(parallel_edges) - 1
    n_transverse = len(transverse_edges) - 1
    for first in range(len(distance1)):
        for second in range(len(distance2)):
            parallel = (distance1[first] - distance2[second]) * cosine
            if folded:
                parallel = abs(parallel)
            transverse = (transverse1[first] + transverse2[second]) * sine
            radial_bin = np.searchsorted(parallel_edges, parallel, side="right") - 1
            transverse_bin = (
                np.searchsorted(transverse_edges, transverse, side="right") - 1
            )
            if 0 <= radial_bin < n_parallel and 0 <= transverse_bin < n_transverse:
                bins[first, second] = radial_bin * n_transverse + transverse_bin
    return bins


@njit(cache=True)
def accumulate_auto_columns(bins, weights, tensors, bin_ids, output, transpose):
    """Accumulate a batch of auto contraction tensors into separation bins.

    Parameters
    ----------
    bins, weights : ndarray, shape (n_first, n_second)
        Left-pair bin IDs and estimator weights; negative bin IDs are excluded.
    tensors : ndarray of float, shape (n_batch, n_first, n_second)
        Right-pair Wick contraction tensors for one term.
    bin_ids : ndarray of int, shape (n_batch,)
        Right-pair output bin IDs.
    output : ndarray of float, shape (n_bin, n_bin)
        Mutable unnormalized accumulator.
    transpose : bool
        Also add the transposed column, for distinct estimator-pair orderings.

    Returns
    -------
    None
        Update output in place. Column sums follow the original row-major
        pixel order, with only one n_bin scratch vector allocated.
    """
    column = np.zeros(len(output))
    for batch in range(len(bin_ids)):
        column[:] = 0.0
        for first in range(bins.shape[0]):
            for second in range(bins.shape[1]):
                bin_id = bins[first, second]
                if bin_id >= 0:
                    column[bin_id] += (
                        weights[first, second] * tensors[batch, first, second]
                    )
        for row in range(len(output)):
            output[row, bin_ids[batch]] += column[row]
            if transpose:
                output[bin_ids[batch], row] += column[row]


@njit(cache=True)
def accumulate_cross(
    bins1, pixels1, weights1, bins2, pixels2, weights2, covariance, diagonal, output
):
    """Accumulate one quasar design pair directly into the cross covariance.

    Parameters
    ----------
    bins1, pixels1, bins2, pixels2 : ndarray of int
        Valid output-bin and covariance-pixel indices for each design. Pixel
        indices are unique within each design; ordering need not be sorted.
    weights1, weights2 : ndarray of float
        Corresponding estimator weights.
    covariance : ndarray of float, shape (n_first, n_second)
        Analysis-pixel covariance.
    diagonal : bool
        Retain only identical pixel indices; requires the same forest.
    output : ndarray of float, shape (n_bin, n_bin)
        Mutable unnormalized accumulator.

    Returns
    -------
    None
        Update output in place, without a pixel-pair or bin-pair temporary.
    """
    if diagonal:
        lookup = np.full(covariance.shape[1], -1, dtype=np.int64)
        for second in range(len(pixels2)):
            lookup[pixels2[second]] = second
        for first in range(len(pixels1)):
            pixel = pixels1[first]
            second = lookup[pixel]
            if second >= 0:
                output[bins1[first], bins2[second]] += (
                    covariance[pixel, pixel] * weights1[first] * weights2[second]
                )
    else:
        for first in range(len(pixels1)):
            for second in range(len(pixels2)):
                output[bins1[first], bins2[second]] += (
                    covariance[pixels1[first], pixels2[second]]
                    * weights1[first]
                    * weights2[second]
                )
