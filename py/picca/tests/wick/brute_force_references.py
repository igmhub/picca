"""Independent brute-force references of the Wick covariance tests."""

from itertools import combinations, product

import numpy as np

# Results that differ only by the floating-point summation order.
RELATIVE_TOLERANCE = 1e-12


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


def relative_difference(reference, value):
    """Return max |value - reference| / max |reference| over all terms.

    Parameters
    ----------
    reference, value : dict of str to ndarray
        Numerators of identical keys and shapes.

    Returns
    -------
    difference : float
    """
    scale = max(np.abs(reference[term]).max() for term in reference)
    return max(np.abs(value[term] - reference[term]).max() for term in reference) / scale
