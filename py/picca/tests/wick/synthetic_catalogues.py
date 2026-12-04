"""Small synthetic catalogues shared by the Wick covariance tests."""

import numpy as np

from picca.wick import Forest, Quasar


def example():
    """Return four unequal-length forests, four quasars and a block-diagonal covariance.

    The pixel covariance is positive definite and block diagonal in the forests
    (independent forests). For such a covariance the leading Wick terms, T1-T3 of the
    autocorrelation and T1-T4 of the cross-correlation, are the complete Gaussian
    covariance of the estimators, which the tests check with independent identities.

    Returns
    -------
    forests : list of Forest
        Forests with 3, 2, 4 and 3 pixels.
    quasars : list of Quasar
        Three quasars and the background quasar of forest 0 (TARGETID 0).
    covariance : ndarray of float, shape (12, 12)
        Joint pixel covariance of all forests, zero between different forests.
    offsets : ndarray of int, shape (5,)
        Start of the pixels of each forest in ``covariance``, and the total.
    """
    rng = np.random.default_rng(428)
    forests = []
    offsets = [0]
    for index, count in enumerate([3, 2, 4, 3]):
        distance = np.linspace(100 + index, 120 + index, count)
        forests.append(
            Forest(
                index,
                0.01 * index,
                0.02 * index,
                distance,
                distance,
                rng.uniform(0.5, 2, count),
                np.linspace(3.5, 3.6, count),
            )
        )
        offsets.append(offsets[-1] + count)
    factor = rng.normal(size=(offsets[-1], offsets[-1]))
    covariance = factor @ factor.T / offsets[-1] + np.eye(offsets[-1])

    # Independent forests: remove the covariance between different forests. The
    # diagonal blocks of a positive-definite matrix remain positive definite.
    forest_of_pixel = np.repeat(np.arange(len(forests)), np.diff(offsets))
    covariance[forest_of_pixel[:, None] != forest_of_pixel[None, :]] = 0.0

    quasars = [
        Quasar(
            100 + index,
            0.01 * index,
            0.01,
            105 + 4 * index,
            105 + 4 * index,
            0.8 + 0.3 * index,
        )
        for index in range(3)
    ]
    quasars.append(Quasar(0, 0, 0, 115, 115, 2))
    return forests, quasars, covariance, np.array(offsets)


def provider(covariance, offsets):
    """Return a same-forest covariance provider for a dense joint pixel covariance.

    Parameters
    ----------
    covariance : ndarray of float, shape (n_pixel, n_pixel)
        Joint pixel covariance of all forests.
    offsets : ndarray of int, shape (n_forest + 1,)
        Start of the pixels of each forest, and the total.

    Returns
    -------
    callable
        ``read(f, g)`` returning the (f, g) block of ``covariance``.
    """

    def read(first, second):
        """Return the covariance block of forests ``first`` and ``second``."""
        return covariance[
            offsets[first] : offsets[first + 1], offsets[second] : offsets[second + 1]
        ]

    return read
