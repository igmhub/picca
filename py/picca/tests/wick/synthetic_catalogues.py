"""Small synthetic catalogues shared by the Wick covariance tests."""

import numpy as np

from picca.wick import Forest, Quasar, projection_matrix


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


def synthetic_patch(seed, n_forest=5):
    """Construct small random forests with projected exponential covariances.

    Parameters
    ----------
    seed : int
        Random-number seed.
    n_forest : int, default=5
        Number of sightlines within about 0.5 degree.

    Returns
    -------
    forests : list of Forest
        Sightlines of unequal pixel numbers (so both orientations occur), with
        a few zero weights.
    blocks : list of ndarray
        Same-forest analysis covariances, shape (n_pixel, n_pixel).
    """
    rng = np.random.default_rng(seed)
    forests, blocks = [], []
    for index in range(n_forest):
        size = int(rng.integers(8, 30))
        distance = 3000.0 + np.sort(rng.uniform(0, 120, size))
        weight = rng.uniform(0.5, 2.0, size)
        weight[rng.random(size) < 0.1] = 0.0
        log_lambda = np.linspace(3.6, 3.62, size)
        forests.append(
            Forest(
                index,
                rng.uniform(0, 0.01),
                rng.uniform(0, 0.01),
                distance,
                distance,
                weight,
                log_lambda,
            )
        )
        projection = projection_matrix(log_lambda, weight, order=1)
        separation = np.abs(distance[:, None] - distance[None, :])
        unprojected = np.exp(-separation / 10.0) + np.diag(rng.uniform(0.1, 0.5, size))
        blocks.append(projection @ unprojected @ projection.T)
    return forests, blocks


def synthetic_cross_patch(seed, n_forest=8, n_other=40):
    """Synthetic forests, their own background quasars and foreground quasars.

    Parameters
    ----------
    seed : int
        Random-number seed.
    n_forest : int, default=8
        Number of forests (TARGETIDs 0 .. n_forest - 1).
    n_other : int, default=40
        Number of additional quasars (TARGETIDs from 1000), spread over the
        forests' radial range and the same 0.6 deg field.

    Returns
    -------
    forests : list of Forest
        Forests of :func:`synthetic_patch`.
    blocks : list of ndarray
        Same-forest analysis covariances.
    quasars : list of Quasar
        Own background quasar of every forest (same TARGETID and sky position,
        20 h^-1 Mpc behind the last forest pixel, hence inside the r_par range
        of its own forest unless excluded) followed by the other quasars.
    """
    forests, blocks = synthetic_patch(seed, n_forest=n_forest)
    rng = np.random.default_rng(seed + 100)
    quasars = [
        Quasar(f.targetid, f.ra, f.dec, f.distance.max() + 20.0, f.distance.max() + 20.0,
               float(rng.uniform(0.5, 1.5)))
        for f in forests
    ]
    for number in range(n_other):
        distance = float(rng.uniform(2980.0, 3150.0))
        quasars.append(Quasar(1000 + number, float(rng.uniform(0, 0.01)),
                              float(rng.uniform(0, 0.01)), distance, distance,
                              float(rng.uniform(0.5, 1.5))))
    return forests, blocks, quasars


def variant_builder(blocks, calls=None):
    """Return a builder of two S_f variants: the block and a rescaled block.

    Parameters
    ----------
    blocks : list of ndarray
        Same-forest covariances of the synthetic patch.
    calls : list, optional
        Collects the forest indices passed to the builder.

    Returns
    -------
    callable
        ``builder(index)`` -> {"base": S_f, "scaled": S_f with a 0.5 diagonal
        offset and factor 1.3} (a positive-definite second variant).
    """

    def builder(index):
        """Return both variants of forest ``index``."""
        if calls is not None:
            calls.append(index)
        block = blocks[index]
        return {"base": block, "scaled": 1.3 * block + 0.5 * np.eye(len(block))}

    return builder


def picca_rebin_matrix(log_lambda, weight, factor=3):
    """Linear operator of the picca delta rebinning, applied to native unit vectors.

    :meth:`picca.data.Delta.rebin` replaces the deltas in each wider wavelength bin by
    their weighted mean. At fixed weights this is linear in the deltas, so its matrix
    is obtained by rebinning the native unit vectors with picca's own code.

    Parameters
    ----------
    log_lambda, weight : ndarray, shape (n_native,)
        Native log10 wavelengths (0.8 Angstrom linear grid) and native weights.
    factor : int, default=3
        Rebin factor.

    Returns
    -------
    matrix : ndarray, shape (n_rebinned, n_native)
        Rebinned deltas are ``matrix @ native_deltas``.
    rebinned_log_lambda, rebinned_weight : ndarray, shape (n_rebinned,)
        Bin-centre log10 wavelengths and summed native weights of the retained bins.
    """
    from picca.data import Delta

    columns = []
    for unit in np.eye(len(log_lambda)):
        # Only the attributes used by Delta.rebin are set.
        delta = Delta.__new__(Delta)
        delta.log_lambda = np.asarray(log_lambda, dtype=float).copy()
        delta.weights = np.asarray(weight, dtype=float).copy()
        delta.delta = unit.copy()
        delta.rebin(factor)
        columns.append(delta.delta)
    return np.column_stack(columns), delta.log_lambda, delta.weights
