"""Weighted projection of the continuum modes of a forest, P = I - X (X^T W X)^-1 X^T W.

Picca removes from every forest the weighted mean and, for order 1, the weighted
log-wavelength slope of the deltas (``picca.data.Delta.project``). The same projector
P_f acts on the pixel covariance of a forest as P_f S_f P_f^T. It is used by the
Xi1D same-forest provider and by the tests of projected covariances.
"""

import numpy as np


def _continuum_basis(wavelength, weight, order):
    """Return the continuum modes X and their weighted Gram matrix X^T W X.

    Parameters
    ----------
    wavelength : ndarray of float, shape (n_pixel,)
        log10 observed wavelength, in log10 Angstrom.
    weight : ndarray of float, shape (n_pixel,)
        Nonnegative projection weights.
    order : {0, 1}
        Polynomial order of the removed modes in log10 wavelength.

    Returns
    -------
    basis : ndarray of float, shape (n_pixel, order + 1)
        Constant mode and, for order 1, log10 wavelength centred on its weighted mean.
    gram : ndarray of float, shape (order + 1, order + 1)
        X^T W X. Its off-diagonal element vanishes analytically and is kept at
        round-off level; the projector solves with the full matrix.
    """
    centered = wavelength - np.average(wavelength, weights=weight)
    basis = np.ones((len(weight), order + 1))
    if order:
        basis[:, 1] = centered
    gram = basis.T @ (weight[:, None] * basis)
    return basis, gram


def projection_matrix(log_lambda, weights, order=1):
    """Construct the weighted continuum-mode projector of one forest.

    Parameters
    ----------
    log_lambda : array_like of float, shape (n_pixel,)
        log10 observed wavelength, in log10 Angstrom.
    weights : array_like of float, shape (n_pixel,)
        Nonnegative projection weights (Picca uses the evolved estimator weights).
    order : {0, 1}, default=1
        Remove a constant (0), or a constant and a log-wavelength slope (1).

    Returns
    -------
    projection : ndarray of float, shape (n_pixel, n_pixel)
        Projector P, in general not symmetric. Apply as P_f S_fg P_g^T.

    Raises
    ------
    ValueError
        Invalid arrays, or a singular normalization of the continuum modes.
    """
    wavelength = np.asarray(log_lambda, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if (
        order not in (0, 1)
        or wavelength.ndim != 1
        or weight.shape != wavelength.shape
        or not np.isfinite(wavelength).all()
        or not np.isfinite(weight).all()
        or np.any(weight < 0)
        or weight.sum() <= 0
    ):
        raise ValueError("Invalid projection inputs")

    basis, gram = _continuum_basis(wavelength, weight, order)
    if np.linalg.matrix_rank(gram) < order + 1:
        raise ValueError("Singular continuum-mode normalization")
    return np.eye(len(weight)) - basis @ np.linalg.solve(gram, basis.T * weight)
