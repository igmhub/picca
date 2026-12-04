"""Estimator-level Gaussian realizations with empirical fourth-moment errors."""

import numpy as np
from numba import njit
from picca.wick import (
    Binning,
    Forest,
    Quasar,
    auto_covariance,
    cross_covariance,
    projection_matrix,
)

from picca.tests.wick.synthetic_catalogues import picca_rebin_matrix


@njit(cache=True)
def measure_realizations(
    samples, first, second, labels, weights, normalization, quadratic
):
    """Measure binned estimators directly for independent analysis-pixel draws.

    Parameters
    ----------
    samples : ndarray, shape (n_realization, n_pixel_total)
        Concatenated projected rebinned fields from independent native draws.
    first, second, labels : ndarray of int, shape (n_pair,)
        Global pixel indices and flattened bin labels. second is unused for cross.
    weights : ndarray, shape (n_pair,)
        Estimator pair weights, with each physical auto pair appearing once.
    normalization : ndarray, shape (n_bin,)
        Exact estimator weights, formed independently of the covariance code.
    quadratic : bool
        True for auto; False for the fixed-catalogue linear cross estimator.

    Returns
    -------
    ndarray, shape (n_realization, n_bin)
        Measured correlations, with zeros in bins with no estimator pairs.
    """
    result = np.zeros((samples.shape[0], normalization.size))
    for realization in range(samples.shape[0]):
        for pair in range(first.size):
            value = samples[realization, first[pair]]
            if quadratic:
                value *= samples[realization, second[pair]]
            result[realization, labels[pair]] += weights[pair] * value
        for index in range(normalization.size):
            if normalization[index] > 0:
                result[realization, index] /= normalization[index]
    return result


def test_gaussian_estimator_covariance():
    """Compare both leading covariances with direct native Gaussian realizations.

    Returns
    -------
    None
        Assert agreement within empirical Monte Carlo errors. Auto errors use
        measured fourth moments, not the Gaussian-estimator Wishart formula.
        No measured covariance model or legacy Wick routine is used.
    """
    rng = np.random.default_rng(20261024)
    realizations = 32768
    forests, blocks, draws, offsets = [], [], [], [0]
    for index in range(4):
        size = 21 + 3 * index
        native_log = np.log10(4000 + 0.8 * np.arange(size))
        native_weight = np.linspace(0.7, 2.1, size) * (1 + 0.2 * index)
        native_weight[5] = 0
        # Rebin by 3 with picca's own Delta.rebin, then evolve the weights
        # ((1 + z) / (1 + z_ref))^(alpha - 1) and project (order 1), as the readers.
        rebin, log_lambda, rebinned_weight = picca_rebin_matrix(native_log, native_weight)
        weight = rebinned_weight * ((10**log_lambda / 1215.67) / 3.25) ** 1.9
        projection = projection_matrix(log_lambda, weight)
        root = np.eye(size) + 0.1 * rng.normal(size=(size, size))
        native_covariance = root @ root.T
        native_draws = rng.normal(size=(realizations, size)) @ root.T
        draws.append(native_draws @ rebin.T @ projection.T)
        blocks.append(projection @ rebin @ native_covariance @ rebin.T @ projection.T)
        distance = 200 + 3 * index + 7 * np.arange(len(weight))
        forests.append(
            Forest(
                100 + index,
                0.005 * index,
                0.01,
                distance,
                distance,
                weight,
                log_lambda,
                rebin_factor=3,
            )
        )
        offsets.append(offsets[-1] + len(weight))
    samples = np.column_stack(draws)
    quasars = [
        Quasar(100, 0.0, 0.01, 220.0, 220.0, 1.0),
        Quasar(201, 0.008, 0.01, 235.0, 235.0, 1.1),
        Quasar(202, 0.018, 0.01, 250.0, 250.0, 1.2),
    ]

    def covariance(first, second):
        """Return one same-forest block, rejecting other Wick topologies.

        Parameters
        ----------
        first, second : int
            Identical forest indices.

        Returns
        -------
        ndarray
            Exact projected covariance of the simulated field.
        """
        assert first == second
        return blocks[first]

    for kind in ("auto", "cross"):
        grid = Binning(
            [0, 7, 15, 30, 60] if kind == "auto" else [-60, -20, -7, 7, 20, 60],
            [0, 1, 3, 10],
            folded=kind == "auto",
        )
        first_pixels, second_pixels, bin_ids, pair_weights = [], [], [], []
        for first_index, forest in enumerate(forests):
            others = (
                list(enumerate(forests))[first_index + 1 :]
                if kind == "auto"
                else list(enumerate(quasars))
            )
            for second_index, other in others:
                if forest.targetid == other.targetid:
                    continue
                cosine = np.sin(forest.dec) * np.sin(other.dec) + np.cos(
                    forest.dec
                ) * np.cos(other.dec) * np.cos(forest.ra - other.ra)
                angle = np.arccos(np.clip(cosine, -1, 1))
                other_distances = np.atleast_1d(other.distance)
                other_weights = np.atleast_1d(other.weight)
                for i, distance in enumerate(forest.distance):
                    for j, other_distance in enumerate(other_distances):
                        parallel = (distance - other_distance) * np.cos(angle / 2)
                        if kind == "auto":
                            parallel = abs(parallel)
                        transverse = (distance + other_distance) * np.sin(angle / 2)
                        radial = (
                            np.searchsorted(grid.parallel_edges, parallel, side="right")
                            - 1
                        )
                        angular = (
                            np.searchsorted(
                                grid.transverse_edges, transverse, side="right"
                            )
                            - 1
                        )
                        if (
                            0 <= radial < len(grid.parallel_edges) - 1
                            and 0 <= angular < len(grid.transverse_edges) - 1
                        ):
                            first_pixels.append(offsets[first_index] + i)
                            second_pixels.append(
                                offsets[second_index] + j if kind == "auto" else 0
                            )
                            bin_ids.append(
                                radial * (len(grid.transverse_edges) - 1) + angular
                            )
                            pair_weights.append(forest.weight[i] * other_weights[j])
        first_pixels, second_pixels, bin_ids = [
            np.asarray(array, dtype=np.int64)
            for array in (first_pixels, second_pixels, bin_ids)
        ]
        pair_weights = np.array(pair_weights)
        normalization = np.bincount(bin_ids, weights=pair_weights, minlength=grid.size)
        measured = measure_realizations(
            samples,
            first_pixels,
            second_pixels,
            bin_ids,
            pair_weights,
            normalization,
            kind == "auto",
        )
        predicted = (
            auto_covariance(forests, covariance, grid)
            if kind == "auto"
            else cross_covariance(forests, quasars, covariance, grid)
        )
        np.testing.assert_allclose(
            predicted["weights"], normalization, rtol=2e-13, atol=1e-13
        )
        # Select from independent realizations, never from the prediction: a
        # missing or negative theoretical row must remain visible to this test.
        empirical_diagonal = np.mean(measured**2, axis=0)
        populated = normalization > 0
        assert np.all(
            np.isfinite(predicted["covariance"][np.ix_(populated, populated)])
        )
        mask = populated & (empirical_diagonal > empirical_diagonal.max() * 1e-11)
        assert mask.sum() >= 4
        values = measured[:, mask]
        empirical = values.T @ values / realizations
        products_second_moment = (values**2).T @ (values**2) / realizations
        # The ensemble estimator mean is exactly zero: different forests are
        # independent. Estimate errors of E[x_A x_B] from its own fourth moments.
        variance_product = products_second_moment - empirical**2
        assert np.all(variance_product > 0)
        error = np.sqrt(variance_product / (realizations - 1))
        theory = predicted["covariance"][np.ix_(mask, mask)]
        score = np.abs(empirical - theory) / error
        print(
            {
                "kind": kind,
                "rebin_factor": 3,
                "realizations": realizations,
                "tested_bins": int(mask.sum()),
                "max_monte_carlo_residual": float(score.max()),
            }
        )
        assert score.max() < 6
