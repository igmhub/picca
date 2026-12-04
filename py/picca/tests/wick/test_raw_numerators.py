"""Combination of unnormalized numerators of disjoint workers before normalization."""

from itertools import combinations

import numpy as np
import pytest

from picca.tests.wick.synthetic_catalogues import example
from picca.wick import (
    Binning,
    auto_covariance,
    cross_covariance,
    projection_matrix,
)
from picca.wick.exact_covariance import normalize_numerators


def projected_inputs():
    """Construct unequal-length forests with mean-and-slope projected blocks.

    Returns
    -------
    forests, quasars : list
        Deterministic small synthetic catalogues.
    blocks : dict of ndarray
        Dimensionless intraforest covariances indexed by physical forest ID.
    """
    forests, quasars, raw, offsets = example()
    blocks = {}
    for index, forest in enumerate(forests):
        selection = slice(offsets[index], offsets[index + 1])
        projection = projection_matrix(forest.log_lambda, forest.weight, order=1)
        blocks[forest.targetid] = projection @ raw[selection, selection] @ projection.T
    return forests, quasars, blocks


def provider_for(forests, blocks):
    """Build a covariance provider with indices local to a forest selection.

    Parameters
    ----------
    forests : sequence of Forest
        Selection whose indices the caller will use.
    blocks : dict of ndarray
        Covariance blocks keyed by physical forest ID.

    Returns
    -------
    callable
        Same-forest provider that rejects interforest requests.
    """

    def covariance(first, second):
        """Return a projected block for equal local forest indices.

        Parameters
        ----------
        first, second : int
            Equal indices in the selected forest list.

        Returns
        -------
        ndarray
            Same-forest pixel covariance, dimensionless.
        """
        assert first == second
        return blocks[forests[first].targetid]

    return covariance


@pytest.mark.parametrize("kind", ["auto", "cross"])
def test_disjoint_raw_reduction(kind):
    """Normalize once after combining disjoint workers, including an idle worker.

    Parameters
    ----------
    kind : str
        Auto or fixed-catalogue cross estimator.

    Returns
    -------
    None
        Assert every term, total, weights and populated-bin mask against the
        unchanged default API. Raw empty bins must contain zeros, not NaNs.
    """
    forests, quasars, blocks = projected_inputs()
    if kind == "auto":
        grid = Binning([0, 5, 15, 50], [0, 3, 10, 20])
        covariance = provider_for(forests, blocks)
        expected = auto_covariance(forests, covariance, grid)
        pairs = list(combinations(range(len(forests)), 2))
        workers = [
            auto_covariance(
                forests, covariance, grid, neighbours=part, return_numerators=True
            )
            for part in (pairs[:1], pairs[1:], [])
        ]
    else:
        grid = Binning([-50, -5, 5, 50], [0, 3, 10, 20], folded=False)
        expected = cross_covariance(
            forests, quasars, provider_for(forests, blocks), grid
        )
        workers = [
            cross_covariance(
                part, quasars, provider_for(part, blocks), grid, return_numerators=True
            )
            for part in (forests[:1], forests[1:], [])
        ]
    totals = {
        name: np.zeros_like(array) for name, array in workers[0]["numerators"].items()
    }
    weights = np.zeros_like(expected["weights"])
    for worker in workers:
        assert set(worker) == {"numerators", "weights", "valid_bins"}
        np.testing.assert_array_equal(worker["valid_bins"], worker["weights"] > 0)
        weights += worker["weights"]
        for name, array in worker["numerators"].items():
            assert np.isfinite(array).all()
            np.testing.assert_array_equal(array[~worker["valid_bins"]], 0)
            totals[name] += array
    assert not workers[-1]["valid_bins"].any()
    assert any(
        np.any(~worker["valid_bins"] & expected["valid_bins"]) for worker in workers
    )
    actual = normalize_numerators(totals, weights, None)
    np.testing.assert_allclose(
        actual["weights"], expected["weights"], rtol=2e-12, atol=1e-13
    )
    np.testing.assert_array_equal(actual["valid_bins"], expected["valid_bins"])
    for name, array in expected["terms"].items():
        np.testing.assert_allclose(actual["terms"][name], array, rtol=2e-12, atol=1e-13)
    np.testing.assert_allclose(
        actual["covariance"], expected["covariance"], rtol=2e-12, atol=1e-13
    )


@pytest.mark.parametrize("value", [None, 1, "yes"])
def test_raw_option_type(value):
    """Reject ambiguous raw-output requests before accumulation.

    Parameters
    ----------
    value : object
        Deliberately non-Boolean raw-output selection.

    Returns
    -------
    None
        Assert TypeError for both estimator entry points.
    """
    forests, quasars, blocks = projected_inputs()
    covariance = provider_for(forests, blocks)
    with pytest.raises(TypeError, match="Boolean"):
        auto_covariance(
            forests, covariance, Binning([0, 50], [0, 20]), return_numerators=value
        )
    with pytest.raises(TypeError, match="Boolean"):
        cross_covariance(
            forests,
            quasars,
            covariance,
            Binning([-50, 50], [0, 20], folded=False),
            return_numerators=value,
        )
