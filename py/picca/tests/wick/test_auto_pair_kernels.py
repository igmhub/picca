"""Exactness of the sparse leading auto Wick terms against the exact covariance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.tests.wick.brute_force_references import (
    RELATIVE_TOLERANCE,
    relative_difference,
)
from picca.tests.wick.synthetic_catalogues import synthetic_patch
from picca.wick import Binning, auto_covariance
from picca.wick.leading_terms.auto_pair_kernels import (
    auto_covariance_leading,
    pair_leading_terms,
)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_numerators_match_exact_covariance(seed):
    """Reproduce the exact T1-T3 numerators and weights of a patch."""
    forests, blocks = synthetic_patch(seed)
    binning = Binning(np.arange(0, 41, 4), np.arange(0, 41, 8))

    def covariance(first, second):
        """Return the same-forest block."""
        assert first == second
        return blocks[first]

    reference = auto_covariance(forests, covariance, binning, return_numerators=True)
    sparse = auto_covariance_leading(forests, covariance, binning, return_numerators=True)
    assert np.abs(reference["numerators"]["T3"]).max() > 0
    assert relative_difference(reference["numerators"], sparse["numerators"]) < RELATIVE_TOLERANCE
    assert_allclose(sparse["weights"], reference["weights"], rtol=1e-15, atol=0)


def test_normalized_output_and_term_subset():
    """Normalized terms and a T3-only selection agree with the exact covariance."""
    forests, blocks = synthetic_patch(7)
    binning = Binning(np.arange(0, 41, 4), np.arange(0, 41, 8))

    def covariance(first, second):
        """Return the same-forest block."""
        return blocks[first]

    reference = auto_covariance(forests, covariance, binning, terms=("T3",))
    sparse = auto_covariance_leading(forests, covariance, binning, terms=("T3",))
    assert set(sparse["terms"]) == {"T3"}
    valid = reference["valid_bins"]
    assert_allclose(
        sparse["covariance"][np.ix_(valid, valid)],
        reference["covariance"][np.ix_(valid, valid)],
        rtol=0,
        atol=RELATIVE_TOLERANCE * np.nanmax(np.abs(reference["covariance"])),
    )


def test_pair_orientation_and_chunking():
    """Exchanging forests and chunking the T3 product leave the pair unchanged."""
    rng = np.random.default_rng(11)
    n_first, n_second, n_bin = 9, 14, 6
    bins = rng.integers(-1, n_bin, size=(n_first, n_second))
    weights = rng.uniform(0.1, 1.0, size=(n_first, n_second))
    within_first = rng.normal(size=(n_first, n_first))
    within_first = within_first @ within_first.T
    within_second = rng.normal(size=(n_second, n_second))
    within_second = within_second @ within_second.T

    # Brute-force quadruple sum of the full product S_f H_B S_g^T.
    active, numerators = pair_leading_terms(bins, weights, within_first, within_second)
    full = np.zeros((len(active), len(active)))
    for a, left in enumerate(active):
        for b, right in enumerate(active):
            left_matrix = np.where(bins == left, weights, 0.0)
            right_matrix = np.where(bins == right, weights, 0.0)
            full[a, b] = np.sum(left_matrix * (within_first @ right_matrix @ within_second.T))
    total = numerators["T1"] + numerators["T2"] + numerators["T3"]
    assert_allclose(total, full, rtol=1e-12, atol=1e-12 * np.abs(full).max())

    swapped_active, swapped = pair_leading_terms(
        bins.T, weights.T, within_second, within_first, chunk_memory_mb=1e-6, row_block=2
    )
    assert np.array_equal(active, swapped_active)
    scale = np.abs(full).max()
    for term in numerators:
        assert_allclose(swapped[term], numerators[term], rtol=0, atol=1e-13 * scale)


def test_rejects_optional_terms():
    """Only the leading terms are available in the sparse path."""
    forests, blocks = synthetic_patch(3)
    with pytest.raises(ValueError):
        auto_covariance_leading(
            forests, lambda i, j: blocks[i], Binning([0, 4], [0, 4]), terms=("T4",)
        )
