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
from picca.wick.leading_terms.auto_pair_kernels import auto_covariance_leading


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
