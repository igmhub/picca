"""Regression tests of the Xi1D accumulation in picca.cf.

Pixels are placed so that several of them fall in the same log-wavelength bin,
which the former fancy-indexed accumulation summed incorrectly. The results of
cf.compute_xi_1d and cf.compute_xi_1d_cross are compared with a direct sum over
pixel pairs; the tolerance (1e-13 absolute) allows only for round-off.
"""

from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from picca import cf

LOG_LAMBDA_MIN = 3.5
DELTA_LOG_LAMBDA = 0.001
NUM_BINS = 5


def projected_forest(offsets, weights, values, thingid=0):
    """Build a forest whose deltas have the weighted mean and slope removed.

    Parameters
    ----------
    offsets : sequence of float
        Pixel positions in units of DELTA_LOG_LAMBDA above LOG_LAMBDA_MIN.
    weights : sequence of float
        Pixel weights.
    values : sequence of float
        Deltas before projection.
    thingid : int, default=0
        Object identifier, used to match forests in the cross-correlation.

    Returns
    -------
    types.SimpleNamespace
        Forest with attributes log_lambda, weights, delta and thingid.
    """
    log_lambda = LOG_LAMBDA_MIN + np.asarray(offsets) * DELTA_LOG_LAMBDA
    weights = np.asarray(weights, dtype=float)
    values = np.asarray(values, dtype=float)

    # Weighted projection of the constant and linear continuum modes.
    centred = log_lambda - np.average(log_lambda, weights=weights)
    delta = values - np.average(values, weights=weights)
    delta -= centred * np.sum(weights * centred * values) / np.sum(weights * centred**2)
    return SimpleNamespace(log_lambda=log_lambda, weights=weights, delta=delta, thingid=thingid)


def set_module_state(monkeypatch, data, data2=None):
    """Set the module-level variables read by the cf Xi1D functions.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture restoring the variables after the test.
    data : list of types.SimpleNamespace
        Forests of the first field, all in HEALPix pixel 0.
    data2 : list of types.SimpleNamespace or None, default=None
        Forests of the second field, all in HEALPix pixel 0.
    """
    state = {
        "data": {0: data},
        "num_data": len(data),
        "num_pixels": NUM_BINS,
        "log_lambda_min": LOG_LAMBDA_MIN,
        "log_lambda_max": LOG_LAMBDA_MIN + (NUM_BINS - 1) * DELTA_LOG_LAMBDA,
        "delta_log_lambda": DELTA_LOG_LAMBDA,
        "counter": SimpleNamespace(value=0),
        "lock": Lock(),
    }
    if data2 is not None:
        state["data2"] = {0: np.array(data2)}
    for name, value in state.items():
        monkeypatch.setattr(cf, name, value)


def direct_pair_sum(row_forest, column_forest):
    """Sum all pixel pairs of two forests in the flattened wavelength-pair table.

    Parameters
    ----------
    row_forest, column_forest : types.SimpleNamespace
        Forests whose wavelength bins give the row and the column of each pair.

    Returns
    -------
    weights : ndarray of float, shape (NUM_BINS**2,)
        Sum of pair weights.
    xi : ndarray of float, shape (NUM_BINS**2,)
        Weighted mean of delta products, zero in empty bins.
    count : ndarray of int, shape (NUM_BINS**2,)
        Number of pairs with positive weight.
    """
    weights = np.zeros(NUM_BINS**2)
    numerator = np.zeros(NUM_BINS**2)
    count = np.zeros(NUM_BINS**2, dtype=int)

    def wavelength_bins(forest):
        return np.floor((forest.log_lambda - LOG_LAMBDA_MIN) / DELTA_LOG_LAMBDA + 0.5).astype(int)

    for i, row_bin in enumerate(wavelength_bins(row_forest)):
        for j, column_bin in enumerate(wavelength_bins(column_forest)):
            index = row_bin * NUM_BINS + column_bin
            pair_weight = row_forest.weights[i] * column_forest.weights[j]
            weights[index] += pair_weight
            numerator[index] += pair_weight * row_forest.delta[i] * column_forest.delta[j]
            count[index] += 1

    xi = np.divide(numerator, weights, out=np.zeros_like(numerator), where=weights > 0)
    return weights, xi, count


@pytest.mark.parametrize("offsets", [[0, 0.2, 0.4, 1.2], [0, 1.1, 2.1, 3.1]])
def test_xi1d_auto_accumulation(monkeypatch, offsets):
    """The auto Xi1D equals the direct pair sum, with and without repeated bins."""
    forest = projected_forest(offsets, [1.0, 2.0, 3.0, 4.0], [0.2, -0.3, 0.8, -0.1])
    set_module_state(monkeypatch, [forest])

    weights, xi, count = cf.compute_xi_1d(0)
    expected_weights, expected_xi, expected_count = direct_pair_sum(forest, forest)

    assert_allclose(weights, expected_weights, rtol=0, atol=1e-13)
    assert_allclose(xi, expected_xi, rtol=0, atol=1e-13)
    assert_array_equal(count, expected_count)


def test_xi1d_cross_accumulation(monkeypatch):
    """The cross Xi1D equals the direct pair sum over forests of the same object.

    Both forests have repeated wavelength bins, and the second field contains a
    forest of another object, which must not contribute. Rows of the table are
    wavelength bins of the second-field forest, as in the original picca index.
    """
    forest1 = projected_forest(
        [0, 0.3, 1.2, 2.4], [1.0, 2.0, 3.0, 4.0], [0.2, -0.3, 0.8, -0.1], thingid=7
    )
    forest2 = projected_forest(
        [0.1, 1.0, 1.3, 3.0], [2.0, 1.0, 0.5, 3.0], [-0.4, 0.1, 0.6, 0.3], thingid=7
    )
    other_object = projected_forest(
        [0, 1, 2, 3], [1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 2.0, 0.5], thingid=8
    )
    set_module_state(monkeypatch, [forest1], data2=[other_object, forest2])

    weights, xi, count = cf.compute_xi_1d_cross(0)
    expected_weights, expected_xi, expected_count = direct_pair_sum(forest2, forest1)

    assert_allclose(weights, expected_weights, rtol=0, atol=1e-13)
    assert_allclose(xi, expected_xi, rtol=0, atol=1e-13)
    assert_array_equal(count, expected_count)


@pytest.mark.parametrize("bad_bin", [-1, NUM_BINS])
@pytest.mark.parametrize("bad_side", ["row", "column"])
def test_xi1d_pairs_rejects_out_of_range_bins(bad_side, bad_bin):
    """A wavelength bin outside [0, NUM_BINS) raises IndexError.

    numba does not check array bounds, so the kernel checks the bins itself;
    the accumulation arrays must be left untouched.
    """
    good_bins = np.array([0, 2, NUM_BINS - 1])
    bad_bins = np.array([0, bad_bin, 1])
    row_bins, column_bins = (bad_bins, good_bins) if bad_side == "row" else (good_bins, bad_bins)
    unit = np.ones(3)

    numerator = np.zeros(NUM_BINS**2)
    weight_sum = np.zeros(NUM_BINS**2)
    count = np.zeros(NUM_BINS**2, dtype=np.int64)
    with pytest.raises(IndexError):
        cf.compute_xi_1d_pairs(
            row_bins, unit, unit, column_bins, unit, unit, numerator, weight_sum, count, NUM_BINS
        )

    assert not numerator.any()
    assert not weight_sum.any()
    assert not count.any()


@pytest.mark.parametrize("x_correlation", [False, True])
def test_compile_xi1d_pairs_matches_measurement_types(monkeypatch, x_correlation):
    """The warm-up compiles the specialization later used by the measurement.

    picca_cf1d calls cf.compile_xi_1d_pairs before forking its pool; if the
    measurement then needed another specialization, every worker would compile
    it again. The number of compiled signatures must therefore not change when
    the measurement runs after the warm-up.
    """
    forest1 = projected_forest([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0], [0.2, -0.3, 0.8, -0.1])
    forest2 = projected_forest([0, 1, 2, 3], [2.0, 1.0, 0.5, 3.0], [-0.4, 0.1, 0.6, 0.3])
    set_module_state(monkeypatch, [forest1], data2=[forest2] if x_correlation else None)
    monkeypatch.setattr(cf, "x_correlation", x_correlation)

    cf.compile_xi_1d_pairs()
    num_signatures = len(cf.compute_xi_1d_pairs.signatures)
    assert num_signatures >= 1

    if x_correlation:
        cf.compute_xi_1d_cross(0)
    else:
        cf.compute_xi_1d(0)
    assert len(cf.compute_xi_1d_pairs.signatures) == num_signatures


def test_cf1d_progress_counter_counts_forests(monkeypatch):
    """corr_func advances the progress counter once per forest, not once more per pixel.

    The progress percentage is the counter divided by the number of forests.
    """
    from picca.bin import picca_cf1d

    forests = [
        projected_forest([0, 1, 2, 3], [1.0, 2.0, 3.0, 4.0], [0.2, -0.3, 0.8, -0.1]),
        projected_forest([0, 1, 2, 3], [2.0, 1.0, 0.5, 3.0], [-0.4, 0.1, 0.6, 0.3]),
    ]
    set_module_state(monkeypatch, forests)
    monkeypatch.setattr(cf, "x_correlation", False)

    picca_cf1d.corr_func(0)
    assert cf.counter.value == len(forests)
