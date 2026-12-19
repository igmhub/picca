"""Tests of the factorized leading auto Wick terms (picca.wick.factorized_auto)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Binning, Forest, PixelGridCovariance, SkyNeighbours
from picca.wick.factorized_auto import (
    CoverageShapes,
    ForestClasses,
    PixelGrid,
    ThetaGrid,
    WeightModel,
    factorized_auto_covariance,
)
from picca.wick.leading_terms.auto_pair_kernels import auto_covariance_leading

LYA = 1215.67
STEP = 2.4
ORIGIN = 3600.8
DELTA = 1e-3  # angular spacing of the synthetic forests, radians


def distances(z):
    """Toy radial and transverse comoving distances (h^-1 Mpc)."""
    return 3000.0 * z, 3000.0 * z


def shape(lam):
    """Weight shape of the synthetic forests."""
    return 1.0 + 0.5 * np.sin(lam / 40.0)


def pixel_table(forests=()):
    """Synthetic pixel-grid same-forest table on the grid of the synthetic forests."""
    n_grid = 600
    lag = np.arange(n_grid)
    variance = 0.3 + 0.1 * np.cos(lag / 30.0)
    correlation = np.exp(-lag / 5.0) * np.cos(lag / 9.0)
    pairs = np.ones(n_grid)
    return PixelGridCovariance(forests, PixelGrid(False, ORIGIN, STEP), variance, correlation,
                               pairs, pairs, input_projected=True, cache_size=64)


def make_forest(index, first, last, gap=0, missing=()):
    """Forest on the common grid between grid pixels first and last (inclusive).

    gap removes a central run of pixels as the representative forests do; missing removes
    the given grid pixels (common mask). Forests lie on the equator, DELTA apart.
    """
    grid = np.arange(first, last + 1)
    grid = grid[~np.isin(grid, missing)]
    if gap:
        start = (len(grid) - gap) // 2
        grid = np.delete(grid, np.arange(start, start + gap))
    lam = ORIGIN + STEP * grid
    z = lam / LYA - 1
    r, d = distances(z)
    amplitude = 0.5 if index % 2 == 0 else 1.5  # pairs average to 1 at every wavelength
    return Forest(index, index * DELTA, 0.0, r, d, amplitude * shape(lam), np.log10(lam))


def catalogue(missing=()):
    """Eight forests: four geometries (two ranges, one with a gap), two amplitudes each."""
    geometries = [(0, 50, 0), (20, 70, 0), (0, 50, 8), (20, 70, 0)]
    forests = []
    for index in range(8):
        first, last, gap = geometries[index // 2]
        forests.append(make_forest(index, first, last, gap, missing))
    return forests


def centred_grid(n):
    """θ grid whose bin centres are the forest separations k DELTA."""
    return ThetaGrid(np.concatenate([[0.0], (np.arange(n) + 0.5) * DELTA]))


def test_hybrid_theta_grid():
    """Fine steps up to the switch, coarse steps beyond, complete coverage."""
    grid = ThetaGrid.hybrid(np.radians(1.0), np.radians(0.1), np.radians(0.0025),
                            np.radians(0.01))
    steps = np.degrees(np.diff(grid.edges))
    assert_allclose(steps[:40], 0.0025)
    assert_allclose(steps[40:], 0.01)
    assert np.degrees(grid.edges[-1]) >= 1.0 - 1e-12
    theta = np.radians([0.0, 0.001, 0.1, 0.5, 2.0])
    index = grid.index(theta)
    assert index[0] == 0 and index[-1] == -1
    inside = index >= 0
    assert np.all(grid.edges[index[inside]] <= theta[inside])
    assert np.all(theta[inside] < grid.edges[index[inside] + 1])


def test_weight_model_recovers_amplitudes():
    """Exactly factorized weights give mw = shape and the amplitudes."""
    forests = catalogue()
    grid = PixelGrid.from_forests(forests)
    assert not grid.logarithmic
    assert_allclose(grid.step, STEP, rtol=1e-9)
    model = WeightModel(forests, grid)
    assert_allclose(model.amplitudes, [0.5, 1.5] * 4, rtol=1e-9)
    assert model.residual_rms(forests) < 1e-9


def test_amplitude_preserves_weight_sums():
    """a_f = Σ w / Σ mw keeps Σ w of every forest."""
    forests = catalogue()
    grid = PixelGrid.from_forests(forests)
    rng = np.random.default_rng(3)
    for forest in forests:  # distort the weight shape within each forest
        forest.weight[:] = forest.weight * (1 + 0.3 * rng.uniform(-1, 1, len(forest.weight)))
    model = WeightModel(forests, grid)
    true = np.array([f.weight.sum() for f in forests])
    predicted = [a * model.shape(f.log_lambda).sum() for a, f in zip(model.amplitudes, forests)]
    assert_allclose(predicted, true, rtol=1e-12)


@pytest.mark.parametrize("missing", [(), (30, 31)])
def test_exact_for_factorized_classes(missing):
    """Forests of one class with the same weight shape and mask (amplitudes aside): the
    class mean and pair moments are exact, so is the factorized covariance."""
    forests = [make_forest(i, *((0, 50) if i < 4 else (20, 70)), missing=missing)
               for i in range(8)]
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    reference = auto_covariance_leading(forests, pixel_table(forests), binning,
                                        return_numerators=False)
    result = run(forests)
    assert result["diagnostics"]["n_classes"] == 2
    assert_allclose(result["diagnostics"]["coverage_summary"][1], 1.0, rtol=1e-10)
    assert_allclose(result["weights"], reference["weights"], rtol=1e-10)
    valid = reference["valid_bins"]
    assert valid.sum() > 10
    for term in ("T1", "T2", "T3"):
        ref = reference["terms"][term][np.ix_(valid, valid)]
        assert_allclose(result["terms"][term][np.ix_(valid, valid)], ref, rtol=1e-8,
                        atol=1e-12 * np.abs(ref).max())


def test_theta_rounding_changes_result():
    """Off-centre separations are moved to the bin centre (sanity of the θ binning)."""
    forests = catalogue()
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    shifted = ThetaGrid(np.concatenate([[0.0], (np.arange(len(forests)) + 0.9) * DELTA]))
    common = dict(neighbours=SkyNeighbours(forests, 40.0), pair_rule="index",
                  lambda_class_step=10.0)
    a = factorized_auto_covariance(forests, [1] * 8, pixel_table(), binning, distances, LYA,
                                   theta_grid=centred_grid(8), **common)
    b = factorized_auto_covariance(forests, [1] * 8, pixel_table(), binning, distances, LYA,
                                   theta_grid=shifted, **common)
    assert not np.allclose(a["weights"], b["weights"])


def test_redshift_classes():
    """With z_qso, forests are classed by z_qso bins; without, by wavelength range."""
    from dataclasses import replace

    forests = catalogue()
    grid = PixelGrid.from_forests(forests)
    by_lambda = ForestClasses(forests, [1] * 8, grid, lambda_class_step=10.0)
    assert not by_lambda.by_redshift and by_lambda.size == 2
    z = [2.01, 2.01, 2.11, 2.11, 2.02, 2.02, 2.12, 2.12]
    with_z = [replace(f, z_qso=zq) for f, zq in zip(forests, z)]
    by_z = ForestClasses(with_z, [1] * 8, grid, z_class_step=0.05)
    assert by_z.by_redshift and by_z.size == 2
    assert by_z.labels[0] == by_z.labels[4] and by_z.labels[2] == by_z.labels[6]
    assert by_z.labels[0] != by_z.labels[2]
    orders = [0, 1] * 4
    assert ForestClasses(with_z, orders, grid, z_class_step=0.05).size == 4
    with pytest.raises(ValueError, match="positive"):
        ForestClasses(with_z, [1] * 8, grid, z_class_step=0.0)


def run(forests, **options):
    """Factorized covariance of the synthetic catalogues (θ at the pair separations)."""
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    return factorized_auto_covariance(
        forests, [1] * len(forests), pixel_table(), binning, distances, LYA,
        neighbours=SkyNeighbours(forests, 40.0),
        theta_grid=centred_grid(len(forests)), pair_rule="index", lambda_class_step=10.0,
        **options)


def coverage_of(forests, lambda_class_step=10.0):
    """Weight model, classes and class coverage shapes of a catalogue."""
    grid = PixelGrid.from_forests(forests)
    model = WeightModel(forests, grid)
    classes = ForestClasses(forests, [1] * len(forests), grid,
                            lambda_class_step=lambda_class_step)
    return model, classes, CoverageShapes(forests, grid, model, classes.labels, classes.size)


def test_coverage_shapes():
    """Missing pixels count as zeros: mw1 = (1 - p) mw; M = (1 - p) mw² within the mask,
    (1 - p)-weighted products across it."""
    forests = [make_forest(i, 0, 50, missing=(20, 21, 22) if i < 2 else ()) for i in range(8)]
    model, classes, coverage = coverage_of(forests)
    assert classes.size == 1
    assert_allclose(model.amplitudes, [0.5, 1.5] * 4, rtol=1e-12)
    index = coverage.pixels(0)
    assert_allclose(index, np.arange(51))
    s = shape(ORIGIN + STEP * index)
    masked = np.isin(index, (20, 21, 22))
    assert_allclose(coverage.linear(0, index), np.where(masked, 6 / 8, 1.0) * s, rtol=1e-10)
    # amplitudes² of the two masked forests: 0.25 + 2.25 of 10
    kept = np.where(masked, 1 - 2.5 / 10, 1.0)
    expected = np.outer(s, s) * np.where(np.outer(masked, masked), 1 - 2.5 / 10,
                                         np.minimum.outer(kept, kept))
    assert_allclose(coverage.moment(0, index), expected, rtol=1e-10)


def test_coverage_moments_of_forest_ends():
    """Pixel pairs that no member contains have M_C = 0 although mw1_C > 0 at both."""
    forests = [make_forest(i, 0, 30) for i in range(4)] + [make_forest(i, 20, 50)
                                                           for i in range(4, 8)]
    model, classes, coverage = coverage_of(forests, lambda_class_step=1000.0)
    assert classes.size == 1
    index = coverage.pixels(0)
    assert_allclose(index, np.arange(51))
    moment = coverage.moment(0, index)
    assert coverage.linear(0, 0) > 0 and coverage.linear(0, 50) > 0
    assert moment[0, 50] == 0 and moment[0, 30] > 0 and moment[20, 50] > 0


def test_coverage_moments_reproduce_weight_products():
    """Per class: Σ_f a_f mw1_C = Σ_f w_f and Σ_f a_f² M_C = Σ_f w_f ⊗ w_f (padded)."""
    rng = np.random.default_rng(5)
    forests = []
    for i in range(12):
        first = int(rng.integers(0, 20))
        forest = make_forest(i, first, first + int(rng.integers(30, 45)),
                             missing=tuple(rng.choice(np.arange(first, first + 30), 5)))
        forest.weight[:] *= rng.uniform(0.2, 3.0) * (
            1 + 0.3 * rng.uniform(-1, 1, len(forest.weight)))
        forests.append(forest)
    model, classes, coverage = coverage_of(forests, lambda_class_step=30.0)
    grid = PixelGrid.from_forests(forests)
    for label in range(classes.size):
        members = np.flatnonzero(classes.labels == label)
        index = coverage.pixels(label)
        dense = np.zeros((len(members), index.max() + 1))
        for row, f in enumerate(members):
            dense[row, grid.index(forests[f].log_lambda)] = forests[f].weight
        dense = dense[:, index]
        a = model.amplitudes[members]
        assert_allclose(a.sum() * coverage.linear(label, index), dense.sum(0), rtol=1e-10)
        assert_allclose((a**2).sum() * coverage.moment(label, index), dense.T @ dense,
                        rtol=1e-10, atol=1e-14)
    assert coverage.summary()[1] > 1.0


def test_mean_coverage_with_masks():
    """Forests of one class with different masks: the weights follow the class coverage."""
    forests = catalogue()  # two forests with a central gap of 8 pixels
    result = run(forests)
    coverage, excess = result["diagnostics"]["coverage_summary"]
    assert 0.9 < coverage < 1.0 and excess > 1.0
    exact = auto_covariance_leading(forests, pixel_table(forests),
                                    Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0)))
    assert abs(result["weights"].sum() / exact["weights"].sum() - 1) < 0.02


def test_cli_defaults():
    """CLI defaults (all terms, measured same-forest table) and removed options."""
    from picca.wick.run_factorized import parse_arguments

    args = parse_arguments(["--out", "x.fits", "--in-dir", "d", "--xi2d", "x2.fits"])
    assert args.terms == ["T1", "T2", "T3", "TSX", "TXX"]
    assert args.xi1d is None and args.z_class_step == 0.1
    base = ["--out", "x.fits", "--in-dir", "d", "--nforest", "2"]
    for removed in (["--reproject"], ["--mask-model", "gaps"],
                    ["--weight-amplitude", "linear"], ["--no-common-mask"],
                    ["--z-class-step", "0"]):
        with pytest.raises(SystemExit):
            parse_arguments(base + removed)


def test_pair_histogram_moments():
    """n1 and n2 are the sums of the per-forest factor products over the pairs."""
    from picca.wick.factorized_auto import pair_histogram

    forests = catalogue()
    labels = np.zeros(len(forests), dtype=int)
    u1 = np.linspace(0.5, 2.0, len(forests))
    u2 = np.linspace(1.0, 3.0, len(forests))
    _, n1, n2, n_pairs = pair_histogram(forests, labels, u1, centred_grid(8),
                                        SkyNeighbours(forests, 40.0), 1, pair_rule="index",
                                        second=u2)
    first, second = np.triu_indices(len(forests), 1)
    # pairs beyond the transverse range are not candidates of the sky index
    assert n_pairs <= len(first)
    pairs = [(f, g) for f, g in zip(first, second)
             if g in SkyNeighbours(forests, 40.0).candidates(forests[f])]
    assert_allclose(n1.sum(), sum(u1[f] * u1[g] for f, g in pairs))
    assert_allclose(n2.sum(), sum(u2[f] * u2[g] for f, g in pairs))
