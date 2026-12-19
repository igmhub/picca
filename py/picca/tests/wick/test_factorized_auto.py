"""Tests of the factorized leading auto Wick terms (picca.wick.factorized_auto)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import Binning, Forest, PixelGridCovariance, SkyNeighbours
from picca.wick.factorized_auto import (
    DEFAULT_MASK_FRACTION_EDGES,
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


def pixel_table(forests=(), reproject=None):
    """Synthetic pixel-grid same-forest table on the grid of the synthetic forests.

    reproject defaults to True when forests are given (exact references), as the
    factorized runs of these tests.
    """
    n_grid = 600
    lag = np.arange(n_grid)
    variance = 0.3 + 0.1 * np.cos(lag / 30.0)
    correlation = np.exp(-lag / 5.0) * np.cos(lag / 9.0)
    pairs = np.ones(n_grid)
    reproject = bool(forests) if reproject is None else reproject
    orders = [1] * len(forests)
    return PixelGridCovariance(forests, PixelGrid(False, ORIGIN, STEP), variance, correlation,
                               pairs, pairs, input_projected=True, reproject=reproject,
                               projection_orders=orders if reproject else None, cache_size=64)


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
    least = WeightModel(forests, grid, amplitude="least-squares")
    assert_allclose(least.amplitudes, [0.5, 1.5] * 4, rtol=1e-9)


def test_linear_amplitude_preserves_weight_sums():
    """The linear amplitude keeps Σ w of every forest; least squares does not in general."""
    forests = catalogue()
    grid = PixelGrid.from_forests(forests)
    rng = np.random.default_rng(3)
    for forest in forests:  # distort the weight shape within each forest
        forest.weight[:] = forest.weight * (1 + 0.3 * rng.uniform(-1, 1, len(forest.weight)))
    linear = WeightModel(forests, grid)
    least = WeightModel(forests, grid, amplitude="least-squares")
    true = np.array([f.weight.sum() for f in forests])
    model = [a * linear.shape(f.log_lambda).sum() for a, f in zip(linear.amplitudes, forests)]
    assert_allclose(model, true, rtol=1e-12)
    model = [a * least.shape(f.log_lambda).sum() for a, f in zip(least.amplitudes, forests)]
    assert not np.allclose(model, true, rtol=1e-3)
    with pytest.raises(ValueError):
        WeightModel(forests, grid, amplitude="quadratic")


def test_mask_models():
    """Common mask and gap classes of the four mask models."""
    missing = (30, 31)  # missing in every forest that covers them: common mask
    forests = catalogue(missing)
    grid = PixelGrid.from_forests(forests)
    orders = [1] * len(forests)
    full = ForestClasses(forests, orders, grid, lambda_class_step=10.0)
    assert full.common_mask[30] and full.common_mask[31] and full.common_mask.sum() == 2
    lengths = {len(f.weight) for f in forests}
    assert {len(full.pixels(c)) for c in range(full.size)} == lengths
    v5 = ForestClasses(forests, orders, grid, lambda_class_step=10.0,
                       mask_fraction_edges=None, common_mask_threshold=None)
    assert v5.common_mask.sum() == 0
    assert {len(v5.pixels(c)) for c in range(v5.size)} == {51}
    v8 = ForestClasses(forests, orders, grid, lambda_class_step=10.0, mask_fraction_edges=None)
    assert {len(v8.pixels(c)) for c in range(v8.size)} == {49}
    v9 = ForestClasses(forests, orders, grid, lambda_class_step=10.0,
                       mask_fraction_edges=(0.0, 1.0))
    # one gap class: the mean masked fraction, 8 of 49 pixels in 2 of 8 forests
    assert v9.size == 2
    assert_allclose([v9.classes[c].masked_fraction for c in range(2)],
                    [8 / 49 / 2, 0.0], atol=1e-12)


GAPS = {"kept_fraction": False, "mask_fraction_edges": DEFAULT_MASK_FRACTION_EDGES}


@pytest.mark.parametrize("missing", [(), (30, 31)])
def test_exact_for_representative_catalogue(missing):
    """Forests that are their own representatives reproduce the exact leading terms. The
    catalogue has a gapped forest, its own representative only with gap classes."""
    forests = catalogue(missing)
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    exact_provider = pixel_table(forests)
    reference = auto_covariance_leading(forests, exact_provider, binning,
                                        return_numerators=False)
    result = factorized_auto_covariance(
        forests, [1] * len(forests), pixel_table(), binning, distances, LYA,
        neighbours=SkyNeighbours(forests, 40.0), reproject=True,
        theta_grid=centred_grid(len(forests)), pair_rule="index", lambda_class_step=10.0,
        **GAPS)
    assert result["diagnostics"]["n_classes"] == 3
    assert_allclose(result["weights"], reference["weights"], rtol=1e-10)
    valid = reference["valid_bins"]
    assert valid.sum() > 10
    for term in ("T1", "T2", "T3"):
        assert_allclose(result["terms"][term][np.ix_(valid, valid)],
                        reference["terms"][term][np.ix_(valid, valid)],
                        rtol=1e-8, atol=1e-12 * np.abs(reference["terms"][term][np.ix_(valid, valid)]).max())


def test_theta_rounding_changes_result():
    """Off-centre separations are moved to the bin centre (sanity of the θ binning)."""
    forests = catalogue()
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    shifted = ThetaGrid(np.concatenate([[0.0], (np.arange(len(forests)) + 0.9) * DELTA]))
    common = dict(neighbours=SkyNeighbours(forests, 40.0), reproject=True, pair_rule="index",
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
    by_lambda = ForestClasses(forests, [1] * 8, grid, lambda_class_step=10.0,
                              mask_fraction_edges=None)
    assert not by_lambda.by_redshift and by_lambda.size == 2
    # geometries 0 and 2 share a z_qso bin; 1 and 3 a second one
    z = [2.01, 2.01, 2.11, 2.11, 2.02, 2.02, 2.12, 2.12]
    with_z = [replace(f, z_qso=zq) for f, zq in zip(forests, z)]
    by_z = ForestClasses(with_z, [1] * 8, grid, z_class_step=0.05)
    assert by_z.by_redshift
    assert by_z.size == 3  # z bins (2.00-2.05, 2.10-2.15) x gap classes of the first bin
    assert by_z.labels[0] == by_z.labels[1] and by_z.labels[2] == by_z.labels[6]


def run(forests, **options):
    """Factorized covariance of the synthetic catalogues (θ at the pair separations)."""
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    return factorized_auto_covariance(
        forests, [1] * len(forests), pixel_table(), binning, distances, LYA,
        neighbours=SkyNeighbours(forests, 40.0), reproject=True,
        theta_grid=centred_grid(len(forests)), pair_rule="index", lambda_class_step=10.0,
        **options)


def test_kept_fraction_without_masks_is_unchanged():
    """Forests equal to their complete representatives have r_f = 1: same result."""
    forests = [make_forest(i, *((0, 50) if i < 4 else (20, 70))) for i in range(8)]
    reference = run(forests, kept_fraction=False)
    kept = run(forests)
    assert kept["diagnostics"]["mean_kept_fraction"] == pytest.approx(1.0)
    assert_allclose(kept["weights"], reference["weights"], rtol=1e-12)
    assert_allclose(kept["covariance"], reference["covariance"], rtol=1e-10, equal_nan=True)


def test_kept_fraction_corrects_the_mask_level():
    """With masked forests, the kept fractions restore the weight level of the exact terms."""
    forests = catalogue()
    binning = Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0))
    exact = auto_covariance_leading(forests, pixel_table(forests), binning)
    complete = run(forests, kept_fraction=False)
    kept = run(forests)
    total = exact["weights"].sum()
    assert abs(kept["weights"].sum() / total - 1) < 0.25 * abs(complete["weights"].sum() / total - 1)
    assert 0.9 < kept["diagnostics"]["mean_kept_fraction"] < 1.0


def coverage_of(forests, lambda_class_step=10.0):
    """Weight model, classes and class coverage shapes of a catalogue."""
    grid = PixelGrid.from_forests(forests)
    model = WeightModel(forests, grid)
    classes = ForestClasses(forests, [1] * len(forests), grid,
                            lambda_class_step=lambda_class_step, mask_fraction_edges=None,
                            common_mask_threshold=None)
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


def test_mean_coverage_without_masks_is_unchanged():
    """Complete, exactly factorized forests: mw1 = mw2 = mw, same result as complete lines."""
    forests = [make_forest(i, *((0, 50) if i < 4 else (20, 70))) for i in range(8)]
    reference = run(forests, kept_fraction=False)
    result = run(forests, kept_fraction=False, mean_coverage=True)
    assert result["diagnostics"]["mean_coverage"]
    assert_allclose(result["diagnostics"]["coverage_summary"], [1.0, 1.0], rtol=1e-10)
    assert_allclose(result["weights"], reference["weights"], rtol=1e-10)
    assert_allclose(result["covariance"], reference["covariance"], rtol=1e-8, equal_nan=True)


def test_mean_coverage_with_masks():
    """Masked forests: the weights are lowered by the coverage, the numerators less."""
    forests = catalogue()  # two forests with a central gap of 8 pixels
    complete = run(forests, kept_fraction=False, common_mask_threshold=None)
    result = run(forests, kept_fraction=False, mean_coverage=True)
    coverage, excess = result["diagnostics"]["coverage_summary"]
    assert 0.9 < coverage < 1.0 and excess > 1.0
    assert result["weights"].sum() < complete["weights"].sum()
    exact = auto_covariance_leading(forests, pixel_table(forests),
                                    Binning(np.arange(0, 61, 6.0), np.arange(0, 41, 8.0)))
    total = exact["weights"].sum()
    assert (abs(result["weights"].sum() / total - 1)
            < 0.25 * abs(complete["weights"].sum() / total - 1))


def test_mean_coverage_options():
    """mean_coverage excludes the kept fractions and the gap classes."""
    with pytest.raises(ValueError, match="mean_coverage requires"):
        run(catalogue(), mean_coverage=True)  # kept_fraction defaults to True


def test_cli_defaults():
    """CLI defaults: mean coverage, no reprojection, linear amplitudes, all terms."""
    from picca.wick.run_factorized import parse_arguments

    args = parse_arguments(["--out", "x.fits", "--in-dir", "d", "--xi1d", "x1.fits",
                            "--xi2d", "x2.fits"])
    assert args.mask_model == "mean-coverage"
    assert not args.reproject
    assert args.weight_amplitude == "linear"
    assert args.terms == ["T1", "T2", "T3", "TSX", "TXX"]
    assert parse_arguments(["--out", "x.fits", "--in-dir", "d", "--nforest", "2"]).xi1d is None


def test_gap_classes_require_kept_fraction_off():
    """Gap classes and kept fractions (the default) are exclusive."""
    with pytest.raises(ValueError):
        run(catalogue(), mask_fraction_edges=(0.0, 1.0))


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
