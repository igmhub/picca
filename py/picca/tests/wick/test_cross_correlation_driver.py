"""Sparse leading cross driver: parity with the exact covariance, picca_xcf pair rule and per-pixel Gamma^ss."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.tests.wick.brute_force_references import (
    RELATIVE_TOLERANCE,
    relative_difference,
)
from picca.tests.wick.synthetic_catalogues import synthetic_cross_patch, variant_builder
from picca.wick import Binning, Quasar, SkyNeighbours, cross_covariance
from picca.wick.leading_terms.cross_correlation import (
    assign_cross_forests,
    leading_cross_covariance,
)
from picca.wick.leading_terms.forest_covariance_cache import ForestCovarianceCache

# Signed forest-minus-quasar parallel separation, as the picca_xcf grid.
BINNING = Binning(np.arange(-40, 41, 8), np.arange(0, 41, 8), folded=False)
TERMS = ("T1", "T2", "T3", "T4")


def built_cache(forests, blocks, directory=None):
    """Cache with the two variants of :func:`synthetic_catalogues.variant_builder`.

    Parameters
    ----------
    forests : list of Forest
    blocks : list of ndarray
    directory : Path, optional
        Disk cache; None keeps the blocks in memory.

    Returns
    -------
    ForestCovarianceCache
    """
    cache = ForestCovarianceCache([f.targetid for f in forests], [len(f.weight) for f in forests],
                                  ("base", "scaled"), directory=directory, cache_memory_mb=0.001)
    cache.build(variant_builder(blocks))
    return cache


def exact_reference(forests, quasars, blocks, tag):
    """Exact leading-term cross numerators on one variant.

    Parameters
    ----------
    forests, quasars : list
    blocks : list of ndarray
    tag : {"base", "scaled"}

    Returns
    -------
    dict
        Output of ``picca.wick.cross_covariance`` with ``return_numerators``.
    """
    builder = variant_builder(blocks)
    return cross_covariance(forests, quasars, lambda f, g: builder(f)[tag], BINNING,
                            quasar_neighbours=SkyNeighbours(quasars, BINNING.transverse_edges[-1]),
                            return_numerators=True)


def picca_xcf_weights(forests, quasars, pixels):
    """Per-pixel WE under the picca_xcf pair rule, written independently of picca.wick.

    Parameters
    ----------
    forests : list of Forest
    quasars : list of Quasar
    pixels : ndarray of int
        Subsample pixel of every forest.

    Returns
    -------
    dict of int to ndarray, shape (n_bin,)
        Pixel -> sum of w_i w_q per bin, as ``picca.xcf.compute_xi``: every
        forest-quasar pair is stored in the forest's pixel; the own background
        quasar (equal TARGETID) is excluded (``picca.xcf.fill_neighs``);
        r_par = (r_i - r_q) cos(theta/2), r_perp = (D_i + D_q) sin(theta/2),
        r_par_min < r_par < r_par_max, r_perp < r_perp_max, bins by floor.
    """
    r_par_min, r_par_max = BINNING.parallel_edges[[0, -1]]
    r_perp_max = BINNING.transverse_edges[-1]
    n_par, n_perp = len(BINNING.parallel_edges) - 1, len(BINNING.transverse_edges) - 1
    result = {}
    for forest, pixel in zip(forests, pixels):
        we = result.setdefault(int(pixel), np.zeros(BINNING.size))
        for quasar in quasars:
            if quasar.targetid == forest.targetid:
                continue
            cosine = (np.sin(forest.dec) * np.sin(quasar.dec) + np.cos(forest.dec)
                      * np.cos(quasar.dec) * np.cos(forest.ra - quasar.ra))
            angle = np.arccos(np.clip(cosine, -1, 1))
            for i in np.flatnonzero(forest.weight > 0):
                r_par = (forest.distance[i] - quasar.distance) * np.cos(angle / 2)
                r_perp = (forest.transverse_distance[i] + quasar.transverse_distance) \
                    * np.sin(angle / 2)
                if r_par >= r_par_max or r_par <= r_par_min or r_perp >= r_perp_max:
                    continue
                parallel_bin = int(np.floor((r_par - r_par_min) / (r_par_max - r_par_min) * n_par))
                transverse_bin = int(np.floor(r_perp / r_perp_max * n_perp))
                we[transverse_bin + n_perp * parallel_bin] += forest.weight[i] * quasar.weight
    return result


@pytest.mark.parametrize("directory", [False, True])
def test_variants_match_exact_covariance(directory, tmp_path):
    """Both variants reproduce the exact cross numerators, in memory and on disk."""
    forests, blocks, quasars = synthetic_cross_patch(3)
    cache = built_cache(forests, blocks, tmp_path / "sf" if directory else None)
    forest_range, costs, neighbours = assign_cross_forests(forests, quasars, BINNING)
    assert forest_range == (0, len(forests)) and np.all(costs > 0)
    results, statistics = leading_cross_covariance(forests, quasars, cache, BINNING, forest_range,
                                                 neighbours, return_numerators=True)
    assert statistics["quasar_pairs"] > len(forests)
    for tag in ("base", "scaled"):
        reference = exact_reference(forests, quasars, blocks, tag)
        assert relative_difference(reference["numerators"], results[tag]["numerators"]) \
            < RELATIVE_TOLERANCE
        assert_allclose(results[tag]["weights"], reference["weights"], rtol=1e-14)
        # T4 (different pixels, different quasars) must be exercised.
        assert np.abs(reference["numerators"]["T4"]).max() > 0


def test_split_ranges_and_normalized_output():
    """Contiguous forest ranges sum to the full result; normalized output as the exact covariance."""
    forests, blocks, quasars = synthetic_cross_patch(5)
    cache = built_cache(forests, blocks)
    neighbours = SkyNeighbours(quasars, BINNING.transverse_edges[-1])
    split = [(0, 3), (3, 3), (3, len(forests))]
    parts = [leading_cross_covariance(forests, quasars, cache, BINNING, part, neighbours,
                                    tags=("base",), return_numerators=True)[0]["base"]
             for part in split]
    summed = {term: sum(part["numerators"][term] for part in parts) for term in TERMS}
    reference = exact_reference(forests, quasars, blocks, "base")
    assert relative_difference(reference["numerators"], summed) < RELATIVE_TOLERANCE

    normalized, _ = leading_cross_covariance(forests, quasars, cache, BINNING, (0, len(forests)),
                                           neighbours, tags=("base",), terms=("T1", "T4"))
    builder = variant_builder(blocks)
    expected = cross_covariance(forests, quasars, lambda f, g: builder(f)["base"], BINNING,
                                terms=("T1", "T4"), quasar_neighbours=neighbours)
    valid = expected["valid_bins"]
    assert_allclose(normalized["base"]["covariance"][np.ix_(valid, valid)],
                    expected["covariance"][np.ix_(valid, valid)], rtol=1e-12, atol=0)


def test_picca_xcf_pair_rule_and_pixel_gamma():
    """Per-pixel weights equal picca_xcf WE; sum_s Gamma^ss = C_W; region by forest pixel.

    The forests are split into two arbitrary pixels. picca_xcf stores each
    forest-quasar pair in the forest's pixel, irrespective of the quasar's
    position, and excludes the forest's own background quasar.
    """
    forests, blocks, quasars = synthetic_cross_patch(7, n_forest=9)
    cache = built_cache(forests, blocks)
    forest_range, _, neighbours = assign_cross_forests(forests, quasars, BINNING)
    pixels = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0])
    written = {}
    results, _ = leading_cross_covariance(
        forests, quasars, cache, BINNING, forest_range, neighbours, tags=("base",),
        pixels=pixels, return_numerators=True,
        pixel_writer=lambda kind, pixel, array: written.__setitem__((kind, pixel), array.copy()))

    # WE against the independent picca_xcf rule.
    expected = picca_xcf_weights(forests, quasars, pixels)
    for pixel in (0, 1):
        assert_allclose(written[("weights", pixel)], expected[pixel], rtol=1e-13,
                        atol=1e-13 * expected[pixel].max())
    # Without the own-quasar exclusion the weights would differ (the test is sensitive).
    unexcluded = picca_xcf_weights(
        forests, [Quasar(q.targetid + 10**6, q.ra, q.dec, q.distance, q.transverse_distance,
                         q.weight) for q in quasars], pixels)
    assert np.abs(unexcluded[0] - expected[0]).max() > 1e-3 * expected[0].max()

    # Per-pixel numerators and Gamma^ss = N_s / (W W^T) sum to the region totals.
    numerator = sum(results["base"]["numerators"][term] for term in TERMS)
    summed = written[("numerator:base", 0)] + written[("numerator:base", 1)]
    assert np.abs(summed - numerator).max() < RELATIVE_TOLERANCE * np.abs(numerator).max()
    region_weights = results["base"]["weights"]
    valid = region_weights > 0
    denominator = np.outer(region_weights[valid], region_weights[valid])
    gamma = [written[("numerator:base", p)][np.ix_(valid, valid)] / denominator for p in (0, 1)]
    covariance = numerator[np.ix_(valid, valid)] / denominator
    scale = np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    assert np.max(np.abs(gamma[0] + gamma[1] - covariance) / scale) < 1e-13

    # Pixel 0 alone as the region: forests of pixel 0, quasars anywhere.
    region, _ = leading_cross_covariance(forests, quasars, cache, BINNING, forest_range, neighbours,
                                       tags=("base",), assigned=pixels == 0,
                                       return_numerators=True)
    assert_allclose(region["base"]["weights"], written[("weights", 0)], rtol=1e-14)
    region_numerator = sum(region["base"]["numerators"][term] for term in TERMS)
    assert np.abs(region_numerator - written[("numerator:base", 0)]).max() \
        < RELATIVE_TOLERANCE * np.abs(region_numerator).max()


def test_invalid_inputs_and_guards():
    """Folded bins, a missing writer and the memory guard raise."""
    forests, blocks, quasars = synthetic_cross_patch(11, n_forest=3, n_other=5)
    cache = built_cache(forests, blocks)
    neighbours = SkyNeighbours(quasars, BINNING.transverse_edges[-1])
    folded = Binning(np.arange(0, 41, 8), np.arange(0, 41, 8))
    with pytest.raises(ValueError):
        leading_cross_covariance(forests, quasars, cache, folded, (0, 3), neighbours)
    with pytest.raises(ValueError):
        leading_cross_covariance(forests, quasars, cache, BINNING, (0, 3), neighbours,
                               pixels=np.zeros(3, dtype=int))
    with pytest.raises(MemoryError):
        leading_cross_covariance(forests, quasars, cache, BINNING, (0, 3), neighbours,
                               memory_limit_mb=1e-3)
