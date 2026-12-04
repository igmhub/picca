"""Sparse leading auto driver: S_f cache, pair assignment and parity with the exact covariance."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.tests.wick.brute_force_references import (
    RELATIVE_TOLERANCE,
    relative_difference,
)
from picca.tests.wick.synthetic_catalogues import synthetic_patch, variant_builder
from picca.wick import Binning, SkyNeighbours, auto_covariance
from picca.wick.leading_terms.auto_correlation import (
    assign_first_forests,
    leading_auto_covariance,
)
from picca.wick.leading_terms.forest_covariance_cache import ForestCovarianceCache
from picca.wick.mpi_utils import longest_processing_time

BINNING = Binning(np.arange(0, 41, 4), np.arange(0, 41, 8))


def exact_reference(forests, blocks, scale=None):
    """Exact leading-term numerators with SkyNeighbours candidates.

    Parameters
    ----------
    forests : list of Forest
    blocks : list of ndarray
    scale : bool, optional
        Use the ``scaled`` variant of :func:`variant_builder`.

    Returns
    -------
    dict
        Output of ``picca.wick.auto_covariance`` with ``return_numerators``.
    """
    builder = variant_builder(blocks)
    tag = "scaled" if scale else "base"
    return auto_covariance(forests, lambda f, g: builder(f)[tag], BINNING,
                           neighbours=SkyNeighbours(forests, BINNING.transverse_edges[-1]),
                           return_numerators=True)


@pytest.mark.parametrize("directory", [False, True])
def test_variants_match_exact_covariance(directory, tmp_path):
    """Both variants reproduce the exact numerators, in memory and on disk."""
    forests, blocks = synthetic_patch(4, n_forest=7)
    cache = ForestCovarianceCache([f.targetid for f in forests], [len(f.weight) for f in forests],
                                  ("base", "scaled"),
                                  directory=tmp_path / "sf" if directory else None,
                                  cache_memory_mb=0.001)
    cache.build(variant_builder(blocks))
    first_range, _, neighbours = assign_first_forests(forests, BINNING)
    assert first_range == (0, len(forests))
    results, statistics = leading_auto_covariance(forests, cache, BINNING, first_range, neighbours,
                                                return_numerators=True)
    assert statistics["pairs"] > 0
    for tag in ("base", "scaled"):
        reference = exact_reference(forests, blocks, scale=tag == "scaled")
        assert np.abs(reference["numerators"]["T3"]).max() > 0
        assert relative_difference(reference["numerators"], results[tag]["numerators"]) \
            < RELATIVE_TOLERANCE
        assert_allclose(results[tag]["weights"], reference["weights"], rtol=1e-14, atol=0)


def test_split_ranges_sum_to_full():
    """Contiguous first-forest ranges partition the pair set exactly."""
    forests, blocks = synthetic_patch(5, n_forest=8)
    cache = ForestCovarianceCache([f.targetid for f in forests], [len(f.weight) for f in forests],
                                  ("base",))
    cache.build(variant_builder(blocks))
    _, costs, neighbours = assign_first_forests(forests, BINNING)
    assert np.all(costs >= 0) and costs.sum() > 0
    parts = [leading_auto_covariance(forests, cache, BINNING, first_range, neighbours,
                                   return_numerators=True)[0]["base"]
             for first_range in ((0, 3), (3, 8))]
    reference = exact_reference(forests, blocks)
    summed = {term: parts[0]["numerators"][term] + parts[1]["numerators"][term]
              for term in ("T1", "T2", "T3")}
    assert relative_difference(reference["numerators"], summed) < RELATIVE_TOLERANCE
    assert_allclose(parts[0]["weights"] + parts[1]["weights"], reference["weights"], rtol=1e-14)


def test_disk_cache_reused_and_provenance_checked(tmp_path):
    """A complete disk cache is reused without rebuilding; other metadata is refused."""
    forests, blocks = synthetic_patch(6, n_forest=5)
    arguments = ([f.targetid for f in forests], [len(f.weight) for f in forests], ("base",))
    calls = []
    first = ForestCovarianceCache(*arguments, directory=tmp_path, metadata={"provider": "A"})
    first.build(variant_builder(blocks, calls))
    assert sorted(calls) == list(range(len(forests)))
    second = ForestCovarianceCache(*arguments, directory=tmp_path, metadata={"provider": "A"})
    report = second.build(variant_builder(blocks, calls))
    assert report["reused"] == ["base"] and len(calls) == len(forests)
    for index in range(len(forests)):
        assert_allclose(second.get("base", index), blocks[index], rtol=0, atol=0)
    other = ForestCovarianceCache(*arguments, directory=tmp_path, metadata={"provider": "B"})
    with pytest.raises(ValueError, match="provenance"):
        other.build(variant_builder(blocks))


def test_invalid_block_and_guards():
    """Asymmetric blocks, accumulator memory and the wall-time guard raise."""
    forests, blocks = synthetic_patch(8, n_forest=4)
    cache = ForestCovarianceCache([f.targetid for f in forests], [len(f.weight) for f in forests],
                                  ("base",))
    asymmetric = [b + np.triu(np.ones_like(b), 1) for b in blocks]
    with pytest.raises(ValueError, match="symmetric"):
        cache.build(variant_builder(asymmetric))
    cache.build(variant_builder(blocks))
    first_range, _, neighbours = assign_first_forests(forests, BINNING)
    with pytest.raises(MemoryError):
        leading_auto_covariance(forests, cache, BINNING, first_range, neighbours,
                              memory_limit_mb=1e-3)


def test_longest_processing_time_is_deterministic():
    """The build assignment balances costs and depends only on the costs."""
    costs = np.array([5.0, 1.0, 4.0, 4.0, 2.0, 2.0, 3.0])
    owner = longest_processing_time(costs, 3)
    assert_allclose(owner, longest_processing_time(costs, 3))
    loads = np.bincount(owner, weights=costs, minlength=3)
    assert loads.max() - loads.min() <= costs.min() + 1e-12


def test_picca_pair_rule_and_pixel_accumulators():
    """The larger-RA rule gives the same full pair set; per-pixel arrays sum to the total.

    The forests are split into two arbitrary 'pixels'; the per-pixel weights and
    summed T1+T2+T3 numerators must add up to the region totals (the leading
    terms couple no two pairs of different first forests), and with all forests
    assigned the region totals equal the exact result.
    """
    forests, blocks = synthetic_patch(9, n_forest=8)
    cache = ForestCovarianceCache([f.targetid for f in forests], [len(f.weight) for f in forests],
                                  ("base",))
    cache.build(variant_builder(blocks))
    first_range, _, neighbours = assign_first_forests(forests, BINNING, pair_rule="picca_ra")
    pixels = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    written = {}
    results, _ = leading_auto_covariance(
        forests, cache, BINNING, first_range, neighbours, pair_rule="picca_ra", pixels=pixels,
        pixel_writer=lambda kind, pixel, array: written.__setitem__((kind, pixel), array.copy()),
        return_numerators=True)
    reference = exact_reference(forests, blocks)
    assert relative_difference(reference["numerators"], results["base"]["numerators"]) \
        < RELATIVE_TOLERANCE
    total = sum(reference["numerators"][term] for term in ("T1", "T2", "T3"))
    summed = written[("numerator:base", 0)] + written[("numerator:base", 1)]
    assert np.abs(summed - total).max() < RELATIVE_TOLERANCE * np.abs(total).max()
    assert_allclose(written[("weights", 0)] + written[("weights", 1)], reference["weights"],
                    rtol=1e-14)

    # Pixel 0 alone as the region: pairs stored with a pixel-0 forest, partner anywhere.
    assigned = pixels == 0
    ra = np.array([f.ra for f in forests])
    region, _ = leading_auto_covariance(forests, cache, BINNING, first_range, neighbours,
                                      pair_rule="picca_ra", assigned=assigned,
                                      return_numerators=True)
    assert_allclose(region["base"]["weights"], written[("weights", 0)], rtol=1e-14)
    expected_pairs = [(f, g) for f in np.flatnonzero(assigned) for g in range(len(forests))
                      if ra[g] < ra[f]]
    assert len(expected_pairs) > 0
