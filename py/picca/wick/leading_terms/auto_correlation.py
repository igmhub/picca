"""MPI driver of the leading auto Wick terms T1-T3 at survey scale.

The driver evaluates the leading terms of the forest autocorrelation covariance with
:func:`picca.wick.leading_terms.auto_pair_kernels.pair_leading_terms`, for one or
several variants of the same-forest covariances S_f (for example with and without
reprojection) in a single pass over the forest pairs: the pixel-pair geometry and
estimator weights of each forest pair are formed once and contracted with every
variant.

Stages
------
1. **Forest covariances.** :class:`ForestCovarianceCache` builds S_f once per forest
   and variant (see ``forest_covariance_cache``).
2. **Pair assignment.** :func:`assign_first_forests` splits the ordered forests into
   contiguous ranges of first-forest indices with equal estimated pair cost
   (contiguous ranges keep the S_f working set of a rank compact when the forests are
   ordered on the sky). The assignment depends only on the catalogue, the number of
   ranks and the cost model.
3. **Pair loop.** :func:`leading_auto_covariance` evaluates every owned pair, with a
   wall-time guard and a per-rank resident-memory guard, then reduces the numerators
   collectively in a fixed order of variants.

The pair rule ``"picca_ra"`` reproduces the pair set of ``picca_cf``: each forest pair
is counted once, in the HEALPix pixel of the forest with the larger right ascension.
Per-pixel weights and numerators can be written for comparisons with subsampling
covariances.

Every rank executes the same collective calls in the same order; a failure on any rank
should terminate the job through :func:`picca.wick.mpi_utils.run_or_abort`, so that no
rank waits indefinitely in a collective.
"""

import time

import numpy as np

from ..estimator_geometry import SkyNeighbours, pair_bins
from ..exact_covariance import (
    AUTO_TERMS,
    allocate_accumulators,
    normalize_numerators,
    select_terms,
)
from ..mpi_utils import contiguous_cost_range, reduce_pixel_accumulators, anonymous_memory_mb
from .auto_pair_kernels import pair_leading_terms


PAIR_RULES = ("index", "picca_ra")


def forest_partners(forests, neighbours, first, pair_rule="index", ra=None):
    """Partners g of first forest f under a unique-pair rule.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Catalogue indexed by ``neighbours``.
    neighbours : picca.wick.SkyNeighbours
        Angular index of ``forests``.
    first : int
        Index of the first (assigned) forest f.
    pair_rule : {"index", "picca_ra"}, default="index"
        ``"index"``: g > f, as ``picca.wick.auto_covariance`` with SkyNeighbours.
        ``"picca_ra"``: RA_f > RA_g, the rule of ``picca_cf``
        (``picca.cf.fill_neighs``): each pair is stored with the larger-RA forest
        and hence in that forest's HEALPix pixel; equal-RA pairs are absent.
    ra : ndarray, shape (n_forest,), optional
        Forest right ascensions in radians (computed if absent).

    Returns
    -------
    ndarray of int
        Candidate partner indices in catalogue order (angular candidates; the
        pixel-pair geometry applies the final separation cuts).
    """
    candidates = neighbours.candidates(forests[first])
    if pair_rule == "index":
        return candidates[candidates > first]
    if pair_rule == "picca_ra":
        if ra is None:
            ra = np.array([f.ra for f in forests])
        return candidates[ra[candidates] < ra[first]]
    raise ValueError(f"pair_rule must be one of {PAIR_RULES}")


def assign_first_forests(forests, binning, comm=None, neighbours=None, pair_rule="index",
                         assigned=None):
    """Deterministic cost-balanced ownership of contiguous first-forest ranges.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Identical ordered catalogue on all ranks (ordered on the sky, and by
        subsample pixel, for a compact per-rank S_f working set and few
        per-pixel accumulators per rank).
    binning : picca.wick.Binning
        Estimator binning; its largest transverse edge defines the candidates.
    comm : mpi4py communicator, optional
        The candidate costs are computed round-robin and summed collectively.
    neighbours : picca.wick.SkyNeighbours, optional
        Angular index; default ``SkyNeighbours(forests, r_perp_max)``.
    pair_rule : {"index", "picca_ra"}, default="index"
        Unique-pair rule, see :func:`forest_partners`.
    assigned : ndarray of bool, shape (n_forest,), optional
        Forests whose pairs are accumulated (the region's forests, whose
        pixel stores the pair under ``"picca_ra"``); partners may be any
        catalogue forest. Default: all forests.

    Returns
    -------
    first_range : tuple of int
        Half-open range [start, stop) of first-forest indices owned by this rank.
    first_costs : ndarray, shape (n_forest,)
        Estimated cost of each first forest, sum over its candidate partners of
        n_f n_g min(n_f, n_g) (the scaling of the banded BLAS stage of the
        sparse path); zero for forests that are not assigned.
    neighbours : picca.wick.SkyNeighbours
        The angular index used.
    """
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    if neighbours is None:
        neighbours = SkyNeighbours(forests, binning.transverse_edges[-1])
    neighbours.validate_catalogue(forests, binning.transverse_edges[-1])
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    n_pixels = np.array([len(f.weight) for f in forests], dtype=float)
    ra = np.array([f.ra for f in forests])

    # Candidate costs (angular candidates only; the pixel geometry is not formed).
    first_costs = np.zeros(len(forests))
    for first in range(rank, len(forests), size):
        if not assigned[first]:
            continue
        partners = forest_partners(forests, neighbours, first, pair_rule, ra)
        n_first = n_pixels[first]
        first_costs[first] = np.sum(n_first * n_pixels[partners]
                                    * np.minimum(n_first, n_pixels[partners]))
    if comm is not None:
        from mpi4py import MPI

        comm.Allreduce(MPI.IN_PLACE, first_costs, op=MPI.SUM)
    return contiguous_cost_range(first_costs, rank, size), first_costs, neighbours


def leading_auto_covariance(forests, cache, binning, first_range, neighbours, comm=None,
                          tags=None, terms=AUTO_TERMS, memory_limit_mb=4096.0,
                          time_limit=None, chunk_memory_mb=64.0, return_numerators=False,
                          log=None, pair_rule="index", assigned=None, pixels=None,
                          pixel_writer=None, log_interval=60.0):
    """Leading auto terms T1-T3 for several S_f variants in one pair pass.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Identical ordered catalogue on all ranks, unique TARGETIDs.
    cache : ForestCovarianceCache
        Built cache with S_f of every requested variant.
    binning : picca.wick.Binning
        Estimator binning (folded for the auto-correlation).
    first_range : tuple of int
        Half-open range of first-forest indices owned by this rank
        (:func:`assign_first_forests`).
    neighbours : picca.wick.SkyNeighbours
        Angular index of ``forests``.
    comm : mpi4py communicator, optional
        Collective reduction; every rank must call this function.
    tags : sequence of str, optional
        Variants to evaluate; default all tags of the cache.
    terms : sequence of str, default=("T1", "T2", "T3")
        Subset of the leading terms.
    memory_limit_mb : float, default=4096
        Per-rank limit in MiB on the output accumulators (checked before the
        loop) and on the anonymous resident memory, which excludes the
        memory-mapped S_f disk cache (checked every 32 pairs).
    time_limit : float, optional
        Wall-time limit in seconds of the pair loop of this rank; exceeding it
        raises TimeoutError.
    chunk_memory_mb : float, default=64.0
        Scratch budget of the per-pair T3 bin chunks.
    return_numerators : bool, default=False
        Return reduced unnormalized numerators instead of normalized terms.
    log : callable, optional
        ``log(message)`` progress output, called on every rank where it is given.
    pair_rule : {"index", "picca_ra"}, default="index"
        Unique-pair rule, see :func:`forest_partners`.
    assigned : ndarray of bool, shape (n_forest,), optional
        Only pairs whose first (assigned) forest is flagged are accumulated;
        default all forests.
    pixels : ndarray of int, shape (n_forest,), optional
        Subsample (HEALPix) pixel of every forest. If given, the per-pixel
        weight sums w_s (n_bin,) and the per-pixel numerators of the summed
        selected terms (n_bin, n_bin) are accumulated by the pixel of the first
        forest and passed to ``pixel_writer`` on rank 0. Normalizing them by
        the region weights, Gamma^ss = N_s / (W W^T), gives the per-subsample
        covariances of x_s = (w_s / W) xi_s, with sum_s Gamma^ss = C_W exactly
        for the leading terms.
    pixel_writer : callable, optional
        ``pixel_writer(kind, pixel, array)`` with kind ``"weights"`` or
        ``"numerator:<tag>"``; required with ``pixels``.
    log_interval : float, default=60.0
        Seconds between progress messages (assigned first forests done, pairs and
        elapsed time). A message is also written after the first and the last
        assigned forest of the range.

    Returns
    -------
    results : dict of str to dict
        Variant tag -> output of ``picca.wick.auto_covariance`` (``terms`` or
        ``numerators``, ``covariance``, ``weights``, ``valid_bins``).
    statistics : dict
        Rank-local counts and timings: ``pairs`` (populated forest pairs),
        ``candidates``, ``geometry_seconds``, ``contraction_seconds`` per tag,
        ``loop_seconds``, ``peak_anonymous_mb`` and ``pixels_touched``.

    Raises
    ------
    MemoryError
        Output accumulators or anonymous resident memory beyond ``memory_limit_mb``.
    TimeoutError
        The local pair loop exceeds ``time_limit``.
    """
    tags = cache.tags if tags is None else tuple(tags)
    selected = select_terms(terms, AUTO_TERMS)
    if pixels is not None and pixel_writer is None:
        raise ValueError("pixel_writer is required with pixels")
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    ra = np.array([f.ra for f in forests])
    max_pixels = int(max(len(f.weight) for f in forests))
    scratch = 8 * max_pixels**2 * 8 + int(chunk_memory_mb * 1024**2)
    # One accumulator set per variant; allocate_accumulators checks the combined requirement.
    output = allocate_accumulators([f"{tag}:{term}" for tag in tags for term in selected], binning.size,
                       memory_limit_mb, scratch)
    output = {tag: {term: output[f"{tag}:{term}"] for term in selected} for tag in tags}
    weights = np.zeros(binning.size)
    pixel_weights, pixel_numerators = {}, {tag: {} for tag in tags}
    statistics = {"pairs": 0, "candidates": 0, "geometry_seconds": 0.0,
                  "contraction_seconds": {tag: 0.0 for tag in tags}, "peak_anonymous_mb": 0.0}

    start = time.perf_counter()
    first_start, first_stop = first_range
    n_assigned = int(np.count_nonzero(assigned[first_start:first_stop]))
    progress = {"done": 0, "logged": start}

    def report():
        """Write one progress message and reset the logging clock."""
        now = time.perf_counter()
        log(f"first forests {progress['done']}/{n_assigned} of range "
            f"[{first_start}, {first_stop}), {statistics['pairs']} pairs, {now - start:.1f} s")
        progress["logged"] = now

    for first in range(first_start, first_stop):
        if not assigned[first]:
            continue
        pixel = None if pixels is None else int(pixels[first])
        if pixel is not None and pixel not in pixel_weights:
            pixel_weights[pixel] = np.zeros(binning.size)
            for tag in tags:
                pixel_numerators[tag][pixel] = np.zeros((binning.size, binning.size))
        for second in forest_partners(forests, neighbours, first, pair_rule, ra):
            second = int(second)
            statistics["candidates"] += 1
            timer = time.perf_counter()
            pair_weights = forests[first].weight[:, None] * forests[second].weight[None, :]
            bins = np.where(pair_weights > 0, pair_bins(forests[first], forests[second], binning), -1)
            populated = bins >= 0
            statistics["geometry_seconds"] += time.perf_counter() - timer
            if not populated.any():
                continue
            statistics["pairs"] += 1
            # Estimator normalization: sum of pair weights per separation bin.
            pair_bin_weights = np.bincount(bins[populated], weights=pair_weights[populated],
                                           minlength=binning.size)
            weights += pair_bin_weights
            if pixel is not None:
                pixel_weights[pixel] += pair_bin_weights
            for tag in tags:
                timer = time.perf_counter()
                active, numerators = pair_leading_terms(
                    bins, pair_weights, cache.get(tag, first), cache.get(tag, second),
                    chunk_memory_mb)
                block = np.ix_(active, active)
                for term in selected:
                    output[tag][term][block] += numerators[term]
                if pixel is not None:
                    pixel_numerators[tag][pixel][block] += sum(numerators[t] for t in selected)
                statistics["contraction_seconds"][tag] += time.perf_counter() - timer

            if statistics["pairs"] % 32 == 0:
                resident = anonymous_memory_mb()
                statistics["peak_anonymous_mb"] = max(statistics["peak_anonymous_mb"], resident)
                if resident > memory_limit_mb:
                    raise MemoryError(f"Anonymous resident memory {resident:.0f} MiB > "
                                      f"{memory_limit_mb} MiB")
                elapsed = time.perf_counter() - start
                if time_limit is not None and elapsed > time_limit:
                    raise TimeoutError(f"Pair loop exceeded {time_limit} s at first forest {first}")
                if log is not None and elapsed - (progress["logged"] - start) >= log_interval:
                    report()
        progress["done"] += 1
        if log is not None and (progress["done"] in (1, n_assigned)
                                or time.perf_counter() - progress["logged"] >= log_interval):
            report()
    statistics["loop_seconds"] = time.perf_counter() - start
    statistics["peak_anonymous_mb"] = max(statistics["peak_anonymous_mb"], anonymous_memory_mb())
    statistics["pixels_touched"] = sorted(pixel_weights)

    # Collective reductions in a fixed order: per-pixel arrays, weights, each variant.
    if pixels is not None:
        reduce_pixel_accumulators(pixel_weights, (binning.size,), comm,
                                   lambda p, a: pixel_writer("weights", p, a))
        for tag in tags:
            reduce_pixel_accumulators(pixel_numerators[tag], (binning.size, binning.size), comm,
                                       lambda p, a, tag=tag: pixel_writer(f"numerator:{tag}", p, a))
    if comm is not None:
        from mpi4py import MPI

        comm.Allreduce(MPI.IN_PLACE, weights, op=MPI.SUM)
    results = {}
    for tag in tags:
        results[tag] = normalize_numerators(output[tag], weights.copy(), comm,
                               return_numerators=return_numerators)
    return results, statistics
