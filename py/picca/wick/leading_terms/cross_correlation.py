"""MPI driver of the leading forest-quasar cross Wick terms T1-T4 at survey scale.

For every forest, the pixel-quasar designs of the quasars within the maximum
transverse separation are formed once (on the populated separation bins only) and
contracted with the same-forest covariance S_f of every variant:

    T1 = sum_q D_q diag(S_f) D_q^T,      T2 = sum_q D_q S_f D_q^T - T1,
    T3 = D diag(S_f) D^T - T1,           T4 = D S_f D^T - D diag(S_f) D^T - T2,

with D_q the design of quasar q (bins x pixels) and D = sum_q D_q. The quasar
positions are held fixed (fixed-catalogue approximation). As in ``picca_xcf``, each
forest-quasar pair is counted in the HEALPix pixel of the forest, and a forest is
never paired with its own background quasar.

:func:`assign_cross_forests` balances contiguous forest ranges over MPI ranks and
:func:`leading_cross_covariance` evaluates the owned forests, with the same guards,
per-pixel outputs and collective reductions as the auto driver.
"""

import time

import numpy as np
from numba import njit

from ..estimator_geometry import SkyNeighbours, cross_design
from ..exact_covariance import (
    CROSS_TERMS,
    contract_same_quasar,
    normalize_numerators,
    select_terms,
)
from ..mpi_utils import contiguous_cost_range, reduce_pixel_accumulators, anonymous_memory_mb


def assign_cross_forests(forests, quasars, binning, comm=None, quasar_neighbours=None,
                         assigned=None):
    """Deterministic cost-balanced ownership of contiguous forest ranges for the cross.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Identical ordered catalogue on all ranks (ordered by subsample pixel).
    quasars : sequence of picca.wick.Quasar
        Fixed quasar catalogue, identical on all ranks.
    binning : picca.wick.Binning
        Signed cross binning (``folded=False``).
    comm : mpi4py communicator, optional
        Candidate costs are computed round-robin and summed collectively.
    quasar_neighbours : picca.wick.SkyNeighbours, optional
        Angular index of ``quasars``; default
        ``SkyNeighbours(quasars, r_perp_max)``.
    assigned : ndarray of bool, shape (n_forest,), optional
        Forests whose pairs are accumulated (the region's forests: picca_xcf
        stores every forest-quasar pair in the forest's pixel). Default: all.

    Returns
    -------
    forest_range : tuple of int
        Half-open range [start, stop) of forest indices owned by this rank.
    forest_costs : ndarray, shape (n_forest,)
        Estimated cost of every forest, n_f^2 times the number of angular
        quasar candidates (see Notes); zero for forests not assigned.
    quasar_neighbours : picca.wick.SkyNeighbours
        The angular index used.

    Notes
    -----
    The cost of one forest is dominated by the dense products of its summed
    design restricted to the active bins, O(n_active^2 n_f + n_active n_f^2), and
    by the per-quasar design contractions, O(n_f^2) per contributing quasar. The
    proxy n_f^2 n_candidate is cheap (no geometry) and only sets the balance of
    the contiguous ranges, not the result.
    """
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    if quasar_neighbours is None:
        quasar_neighbours = SkyNeighbours(quasars, binning.transverse_edges[-1])
    quasar_neighbours.validate_catalogue(quasars, binning.transverse_edges[-1])
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)

    forest_costs = np.zeros(len(forests))
    for index in range(rank, len(forests), size):
        if not assigned[index]:
            continue
        n_candidates = len(quasar_neighbours.candidates(forests[index]))
        forest_costs[index] = float(len(forests[index].weight)) ** 2 * n_candidates
    if comm is not None:
        from mpi4py import MPI

        comm.Allreduce(MPI.IN_PLACE, forest_costs, op=MPI.SUM)
    return contiguous_cost_range(forest_costs, rank, size), forest_costs, quasar_neighbours


@njit(cache=True)
def _add_term_blocks(stack, pixel_sum, active, workspace, rows, n_active, with_pixel):
    """Add the active-bin term blocks of one forest to the region and pixel accumulators.

    Parameters
    ----------
    stack : ndarray, shape (n_term, n_bin, n_bin)
        Mutable region accumulators of the selected terms.
    pixel_sum : ndarray, shape (n_bin, n_bin)
        Mutable per-pixel accumulator of the summed selected terms (ignored
        unless ``with_pixel``).
    active : ndarray of int64, shape (n_active,)
        Bin indices of the block rows and columns.
    workspace : ndarray, shape (4, m)
        Flat term blocks of :func:`contract_cross_designs` (row-major
        n_active x n_active prefixes).
    rows : ndarray of int64, shape (n_term,)
        Workspace row of every selected term.
    n_active : int
    with_pixel : bool

    Returns
    -------
    None
        One pass over the blocks: each element is read once and added to its
        term accumulator and to the pixel sum.
    """
    for i in range(n_active):
        row = active[i]
        for j in range(n_active):
            column = active[j]
            flat = i * n_active + j
            summed = 0.0
            for k in range(rows.size):
                value = workspace[rows[k], flat]
                stack[k, row, column] += value
                summed += value
            if with_pixel:
                pixel_sum[row, column] += summed


class QuasarCatalogue:
    """Array view of a fixed quasar catalogue for conservative candidate pruning.

    Parameters
    ----------
    quasars : sequence of picca.wick.Quasar
        Catalogue in the order indexed by the angular neighbour index.

    Notes
    -----
    ``SkyNeighbours.candidates`` returns every quasar in HEALPix cells touching
    a disc whose radius bounds r_perp < r_perp_max for the closest possible
    distances; for DR3 forests only about 7% of these candidates contribute.
    :meth:`prune` removes, by vectorized bounds, the candidates that cannot
    contribute any pixel pair, so the per-quasar design loop only visits
    possible partners. Removed candidates have empty designs in
    ``picca.wick.cross_design`` and contribute nothing; the order of the
    retained ones is unchanged, so all sums are identical.
    """

    def __init__(self, quasars):
        """Store coordinate arrays; see the class docstring for parameters."""
        self.ra = np.array([q.ra for q in quasars])
        self.dec = np.array([q.dec for q in quasars])
        self.distance = np.array([q.distance for q in quasars])
        self.transverse_distance = np.array([q.transverse_distance for q in quasars])
        self.weight = np.array([q.weight for q in quasars])

    def prune(self, forest, candidates, binning, margin=1e-6):
        """Return the candidates that may form a pixel pair inside the grid.

        Parameters
        ----------
        forest : picca.wick.Forest
            Query forest.
        candidates : ndarray of int
            Candidate quasar indices (from ``SkyNeighbours.candidates``).
        binning : picca.wick.Binning
            Signed cross binning.
        margin : float, default=1e-6
            Safety margin in h^-1 Mpc on every bound (roundoff of the angle).

        Returns
        -------
        ndarray of int
            Subset of ``candidates`` in the original order.

        Notes
        -----
        With theta the forest-quasar angle, a pixel i pairs only if
        r_perp = (D_i + D_q) sin(theta/2) < r_perp_max and
        r_par_min <= (r_i - r_q) cos(theta/2) < r_par_max. Hence the bounds
        (min D_i + D_q) sin(theta/2) < r_perp_max and
        min r_i - r_par_max / cos(theta/2) < r_q <= max r_i - r_par_min / cos(theta/2),
        each relaxed by ``margin``; zero-weight quasars never contribute.
        """
        candidates = np.asarray(candidates, dtype=np.int64)
        haversine = (np.sin((self.dec[candidates] - forest.dec) / 2) ** 2
                     + np.cos(self.dec[candidates]) * np.cos(forest.dec)
                     * np.sin((self.ra[candidates] - forest.ra) / 2) ** 2)
        half_angle = np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))
        cosine = np.cos(half_angle)
        r_par_min, r_par_max = binning.parallel_edges[0], binning.parallel_edges[-1]
        r_perp_max = binning.transverse_edges[-1]
        mask = ((float(forest.transverse_distance.min()) + self.transverse_distance[candidates])
                * np.sin(half_angle) < r_perp_max + margin)
        mask &= self.distance[candidates] > forest.distance.min() - r_par_max / cosine - margin
        mask &= self.distance[candidates] < forest.distance.max() - r_par_min / cosine + margin
        mask &= self.weight[candidates] > 0
        return candidates[mask]


def active_cross_designs(forest, quasars, binning):
    """Pixel-quasar designs of one forest restricted to its populated bins.

    Parameters
    ----------
    forest : picca.wick.Forest
        Analysis pixels and estimator weights.
    quasars : iterable of picca.wick.Quasar
        Candidate quasars (in catalogue order); the forest's own background
        quasar (equal TARGETID) is excluded, as in picca_xcf.
    binning : picca.wick.Binning
        Signed cross binning.

    Returns
    -------
    active : ndarray of int, shape (n_active,) or None
        Separation bins populated by any pixel-quasar pair of this forest;
        None when the forest has no contributing pair.
    designs : list of tuple
        Per contributing quasar, (active-bin index, pixel index, weight) arrays.
    total : ndarray, shape (n_active, n_pixel)
        Summed design D = sum_q D_q on the active bins.

    Notes
    -----
    The geometry and weights are those of ``picca.wick.cross_design``; the
    estimator weight of the forest per active bin is ``total.sum(axis=1)``.
    """
    objects, total = cross_design(forest, quasars, binning)
    if not objects:
        return None, [], None
    active = np.flatnonzero(total.any(axis=1))
    lookup = np.full(binning.size, -1, dtype=np.int64)
    lookup[active] = np.arange(len(active))
    designs = [(lookup[bins], pixels, weights) for bins, pixels, weights in objects.values()]
    return active, designs, total[active]


_CROSS_WORKSPACE_ROW = {"T2": 0, "T1": 1, "T3": 2, "T4": 3}


def contract_cross_designs(designs, total, block, selected=CROSS_TERMS, workspace=None):
    """Leading fixed-catalogue cross numerators T1-T4 of one forest.

    Parameters
    ----------
    designs : list of tuple
        Active-bin designs of :func:`active_cross_designs`.
    total : ndarray, shape (n_active, n_pixel)
        Summed design on the active bins.
    block : ndarray, shape (n_pixel, n_pixel)
        Same-forest analysis covariance S_f.
    selected : sequence of str, default=("T1", "T2", "T3", "T4")
        Leading terms to return.
    workspace : ndarray, shape (4, m), optional
        Reusable float64 buffers with m >= n_active^2 (for example
        ``np.empty((4, n_bin**2))``); the returned arrays are views into it and
        are overwritten by the next call. None allocates new arrays. Reusing
        the buffers avoids four fresh n_active^2 allocations (and their page
        faults) per forest; the arithmetic is unchanged.

    Returns
    -------
    dict of str to ndarray, shape (n_active, n_active)
        Unnormalized contributions of the selected terms on the active bins.

    Notes
    -----
    Same order of operations as ``picca.wick.cross_covariance`` (leading-only
    path), with D_q the design of quasar q (bins x pixels) and D = sum_q D_q:
    T1 = sum_q D_q diag(S) D_q^T, T2 = sum_q D_q S D_q^T - T1,
    T3 = D diag(S) D^T - T1, T4 = D S D^T - D diag(S) D^T - T2.
    Restricting D to its non-zero rows changes no element; only the BLAS
    blocking of the dense products may differ (roundoff level).
    """
    n_active = total.shape[0]
    if workspace is None:
        workspace = np.empty((4, n_active * n_active))
    if workspace.shape[0] < 4 or workspace.shape[1] < n_active * n_active:
        raise ValueError("Workspace too small for the active bins")
    # Workspace rows: T2 (same quasar), T1 (coincident pixels), T3, T4.
    same_object, diagonal_object, diagonal_total, full = (
        workspace[k, : n_active * n_active].reshape(n_active, n_active) for k in range(4))

    # Same-quasar contractions: all pixel pairs (T1+T2) and coincident pixels (T1).
    same_object.fill(0.0)
    diagonal_object.fill(0.0)
    for design in designs:
        contract_same_quasar(design, design, block, n_active, out=same_object)
        contract_same_quasar(design, design, block, n_active, diagonal=True, out=diagonal_object)

    numerators = {"T1": diagonal_object}
    same_object -= diagonal_object
    numerators["T2"] = same_object
    if set(selected) & {"T3", "T4"}:
        np.matmul(total * np.diag(block), total.T, out=diagonal_total)
        if "T4" in selected:
            np.matmul(total @ block, total.T, out=full)
            full -= diagonal_total
            full -= same_object
            numerators["T4"] = full
        diagonal_total -= diagonal_object
        numerators["T3"] = diagonal_total
    return {term: numerators[term] for term in selected}


def leading_cross_covariance(forests, quasars, cache, binning, forest_range, quasar_neighbours,
                           comm=None, tags=None, terms=CROSS_TERMS, memory_limit_mb=4096.0,
                           time_limit=None, return_numerators=False, log=None, assigned=None,
                           pixels=None, pixel_writer=None, log_interval=60.0):
    """Leading fixed-catalogue cross terms T1-T4 for several S_f variants in one pass.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Identical ordered catalogue on all ranks, unique TARGETIDs.
    quasars : sequence of picca.wick.Quasar
        Fixed quasar catalogue, unique TARGETIDs, identical on all ranks; must
        contain every quasar within r_perp_max of an assigned forest.
    cache : ForestCovarianceCache
        Built cache with S_f of every requested variant for (at least) the
        assigned forests; only same-forest blocks enter the leading terms.
    binning : picca.wick.Binning
        Signed cross binning (``folded=False``).
    forest_range : tuple of int
        Half-open range of forest indices owned by this rank
        (:func:`assign_cross_forests`).
    quasar_neighbours : picca.wick.SkyNeighbours
        Angular index of ``quasars``.
    comm : mpi4py communicator, optional
        Collective reduction; every rank must call this function.
    tags : sequence of str, optional
        Variants to evaluate; default all tags of the cache.
    terms : sequence of str, default=("T1", "T2", "T3", "T4")
        Subset of the leading cross terms.
    memory_limit_mb : float, default=4096
        Per-rank limit in MiB on the output accumulators (checked before the
        loop) and on the anonymous resident memory, which excludes the
        memory-mapped S_f disk cache (checked every 8 forests).
    time_limit : float, optional
        Wall-time limit in seconds of the forest loop of this rank; exceeding it
        raises TimeoutError.
    return_numerators : bool, default=False
        Return reduced unnormalized numerators instead of normalized terms.
    log : callable, optional
        ``log(message)`` progress output, called on every rank where it is given.
    assigned : ndarray of bool, shape (n_forest,), optional
        Only forests flagged here contribute (the region's forests); default all.
    pixels : ndarray of int, shape (n_forest,), optional
        Subsample (HEALPix) pixel of every forest. picca_xcf stores every
        forest-quasar pair in the pixel of the forest, so the per-pixel weights
        w_s (n_bin,) equal its ``WE`` and the per-pixel numerators N_s
        (n_bin, n_bin) of the summed selected terms are accumulated by the
        forest's pixel and passed to ``pixel_writer`` on rank 0.
        Gamma^ss = N_s / (W W^T) with W the region weights, and
        sum_s Gamma^ss = C_W exactly for the leading terms.
    pixel_writer : callable, optional
        ``pixel_writer(kind, pixel, array)`` with kind ``"weights"`` or
        ``"numerator:<tag>"``; required with ``pixels``.
    log_interval : float, default=60.0
        Seconds between progress messages (assigned forests done, forest-quasar pairs
        and elapsed time). A message is also written after the first and the last
        assigned forest of the range.

    Returns
    -------
    results : dict of str to dict
        Variant tag -> output in the format of ``picca.wick.cross_covariance``
        (``terms`` or ``numerators``, ``covariance``, ``weights``, ``valid_bins``).
    statistics : dict
        Rank-local counts and timings: ``forests`` (with a contributing pair),
        ``quasar_pairs`` (contributing forest-quasar pairs), ``active_bins``
        (sum over forests of n_active), ``geometry_seconds`` (designs; shared by
        the variants), ``contraction_seconds`` per tag, ``loop_seconds``,
        ``peak_anonymous_mb`` and ``pixels_touched``.

    Raises
    ------
    ValueError
        Folded binning, duplicate TARGETIDs or a missing pixel writer.
    MemoryError
        Output accumulators or anonymous resident memory beyond ``memory_limit_mb``.
    TimeoutError
        The local loop exceeds ``time_limit``.

    Notes
    -----
    The active-bin designs (pixel-quasar geometry and weights) of a forest are
    formed once and contracted with every variant; the T1/T2 contractions and
    the dense products depend on S_f and are repeated per variant.
    """
    tags = cache.tags if tags is None else tuple(tags)
    selected = select_terms(terms, CROSS_TERMS)
    if binning.folded:
        raise ValueError("The cross requires signed (unfolded) parallel bins")
    if (len({f.targetid for f in forests}) != len(forests)
            or len({q.targetid for q in quasars}) != len(quasars)):
        raise ValueError("Require unique forest and quasar TARGETIDs")
    if pixels is not None and pixel_writer is None:
        raise ValueError("pixel_writer is required with pixels")
    quasar_neighbours.validate_catalogue(quasars, binning.transverse_edges[-1])
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    catalogue = QuasarCatalogue(quasars)

    # Scratch: summed design (n_bin x n_pixel), the four-square workspace and the
    # per-pixel numerators of about two pixels per rank and variant.
    max_pixels = int(max(len(f.weight) for f in forests))
    scratch = 8 * (2 * binning.size * max_pixels + (4 + 2 * len(tags)) * binning.size**2
                   + 4 * max_pixels**2)
    # Region accumulators as one (n_term, n_bin, n_bin) stack per variant, with
    # the memory requirement of picca.wick.exact_covariance.allocate_accumulators (normalized copies included).
    required = (2 * len(tags) * len(selected) + 3) * binning.size**2 * 8 + scratch
    if required > memory_limit_mb * 1024**2:
        raise MemoryError(f"Cross accumulators need about {required / 1024**2:.1f} MiB per rank")
    stacks = {tag: np.zeros((len(selected), binning.size, binning.size)) for tag in tags}
    output = {tag: {term: stacks[tag][k] for k, term in enumerate(selected)} for tag in tags}
    workspace = np.empty((4, binning.size**2))
    workspace_rows = np.array([_CROSS_WORKSPACE_ROW[term] for term in selected], dtype=np.int64)
    no_pixel = np.zeros((1, 1))
    weights = np.zeros(binning.size)
    pixel_weights, pixel_numerators = {}, {tag: {} for tag in tags}
    statistics = {"forests": 0, "quasar_pairs": 0, "active_bins": 0, "geometry_seconds": 0.0,
                  "contraction_seconds": {tag: 0.0 for tag in tags}, "peak_anonymous_mb": 0.0}

    start = time.perf_counter()
    forest_start, forest_stop = forest_range
    n_assigned = int(np.count_nonzero(assigned[forest_start:forest_stop]))
    done, logged = 0, start
    for index in range(forest_start, forest_stop):
        if not assigned[index]:
            continue
        done += 1
        if log is not None and (done == 2
                                or time.perf_counter() - logged >= log_interval):
            # Progress before this forest: done - 1 forests are complete.
            logged = time.perf_counter()
            log(f"forests {done - 1}/{n_assigned} of range [{forest_start}, {forest_stop}), "
                f"{statistics['quasar_pairs']} forest-quasar pairs, {logged - start:.1f} s")
        forest = forests[index]
        timer = time.perf_counter()
        candidates = catalogue.prune(forest, quasar_neighbours.candidates(forest), binning)
        nearby = (quasars[q] for q in candidates)
        active, designs, total = active_cross_designs(forest, nearby, binning)
        statistics["geometry_seconds"] += time.perf_counter() - timer
        if active is None:
            continue
        statistics["forests"] += 1
        statistics["quasar_pairs"] += len(designs)
        statistics["active_bins"] += len(active)

        # Estimator normalization: the forest's pixel-quasar weights per bin.
        forest_weights = total.sum(axis=1)
        weights[active] += forest_weights
        pixel = None if pixels is None else int(pixels[index])
        if pixel is not None:
            if pixel not in pixel_weights:
                pixel_weights[pixel] = np.zeros(binning.size)
                for tag in tags:
                    pixel_numerators[tag][pixel] = np.zeros((binning.size, binning.size))
            pixel_weights[pixel][active] += forest_weights

        for tag in tags:
            timer = time.perf_counter()
            contract_cross_designs(designs, total, cache.get(tag, index), selected, workspace)
            _add_term_blocks(stacks[tag],
                             no_pixel if pixel is None else pixel_numerators[tag][pixel],
                             active, workspace, workspace_rows, len(active), pixel is not None)
            statistics["contraction_seconds"][tag] += time.perf_counter() - timer
        del designs, total

        if statistics["forests"] % 8 == 0:
            resident = anonymous_memory_mb()
            statistics["peak_anonymous_mb"] = max(statistics["peak_anonymous_mb"], resident)
            if resident > memory_limit_mb:
                raise MemoryError(f"Anonymous resident memory {resident:.0f} MiB > "
                                  f"{memory_limit_mb} MiB")
            if time_limit is not None and time.perf_counter() - start > time_limit:
                raise TimeoutError(f"Cross loop exceeded {time_limit} s at forest {index}")
    statistics["loop_seconds"] = time.perf_counter() - start
    if log is not None:
        log(f"forests {done}/{n_assigned} of range [{forest_start}, {forest_stop}), "
            f"{statistics['quasar_pairs']} forest-quasar pairs, {statistics['loop_seconds']:.1f} s")
    statistics["peak_anonymous_mb"] = max(statistics["peak_anonymous_mb"], anonymous_memory_mb())
    statistics["pixels_touched"] = sorted(pixel_weights)

    # The contraction workspace (4 n_bin^2 floats) is not needed by the reductions.
    del workspace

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
