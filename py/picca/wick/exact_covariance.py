"""Exact leading Wick terms of the covariance of the Picca correlation estimators.

For a Gaussian delta field, the covariance of two bins A and B of the forest
autocorrelation,

    xi_A = sum_{(i, j) in A} w_i w_j delta_i delta_j / W_A,

is a sum of products of two pixel covariances (Wick's theorem). If only the
same-forest covariances S_f are kept (pixel covariances between different forests are
neglected), the two factors connect the pixels of the same measured forest pair (f, g),
and the covariance splits into three terms:

- T1: both factors are diagonal, S_f[i, i] S_g[j, j] (the same pixel pair);
- T2: one pixel shared and the other different;
- T3: both pixels different.

For the forest-quasar cross-correlation at a fixed quasar catalogue the same-forest
terms are T1-T4: same or different quasar, combined with same or different pixel
(see ``picca/wick/README.md`` for the definitions).

``auto_covariance`` and ``cross_covariance`` evaluate these terms exactly, streaming
over forest pairs (or forests) and contracting dense pixel-pair tensors. They are the
definition of the terms and the reference of the tests; their cost restricts them to
small patches. The scalable implementation is ``picca.wick.leading_terms``.

The same-forest covariance is supplied by a callable ``covariance(f, f) -> S_f``,
which must return the covariance of the analysis pixels including noise and the
continuum projection.
"""

import numpy as np

from .estimator_geometry import cross_design, estimator_edges
from .mpi_utils import allreduce_in_slices
from .pixel_pair_kernels import accumulate_auto_columns, accumulate_cross

AUTO_TERMS = ("T1", "T2", "T3")
CROSS_TERMS = ("T1", "T2", "T3", "T4")


def select_terms(terms, allowed):
    """Validate a requested set of Wick terms.

    Parameters
    ----------
    terms : sequence of str
        Requested term names.
    allowed : sequence of str
        Term names available for this estimator.

    Returns
    -------
    selected : tuple of str
        The requested names, in their requested order.

    Raises
    ------
    ValueError
        Empty selection, duplicate names or unsupported names.
    """
    selected = tuple(terms)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(allowed)
    ):
        raise ValueError(f"Select unique terms from {allowed}")
    return selected


def covariance_block(provider, forests, first, second):
    """Read and validate one pixel covariance block from a provider.

    Parameters
    ----------
    provider : callable
        ``provider(first, second)`` returns the pixel covariance S_fg.
    forests : sequence of Forest
        Forests, used to check the shape of the block.
    first, second : int
        Forest indices.

    Returns
    -------
    block : ndarray of float, shape (n_first, n_second)
        Finite dimensionless pixel covariance.

    Raises
    ------
    ValueError
        Missing or non-finite block, incorrect shape, or asymmetric same-forest block.
    """
    value = np.asarray(provider(first, second), dtype=float)
    expected = (len(forests[first].weight), len(forests[second].weight))
    if value.shape != expected or not np.isfinite(value).all():
        raise ValueError(
            f"Invalid/missing covariance block {first},{second}: expected {expected}"
        )
    if first == second and not np.allclose(value, value.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Same-forest covariance is not symmetric")
    return value


def normalize_numerators(numerators, weights, comm, return_numerators=False):
    """Reduce the term numerators over MPI ranks and normalize them.

    Parameters
    ----------
    numerators : dict of str to ndarray of float, shape (n_bin, n_bin)
        Rank-local unnormalized term accumulators; reduced and normalized in place
        (C-contiguous arrays).
    weights : ndarray of float, shape (n_bin,)
        Estimator normalization W_A, identical on every rank.
    comm : mpi4py communicator or None
        Communicator of the collective reduction; None for serial execution.
    return_numerators : bool, default=False
        Return the reduced unnormalized numerators, for later combination of
        disjoint worker contributions, instead of normalized terms.

    Returns
    -------
    result : dict
        ``terms`` (term name to covariance, shape (n_bin, n_bin)), ``covariance``
        (their sum), ``weights`` and ``valid_bins`` (W_A > 0). Rows and columns of
        empty bins are NaN. With ``return_numerators``, only ``numerators``,
        ``weights`` and ``valid_bins``; empty-bin numerators are zero.
    """
    # Sum over ranks in bounded slices (see picca.wick.mpi_utils.allreduce_in_slices).
    for array in numerators.values():
        allreduce_in_slices(array, comm)
    if return_numerators:
        return {
            "numerators": numerators,
            "weights": weights,
            "valid_bins": weights > 0,
        }

    # Normalize in place: no second n_bin x n_bin copy of every term per rank.
    denominator = weights[:, None] * weights[None, :]
    populated = denominator > 0
    for array in numerators.values():
        np.divide(array, denominator, out=array, where=populated)
        array[~populated] = np.nan
    del denominator, populated
    return {
        "terms": numerators,
        "weights": weights,
        "covariance": sum(numerators.values()),
        "valid_bins": weights > 0,
    }


def allocate_accumulators(terms, size, memory_limit_mb, scratch_bytes=0):
    """Allocate dense per-rank term accumulators within a memory guard.

    Parameters
    ----------
    terms : sequence of str
        Selected term names.
    size : int
        Number of separation bins.
    memory_limit_mb : float
        Memory allowance in MiB, excluding caches owned by the covariance provider.
    scratch_bytes : int, default=0
        Conservative allowance for scratch arrays, in bytes.

    Returns
    -------
    accumulators : dict of str to ndarray of float, shape (size, size)
        Zero-filled arrays.

    Raises
    ------
    MemoryError
        The estimated working memory exceeds the allowance.
    """
    # Normalized copies, the denominator and the summed covariance are included.
    required = (2 * len(terms) + 3) * size * size * 8 + scratch_bytes
    if required > memory_limit_mb * 1024**2:
        raise MemoryError(
            f"Covariance output needs about {required / 1024**2:.1f} MiB per rank"
        )
    return {term: np.zeros((size, size)) for term in terms}


def auto_covariance(
    forests,
    covariance,
    binning,
    terms=AUTO_TERMS,
    *,
    neighbours=None,
    comm=None,
    bin_batch=4,
    memory_limit_mb=1024,
    return_numerators=False,
):
    """Compute the leading Wick terms of the forest autocorrelation covariance.

    Parameters
    ----------
    forests : sequence of Forest
        Identical ordered forests on all MPI ranks, with unique TARGETIDs.
    covariance : callable
        ``covariance(f, f)`` returns the same-forest analysis-pixel covariance S_f,
        shape (n_pixel_f, n_pixel_f), including noise and projection exactly once.
    binning : Binning
        Separation grid of the estimator (folded).
    terms : sequence of str, default=("T1", "T2", "T3")
        Any subset of T1, T2, T3.
    neighbours : SkyNeighbours or iterable of (int, int), optional
        Complete set of candidate forest pairs with first < second. None tests all
        pairs, suitable only for small patches.
    comm : mpi4py communicator, optional
        Distributes the forest pairs over ranks and reduces the numerators. All
        ranks must call with identical inputs.
    bin_batch : int, default=4
        Number of right-hand bins contracted at once.
    memory_limit_mb : float, default=1024
        Per-rank memory guard of the output and scratch arrays, in MiB.
    return_numerators : bool, default=False
        Return unnormalized numerators and estimator weights (reduced over ranks if
        ``comm`` is given), to be combined with other disjoint contributions before
        normalization.

    Returns
    -------
    result : dict
        ``terms`` maps names to covariance matrices, shape (n_bin, n_bin);
        ``covariance`` is their sum, ``weights`` the estimator normalization W_A,
        shape (n_bin,), and ``valid_bins`` a Boolean mask. Rows and columns of empty
        bins are NaN. With ``return_numerators``, ``numerators`` replaces ``terms``
        and ``covariance`` is omitted.

    Raises
    ------
    TypeError
        return_numerators is not Boolean.
    ValueError
        Invalid term selection, bin_batch or duplicate TARGETIDs.
    """
    selected = select_terms(terms, AUTO_TERMS)
    if not isinstance(return_numerators, (bool, np.bool_)):
        raise TypeError("return_numerators must be Boolean")
    if bin_batch < 1 or len({f.targetid for f in forests}) != len(forests):
        raise ValueError("Require positive bin_batch and unique forest IDs")
    max_pixels = max((len(f.weight) for f in forests), default=0)
    scratch = (16 * bin_batch + 16) * max_pixels**2 * 8
    output = allocate_accumulators(selected, binning.size, memory_limit_mb, scratch)
    weights = np.zeros(binning.size)
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

    for edge in estimator_edges(forests, binning, neighbours, rank=rank, size=size):
        # Estimator normalization W_A of this rank's forest pairs.
        mask = edge.bins >= 0
        weights[:] += np.bincount(
            edge.bins[mask], weights=edge.weights[mask], minlength=binning.size
        )

        # Same-forest covariances of the two forests of the measured pair.
        within_first = covariance_block(covariance, forests, edge.first, edge.first)
        within_second = covariance_block(covariance, forests, edge.second, edge.second)
        diagonal_first, diagonal_second = (
            np.diag(within_first),
            np.diag(within_second),
        )

        active = edge.active
        for start in range(0, len(active), bin_batch):
            bin_ids = active[start : start + bin_batch]
            # H_B: pixel-pair weights of the right-hand bins, shape (n_batch, n_f, n_g).
            matrices = edge.matrices(bin_ids)
            tensors = {}

            # T1: S_f[i, i] S_g[j, j] H_B[i, j].
            diagonal = (
                diagonal_first[None, :, None] * matrices * diagonal_second[None, None, :]
            )
            tensors["T1"] = diagonal
            if set(selected) & {"T2", "T3"}:
                # One shared pixel: (H_B S_g^T) and (S_f H_B), minus the T1 overlap.
                along_second = matrices @ within_second.T
                along_first = within_first @ matrices
                tensors["T2"] = (
                    diagonal_first[None, :, None] * along_second
                    + along_first * diagonal_second[None, None, :]
                    - 2 * diagonal
                )
                if "T3" in selected:
                    # Full contraction S_f H_B S_g^T minus the T1 and T2 parts.
                    tensors["T3"] = (
                        within_first @ along_second - diagonal - tensors["T2"]
                    )

            # Histogram the left-hand pixel pairs into their bins.
            for term in selected:
                if term not in tensors:
                    continue
                accumulate_auto_columns(
                    edge.bins,
                    edge.weights,
                    tensors[term],
                    bin_ids,
                    output[term],
                    False,
                )

    if comm is not None:
        reduced_weights = np.empty_like(weights)
        comm.Allreduce(weights, reduced_weights)
        weights = reduced_weights
    return normalize_numerators(output, weights, comm, return_numerators=return_numerators)


def contract_same_quasar(first, second, covariance, size, diagonal=False, out=None):
    """Contract the designs of one quasar in two forests with their pixel covariance.

    Parameters
    ----------
    first, second : tuple of ndarray
        Bin indices, pixel indices and estimator weights of the pixel-quasar pairs
        of the same quasar in the two forests.
    covariance : ndarray of float, shape (n_first, n_second)
        Pixel covariance between the two forests.
    size : int
        Number of separation bins.
    diagonal : bool, default=False
        Keep only identical pixel indices; valid only for the same forest.
    out : ndarray of float, shape (size, size), optional
        Add the contraction to this matrix in place; otherwise allocate a new one.

    Returns
    -------
    numerator : ndarray of float, shape (size, size)
        Accumulated unnormalized covariance (``out`` when given).
    """
    bins1, pixels1, weights1 = first
    bins2, pixels2, weights2 = second
    if out is None:
        out = np.zeros((size, size))
    accumulate_cross(
        bins1,
        pixels1,
        weights1,
        bins2,
        pixels2,
        weights2,
        covariance,
        diagonal,
        out,
    )
    return out


def cross_covariance(
    forests,
    quasars,
    covariance,
    binning,
    terms=CROSS_TERMS,
    *,
    comm=None,
    quasar_neighbours=None,
    memory_limit_mb=1024,
    return_numerators=False,
):
    """Compute the same-forest Wick terms of the forest-quasar cross-correlation covariance.

    Parameters
    ----------
    forests : sequence of Forest
        Forests with unique TARGETIDs.
    quasars : sequence of Quasar
        Fixed quasar catalogue with unique TARGETIDs. Pairs of a forest with its own
        background quasar are excluded, as in Picca.
    covariance : callable
        ``covariance(f, f)`` returns the same-forest analysis-pixel covariance S_f.
        The quasar positions are held fixed (fixed-catalogue approximation).
    binning : Binning
        Signed forest-minus-quasar separation grid (``folded=False``).
    terms : sequence of str, default=("T1", "T2", "T3", "T4")
        Any subset of T1-T4.
    comm : mpi4py communicator, optional
        Distributes the forests over ranks; all ranks supply identical inputs.
    quasar_neighbours : SkyNeighbours, optional
        Index of the same quasar catalogue with transverse_max at least the upper
        transverse edge. Candidates are then queried per forest; the exact pixel
        cuts are unchanged.
    memory_limit_mb : float, default=1024
        Memory guard of the output, design and contraction arrays, in MiB.
    return_numerators : bool, default=False
        Return unnormalized numerators and estimator weights (reduced over ranks if
        ``comm`` is given).

    Returns
    -------
    result : dict
        Same structure as the result of ``auto_covariance``.

    Raises
    ------
    TypeError
        return_numerators is not Boolean.
    ValueError
        Folded binning, invalid term selection or duplicate TARGETIDs.
    """
    selected = select_terms(terms, CROSS_TERMS)
    if not isinstance(return_numerators, (bool, np.bool_)):
        raise TypeError("return_numerators must be Boolean")
    if (
        binning.folded
        or len({f.targetid for f in forests}) != len(forests)
        or len({q.targetid for q in quasars}) != len(quasars)
    ):
        raise ValueError("Require signed bins and unique forest/quasar IDs")
    if quasar_neighbours is not None:
        quasar_neighbours.validate_catalogue(quasars, binning.transverse_edges[-1])

    # Only one forest design is held at a time.
    max_pixels = max((len(f.weight) for f in forests), default=0)
    indexed = quasar_neighbours is not None
    catalogue_size = 0 if indexed else len(quasars)
    scratch = (
        12 * binning.size**2
        + binning.size * max_pixels
        + 3 * catalogue_size * max_pixels
        + 66 * catalogue_size
        + 6 * max_pixels**2
    ) * 8
    output = allocate_accumulators(selected, binning.size, memory_limit_mb, scratch)
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    weights = np.zeros(binning.size)

    for forest_index in range(len(forests)):
        if forest_index % size != rank:
            continue
        nearby = quasars
        if indexed:
            candidates = quasar_neighbours.candidates(forests[forest_index])
            required = (
                (2 * len(selected) + 3) * binning.size**2 * 8
                + scratch
                + 3 * len(candidates) * len(forests[forest_index].weight) * 8
                + 528 * len(candidates)
            )
            if required > memory_limit_mb * 1024**2:
                raise MemoryError("Local quasar designs exceed the working-memory allowance")
            nearby = (quasars[index] for index in candidates)

        # Designs: per quasar (bins, pixels, weights), and their sum over quasars,
        # total[A, i] = sum_q w_i w_q [bin(i, q) = A].
        objects, total = cross_design(forests[forest_index], nearby, binning)
        weights += total.sum(axis=1)
        if not objects:
            del objects, total
            continue

        block = covariance_block(covariance, forests, forest_index, forest_index)
        same_object = np.zeros((binning.size, binning.size))
        diagonal_object = np.zeros_like(same_object)
        for targetid in objects:
            contract_same_quasar(
                objects[targetid], objects[targetid], block, binning.size, out=same_object
            )
            contract_same_quasar(
                objects[targetid],
                objects[targetid],
                block,
                binning.size,
                diagonal=True,
                out=diagonal_object,
            )

        # T1: same quasar, same pixel; T2: same quasar, different pixels;
        # T3: different quasars, same pixel; T4: different quasars and pixels.
        contributions = {
            "T1": diagonal_object,
            "T2": same_object - diagonal_object,
        }
        if set(selected) & {"T3", "T4"}:
            diagonal_total = (total * np.diag(block)) @ total.T
            contributions["T3"] = diagonal_total - diagonal_object
            if "T4" in selected:
                contributions["T4"] = (
                    total @ block @ total.T - diagonal_total - contributions["T2"]
                )
        for term in selected:
            output[term] += contributions[term]
        del objects, total

    if comm is not None:
        # Each forest's estimator weights were accumulated on exactly one rank.
        reduced_weights = np.empty_like(weights)
        comm.Allreduce(weights, reduced_weights)
        weights = reduced_weights
    return normalize_numerators(output, weights, comm, return_numerators=return_numerators)
