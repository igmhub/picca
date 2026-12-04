"""Sparse pixel-pair evaluation of the leading auto Wick terms T1-T3.

This module evaluates exactly the same terms as
:func:`picca.wick.exact_covariance.auto_covariance` (T1, T2 and T3; see
``picca/wick/README.md``), but replaces its per-bin scan of the full
``n_f x n_g`` pixel-pair array by per-pair sparse pixel-pair lists.

For one forest pair (f, g) with estimator weights ``w_p`` on the valid pixel
pairs ``p = (i, j)`` in separation bin ``A_p``, and same-forest analysis
covariances ``S_f``, ``S_g``, the numerators are

* T1[A, A]  = sum_{p in A} w_p^2 S_f[i,i] S_g[j,j];
* T2[A, B]  = sum_{p in A, q in B, i_q = i_p} w_p w_q S_f[i,i] S_g[j_p, l_q]
            + sum_{p in A, q in B, l_q = j_p} w_p w_q S_g[j,j] S_f[i_p, k_q]
            - 2 T1[A, B];
* T3[A, B]  = sum_{p in A, q in B} w_p w_q S_f[i_p, k_q] S_g[j_p, l_q]
            - T1[A, B] - T2[A, B],

which are the bin sums of the exact tensors ``D``, ``S_f D_f + ...`` and
``S_f H_B S_g^T - D - T2``. The same-row/same-column sums of T2 cost
``sum_i |R_i|^2 + sum_j |C_j|^2`` operations (|R_i| valid pairs in pixel row
i), independent of the number of occupied bins. The full product of T3 is
built per chunk of right bins b from ``Z[k, (j, b)] = sum_{l : (k, l) in b}
w_kl S_g[j, l]`` (bin-sorted pair list), and contracted by BLAS as
``S_f[I, :] @ Z[:, window(I)]`` for blocks I of pixel rows, where window(I) is
the range of second-forest pixels spanned by the valid pairs of the block
(|r_par| < r_max confines it to a band). One pass over the valid pairs then
histograms the left bins. The cost is about ``B n_short N_band`` in BLAS
(N_band <= n_f n_g, the band area) plus ``O(N_pp (n_long + B))`` in the Numba
kernels, instead of ``B n_f n_g (2 n_f + n_g)`` in BLAS plus about
``B n_f n_g`` masked array passes.

Only the floating-point summation order differs from the exact implementation.
"""

import numpy as np
from numba import njit

from ..estimator_geometry import estimator_edges
from ..exact_covariance import (
    AUTO_TERMS,
    allocate_accumulators,
    covariance_block,
    normalize_numerators,
    select_terms,
)


@njit(cache=True)
def _mixed_and_diagonal(
    first_index,
    second_index,
    pair_weight,
    local_bin,
    row_start,
    column_order,
    column_start,
    within_first,
    within_second,
    n_active,
):
    """Accumulate the T1 and T2 numerators of one forest pair in local bins.

    Parameters
    ----------
    first_index, second_index : ndarray of int64, shape (n_pair,)
        Pixel indices in the first and second forest of the valid pixel
        pairs, in row-major order (sorted by first, then second index).
    pair_weight : ndarray of float, shape (n_pair,)
        Estimator weights w_p = w_i w_j of the valid pairs.
    local_bin : ndarray of int64, shape (n_pair,)
        Index of each pair's separation bin among the occupied bins.
    row_start : ndarray of int64, shape (n_first + 1,)
        Row pointer: pairs of pixel row i are row_start[i]:row_start[i + 1].
    column_order : ndarray of int64, shape (n_pair,)
        Pair indices sorted (stably) by second-forest pixel.
    column_start : ndarray of int64, shape (n_second + 1,)
        Column pointer into column_order.
    within_first, within_second : ndarray of float, shapes (n_first, n_first)
        and (n_second, n_second)
        Same-forest analysis covariances S_f and S_g (dimensionless).
    n_active : int
        Number of occupied bins of the pair.

    Returns
    -------
    diagonal_term : ndarray of float, shape (n_active, n_active)
        Unnormalized T1 numerator (non-zero only on the diagonal).
    mixed_term : ndarray of float, shape (n_active, n_active)
        Unnormalized T2 numerator.
    """
    diagonal_term = np.zeros((n_active, n_active))
    mixed_term = np.zeros((n_active, n_active))

    # T1: identical pixels on both sides of the contraction.
    for pair in range(len(pair_weight)):
        first = first_index[pair]
        second = second_index[pair]
        diagonal_term[local_bin[pair], local_bin[pair]] += (
            pair_weight[pair] ** 2 * within_first[first, first] * within_second[second, second]
        )

    # Shared first-forest pixel: S_f[i,i] (H_B S_g^T)[i, j], same pixel row.
    for first in range(len(row_start) - 1):
        variance_first = within_first[first, first]
        for left in range(row_start[first], row_start[first + 1]):
            scale = pair_weight[left] * variance_first
            row_bin = local_bin[left]
            left_second = second_index[left]
            for right in range(row_start[first], row_start[first + 1]):
                mixed_term[row_bin, local_bin[right]] += (
                    scale * pair_weight[right] * within_second[left_second, second_index[right]]
                )

    # Shared second-forest pixel: (S_f H_B)[i, j] S_g[j,j], same pixel column.
    for second in range(len(column_start) - 1):
        variance_second = within_second[second, second]
        for left_position in range(column_start[second], column_start[second + 1]):
            left = column_order[left_position]
            scale = pair_weight[left] * variance_second
            row_bin = local_bin[left]
            left_first = first_index[left]
            for right_position in range(column_start[second], column_start[second + 1]):
                right = column_order[right_position]
                mixed_term[row_bin, local_bin[right]] += (
                    scale * pair_weight[right] * within_first[left_first, first_index[right]]
                )

    # Remove the coincident-pixel contribution counted once in each sum above.
    for active in range(n_active):
        mixed_term[active, active] -= 2.0 * diagonal_term[active, active]
    return diagonal_term, mixed_term


@njit(cache=True)
def _right_operand(
    first_index,
    second_index,
    pair_weight,
    bin_start,
    bin_order,
    chunk_start,
    chunk_size,
    within_second_transposed,
    operand,
):
    """Build Z[k, j * chunk_size + b] = sum_{(k, l) in b} w_kl S_g[j, l].

    Parameters
    ----------
    first_index, second_index : ndarray of int64, shape (n_pair,)
        Pixel indices of the valid pairs.
    pair_weight : ndarray of float, shape (n_pair,)
        Estimator weights of the valid pairs.
    bin_start : ndarray of int64, shape (n_active + 1,)
        Pointer into bin_order: pairs of local bin b are
        bin_order[bin_start[b]:bin_start[b + 1]].
    bin_order : ndarray of int64, shape (n_pair,)
        Pair indices sorted (stably) by local bin.
    chunk_start, chunk_size : int
        Local bins chunk_start, ..., chunk_start + chunk_size - 1 are built.
    within_second_transposed : ndarray of float, shape (n_second, n_second)
        C-contiguous S_g^T, so that row l holds S_g[:, l].
    operand : ndarray of float, shape (n_first, n_second * chunk_size)
        Output array, overwritten; Z = H_b S_g^T for the bin chunk, with the
        bin index fastest so that a range of second-forest pixels j is one
        contiguous column window for all bins of the chunk.

    Returns
    -------
    None
        Fill operand in place.
    """
    operand[:, :] = 0.0
    n_second = within_second_transposed.shape[0]
    for chunk_bin in range(chunk_size):
        local = chunk_start + chunk_bin
        for position in range(bin_start[local], bin_start[local + 1]):
            pair = bin_order[position]
            first = first_index[pair]
            column = within_second_transposed[second_index[pair]]
            weight = pair_weight[pair]
            for second in range(n_second):
                operand[first, second * chunk_size + chunk_bin] += weight * column[second]


@njit(cache=True)
def _bin_band_product(
    second_index,
    pair_weight,
    local_bin,
    first_index,
    pair_start,
    pair_stop,
    row_offset,
    column_offset,
    chunk_start,
    chunk_size,
    left_stop,
    product,
    full_term,
):
    """Histogram the left pixel pairs of one row block of S_f H_b S_g^T.

    Parameters
    ----------
    second_index, pair_weight, local_bin, first_index : ndarray, shape (n_pair,)
        Second-forest pixel, estimator weight, occupied-bin index (left bin
        A) and first-forest pixel of the valid pairs, row-major ordered.
    pair_start, pair_stop : int
        Pairs of the row block, pair_start:pair_stop.
    row_offset, column_offset : int
        First pixel row of the block and first second-forest pixel of its
        column window.
    chunk_start, chunk_size : int
        Local-bin chunk of the right bins b.
    left_stop : int
        Only left bins A < left_stop are accumulated.
    product : ndarray of float, shape (n_rows, n_window * chunk_size)
        S_f[rows, :] @ Z[:, window] for the block.
    full_term : ndarray of float, shape (n_active, n_active)
        Mutable accumulator of sum_{p in A} w_p (S_f H_b S_g^T)[i_p, j_p].

    Returns
    -------
    None
        Update full_term in place.
    """
    for pair in range(pair_start, pair_stop):
        if local_bin[pair] >= left_stop:
            continue
        row = first_index[pair] - row_offset
        base = (second_index[pair] - column_offset) * chunk_size
        weight = pair_weight[pair]
        target = local_bin[pair]
        for chunk_bin in range(chunk_size):
            full_term[target, chunk_start + chunk_bin] += weight * product[row, base + chunk_bin]


def pair_leading_terms(
    bins,
    weights,
    within_first,
    within_second,
    chunk_memory_mb=64.0,
    row_block=32,
    bin_chunk=16,
    use_symmetry=True,
):
    """Evaluate the leading auto Wick numerators of one forest pair.

    Parameters
    ----------
    bins : ndarray of int, shape (n_first, n_second)
        Separation-bin IDs of the pixel pairs, -1 for excluded or zero-weight
        pairs (as produced by ``picca.wick.estimator_edges``).
    weights : ndarray of float, shape (n_first, n_second)
        Estimator weights w_i w_j of the pixel pairs.
    within_first, within_second : ndarray of float
        Same-forest analysis covariances S_f (n_first, n_first) and S_g
        (n_second, n_second), including noise and projection.
    chunk_memory_mb : float, default=64.0
        Memory budget in MiB of the dense right operand Z of one chunk of
        right bins, shape (n_short, n_long * chunk).
    row_block : int, default=32
        Number of first-forest pixel rows per BLAS product; each block is
        multiplied only against the window of second-forest pixels spanned
        by its valid pairs.
    bin_chunk : int, default=16
        Maximum number of right bins per operand chunk (also capped by
        chunk_memory_mb).
    use_symmetry : bool, default=True
        Compute the full product only for left bins A not beyond the right
        chunk and fill the rest by A <-> b symmetry. Exact for symmetric S_f,
        S_g (the exact implementation requires symmetry to rtol 1e-12).

    Returns
    -------
    active : ndarray of int64, shape (n_active,)
        Occupied separation-bin IDs in increasing order.
    numerators : dict of str to ndarray, shape (n_active, n_active)
        Unnormalized T1, T2 and T3 numerators restricted to the occupied bins;
        element [a, b] is the contribution of left bin active[a] and right bin
        active[b], identical to the exact accumulation with
        ``transpose=False``.

    Notes
    -----
    The pair is oriented so that the dense product is contracted over the
    shorter forest; the estimator is invariant under exchanging the forests
    together with transposing the pixel-pair arrays.
    """
    bins = np.asarray(bins)
    weights = np.asarray(weights, dtype=float)
    within_first = np.asarray(within_first, dtype=float)
    within_second = np.asarray(within_second, dtype=float)
    if bins.shape[0] > bins.shape[1]:
        bins, weights = bins.T, weights.T
        within_first, within_second = within_second, within_first
    n_first, n_second = bins.shape

    # Sparse pixel-pair list in row-major order, with occupied-bin labels.
    first_index, second_index = np.nonzero(bins >= 0)
    first_index = first_index.astype(np.int64)
    second_index = second_index.astype(np.int64)
    pair_weight = np.ascontiguousarray(weights[first_index, second_index])
    active, local_bin = np.unique(bins[first_index, second_index], return_inverse=True)
    active = active.astype(np.int64)
    local_bin = local_bin.astype(np.int64).ravel()
    n_active = len(active)
    if n_active == 0:
        empty = np.zeros((0, 0))
        return active, {"T1": empty, "T2": empty.copy(), "T3": empty.copy()}

    # Row, column and bin pointers (CSR-like) of the pair list.
    row_start = np.searchsorted(first_index, np.arange(n_first + 1)).astype(np.int64)
    column_order = np.argsort(second_index, kind="stable").astype(np.int64)
    column_start = np.searchsorted(
        second_index[column_order], np.arange(n_second + 1)
    ).astype(np.int64)
    bin_order = np.argsort(local_bin, kind="stable").astype(np.int64)
    bin_start = np.searchsorted(local_bin[bin_order], np.arange(n_active + 1)).astype(np.int64)

    within_first = np.ascontiguousarray(within_first)
    within_second = np.ascontiguousarray(within_second)
    diagonal_term, mixed_term = _mixed_and_diagonal(
        first_index,
        second_index,
        pair_weight,
        local_bin,
        row_start,
        column_order,
        column_start,
        within_first,
        within_second,
        n_active,
    )

    # Full product S_f H_b S_g^T. The left pairs of a block of pixel rows
    # occupy a narrow window of second-forest pixels (|r_par| < r_max), so
    # only that window of Z enters the BLAS product of the block. The full
    # term is symmetric in (A, b) for symmetric S_f and S_g; only A < end of
    # the right-bin chunk is computed. Occupied bins are ordered by the
    # parallel-major bin ID, so the window narrows for small r_par chunks.
    within_second_transposed = np.ascontiguousarray(within_second.T)
    chunk = int(chunk_memory_mb * 1024**2 // (8 * n_first * n_second))
    chunk = max(1, min(n_active, bin_chunk, chunk))
    operand_buffer = np.empty(n_first * n_second * chunk)
    full_term = np.zeros((n_active, n_active))
    for chunk_start in range(0, n_active, chunk):
        chunk_size = min(chunk, n_active - chunk_start)
        left_stop = chunk_start + chunk_size if use_symmetry else n_active
        operand = operand_buffer[: n_first * n_second * chunk_size].reshape(
            n_first, n_second * chunk_size
        )
        _right_operand(
            first_index,
            second_index,
            pair_weight,
            bin_start,
            bin_order,
            chunk_start,
            chunk_size,
            within_second_transposed,
            operand,
        )
        left_mask = local_bin < left_stop
        for row_offset in range(0, n_first, row_block):
            row_stop = min(row_offset + row_block, n_first)
            pair_start, pair_stop = row_start[row_offset], row_start[row_stop]
            window = second_index[pair_start:pair_stop][left_mask[pair_start:pair_stop]]
            if len(window) == 0:
                continue
            window_start, window_stop = window.min(), window.max() + 1
            product = (
                within_first[row_offset:row_stop]
                @ operand[:, window_start * chunk_size : window_stop * chunk_size]
            )
            _bin_band_product(
                second_index,
                pair_weight,
                local_bin,
                first_index,
                pair_start,
                pair_stop,
                row_offset,
                window_start,
                chunk_start,
                chunk_size,
                left_stop,
                product,
                full_term,
            )
    if use_symmetry:
        full_term = np.triu(full_term) + np.triu(full_term, 1).T

    numerators = {
        "T1": diagonal_term,
        "T2": mixed_term,
        "T3": full_term - diagonal_term - mixed_term,
    }
    return active, numerators


def auto_covariance_leading(
    forests,
    covariance,
    binning,
    terms=AUTO_TERMS,
    *,
    neighbours=None,
    comm=None,
    memory_limit_mb=1024,
    chunk_memory_mb=64.0,
    return_numerators=False,
):
    """Leading auto Wick terms T1-T3 with sparse pixel-pair contractions.

    Drop-in equivalent of ``picca.wick.auto_covariance`` restricted to
    subsets of ``("T1", "T2", "T3")``: identical forest-pair streaming, MPI
    ownership, estimator weights, normalization and output dictionary.

    Parameters
    ----------
    forests : sequence of picca.wick.Forest
        Identical ordered subset on all MPI ranks; unique physical IDs.
    covariance : callable
        ``covariance(f, g)`` returns the finite analysis covariance S_fg;
        only same-forest blocks S_ff are requested.
    binning : picca.wick.Binning
        Estimator separation grid.
    terms : sequence of str, default=("T1", "T2", "T3")
        Non-empty subset of the leading terms.
    neighbours : iterable of (int, int) or SkyNeighbours, optional
        Candidate graph as in ``picca.wick.auto_covariance``; None tests all
        pairs.
    comm : mpi4py communicator, optional
        Pair ownership and collective numerator reduction.
    memory_limit_mb : float, default=1024
        Per-rank output memory guard in MiB.
    chunk_memory_mb : float, default=64.0
        Scratch budget in MiB of the per-pair T3 bin chunks.
    return_numerators : bool, default=False
        Return reduced unnormalized numerators and estimator weights.

    Returns
    -------
    result : dict
        As ``picca.wick.auto_covariance``: ``terms`` (or ``numerators``),
        ``covariance`` (normalized mode only), ``weights`` with shape (n_bin,)
        and the Boolean ``valid_bins``.

    Raises
    ------
    ValueError
        Terms outside T1-T3, duplicate forest IDs or invalid covariance blocks.
    TypeError
        return_numerators is not Boolean.
    """
    selected = select_terms(terms, AUTO_TERMS)
    if not isinstance(return_numerators, (bool, np.bool_)):
        raise TypeError("return_numerators must be Boolean")
    if len({f.targetid for f in forests}) != len(forests):
        raise ValueError("Require unique forest IDs")
    max_pixels = max((len(f.weight) for f in forests), default=0)
    scratch = 8 * max_pixels**2 * 8 + int(chunk_memory_mb * 1024**2)
    output = allocate_accumulators(selected, binning.size, memory_limit_mb, scratch)
    weights = np.zeros(binning.size)
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

    for edge in estimator_edges(forests, binning, neighbours, rank=rank, size=size):
        # Estimator normalization: sum of pair weights per separation bin.
        mask = edge.bins >= 0
        weights += np.bincount(edge.bins[mask], weights=edge.weights[mask], minlength=binning.size)

        within_first = covariance_block(covariance, forests, edge.first, edge.first)
        within_second = covariance_block(covariance, forests, edge.second, edge.second)
        active, numerators = pair_leading_terms(
            edge.bins, edge.weights, within_first, within_second, chunk_memory_mb
        )
        block = np.ix_(active, active)
        for term in selected:
            output[term][block] += numerators[term]

    if comm is not None:
        reduced_weights = np.empty_like(weights)
        comm.Allreduce(weights, reduced_weights)
        weights = reduced_weights
    return normalize_numerators(output, weights, comm, return_numerators=return_numerators)
