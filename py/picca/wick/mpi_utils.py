"""Process and MPI utilities of the Wick covariance drivers.

Fail-fast collective calls, deterministic cost-balanced work assignment, reduction of
per-HEALPix-pixel accumulators and monitoring of the anonymous resident memory. ``mpi4py`` is imported
only inside functions that perform a reduction with a communicator; every function
accepts ``comm=None`` for serial use.
"""

import traceback
from pathlib import Path

import numpy as np


def anonymous_memory_mb():
    """Return the anonymous resident memory of the calling process.

    Anonymous memory holds the heap and the numpy arrays of the process: the output
    accumulators, the pair scratch arrays and the in-memory block cache of
    :class:`picca.wick.leading_terms.forest_covariance_cache.ForestCovarianceCache`.
    The total resident set size (VmRSS) also counts the pages of memory-mapped files,
    such as the disk cache of S_f blocks. Those pages are shared between the ranks of a
    node and reclaimable by the kernel, so they are excluded here.

    Returns
    -------
    float
        Anonymous resident memory in MiB (``RssAnon`` of /proc/self/status, Linux
        4.5 and later), or NaN when it is not available.
    """
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def run_or_abort(function, comm, *args, **kwargs):
    """Call a collective function and abort all ranks on any exception.

    Parameters
    ----------
    function : callable
        Function executed on every rank.
    comm : mpi4py communicator or None
        Communicator to abort; None re-raises the exception (serial use).
    *args, **kwargs
        Passed to ``function``.

    Returns
    -------
    object
        Return value of ``function``.

    Notes
    -----
    Fail-fast behaviour: a rank that raises prints its traceback with its rank
    number and calls ``comm.Abort(1)``, which terminates the whole job step
    instead of leaving the other ranks blocked in a subsequent collective.
    """
    try:
        return function(*args, **kwargs)
    except BaseException:
        if comm is None:
            raise
        rank = comm.rank
        print(f"[rank {rank}] fatal error:\n{traceback.format_exc()}", flush=True)
        comm.Abort(1)
        raise


def longest_processing_time(costs, size):
    """Deterministic longest-processing-time assignment of items to ranks.

    Parameters
    ----------
    costs : ndarray, shape (n_item,)
        Estimated cost of each item (arbitrary units).
    size : int
        Number of ranks.

    Returns
    -------
    owner : ndarray of int, shape (n_item,)
        Rank of each item. Ties are broken by item index and rank number.
    """
    owner = np.empty(len(costs), dtype=int)
    load = np.zeros(size)
    for item in np.argsort(-np.asarray(costs, dtype=float), kind="stable"):
        rank = int(np.argmin(load))
        owner[item] = rank
        load[rank] += costs[item]
    return owner


def contiguous_cost_range(costs, rank, size):
    """Contiguous range of items of one rank at equal cumulative cost.

    Parameters
    ----------
    costs : ndarray, shape (n_item,)
        Estimated cost of every item, identical on all ranks.
    rank, size : int
        Rank and number of ranks.

    Returns
    -------
    tuple of int
        Half-open range [start, stop) of item indices owned by ``rank``.
    """
    cumulative = np.cumsum(costs)
    total = cumulative[-1] if len(cumulative) else 0.0
    boundaries = np.searchsorted(cumulative, total * np.arange(1, size) / size, side="left")
    boundaries = np.concatenate([[0], boundaries, [len(costs)]]).astype(int)
    return int(boundaries[rank]), int(boundaries[rank + 1])


def reduce_pixel_accumulators(local, n_bin, comm, writer):
    """Reduce per-pixel accumulators to rank 0 one pixel at a time.

    Parameters
    ----------
    local : dict of int to ndarray
        Rank-local accumulators of the touched pixels (any shape, common to all).
    n_bin : tuple of int
        Shape of one accumulator.
    comm : mpi4py communicator or None
    writer : callable
        ``writer(pixel, array)`` called on rank 0 for every pixel touched by any
        rank, in increasing pixel order; the array is not retained afterwards.

    Returns
    -------
    list of int
        Sorted pixels reduced.
    """
    touched = set(local)
    if comm is not None:
        touched = set().union(*comm.allgather(sorted(local)))
    for pixel in sorted(touched):
        array = local.get(pixel)
        if comm is not None:
            from mpi4py import MPI

            send = array if array is not None else np.zeros(n_bin)
            receive = np.empty(n_bin) if comm.rank == 0 else None
            comm.Reduce(send, receive, op=MPI.SUM, root=0)
            array = receive
        if comm is None or comm.rank == 0:
            writer(pixel, array)
        local.pop(pixel, None)
    return sorted(touched)
