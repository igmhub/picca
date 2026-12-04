"""Cache of same-forest pixel covariances S_f of several variants, built once.

The leading Wick terms need S_f of every forest once per forest pair. The cache builds
each block once, distributing the forests over MPI ranks with a deterministic
longest-processing-time assignment, and keeps the blocks in memory or in per-rank
shard files on disk keyed by TARGETID and variant tag (``shard_<rank>_of_<size>.npy``
with an index), which later runs with identical provenance metadata reuse.
"""

import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from ..mpi_utils import longest_processing_time


class ForestCovarianceCache:
    """Same-forest analysis covariances S_f of several variants, built once.

    Parameters
    ----------
    targetids : sequence of int
        TARGETID of every forest, in catalogue order (unique).
    n_pixels : sequence of int
        Number of analysis pixels of every forest; S_f has shape (n, n).
    tags : sequence of str
        Variant tags (for example ``"xi1d"`` and ``"xi1d_reprojected"``).
    directory : str or Path, optional
        Disk cache. Each variant is stored in ``directory/<tag>/`` as one flat
        float64 shard per building rank with an index of (TARGETID, offset, n),
        read back by memory mapping. None keeps all blocks in memory on every
        rank (suitable only for small patches).
    cache_memory_mb : float, default=2048
        Budget of the in-memory least-recently-used cache of blocks read from
        disk, per rank.
    metadata : dict, optional
        JSON-serializable provenance stored with each variant (provider tag, fit
        file, source hashes, rebin factor). A reused cache must carry the same
        metadata.

    Notes
    -----
    Blocks are validated at build time (shape, finiteness and symmetry to
    rtol 1e-12, as required by the exact implementation), so the pair loop does not
    repeat the O(n^2) checks for every pair.
    """

    def __init__(self, targetids, n_pixels, tags, directory=None, cache_memory_mb=2048.0,
                 metadata=None):
        """Initialize an empty cache; see the class docstring for parameters."""
        self.targetids = np.asarray(targetids, dtype=np.int64)
        self.n_pixels = np.asarray(n_pixels, dtype=np.int64)
        if len(np.unique(self.targetids)) != len(self.targetids):
            raise ValueError("Require unique TARGETIDs")
        if self.targetids.shape != self.n_pixels.shape:
            raise ValueError("targetids and n_pixels must have equal length")
        self.tags = tuple(tags)
        self.directory = None if directory is None else Path(directory)
        self.cache_memory_mb = float(cache_memory_mb)
        self.metadata = {} if metadata is None else dict(metadata)
        self.build_seconds = {}
        self._memory = {tag: {} for tag in self.tags}
        self._shards = {tag: [] for tag in self.tags}
        self._location = {tag: {} for tag in self.tags}
        self._cache = OrderedDict()
        self._cache_bytes = 0

    # ------------------------------------------------------------------ build
    def _complete(self, tag):
        """Return True if a complete, consistent disk cache of ``tag`` exists.

        Parameters
        ----------
        tag : str
            Variant tag.

        Returns
        -------
        bool
            The variant directory holds ``complete.json`` with identical metadata
            and covering every requested TARGETID.
        """
        if self.directory is None:
            return False
        marker = self.directory / tag / "complete.json"
        if not marker.exists():
            return False
        record = json.loads(marker.read_text())
        if record.get("metadata") != json.loads(json.dumps(self.metadata)):
            raise ValueError(f"Cached variant {tag} has different provenance metadata")
        self._open(tag)
        return all(int(t) in self._location[tag] for t in self.targetids)

    def _open(self, tag):
        """Memory-map every shard of a variant and index its TARGETIDs.

        Parameters
        ----------
        tag : str
            Variant tag.

        Returns
        -------
        None
        """
        self._shards[tag], self._location[tag] = [], {}
        for index_path in sorted((self.directory / tag).glob("shard_*.index.npz")):
            data_path = index_path.with_name(index_path.name.replace(".index.npz", ".npy"))
            shard = np.load(data_path, mmap_mode="r")
            number = len(self._shards[tag])
            self._shards[tag].append(shard)
            with np.load(index_path) as saved:
                for targetid, offset, n in zip(saved["targetids"], saved["offsets"], saved["sizes"]):
                    self._location[tag][int(targetid)] = (number, int(offset), int(n))

    def build(self, builder, comm=None, costs=None, time_limit=None, log=None):
        """Build all missing variants once per forest, distributed over ranks.

        Parameters
        ----------
        builder : callable
            ``builder(index)`` returns a dict tag -> S_f (n, n) for forest
            ``index`` and at least every tag of the cache (extra tags are ignored).
        comm : mpi4py communicator, optional
            Collective communicator; every rank must call this method.
        costs : ndarray, shape (n_forest,), optional
            Estimated build cost of each forest for the deterministic
            longest-processing-time assignment; default n_pixel^2.
        time_limit : float, optional
            Wall-time limit in seconds of this rank's build loop; exceeding it
            raises TimeoutError (use with :func:`run_or_abort`).
        log : callable, optional
            ``log(message)`` progress output.

        Returns
        -------
        dict
            ``seconds`` (rank-local wall time per forest index, for the forests
            built here) and ``reused`` (tags read from an existing disk cache).

        Raises
        ------
        ValueError
            A block with wrong shape, non-finite values or asymmetry.
        TimeoutError
            The local build loop exceeds ``time_limit``.
        """
        rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
        reused = [tag for tag in self.tags if self._complete(tag)]
        missing = [tag for tag in self.tags if tag not in reused]
        timings = {}
        if not missing:
            return {"seconds": timings, "reused": reused}

        if costs is None:
            costs = self.n_pixels.astype(float) ** 2
        owner = longest_processing_time(costs, size)
        local_indices = np.flatnonzero(owner == rank)
        local_blocks = {tag: {} for tag in missing}
        start = time.perf_counter()
        for count, index in enumerate(local_indices):
            timer = time.perf_counter()
            blocks = builder(int(index))
            timings[int(index)] = time.perf_counter() - timer
            for tag in missing:
                local_blocks[tag][int(index)] = self._validated(blocks[tag], int(index))
            if time_limit is not None and time.perf_counter() - start > time_limit:
                raise TimeoutError(f"S_f build exceeded {time_limit} s after {count + 1} forests")
            if log is not None and rank == 0 and count % 200 == 0:
                log(f"S_f build: {count + 1}/{len(local_indices)} forests on rank 0")

        if self.directory is None:
            for tag in missing:
                gathered = [local_blocks[tag]] if comm is None else comm.allgather(local_blocks[tag])
                for part in gathered:
                    self._memory[tag].update(part)
        else:
            for tag in missing:
                self._write_shard(tag, local_blocks[tag], rank, size)
            if comm is not None:
                comm.Barrier()
            for tag in missing:
                if rank == 0:
                    marker = {"metadata": self.metadata, "n_forest": len(self.targetids),
                              "ranks": size, "tag": tag}
                    (self.directory / tag / "complete.json").write_text(json.dumps(marker, indent=1))
            if comm is not None:
                comm.Barrier()
            for tag in missing:
                self._open(tag)
                if not all(int(t) in self._location[tag] for t in self.targetids):
                    raise RuntimeError(f"Disk cache of {tag} incomplete after build")
        return {"seconds": timings, "reused": reused}

    def _validated(self, block, index):
        """Check one block as ``picca.wick.exact_covariance.covariance_block`` does.

        Parameters
        ----------
        block : array_like, shape (n, n)
            Candidate S_f.
        index : int
            Forest index.

        Returns
        -------
        ndarray, shape (n, n)
            Contiguous float64 copy of the block.

        Raises
        ------
        ValueError
            Wrong shape, non-finite values or asymmetry beyond rtol 1e-12.
        """
        block = np.ascontiguousarray(block, dtype=float)
        n = int(self.n_pixels[index])
        if block.shape != (n, n) or not np.isfinite(block).all():
            raise ValueError(f"Invalid S_f of forest {index}: shape {block.shape}, expected {(n, n)}")
        if not np.allclose(block, block.T, rtol=1e-12, atol=1e-14):
            raise ValueError(f"S_f of forest {index} is not symmetric")
        return block

    def _write_shard(self, tag, blocks, rank, size):
        """Write this rank's blocks of one variant as a flat shard plus index.

        Parameters
        ----------
        tag : str
            Variant tag.
        blocks : dict of int to ndarray
            Forest index -> S_f.
        rank, size : int
            Writing rank and number of ranks (part of the shard name).

        Returns
        -------
        None
        """
        folder = self.directory / tag
        folder.mkdir(parents=True, exist_ok=True)
        indices = sorted(blocks)
        sizes = np.array([blocks[i].shape[0] for i in indices], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(sizes**2)[:-1]]).astype(np.int64)
        flat = (np.concatenate([blocks[i].ravel() for i in indices]) if indices
                else np.zeros(0))
        stem = folder / f"shard_{rank:05d}_of_{size:05d}"
        np.save(stem.with_suffix(".npy"), flat)
        np.savez(stem.with_name(stem.name + ".index.npz"),
                 targetids=self.targetids[indices], offsets=offsets, sizes=sizes)

    # ------------------------------------------------------------------ access
    def get(self, tag, index):
        """Return S_f of one forest and variant.

        Parameters
        ----------
        tag : str
            Variant tag.
        index : int
            Forest index in catalogue order.

        Returns
        -------
        ndarray, shape (n, n)
            Analysis covariance (read-only view for disk-cached blocks).
        """
        if self.directory is None:
            return self._memory[tag][index]
        key = (tag, index)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        shard, offset, n = self._location[tag][int(self.targetids[index])]
        block = np.array(self._shards[tag][shard][offset : offset + n * n]).reshape(n, n)
        self._cache[key] = block
        self._cache_bytes += block.nbytes
        while self._cache_bytes > self.cache_memory_mb * 1024**2 and len(self._cache) > 1:
            _, removed = self._cache.popitem(last=False)
            self._cache_bytes -= removed.nbytes
        return block
