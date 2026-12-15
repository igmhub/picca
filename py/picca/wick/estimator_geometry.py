"""Geometry of the Picca correlation estimators used by the Wick covariance.

- ``Binning``: separation grid in (r_par, r_perp), parallel-major flattened bins as in
  Picca; folded |r_par| for the forest autocorrelation, signed r_par for the
  forest-quasar cross-correlation.
- ``Forest`` and ``Quasar``: the analysis pixels of one sightline (comoving distances,
  estimator weights, wavelengths) and one tracer of the fixed catalogue.
- ``SkyNeighbours``: HEALPix index returning a complete, conservative set of candidate
  pairs within the maximum transverse separation.
- ``pair_bins``, ``estimator_edges`` and ``cross_design``: the separation bins and
  estimator weights of every pixel pair of two forests, and of every pixel-quasar
  pair of one forest.
"""

from dataclasses import dataclass

import numpy as np

from .pixel_pair_kernels import pixel_bins


@dataclass(frozen=True)
class Binning:
    """Separation grid with half-open bins, in h^-1 Mpc.

    Parameters
    ----------
    parallel_edges, transverse_edges : array_like
        Strictly increasing finite bin edges. Transverse edges are nonnegative.
    folded : bool, default=True
        Fold the parallel separation for the forest autocorrelation. Set False
        for the signed forest-minus-quasar separation in the cross-correlation.
    """

    parallel_edges: np.ndarray
    transverse_edges: np.ndarray
    folded: bool = True

    def __post_init__(self):
        """Validate and copy the grid; raise ValueError for invalid edges."""
        for name in ("parallel_edges", "transverse_edges"):
            edges = np.array(getattr(self, name), dtype=float, copy=True)
            if (
                edges.ndim != 1
                or len(edges) < 2
                or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)
            ):
                raise ValueError(f"Invalid {name}")
            if (name == "transverse_edges" or self.folded) and edges[0] < 0:
                raise ValueError("Folded/transverse bins must be nonnegative")
            object.__setattr__(self, name, edges)

    @property
    def size(self):
        """Return the number of bins (int), parallel-major ordering."""
        return (len(self.parallel_edges) - 1) * (len(self.transverse_edges) - 1)

    def indices(self, parallel, transverse):
        """Return bin indices, or -1 outside the grid.

        Parameters
        ----------
        parallel, transverse : array_like
            Broadcast-compatible separations, in h^-1 Mpc.

        Returns
        -------
        indices : ndarray of int
            Broadcast shape, parallel-major flattened bin indices.
        """
        parallel, transverse = np.broadcast_arrays(parallel, transverse)
        if self.folded:
            parallel = np.abs(parallel)
        radial = np.searchsorted(self.parallel_edges, parallel, side="right") - 1
        angular = np.searchsorted(self.transverse_edges, transverse, side="right") - 1
        valid = (
            (radial >= 0)
            & (radial < len(self.parallel_edges) - 1)
            & (angular >= 0)
            & (angular < len(self.transverse_edges) - 1)
        )
        return np.where(valid, radial * (len(self.transverse_edges) - 1) + angular, -1)


@dataclass(frozen=True)
class Forest:
    """Selected analysis pixels on one physical sightline.

    Parameters
    ----------
    targetid : int
        Unique physical sightline identifier.
    ra, dec : float
        Sky coordinates in radians.
    distance, transverse_distance : ndarray, shape (n_pixel,)
        Radial and transverse comoving distances, in h^-1 Mpc.
    weight : ndarray, shape (n_pixel,)
        Nonnegative estimator weights, including requested redshift evolution.
    log_lambda : ndarray, shape (n_pixel,)
        log10 observed wavelength in Angstroms.
    rebin_factor : int or None, default=None
        Reader pixelization; None denotes unspecified synthetic geometry.
    z_qso : float or None, default=None
        Redshift of the background quasar (used by the factorized covariance classes;
        not by the estimator geometry).
    """

    targetid: int
    ra: float
    dec: float
    distance: np.ndarray
    transverse_distance: np.ndarray
    weight: np.ndarray
    log_lambda: np.ndarray
    rebin_factor: int | None = None
    z_qso: float | None = None

    def __post_init__(self):
        """Validate pixel arrays; raise ValueError for invalid input."""
        arrays = [
            np.asarray(getattr(self, name), dtype=float)
            for name in ("distance", "transverse_distance", "weight", "log_lambda")
        ]
        if (
            any(
                a.ndim != 1 or a.shape != arrays[0].shape or not np.isfinite(a).all()
                for a in arrays
            )
            or arrays[0].size == 0
            or np.any(arrays[2] < 0)
            or not np.isfinite([self.ra, self.dec]).all()
        ):
            raise ValueError("Invalid forest arrays/coordinates")
        for name, array in zip(
            ("distance", "transverse_distance", "weight", "log_lambda"), arrays
        ):
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class Quasar:
    """Fixed catalogue object.

    Parameters
    ----------
    targetid : int
        Unique catalogue identifier, also used for self-sightline exclusion.
    ra, dec : float
        Sky coordinates in radians.
    distance, transverse_distance : float
        Radial/transverse comoving distance, h^-1 Mpc.
    weight : float, default=1
        Nonnegative estimator weight.
    """

    targetid: int
    ra: float
    dec: float
    distance: float
    transverse_distance: float
    weight: float = 1.0

    def __post_init__(self):
        """Reject nonfinite coordinates or negative weights with ValueError."""
        if (
            not np.isfinite(
                [
                    self.ra,
                    self.dec,
                    self.distance,
                    self.transverse_distance,
                    self.weight,
                ]
            ).all()
            or self.weight < 0
        ):
            raise ValueError("Invalid quasar")


def angular_separation(first, second):
    """Return the stable great-circle angle between two objects.

    Parameters
    ----------
    first, second : Forest or Quasar
        Objects with ra and dec in radians.

    Returns
    -------
    angle : float
        Angular separation in radians. Clip roundoff in the haversine only."""
    haversine = (
        np.sin((first.dec - second.dec) / 2) ** 2
        + np.cos(first.dec)
        * np.cos(second.dec)
        * np.sin((first.ra - second.ra) / 2) ** 2
    )
    return 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def pair_bins(first, second, binning):
    """Assign pixel pairs to bins using the bisector line of sight.

    Parameters
    ----------
    first, second : Forest or Quasar
        Objects with comoving distances in h^-1 Mpc.
    binning : Binning
        Separation grid, including its folding convention.

    Returns
    -------
    bins : ndarray of int, shape (n_first, n_second)
        Flattened bin indices; -1 denotes excluded pairs."""
    angle = angular_separation(first, second)
    return pixel_bins(
        np.atleast_1d(first.distance),
        np.atleast_1d(first.transverse_distance),
        np.atleast_1d(second.distance),
        np.atleast_1d(second.transverse_distance),
        np.cos(angle / 2),
        np.sin(angle / 2),
        binning.parallel_edges,
        binning.transverse_edges,
        binning.folded,
    )


@dataclass
class EstimatorEdge:
    """Estimator geometry of one unordered forest pair (an edge of the estimator graph).

    Parameters
    ----------
    first, second : int
        Forest indices, first < second.
    bins : ndarray of int, shape (n_first, n_second)
        Separation-bin index of every pixel pair, -1 outside the grid or for zero weight.
    weights : ndarray of float, shape (n_first, n_second)
        Pixel-pair estimator weights w_i w_j.
    """

    first: int
    second: int
    bins: np.ndarray
    weights: np.ndarray

    @property
    def active(self):
        """Return populated bin IDs (one-dimensional integer array)."""
        return np.unique(self.bins[self.bins >= 0])

    def matrices(self, ids):
        """Return weighted bin matrices.

        Parameters
        ----------
        ids : ndarray of int, shape (n_batch,)
            Selected separation-bin IDs.

        Returns
        -------
        matrices : ndarray, shape (n_batch,n_first,n_second)
            H_A matrices, generated only for this bin batch.
        """
        return (self.bins[None, :, :] == ids[:, None, None]) * self.weights


class SkyNeighbours:
    """Index sightlines with the HEALPix disc query used by Picca.

    Parameters
    ----------
    objects : sequence of Forest or Quasar
        Fixed catalogue with nonnegative transverse comoving distances.
    transverse_max : float
        Maximum transverse separation to retain, in h^-1 Mpc.
    nside : int, default=32
        HEALPix resolution. It changes candidate counts, not the estimator cut.

    Notes
    -----
    For each query forest, the angular radius uses its minimum transverse
    distance and the catalogue-wide minimum. This bounds every possible
    pixel-pair angle conservatively. Inclusive HEALPix cells add extra candidates;
    the existing pixel geometry applies the final separation cuts. Geometry must
    remain unchanged after constructing the index. Storage is linear in catalogue
    size; neighbour lists are generated on demand.
    """

    def __init__(self, objects, transverse_max, nside=32):
        """Build the angular index using the parameters described above.

        Raises
        ------
        ValueError
            Invalid sky coordinates, distances, transverse range or nside.
        """
        import healpy

        self.objects = tuple(objects)
        self.transverse_max = float(transverse_max)
        self.nside = nside
        if (
            not healpy.isnsideok(nside)
            or not np.isfinite(transverse_max)
            or transverse_max <= 0
        ):
            raise ValueError("Invalid HEALPix resolution or transverse range")
        self.minimum_distance = min(
            (float(np.min(obj.transverse_distance)) for obj in self.objects),
            default=0.0,
        )
        ra = np.array([obj.ra for obj in self.objects])
        dec = np.array([obj.dec for obj in self.objects])
        if (
            self.minimum_distance < 0
            or not np.isfinite(self.minimum_distance)
            or not np.isfinite(ra).all()
            or not np.isfinite(dec).all()
            or np.any(np.abs(dec) > np.pi / 2)
        ):
            raise ValueError("Invalid geometry for angular neighbour selection")
        pixels = healpy.ang2pix(nside, np.pi / 2 - dec, ra % (2 * np.pi))
        order = np.argsort(pixels, kind="stable")
        unique, starts = np.unique(pixels[order], return_index=True)
        stops = np.append(starts[1:], len(order)) if len(starts) else starts.copy()
        self.cells = {
            int(pixel): order[start:stop]
            for pixel, start, stop in zip(unique, starts, stops, strict=True)
        }

    def candidates(self, forest):
        """Return a complete conservative set of candidate catalogue indices.

        Parameters
        ----------
        forest : Forest or Quasar
            Query sightline, with nonnegative transverse distances.

        Returns
        -------
        indices : ndarray of int
            Unique candidates, sorted in original catalogue order.
        """
        import healpy

        minimum = float(np.min(forest.transverse_distance))
        if minimum < 0 or not np.isfinite(minimum) or abs(forest.dec) > np.pi / 2:
            raise ValueError("Invalid query geometry")
        if not self.cells:
            return np.empty(0, dtype=int)
        distance_sum = minimum + self.minimum_distance
        ratio = self.transverse_max / distance_sum if distance_sum > 0 else 1.0
        radius = min(np.pi, np.nextafter(2 * np.arcsin(min(1.0, ratio)), np.inf))
        vector = [
            np.cos(forest.dec) * np.cos(forest.ra),
            np.cos(forest.dec) * np.sin(forest.ra),
            np.sin(forest.dec),
        ]
        pixels = healpy.query_disc(self.nside, vector, radius, inclusive=True)
        cells = [self.cells[int(pixel)] for pixel in pixels if int(pixel) in self.cells]
        return np.sort(np.concatenate(cells)) if cells else np.empty(0, dtype=int)

    def __iter__(self):
        """Yield all unique candidate pairs; see pairs for MPI ownership."""
        yield from self.pairs()

    def pairs(self, rank=0, size=1):
        """Yield candidate pairs owned by a subset of first sightlines.

        Parameters
        ----------
        rank : int, default=0
            Rank owning first indices rank, rank+size, and so on.
        size : int, default=1
            Number of MPI ranks sharing the catalogue.

        Yields
        ------
        first, second : int
            Catalogue indices with first < second. Ownership precedes geometry.
        """
        if not 0 <= rank < size:
            raise ValueError("Require 0 <= rank < size")
        for first in range(rank, len(self.objects), size):
            for second in self.candidates(self.objects[first]):
                if first < second:
                    yield first, int(second)

    def validate_catalogue(self, objects, transverse_max):
        """Check that this index covers the requested estimator catalogue.

        Parameters
        ----------
        objects : sequence of Forest or Quasar
            The identical objects, in the same order, used to create the index.
        transverse_max : float
            Required maximum transverse separation, in h^-1 Mpc.

        Returns
        -------
        None
            Raise ValueError for a different catalogue or insufficient radius.
        """
        if (
            self.transverse_max < transverse_max
            or len(objects) != len(self.objects)
            or any(
                first is not second
                for first, second in zip(objects, self.objects, strict=True)
            )
        ):
            raise ValueError("Neighbour index does not cover this estimator catalogue")


def estimator_edges(forests, binning, neighbours, rank=0, size=1):
    """Yield unique, populated estimator forest pairs.

    Parameters
    ----------
    forests : sequence of Forest
        Physical sightlines.
    binning : Binning
        Separation grid.
    neighbours : iterable of (int, int) or None
        Complete unique candidate graph with first < second; None tests all pairs.

    rank, size : int, default=0, 1
        MPI ownership. Candidate filtering occurs before pixel-pair geometry.

    Yields
    ------
    edge : EstimatorEdge
        One populated pair with pixel-bin geometry and estimator weights.

    Raises
    ------
    ValueError
        Duplicate or invalid candidate indices."""
    indexed = isinstance(neighbours, SkyNeighbours)
    if indexed:
        neighbours.validate_catalogue(forests, binning.transverse_edges[-1])
        candidates = neighbours.pairs(rank, size)
    elif neighbours is None:
        candidates = (
            (first, second)
            for first in range(rank, len(forests), size)
            for second in range(first + 1, len(forests))
        )
    else:
        candidates = neighbours
    previous = set() if neighbours is not None and not indexed else None
    for task, (first, second) in enumerate(candidates):
        if not 0 <= first < second < len(forests):
            raise ValueError("Neighbour edges must have 0 <= first < second < n_forest")
        if previous is not None:
            if (first, second) in previous:
                raise ValueError("Duplicate neighbour edge")
            previous.add((first, second))
            if task % size != rank:
                continue
        bins = pair_bins(forests[first], forests[second], binning)
        weights = forests[first].weight[:, None] * forests[second].weight[None, :]
        bins = np.where(weights > 0, bins, -1)
        if np.any(bins >= 0):
            yield EstimatorEdge(first, second, bins, weights)


def cross_design(forest, quasars, binning):
    """Construct sparse quasar designs and their sum for one forest.

    Parameters
    ----------
    forest : Forest
        Analysis pixels and estimator weights.
    quasars : sequence of Quasar
        Fixed catalogue with unique physical IDs.
    binning : Binning
        Signed separation grid.

    Returns
    -------
    designs : dict
        Physical quasar ID to (bin IDs, pixel indices, weights), each a 1D array.
    total : ndarray, shape (n_bin, n_pixel)
        Sum of the quasar-specific design matrices."""
    designs = {}
    total = np.zeros((binning.size, len(forest.weight)))
    for quasar in quasars:
        if forest.targetid == quasar.targetid:
            continue
        bins = pair_bins(forest, quasar, binning)[:, 0]
        mask = (bins >= 0) & (forest.weight > 0) & (quasar.weight > 0)
        if not mask.any():
            continue
        pixels = np.flatnonzero(mask)
        weights = forest.weight[mask] * quasar.weight
        # Each pixel appears once for this quasar, so advanced addition is unique.
        total[bins[mask], pixels] += weights
        designs[quasar.targetid] = (bins[mask], pixels, weights)
    return designs, total
