"""Same-forest pixel covariance measured on the common pixel grid of the deltas.

The 2-forest Wick terms need, for every forest f, the covariance S_f of its pixels. This
module measures survey averages directly on the pixel grid of the deltas
(:class:`picca.wick.factorized_auto.PixelGrid`, linear in λ for DESI) and rebuilds

    S_f[i, k] = sqrt(V[n_i] V[n_k]) R[|n_i - n_k|],

n_i the grid index of pixel i:

    V[n] = Σ w_i² δ_i² / Σ w_i²                          (pixels at grid index n)
    R[L] = Σ w_i w_k δ_i δ_k / Σ w_i w_k sqrt(V V)       (pairs i < k of one forest at grid
                                                          lag L; R[0] = 1)

with the estimator weights w of the correlation function, so that Σ w_i w_k S[i, k]
reproduces Σ w_i w_k δ_i δ_k at every lag, summed over the forests. Unlike the
``picca_cf1d`` tables (log-λ bins, lags of rounded bins), a lag of one pixel is always
L = 1, so the correlation of neighbouring pixels is not mixed with that of the next ones.

It is a survey average, not the covariance of individual forests: the dependence on the
forest length (continuum projection) is averaged over.

The FITS table (HDU ``PIXCOV``) has columns ``VAR``, ``WVAR``, ``NVAR`` (per grid pixel)
and ``CORR``, ``WCORR``, ``NCORR`` (per lag, same length), and the header keys
``GRIDLOG``, ``ORIGIN``, ``STEP`` (the grid), ``PROJ``, ``REBIN``, ``ZEVOL``.
"""

from functools import lru_cache

import numpy as np
from numba import njit

from .continuum_projection import projection_matrix

EXTNAME = "PIXCOV"


class PixelGridCovariance:
    """Same-forest covariance provider from a pixel-grid table.

    Parameters
    ----------
    forests : sequence of Forest
    grid : PixelGrid
        Grid of the table.
    variance, correlation : array_like, shape (n_grid,)
        V per grid pixel and R per grid lag (R[0] = 1).
    variance_pairs, correlation_pairs : array_like, shape (n_grid,)
        Counts defining the measured support.
    input_projected : bool
        Projection convention of the measured deltas (``PROJ``).
    reproject : bool, default=False
        Apply each forest's projection P_f S_f P_fᵀ (``projection_orders`` required).
    projection_orders : sequence of {0, 1}, optional
    cache_size : int, default=2
    """

    def __init__(self, forests, grid, variance, correlation, variance_pairs,
                 correlation_pairs, *, input_projected, reproject=False,
                 projection_orders=None, cache_size=2):
        self.forests = tuple(forests)
        self.grid = grid
        self.variance = np.asarray(variance, dtype=float).copy()
        self.correlation = np.asarray(correlation, dtype=float).copy()
        self.variance_pairs = np.asarray(variance_pairs).copy()
        self.correlation_pairs = np.asarray(correlation_pairs).copy()
        if (self.variance.ndim != 1 or self.correlation.ndim != 1
                or self.variance_pairs.shape != self.variance.shape
                or self.correlation_pairs.shape != self.correlation.shape
                or cache_size < 0):
            raise ValueError("Invalid pixel-grid covariance table shapes")
        if not np.isclose(self.correlation[0], 1.0) or self.correlation_pairs[0] <= 0:
            raise ValueError("The pixel-grid correlation must have R[0] = 1")
        if not isinstance(input_projected, (bool, np.bool_)):
            raise ValueError("Declare input_projected explicitly as a Boolean")
        self.input_projected = bool(input_projected)
        self.reproject = bool(reproject)
        self.projection_orders = projection_orders
        if reproject and (projection_orders is None
                          or len(projection_orders) != len(self.forests)):
            raise ValueError("Specify a projection order for every forest")
        self._cached = lru_cache(maxsize=cache_size)(self._compute)

    @classmethod
    def from_fits(cls, filename, forests, *, input_projected, reproject=False,
                  projection_orders=None, cache_size=2):
        """Read a table written by :func:`write_pixel_grid_covariance`."""
        import fitsio

        from .factorized_auto import PixelGrid

        with fitsio.FITS(str(filename)) as hdul:
            header = hdul[EXTNAME].read_header()
            table = hdul[EXTNAME].read()
        if "PROJ" in header and bool(header["PROJ"]) != input_projected:
            raise ValueError("Projection declaration disagrees with the table metadata")
        for forest in forests:
            if forest.rebin_factor is not None and forest.rebin_factor != header.get("REBIN"):
                raise ValueError("Table and forest rebin factors differ")
        grid = PixelGrid(bool(header["GRIDLOG"]), float(header["ORIGIN"]), float(header["STEP"]))
        result = cls(forests, grid, table["VAR"], table["CORR"], table["NVAR"],
                     table["NCORR"], input_projected=input_projected, reproject=reproject,
                     projection_orders=projection_orders, cache_size=cache_size)
        result.source = str(filename)
        return result

    def bins(self, log_lambda):
        """Grid index of log10 wavelengths (ndarray of int)."""
        return self.grid.index(log_lambda)

    def supported(self, log_lambda):
        """Pixels with a measured, positive variance (Boolean ndarray)."""
        bins = self.bins(log_lambda)
        ok = (bins >= 0) & (bins < len(self.variance))
        ok[ok] &= (self.variance_pairs[bins[ok]] > 0) & (self.variance[bins[ok]] > 0)
        return ok

    def block(self, forest, *, reproject=None, order=None, zero_unmeasured_lags=False):
        """S block of any forest (not necessarily in ``forests``).

        Parameters
        ----------
        forest : Forest
        reproject : bool, optional
            Default ``self.reproject``.
        order : {0, 1}, optional
            Projection order, required to reproject.
        zero_unmeasured_lags : bool, default=False
            R = 0 at lags without measured pairs (longer than any forest) instead of an
            error.

        Returns
        -------
        ndarray, shape (n_pixel, n_pixel)
        """
        bins = self.bins(forest.log_lambda)
        if np.any(bins < 0) or np.any(bins >= len(self.variance)):
            raise ValueError("Forest wavelengths outside the measured pixel grid")
        if len(np.unique(bins)) != len(bins):
            raise ValueError("Two pixels of a forest on one grid pixel")
        lag = np.abs(bins[:, None] - bins)
        if lag.max(initial=0) >= len(self.correlation):
            raise ValueError("Pixel lags exceed the measured table")
        variance = self.variance[bins]
        correlation = self.correlation[lag]
        unmeasured = ~(self.correlation_pairs[lag] > 0)
        if zero_unmeasured_lags:
            correlation = np.where(unmeasured, 0.0, correlation)
        elif np.any(unmeasured):
            raise ValueError("Missing measured pixel-grid lags")
        if (np.any(self.variance_pairs[bins] <= 0) or np.any(variance <= 0)
                or not np.isfinite(variance).all() or not np.isfinite(correlation).all()):
            raise ValueError("Missing or invalid measured pixel-grid variance")
        block = np.sqrt(variance[:, None] * variance) * correlation
        if self.reproject if reproject is None else reproject:
            if order is None:
                raise ValueError("Specify the projection order to reproject")
            projection = projection_matrix(forest.log_lambda, forest.weight, order)
            block = projection @ block @ projection.T
        return block

    def _compute(self, index):
        order = self.projection_orders[index] if self.reproject else None
        block = self.block(self.forests[index], order=order)
        block.setflags(write=False)
        return block

    def __call__(self, first, second):
        """Cached S block of forest ``first`` (``second`` must equal it)."""
        if first != second:
            raise ValueError("The table supplies same-forest blocks only")
        if not 0 <= first < len(self.forests):
            raise IndexError("Forest index outside the selected catalogue")
        return self._cached(first)


# --------------------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _accumulate_pairs(bins, wd, w, sqrt_v, num, den, count):
    n = len(bins)
    for i in range(n):
        for k in range(i + 1, n):
            lag = abs(bins[k] - bins[i])
            num[lag] += wd[i] * wd[k]
            den[lag] += w[i] * w[k] * sqrt_v[i] * sqrt_v[k]
            count[lag] += 1


def measure_pixel_grid_covariance(forests, deltas, grid, n_grid=None, comm=None):
    """Measure V and R on the pixel grid (see the module docstring).

    Parameters
    ----------
    forests : sequence of Forest
        Weights and wavelengths.
    deltas : sequence of ndarray
        δ of every forest, aligned with its pixels.
    grid : PixelGrid
    n_grid : int, optional
        Number of grid pixels; default from the forests.
    comm : mpi4py communicator, optional
        Each rank measures its own forests; the sums are combined.

    Returns
    -------
    dict
        ``VAR``, ``WVAR``, ``NVAR``, ``CORR``, ``WCORR``, ``NCORR`` (ndarrays, n_grid).
    """
    bins_of = [grid.index(f.log_lambda) for f in forests]
    if n_grid is None:
        n_grid = max(int(b.max()) for b in bins_of) + 1
        if comm is not None:
            from mpi4py import MPI

            n_grid = comm.allreduce(n_grid, op=MPI.MAX)
    if any(b.min() < 0 or b.max() >= n_grid for b in bins_of):
        raise ValueError("Forest pixels outside the grid")
    sw2d2, sw2, npix = np.zeros(n_grid), np.zeros(n_grid), np.zeros(n_grid)
    for forest, delta, bins in zip(forests, deltas, bins_of):
        if len(np.unique(bins)) != len(bins):
            raise ValueError("Two pixels of a forest on one grid pixel")
        w = forest.weight
        sw2d2 += np.bincount(bins, w**2 * np.asarray(delta, dtype=float)**2, n_grid)
        sw2 += np.bincount(bins, w**2, n_grid)
        npix += np.bincount(bins, minlength=n_grid)
    if comm is not None:
        from mpi4py import MPI

        for array in (sw2d2, sw2, npix):
            comm.Allreduce(MPI.IN_PLACE, array, op=MPI.SUM)
    variance = np.divide(sw2d2, sw2, out=np.zeros(n_grid), where=sw2 > 0)
    num, den, count = np.zeros(n_grid), np.zeros(n_grid), np.zeros(n_grid)
    for forest, delta, bins in zip(forests, deltas, bins_of):
        w = np.ascontiguousarray(forest.weight, dtype=float)
        _accumulate_pairs(np.ascontiguousarray(bins, dtype=np.int64),
                          w * np.asarray(delta, dtype=float), w, np.sqrt(variance[bins]),
                          num, den, count)
    if comm is not None:
        from mpi4py import MPI

        for array in (num, den, count):
            comm.Allreduce(MPI.IN_PLACE, array, op=MPI.SUM)
    correlation = np.divide(num, den, out=np.zeros(n_grid), where=den > 0)
    correlation[0], den[0], count[0] = 1.0, sw2.sum(), npix.sum()
    return {"VAR": variance, "WVAR": sw2, "NVAR": npix.astype(np.int64),
            "CORR": correlation, "WCORR": den, "NCORR": count.astype(np.int64)}


def write_pixel_grid_covariance(filename, table, grid, *, projected, rebin_factor, z_evol,
                                extra_header=None):
    """Write the table of :func:`measure_pixel_grid_covariance` (HDU ``PIXCOV``)."""
    import fitsio

    n = len(table["VAR"])
    data = np.zeros(n, dtype=[("VAR", "f8"), ("WVAR", "f8"), ("NVAR", "i8"),
                              ("CORR", "f8"), ("WCORR", "f8"), ("NCORR", "i8")])
    for name in data.dtype.names:
        data[name] = table[name]
    header = [
        {"name": "GRIDLOG", "value": bool(grid.logarithmic), "comment": "Grid in log10 lambda"},
        {"name": "ORIGIN", "value": float(grid.origin), "comment": "Grid pixel 0 (A or log10 A)"},
        {"name": "STEP", "value": float(grid.step), "comment": "Grid step (A or log10 A)"},
        {"name": "PROJ", "value": bool(projected), "comment": "Projected deltas"},
        {"name": "REBIN", "value": rebin_factor},
        {"name": "ZEVOL", "value": z_evol, "comment": "Weight redshift evolution"},
    ] + list(extra_header or [])
    fitsio.write(str(filename), data, extname=EXTNAME, header=header, clobber=True)


def same_forest_table(filename, forests, *, reproject=False, projection_orders=None,
                      cache_size=2):
    """Open a same-forest covariance table of either format.

    A ``PIXCOV`` table (:class:`PixelGridCovariance`) or a ``picca_cf1d`` ``1DCOR`` table
    (:class:`picca.wick.Xi1DCovariance`); the projection convention is read from ``PROJ``.
    """
    import fitsio

    from .xi1d_covariance import Xi1DCovariance

    with fitsio.FITS(str(filename)) as hdul:
        names = [hdu.get_extname() for hdu in hdul]
        extname = EXTNAME if EXTNAME in names else "1DCOR"
        header = hdul[extname].read_header()
    if "PROJ" not in header:
        raise ValueError(f"{filename}: table without PROJ key")
    kind = PixelGridCovariance if extname == EXTNAME else Xi1DCovariance
    return kind.from_fits(filename, forests, input_projected=bool(header["PROJ"]),
                          reproject=reproject, projection_orders=projection_orders,
                          cache_size=cache_size)
