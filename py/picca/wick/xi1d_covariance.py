"""Same-forest pixel covariance reconstructed from the Picca Xi1D tables.

``picca_cf1d`` measures the survey-averaged one-dimensional variance V(λ) and
normalized correlation R(Δλ) of the deltas on a log-wavelength grid. This module
rebuilds the covariance of the pixels of one forest from these tables,

    S_f[i, j] = sqrt(V[b_i] V[b_j]) R[|b_i - b_j|],

with b_i the Xi1D wavelength bin of pixel i. It is the same-forest provider S_f of
the leading-term Wick covariance.

Limitations
-----------
This is a population-averaged approximation, not the covariance of an individual
forest. Compared with a per-forest pixel-covariance model on a tested subset of
forests, it showed the following:

- Per-forest variances were wrong by factors of 2 to 30 for noisy forests. The
  median ratio of the per-bin estimator variances to the model was still 0.82 to 1.08
  (the inverse-weight diagonal 1/w gives 1.8 to 3.1).
- Most blocks were indefinite (6 of the 8 tested). The weighted aggregate had a minimum
  eigenvalue of -0.17.
- The blocks did not satisfy the continuum-projection constraints of each forest, with
  ||S u|| / ||S|| of 0.26 to 0.90 for the projected null modes u.

Use ``reproject=True`` to apply each forest's own projection P_f S_f P_fᵀ. On the tested
subset this removed the negative modes, but it does not prove that the blocks are correct.
"""

from functools import lru_cache

import numpy as np

from .continuum_projection import projection_matrix


class Xi1DCovariance:
    """Same-forest pixel covariance provider built from the Picca Xi1D tables.

    Parameters
    ----------
    forests : sequence of Forest
        Selected forests, in the order of the covariance routines.
    log_lambda_min, delta_log_lambda : float
        log10 wavelength of Xi1D bin zero and bin width, in log10(Angstrom).
    variance, correlation : array_like, shape (n_wave,)
        Total pixel variance in each wavelength bin (``v1d``) and normalized
        correlation at integer wavelength-bin lag (``c1d``). The pixel noise is
        already included in the variance; no noise term is added.
    variance_pairs, correlation_pairs : array_like, shape (n_wave,)
        Pair counts (``nv1d``, ``nb1d``) defining the measured support. Unmeasured
        bins are not interpolated.
    input_projected : bool
        Whether the deltas from which Xi1D was measured were continuum projected
        (``picca_cf1d`` default). Must be given explicitly.
    reproject : bool, default=False
        Apply each forest's continuum projection, S_f → P_f S_f P_fᵀ, using the
        forest's own weights and ``projection_orders``. For unprojected input this is
        the single projection. For projected input, it enforces the projection null
        modes of each forest, which the survey-averaged table does not satisfy (see
        the module docstring). P_f is idempotent, so the block of an exactly projected
        forest is unchanged.
    projection_orders : sequence of {0, 1}, optional
        Continuum-projection order of every forest, in the convention of
        :func:`picca.wick.projection_matrix`. Required if ``reproject=True``.
    cache_size : int, default=2
        Maximum number of cached same-forest blocks.

    Notes
    -----
    Pixels are assigned to Xi1D bins by rounding, b = floor((log λ - log_lambda_min) /
    delta_log_lambda + 0.5), as in ``picca_cf1d``. Two pixels of one forest may not
    share a bin. The table is not extrapolated, smoothed or regularized; see the
    module docstring for the measured limitations.
    """

    def __init__(
        self,
        forests,
        log_lambda_min,
        delta_log_lambda,
        variance,
        correlation,
        variance_pairs,
        correlation_pairs,
        *,
        input_projected,
        reproject=False,
        projection_orders=None,
        cache_size=2,
    ):
        """Validate and store the Xi1D inputs described in the class docstring.

        Raises
        ------
        ValueError
            Invalid grid, table shapes, zero-lag normalization, projection
            declaration, projection orders or cache size. Missing support is
            checked when a block is requested.
        """
        self.forests = tuple(forests)
        self.log_lambda_min = float(log_lambda_min)
        self.delta_log_lambda = float(delta_log_lambda)
        self.variance = np.asarray(variance, dtype=float).copy()
        self.correlation = np.asarray(correlation, dtype=float).copy()
        self.variance_pairs = np.asarray(variance_pairs).copy()
        self.correlation_pairs = np.asarray(correlation_pairs).copy()
        arrays = [
            self.variance,
            self.correlation,
            self.variance_pairs,
            self.correlation_pairs,
        ]
        if (
            not np.isfinite([self.log_lambda_min, self.delta_log_lambda]).all()
            or self.delta_log_lambda <= 0
            or self.variance.size == 0
            or any(a.ndim != 1 or a.shape != self.variance.shape for a in arrays)
            or cache_size < 0
        ):
            raise ValueError("Invalid Xi1D grid or table shapes")
        if not isinstance(input_projected, (bool, np.bool_)):
            raise ValueError("Declare input_projected explicitly as a Boolean")
        if (
            self.correlation_pairs[0] <= 0
            or not np.isfinite(self.correlation[0])
            or not np.isclose(self.correlation[0], 1, rtol=1e-8, atol=1e-10)
        ):
            raise ValueError("Xi1D must be normalized with measured R(0)=1")
        self.input_projected = bool(input_projected)
        self.reproject = bool(reproject)
        self.projection_orders = projection_orders
        if reproject and (
            projection_orders is None
            or len(projection_orders) != len(self.forests)
            or any(order not in (0, 1) for order in projection_orders)
        ):
            raise ValueError("Specify a valid projection order for every forest")
        self._cached = lru_cache(maxsize=cache_size)(self._compute)

    @classmethod
    def from_fits(
        cls,
        filename,
        forests,
        *,
        input_projected,
        reproject=False,
        projection_orders=None,
        cache_size=2,
    ):
        """Read an existing ``picca_cf1d`` output.

        Parameters
        ----------
        filename : path-like
            ``picca_cf1d`` FITS file, with the ``LLMIN``, ``LLMAX`` and ``DLL`` header
            keys and the ``v1d``, ``c1d``, ``nv1d`` and ``nb1d`` columns in the
            ``1DCOR`` extension.
        forests : sequence of Forest
            Selected forests.
        input_projected : bool
            Projection convention of the measured deltas. Checked against the
            ``PROJ`` header key when it is present.
        reproject : bool, default=False
            Apply each forest's continuum projection; see the class docstring.
        projection_orders : sequence of {0, 1}, optional
            Per-forest projection orders, required if ``reproject=True``.
        cache_size : int, default=2
            Maximum number of cached same-forest blocks.

        Returns
        -------
        covariance : Xi1DCovariance
            Same-forest provider, with the file path in ``source``.

        Raises
        ------
        ValueError
            A cross-field table (``XCORR``), a projection declaration that contradicts
            ``PROJ``, a forest rebin factor that differs from ``REBIN``, or forest
            wavelengths outside [``LLMIN``, ``LLMAX``].
        """
        import fitsio

        with fitsio.FITS(str(filename)) as hdul:
            header = hdul["1DCOR"].read_header()
            table = hdul["1DCOR"].read()
        if header.get("XCORR", False):
            raise ValueError("A cross-field Xi1D table is not an auto-variance input")
        if "PROJ" in header and bool(header["PROJ"]) != input_projected:
            raise ValueError("Xi1D projection declaration disagrees with FITS metadata")
        for forest in forests:
            if forest.rebin_factor is not None and forest.rebin_factor != header.get(
                "REBIN"
            ):
                raise ValueError("Xi1D and forest rebin factors differ")
            if (
                forest.log_lambda.min() < header["LLMIN"] - 1e-14
                or forest.log_lambda.max() > header["LLMAX"] + 1e-14
            ):
                raise ValueError("Forest wavelengths exceed measured Xi1D support")
        names = {name.lower(): name for name in table.dtype.names}
        result = cls(
            forests,
            header["LLMIN"],
            header["DLL"],
            table[names["v1d"]],
            table[names["c1d"]],
            table[names["nv1d"]],
            table[names["nb1d"]],
            input_projected=input_projected,
            reproject=reproject,
            projection_orders=projection_orders,
            cache_size=cache_size,
        )
        result.source = str(filename)
        return result

    def _compute(self, index):
        """Build one same-forest covariance block.

        Parameters
        ----------
        index : int
            Forest index in ``forests``.

        Returns
        -------
        covariance : ndarray, shape (n_pixel, n_pixel)
            Read-only, dimensionless pixel covariance. It is reprojected if
            ``reproject=True``.

        Raises
        ------
        ValueError
            Wavelengths or lags outside the measured support, two pixels in one Xi1D
            bin, or non-finite or non-positive sampled entries.
        """
        order = self.projection_orders[index] if self.reproject else None
        block = self.block(self.forests[index], order=order)
        block.setflags(write=False)
        return block

    def bins(self, log_lambda):
        """Xi1D bin of log10 wavelengths, by rounding (ndarray of int)."""
        return np.floor(
            (np.asarray(log_lambda) - self.log_lambda_min) / self.delta_log_lambda + 0.5
        ).astype(int)

    def supported(self, log_lambda):
        """Pixels whose Xi1D bin has a measured, positive variance (Boolean ndarray)."""
        bins = self.bins(log_lambda)
        ok = (bins >= 0) & (bins < len(self.variance))
        ok[ok] &= (self.variance_pairs[bins[ok]] > 0) & (self.variance[bins[ok]] > 0)
        ok[ok] &= np.isfinite(self.variance[bins[ok]])
        return ok

    def block(self, forest, *, reproject=None, order=None, zero_unmeasured_lags=False):
        """Covariance block of any forest (not necessarily in ``forests``).

        Parameters
        ----------
        forest : Forest
        reproject : bool, optional
            Default ``self.reproject``.
        order : {0, 1}, optional
            Projection order, required to reproject.
        zero_unmeasured_lags : bool, default=False
            Correlation 0 at lags without measured pairs instead of an error.

        Returns
        -------
        ndarray, shape (n_pixel, n_pixel)
        """
        bins = self.bins(forest.log_lambda)
        if np.any(bins < 0) or np.any(bins >= len(self.variance)):
            raise ValueError("Forest wavelengths exceed measured Xi1D support")
        if len(np.unique(bins)) != len(bins):
            raise ValueError(
                "Multiple native pixels share a Xi1D bin; use a finer wavelength grid"
            )
        lag = np.abs(bins[:, None] - bins)
        variance = self.variance[bins]
        correlation = self.correlation[lag]
        pairs = self.correlation_pairs[lag]
        if zero_unmeasured_lags:
            correlation = np.where(pairs > 0, correlation, 0.0)
            pairs = np.where(pairs > 0, pairs, 1)
        if (
            np.any(self.variance_pairs[bins] <= 0)
            or np.any(pairs <= 0)
            or not np.isfinite(variance).all()
            or np.any(variance <= 0)
            or not np.isfinite(correlation).all()
        ):
            raise ValueError("Missing or invalid measured Xi1D variance/lag bins")
        block = np.sqrt(variance[:, None] * variance) * correlation
        if self.reproject if reproject is None else reproject:
            if order is None:
                raise ValueError("Specify the projection order to reproject")
            projection = projection_matrix(forest.log_lambda, forest.weight, order)
            block = projection @ block @ projection.T
        return block

    def __call__(self, first, second):
        """Return the cached covariance block of one forest.

        Parameters
        ----------
        first, second : int
            Forest indices. They must be equal: Xi1D does not determine the
            covariance between different forests.

        Returns
        -------
        covariance : ndarray, shape (n_pixel, n_pixel)
            Read-only pixel covariance of the forest.

        Raises
        ------
        ValueError
            The two indices differ.
        IndexError
            Forest index outside the selected catalogue.
        """
        if first != second:
            raise ValueError("Xi1D supplies same-forest blocks only")
        if not 0 <= first < len(self.forests):
            raise IndexError("Forest index outside the selected catalogue")
        return self._cached(first)
