"""Factorized ξ x ξ (4-forest) Wick term of the forest auto-correlation covariance.

The term of the covariance with no same-forest factor,

    T_XX[A, B] = 1/(W_A W_B) Σ_{(i,j) in A} Σ_{(k,l) in B} w_i w_j w_k w_l
                 [ξ(x_i - x_k) ξ(x_j - x_l) + ξ(x_i - x_l) ξ(x_j - x_k)],

covers four distinct forests and the ξ x ξ pairing of the 3- and 2-forest configurations.

Continuum approximation: every forest is a mean line at random transverse position, i.e.
the weighted pixel density n_w(x) is smooth and locally constant over the range of the
kernel (twice the ξ range). Writing pairs as a position and a separation, s in A and t in
B (both signs of the folded r∥),

    T_XX[A, B] = 1/(W_A W_B) G_AB Σ_z dW_A(z) dW_B(z) (1 + z)^(2γ) / dV_eff(z),
    G_AB = 2 <Z(s - t)>_{s in A, t in B},    Z(d) = ∫ d³u ξ0(u) ξ0(u + d),

with ξ0 = ξ / (1 + z)^γ the measured correlation without its redshift evolution,
dW_A(z) the estimator weight of bin A from pairs of redshift in slice z, and
dV_eff(z) = Ω_eff D_M(z)² Δχ(z) the comoving volume of the slice over the effective solid
angle Ω_eff = ΔΩ (Σ_p m_p²)² / Σ_p m_p⁴ of the HEALPix map m_p of forest weights (the
pair density squared, ∫ n_w⁴, is not the square of its mean on a non-uniform footprint).

- Z is computed with a 3D FFT of ξ0 sampled at cell centres (step ``grid_step``) in a box
  large enough to avoid wrap-around, and tabulated on (d∥, d⊥) lags.
- G averages Z over the bins: sub-cells of width ``sub_step`` in r∥ (both signs, so
  d∥ = |s∥| ± |t∥|) and r⊥ (weight ∝ r⊥), and the uniform relative azimuth of s⊥ and t⊥.
- Neglected: pixels lying on lines (configurations with i and k on one forest, about the
  ∫ξ² of a line, belong to the S x ξ term and are counted twice), quasar clustering,
  variations of the pair density over the kernel range (footprint edges), and the
  redshift dependence of the shape of ξ.
"""

import numpy as np
from numba import njit

from .factorized_three_forest import _grid_lookup


# --------------------------------------------------------------------------------------
# Self-convolution of ξ
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _sample_xi(table, parallel_step, transverse_step, parallel_max, transverse_max,
               n_par, n_perp, step):
    """ξ0 at the cell centres of a (n_par, n_perp, n_perp) box centred on 0."""
    out = np.zeros((n_par, n_perp, n_perp))
    for i in range(n_par):
        z = (i - n_par / 2 + 0.5) * step
        for j in range(n_perp):
            x = (j - n_perp / 2 + 0.5) * step
            for k in range(n_perp):
                y = (k - n_perp / 2 + 0.5) * step
                out[i, j, k] = _grid_lookup(table, parallel_step, transverse_step,
                                            parallel_max, transverse_max, 0.5, z,
                                            np.sqrt(x * x + y * y))
    return out


class XiSelfConvolution:
    """Z(d∥, d⊥) = ∫ d³u ξ0(u) ξ0(u + d) of a :class:`MeasuredXi` (without (1 + z)^γ).

    Parameters
    ----------
    xi : MeasuredXi
    grid_step : float, default=4.0
        Cell size of the FFT box, h⁻¹ Mpc.

    Attributes
    ----------
    table : ndarray, shape (n_par, n_perp)
        Z at lags (n∥ grid_step, n⊥ grid_step), mean of the two transverse axes.
    """

    def __init__(self, xi, grid_step=4.0):
        self.step = float(grid_step)
        h_par, h_perp = xi.parallel_max, xi.transverse_max
        # Circular correlation is exact for lags <= L - 2h; Z vanishes beyond 2h.
        n_par = 2 * int(np.ceil(2 * h_par / self.step))
        n_perp = 2 * int(np.ceil(2 * h_perp / self.step))
        field = _sample_xi(xi.table, xi.parallel_step, xi.transverse_step, h_par, h_perp,
                           n_par, n_perp, self.step)
        power = np.abs(np.fft.rfftn(field)) ** 2
        del field
        lag = np.fft.irfftn(power, s=(n_par, n_perp, n_perp)) * self.step**3
        del power
        k_par, k_perp = n_par // 2, n_perp // 2
        self.table = 0.5 * (lag[:k_par + 1, :k_perp + 1, 0] + lag[:k_par + 1, 0, :k_perp + 1])
        self.parallel_max = k_par * self.step
        self.transverse_max = k_perp * self.step

    def __call__(self, d_par, d_perp):
        """Z at lags in h⁻¹ Mpc (scalars)."""
        return _grid_lookup(self.table, self.step, self.step, self.parallel_max,
                            self.transverse_max, 0.0, d_par, d_perp)


# --------------------------------------------------------------------------------------
# Bin average G_AB
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _ring_average_z(table, step, parallel_max, transverse_max, n_lag, n_ring, sub_step,
                    phi_resolution):
    """R[n, p, q] = mean over φ of Z(n h, |a_p - b_q e^{iφ}|), a_p = (p + 1/2) h."""
    out = np.zeros((n_lag, n_ring, n_ring))
    for p in range(n_ring):
        a = (p + 0.5) * sub_step
        for q in range(p, n_ring):
            b = (q + 0.5) * sub_step
            n_phi = max(8, int(np.ceil(np.pi * min(a, b) / phi_resolution)))
            for m in range(n_phi):
                phi = (m + 0.5) * np.pi / n_phi
                s = np.sqrt(max(a * a + b * b - 2 * a * b * np.cos(phi), 0.0))
                for n in range(n_lag):
                    out[n, p, q] += _grid_lookup(table, step, step, parallel_max,
                                                 transverse_max, 0.0, n * sub_step, s)
            for n in range(n_lag):
                out[n, p, q] /= n_phi
                out[n, q, p] = out[n, p, q]
    return out


def _sub_cells(edges, sub_step):
    """Bin of each sub-cell (centre (m + 1/2) sub_step) of [0, edges[-1]); -1 outside."""
    n_sub = int(np.ceil(edges[-1] / sub_step - 1e-9))
    centres = (np.arange(n_sub) + 0.5) * sub_step
    index = np.searchsorted(edges, centres, side="right") - 1
    index[(centres < edges[0]) | (centres >= edges[-1])] = -1
    return centres, index


def bin_average(z, binning, sub_step=2.0, phi_resolution=2.0):
    """G_AB = 2 <Z(s - t)>_{s in A, t in B} for a folded binning.

    Parameters
    ----------
    z : XiSelfConvolution
    binning : Binning
        Folded estimator binning.
    sub_step : float, default=2.0
        Sub-cell width of the bin quadrature in r∥ and r⊥, h⁻¹ Mpc.
    phi_resolution : float, default=2.0
        Largest arc length between azimuth nodes on the smaller ring, h⁻¹ Mpc.

    Returns
    -------
    ndarray, shape (binning.size, binning.size)
    """
    if not binning.folded:
        raise ValueError("bin_average needs a folded binning")
    par_centres, par_bin = _sub_cells(binning.parallel_edges, sub_step)
    perp_centres, perp_bin = _sub_cells(binning.transverse_edges, sub_step)
    n_par = len(binning.parallel_edges) - 1
    n_perp = len(binning.transverse_edges) - 1
    n_lag = 2 * len(par_centres) + 1
    ring = _ring_average_z(z.table, z.step, z.parallel_max, z.transverse_max, n_lag,
                           len(perp_centres), float(sub_step), float(phi_resolution))

    transverse = np.zeros((n_perp, len(perp_centres)))
    ok = perp_bin >= 0
    transverse[perp_bin[ok], np.flatnonzero(ok)] = perp_centres[ok]
    transverse /= transverse.sum(axis=1, keepdims=True)
    # ring_bins[n, TA, TB] = Σ_{p in TA, q in TB} w_p w_q R[n, p, q]
    ring_bins = np.einsum("ap,npq,bq->nab", transverse, ring, transverse, optimize=True)

    # parallel[PA, PB, n]: distribution of d∥ / h = |i - j| or i + j + 1 (equal weights)
    parallel = np.zeros((n_par, n_par, n_lag))
    i, j = np.meshgrid(np.flatnonzero(par_bin >= 0), np.flatnonzero(par_bin >= 0),
                       indexing="ij")
    i, j = i.ravel(), j.ravel()
    for lag in (np.abs(i - j), i + j + 1):
        np.add.at(parallel, (par_bin[i], par_bin[j], lag), 0.5)
    counts = np.bincount(par_bin[par_bin >= 0], minlength=n_par).astype(float)
    parallel /= (counts[:, None] * counts[None, :])[:, :, None]

    g = (parallel.reshape(n_par * n_par, n_lag) @ ring_bins.reshape(n_lag, n_perp * n_perp))
    g = g.reshape(n_par, n_par, n_perp, n_perp).transpose(0, 2, 1, 3)
    return 2 * g.reshape(n_par * n_perp, n_par * n_perp)


# --------------------------------------------------------------------------------------
# Survey moments
# --------------------------------------------------------------------------------------
def effective_solid_angle(forests, nside=16, assigned=None):
    """Ω_eff = ΔΩ (Σ m²)² / Σ m⁴ (sr), m the HEALPix map of the summed forest weights."""
    import healpy

    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    ra = np.array([f.ra for f in forests])[assigned]
    dec = np.array([f.dec for f in forests])[assigned]
    total = np.array([f.weight.sum() for f in forests])[assigned]
    pixels = healpy.ang2pix(nside, np.pi / 2 - dec, ra)
    m = np.bincount(pixels, weights=total, minlength=healpy.nside2npix(nside))
    return healpy.nside2pixarea(nside) * np.sum(m**2) ** 2 / np.sum(m**4)


def slice_volumes(z_edges, distances, omega, n_sub=16):
    """Ω ∫ D_M² dχ over each redshift slice, (h⁻¹ Mpc)³."""
    volumes = np.zeros(len(z_edges) - 1)
    for n, (low, high) in enumerate(zip(z_edges[:-1], z_edges[1:])):
        z = np.linspace(low, high, n_sub + 1)
        radial, transverse = distances(z)
        radial, transverse = np.asarray(radial), np.asarray(transverse)
        middle = 0.5 * (transverse[1:] ** 2 + transverse[:-1] ** 2)
        volumes[n] = omega * np.sum(middle * np.diff(radial))
    return volumes


class RedshiftSlices:
    """Pair-redshift slices of the estimator weights, z_pair = (z_i + z_j) / 2."""

    def __init__(self, z_min, z_max, step):
        start = step * np.floor(z_min / step)
        self.edges = np.arange(start, z_max + step, step)
        if self.edges[-1] <= z_max:
            self.edges = np.append(self.edges, self.edges[-1] + step)
        self.step = float(step)

    @property
    def size(self):
        """Number of slices (int)."""
        return len(self.edges) - 1

    @property
    def centres(self):
        """Slice centres (ndarray)."""
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def index(self, z):
        """Slice of each redshift, clipped to the range (ndarray of int)."""
        return np.clip(((z - self.edges[0]) / self.step).astype(int), 0, self.size - 1)


def four_forest_numerator(xi, binning, slice_weights, slices, distances, omega,
                          grid_step=4.0, sub_step=2.0, phi_resolution=2.0, log=None):
    """Numerator of T_XX: G_AB Σ_z dW_A(z) dW_B(z) (1 + z)^(2γ) / dV_eff(z).

    Parameters
    ----------
    xi : MeasuredXi
    binning : Binning
    slice_weights : ndarray, shape (binning.size, slices.size)
        Estimator weights dW_A(z) by pair-redshift slice (their sum over z is W_A).
    slices : RedshiftSlices
    distances : callable
        ``distances(z)`` -> (radial, transverse) comoving distances, h⁻¹ Mpc.
    omega : float
        Effective solid angle, sr.
    grid_step, sub_step, phi_resolution : float
        See :class:`XiSelfConvolution` and :func:`bin_average`.
    log : callable, optional

    Returns
    -------
    numerator : ndarray, shape (binning.size, binning.size)
    diagnostics : dict
    """
    import time

    start = time.perf_counter()
    z = XiSelfConvolution(xi, grid_step)
    z_time = time.perf_counter() - start
    g = bin_average(z, binning, sub_step, phi_resolution)
    g_time = time.perf_counter() - start - z_time
    volumes = slice_volumes(slices.edges, distances, omega)
    factor = (1 + slices.centres) ** (2 * xi.gamma) / volumes
    moments = (slice_weights * factor[None, :]) @ slice_weights.T
    if log is not None:
        log(f"4-forest: Z table {z.table.shape} in {z_time:.1f} s (Z(0) = "
            f"{z.table[0, 0]:.4g}), bin average in {g_time:.1f} s; Ω_eff = "
            f"{omega * (180 / np.pi) ** 2:.1f} deg², {slices.size} z slices")
    diagnostics = {"omega_eff": float(omega), "z0": float(z.table[0, 0]),
                   "n_slices": slices.size, "z_step": slices.step}
    return g * moments, diagnostics
