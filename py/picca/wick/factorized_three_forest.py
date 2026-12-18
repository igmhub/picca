"""Factorized 3-forest (S x ξ) Wick term of the forest auto-correlation covariance.

Two forest pairs that share exactly one forest c, P1 = {c, a} and P2 = {c, b} with a != b,
contribute through the same-forest covariance of c and the cross-forest correlation ξ
between a and b:

    T_SX[A, B] = 1/(W_A W_B) Σ_c Σ_{a != b} Σ_{i,k in c} Σ_{j in a} Σ_{l in b}
                 1_A(i, j) 1_B(k, l) w_i w_k w_j w_l S̃_c[i, k] ξ(r_j - r_l).

(The other Wick pairing of the same configuration, ξ(i, l) ξ(j, k), is a ξ x ξ term and
belongs with the 4-forest term.) The sum is linear in ξ, so the noise of a measured ξ adds
scatter but no bias.

Factorization (see the README for the derivation and the validation):

- Central forest c: representative forest of its class C (z_qso bins of
  ``z_class_step``, default 0.2, and projection order), weights a_c mw(λ), kept fraction
  r_c, as in :mod:`picca.wick.factorized_auto`.
- Neighbour forests a, b: only their angle to c is kept (θ bins α, β). Assuming the
  wavelength coverage of a neighbour independent of its angle, every neighbour is replaced
  by a mean line on the common grid with weights mw(λ) q(λ), q(λ) = Σ_a a_a v_a(λ) / Σ_a a_a
  the amplitude-weighted fraction of forests with a valid pixel at λ (forest ends and
  masks). Its amplitude is in the histogram h_c(α) = Σ_{a in α} a_a.
- The azimuth between a and b around c is uniform: the cross-forest factor is ξ averaged
  over the azimuth, X_αβ[j, l] = <ξ(|d_j - d_l|, s (D_j + D_l) / 2)>_φ (1 + z_jl)^γ, with
  s² = θ_α² + θ_β² - 2 θ_α θ_β cos φ. The factor cos(s/2) of picca's r∥ is omitted
  (s < 3.5 deg: r∥ changes by less than 5e-4).
- ξ is the measured correlation (``cf_exp.fits.gz``) divided by (1 + Z)^γ per bin
  (default γ = 3.8), linearly interpolated, zero beyond the measured range.

Mean coverage (``mean_coverage=True``, the default of ``picca_wick_factorized``): the
central forest enters only through w_i w_k S̃_c[i, k], as in the 2-forest terms. Its
representative covers the union of the class members (zero weights for missing pixels) with
the class pair moments M_C[i, k] = Σ_{c∈C} w_c(i) w_c(k) / Σ_{c∈C} a_c² in place of
w_i w_k (S block times M_C, unit pair weights, r_c = 1), the members being the central
forests counted. The neighbours enter linearly: the mean line has weights
Σ_a w_a(λ) / Σ_a a_a over all forests (zero weights for missing pixels), which keeps the
neighbour weight sums.

Then

    N_AB = Σ_C Σ_{α, β} Q_C(α, β) K_AB(C, α, β),
    Q_C(α, β) = Σ_{c in C} a_c² r_c [h_c(α) h_c(β) - δ_αβ Σ_{a in α} a_a²],
    K_AB(C, α, β) = Σ_{i,k,j,l} H^α_A[i, j] S̃_C[i, k] H^β_B[k, l] X_αβ[j, l],

with H^α_A[i, j] = 1_A(i, j; θ_α) mw_i mw_j q_j for the representative of C and the mean
line at θ_α. The a = b term of Q is removed exactly. The kernel is evaluated once per
populated cell (C, α <= β); K(C, β, α) = K(C, α, β)ᵀ.
"""

from dataclasses import dataclass
import time

import numpy as np
from numba import njit

from .estimator_geometry import Forest, pair_bins

DEFAULT_GAMMA = 3.8


# --------------------------------------------------------------------------------------
# Measured correlation function
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _grid_lookup(table, parallel_step, transverse_step, parallel_max, transverse_max,
                 offset, r_par, r_perp):
    """Bilinear interpolation of a (n_par, n_perp) table sampled at (n + offset) x step.

    offset is 0.5 for bin centres, 0 for grid nodes. Separations outside the sampled
    points but within the range take the edge value; separations beyond the range give 0.
    """
    if r_par < 0:
        r_par = -r_par
    if r_par >= parallel_max or r_perp >= transverse_max or r_perp < 0:
        return 0.0
    n_par, n_perp = table.shape
    x = r_par / parallel_step - offset
    y = r_perp / transverse_step - offset
    if x <= 0:
        i0, fx = 0, 0.0
    elif x >= n_par - 1:
        i0, fx = n_par - 2, 1.0
    else:
        i0 = int(x)
        fx = x - i0
    if y <= 0:
        j0, fy = 0, 0.0
    elif y >= n_perp - 1:
        j0, fy = n_perp - 2, 1.0
    else:
        j0 = int(y)
        fy = y - j0
    return ((1 - fx) * ((1 - fy) * table[i0, j0] + fy * table[i0, j0 + 1])
            + fx * ((1 - fy) * table[i0 + 1, j0] + fy * table[i0 + 1, j0 + 1]))


@njit(cache=True)
def _xi_lookup(table, parallel_step, transverse_step, parallel_max, transverse_max,
               r_par, r_perp):
    """Bilinear interpolation of a (n_par, n_perp) table on regular bin centres."""
    return _grid_lookup(table, parallel_step, transverse_step, parallel_max, transverse_max,
                        0.5, r_par, r_perp)


@dataclass(frozen=True)
class MeasuredXi:
    """Measured auto-correlation ξ(r∥, r⊥, z) with power-law redshift evolution.

    Parameters
    ----------
    table : ndarray, shape (n_par, n_perp)
        ξ divided by (1 + z)^gamma in each bin, on regular bins of the folded r∥ in
        [0, parallel_max) and r⊥ in [0, transverse_max), parallel-major.
    parallel_max, transverse_max : float
        Upper edges of the binned range, h⁻¹ Mpc. ξ = 0 beyond.
    gamma : float
        ξ(z) = table (1 + z)^gamma.
    """

    table: np.ndarray
    parallel_max: float
    transverse_max: float
    gamma: float = DEFAULT_GAMMA

    def __post_init__(self):
        """Validate the table; raise ValueError if invalid."""
        table = np.ascontiguousarray(self.table, dtype=float)
        if table.ndim != 2 or min(table.shape) < 2 or not np.isfinite(table).all():
            raise ValueError("ξ table must be a finite 2D array with at least 2 x 2 bins")
        if self.parallel_max <= 0 or self.transverse_max <= 0:
            raise ValueError("Invalid ξ range")
        object.__setattr__(self, "table", table)

    @property
    def parallel_step(self):
        """r∥ bin width (float)."""
        return self.parallel_max / self.table.shape[0]

    @property
    def transverse_step(self):
        """r⊥ bin width (float)."""
        return self.transverse_max / self.table.shape[1]

    @classmethod
    def from_fits(cls, filename, column=None, gamma=DEFAULT_GAMMA):
        """Read the exported auto-correlation (``picca_export`` output, HDU ``COR``).

        Parameters
        ----------
        filename : path-like
        column : str, optional
            Correlation column; default ``DA`` if present, else ``DA_BLIND``.
        gamma : float
            Redshift-evolution exponent; each bin is divided by (1 + Z)^gamma with its
            own mean redshift ``Z``.

        Returns
        -------
        MeasuredXi
        """
        import fitsio

        with fitsio.FITS(str(filename)) as hdul:
            header = hdul["COR"].read_header()
            names = hdul["COR"].get_colnames()
            if column is None:
                column = "DA" if "DA" in names else "DA_BLIND"
            data = hdul["COR"].read(columns=[column, "Z"])
        if header["RPMIN"] != 0:
            raise ValueError("Need the folded auto-correlation (RPMIN = 0)")
        n_par, n_perp = int(header["NP"]), int(header["NT"])
        xi = np.asarray(data[column], dtype=float).reshape(n_par, n_perp)
        z = np.asarray(data["Z"], dtype=float).reshape(n_par, n_perp)
        return cls(xi / (1 + z) ** gamma, float(header["RPMAX"]), float(header["RTMAX"]),
                   gamma)

    def __call__(self, r_par, r_perp, z):
        """ξ at separations (h⁻¹ Mpc) and redshift z (broadcast arrays)."""
        r_par, r_perp, z = np.broadcast_arrays(np.asarray(r_par, float),
                                               np.asarray(r_perp, float),
                                               np.asarray(z, float))
        out = np.empty(r_par.shape)
        flat = out.reshape(-1)
        for n, (p, t) in enumerate(zip(r_par.reshape(-1), r_perp.reshape(-1))):
            flat[n] = _xi_lookup(self.table, self.parallel_step, self.transverse_step,
                                 self.parallel_max, self.transverse_max, p, t)
        return out * (1 + z) ** self.gamma


# --------------------------------------------------------------------------------------
# Azimuthal average over two coaxial rings
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _ring_table(table, parallel_step, transverse_step, parallel_max, transverse_max,
                ring_step, n_ring, phi_resolution):
    """R[n, p, q] = mean over φ in [0, π] of ξ(r∥_n, sqrt(a² + b² - 2 a b cos φ)).

    r∥_n are the ξ bin centres, a = p ring_step, b = q ring_step.
    """
    n_par = table.shape[0]
    out = np.zeros((n_par, n_ring, n_ring))
    for p in range(n_ring):
        a = p * ring_step
        for q in range(p, n_ring):
            b = q * ring_step
            if b - a >= transverse_max:
                continue
            n_phi = max(8, int(np.ceil(np.pi * min(a, b) / phi_resolution)))
            for m in range(n_phi):
                phi = (m + 0.5) * np.pi / n_phi
                s = np.sqrt(max(a * a + b * b - 2 * a * b * np.cos(phi), 0.0))
                for n in range(n_par):
                    r_par = (n + 0.5) * parallel_step
                    out[n, p, q] += _xi_lookup(table, parallel_step, transverse_step,
                                               parallel_max, transverse_max, r_par, s)
            for n in range(n_par):
                out[n, p, q] /= n_phi
                out[n, q, p] = out[n, p, q]
    return out


@njit(cache=True)
def _ring_lookup(ring, parallel_step, parallel_max, ring_step, r_par, a, b):
    """Linear interpolation of the ring table in r∥ (between ξ centres), a and b."""
    if r_par < 0:
        r_par = -r_par
    if r_par >= parallel_max:
        return 0.0
    n_par, n_ring = ring.shape[0], ring.shape[1]
    x = r_par / parallel_step - 0.5
    if x <= 0:
        i0, fx = 0, 0.0
    elif x >= n_par - 1:
        i0, fx = n_par - 2, 1.0
    else:
        i0 = int(x)
        fx = x - i0
    u, v = a / ring_step, b / ring_step
    if u >= n_ring - 1 or v >= n_ring - 1:
        return 0.0
    p0, q0 = int(u), int(v)
    fu, fv = u - p0, v - q0
    total = 0.0
    for di, wi in ((0, 1 - fx), (1, fx)):
        if wi == 0:
            continue
        r = ring[i0 + di]
        total += wi * ((1 - fu) * ((1 - fv) * r[p0, q0] + fv * r[p0, q0 + 1])
                       + fu * ((1 - fv) * r[p0 + 1, q0] + fv * r[p0 + 1, q0 + 1]))
    return total


class RingAverage:
    """ξ averaged over the relative azimuth of two coaxial rings of radii a and b.

    Parameters
    ----------
    xi : MeasuredXi
    ring_max : float, optional
        Largest ring radius tabulated, h⁻¹ Mpc; default 1.5 x the ξ transverse range.
        Larger radii give 0.
    ring_step : float, default=1.0
        Tabulation step of the radii, h⁻¹ Mpc.
    phi_resolution : float, default=0.5
        Largest arc length, in h⁻¹ Mpc, between two azimuth nodes on the smaller ring.
    table : ndarray, optional
        Precomputed table (for example broadcast from another MPI rank).
    """

    def __init__(self, xi, ring_max=None, ring_step=1.0, phi_resolution=0.5, table=None):
        self.xi = xi
        self.ring_step = float(ring_step)
        if ring_max is None:
            ring_max = 1.5 * xi.transverse_max
        n_ring = int(np.ceil(ring_max / ring_step)) + 2
        if table is None:
            table = _ring_table(xi.table, xi.parallel_step, xi.transverse_step,
                                xi.parallel_max, xi.transverse_max, self.ring_step, n_ring,
                                float(phi_resolution))
        self.table = table

    def __call__(self, r_par, a, b):
        """Azimuthal mean of the z-scaled table (no (1 + z)^γ factor), scalar inputs."""
        return _ring_lookup(self.table, self.xi.parallel_step, self.xi.parallel_max,
                            self.ring_step, r_par, a, b)


@njit(cache=True)
def _mean_line_cross(distance_j, transverse_j, one_plus_z_j, distance_l, transverse_l,
                     one_plus_z_l, theta_a, theta_b, ring, parallel_step, parallel_max,
                     ring_step, gamma):
    """X_αβ[j, l] for two mean lines at angles θ_α and θ_β from the central forest."""
    out = np.zeros((len(distance_j), len(distance_l)))
    for j in range(len(distance_j)):
        for l in range(len(distance_l)):
            r_par = distance_j[j] - distance_l[l]
            if abs(r_par) >= parallel_max:
                continue
            mean_transverse = 0.5 * (transverse_j[j] + transverse_l[l])
            value = _ring_lookup(ring, parallel_step, parallel_max, ring_step, r_par,
                                 theta_a * mean_transverse, theta_b * mean_transverse)
            if value != 0.0:
                out[j, l] = value * (0.5 * (one_plus_z_j[j] + one_plus_z_l[l])) ** gamma
    return out


@njit(cache=True)
def _forest_cross(distance_j, transverse_j, one_plus_z_j, distance_l, transverse_l,
                  one_plus_z_l, cos_half, sin_half, table, parallel_step, transverse_step,
                  parallel_max, transverse_max, gamma):
    """ξ between the pixels of two forests separated by an angle (cos and sin of half)."""
    out = np.zeros((len(distance_j), len(distance_l)))
    for j in range(len(distance_j)):
        for l in range(len(distance_l)):
            r_par = (distance_j[j] - distance_l[l]) * cos_half
            r_perp = (transverse_j[j] + transverse_l[l]) * sin_half
            value = _xi_lookup(table, parallel_step, transverse_step, parallel_max,
                               transverse_max, r_par, r_perp)
            if value != 0.0:
                out[j, l] = value * (0.5 * (one_plus_z_j[j] + one_plus_z_l[l])) ** gamma
    return out


def forest_cross(first, second, xi, lambda_abs):
    """Cross-forest correlation matrix ξ(r_j - r_l) of two forests (exact geometry).

    Parameters
    ----------
    first, second : Forest
    xi : MeasuredXi
    lambda_abs : float

    Returns
    -------
    ndarray, shape (n_first, n_second)
    """
    from .estimator_geometry import angular_separation

    angle = angular_separation(first, second)
    return _forest_cross(first.distance, first.transverse_distance,
                         10**first.log_lambda / lambda_abs, second.distance,
                         second.transverse_distance, 10**second.log_lambda / lambda_abs,
                         np.cos(angle / 2), np.sin(angle / 2), xi.table, xi.parallel_step,
                         xi.transverse_step, xi.parallel_max, xi.transverse_max, xi.gamma)


# --------------------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _right_operand_cross(k_index, l_position, weight, local_bin, cross_transposed, operand):
    """operand[k, j, b] += w_kl X[j, l] for the pairs (k, l) of right bins b."""
    n_window = cross_transposed.shape[1]
    for p in range(len(k_index)):
        k, l, b, w = k_index[p], l_position[p], local_bin[p], weight[p]
        for j in range(n_window):
            operand[k, j, b] += w * cross_transposed[l, j]


@njit(cache=True)
def _left_contract(i_index, j_position, weight, local_bin, product, out, offset):
    """out[a, offset + b] += Σ_{(i, j) in a} w_ij product[i, j, b]."""
    n_chunk = product.shape[2]
    for p in range(len(i_index)):
        i, j, a, w = i_index[p], j_position[p], local_bin[p], weight[p]
        for b in range(n_chunk):
            out[a, offset + b] += w * product[i, j, b]


def three_forest_kernel(bins_a, weights_a, bins_b, weights_b, block, cross,
                        chunk_memory_mb=64.0):
    """K[A, B] = Σ_{i,j,k,l} 1_A(i,j) w_ij S[i,k] 1_B(k,l) w_kl X[j,l].

    Parameters
    ----------
    bins_a, bins_b : ndarray of int, shape (n_i, n_j), (n_i, n_l)
        Separation bins of the pixel pairs (central forest, first or second neighbour),
        -1 excluded.
    weights_a, weights_b : ndarray of float
        Pixel-pair weights, same shapes.
    block : ndarray, shape (n_i, n_i)
        Same-forest covariance of the central forest.
    cross : ndarray, shape (n_j, n_l)
        Cross-forest correlation between the two neighbours.
    chunk_memory_mb : float
        Memory budget of the dense operand of one chunk of right bins.

    Returns
    -------
    active_a, active_b : ndarray of int64
        Occupied left and right bins.
    kernel : ndarray, shape (n_active_a, n_active_b)
    """
    valid_a = (bins_a >= 0) & (weights_a != 0)
    valid_b = (bins_b >= 0) & (weights_b != 0)
    i_index, j_index = np.nonzero(valid_a)
    k_index, l_index = np.nonzero(valid_b)
    if len(i_index) == 0 or len(k_index) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), np.zeros((0, 0))
    active_a, local_a = np.unique(bins_a[i_index, j_index], return_inverse=True)
    active_b, local_b = np.unique(bins_b[k_index, l_index], return_inverse=True)
    local_a, local_b = local_a.ravel().astype(np.int64), local_b.ravel().astype(np.int64)
    window_j, j_position = np.unique(j_index, return_inverse=True)
    window_l, l_position = np.unique(l_index, return_inverse=True)
    cross_transposed = np.ascontiguousarray(cross[np.ix_(window_j, window_l)].T)
    w_a = np.ascontiguousarray(weights_a[i_index, j_index], dtype=float)
    w_b = np.ascontiguousarray(weights_b[k_index, l_index], dtype=float)
    i_index = i_index.astype(np.int64)
    j_position = j_position.ravel().astype(np.int64)
    k_index = k_index.astype(np.int64)
    l_position = l_position.ravel().astype(np.int64)

    n_i, n_window = block.shape[0], len(window_j)
    n_right = len(active_b)
    chunk = int(chunk_memory_mb * 1024**2 // (8 * n_i * n_window))
    chunk = max(1, min(n_right, chunk))
    order = np.argsort(local_b, kind="stable")
    starts = np.searchsorted(local_b[order], np.arange(n_right + 1))
    block = np.ascontiguousarray(block, dtype=float)
    out = np.zeros((len(active_a), n_right))
    for first in range(0, n_right, chunk):
        size = min(chunk, n_right - first)
        sel = order[starts[first]:starts[first + size]]
        operand = np.zeros((n_i, n_window, size))
        _right_operand_cross(k_index[sel], l_position[sel], w_b[sel], local_b[sel] - first,
                             cross_transposed, operand)
        product = (block @ operand.reshape(n_i, n_window * size)).reshape(n_i, n_window, size)
        _left_contract(i_index, j_position, w_a, local_a, product, out, first)
    return active_a.astype(np.int64), active_b.astype(np.int64), out


# --------------------------------------------------------------------------------------
# Neighbour moments and mean coverage
# --------------------------------------------------------------------------------------
def coverage_fraction(forests, amplitudes, grid, n_grid):
    """Amplitude-weighted fraction q(λ) of forests with a valid pixel at each grid pixel.

    Parameters
    ----------
    forests : sequence of Forest
    amplitudes : ndarray of float
        Weight amplitudes a_f.
    grid : PixelGrid
    n_grid : int
        Number of grid pixels.

    Returns
    -------
    ndarray, shape (n_grid,)
    """
    total = np.zeros(n_grid)
    for amplitude, forest in zip(amplitudes, forests):
        index = np.unique(grid.index(forest.log_lambda[forest.weight > 0]))
        total[index[(index >= 0) & (index < n_grid)]] += amplitude
    return total / np.sum(amplitudes)


def mean_line_weight(forests, amplitudes, grid, n_grid):
    """Mean neighbour weight Σ_a w_a(λ) / Σ_a a_a on the grid, missing pixels as zeros.

    Parameters
    ----------
    forests : sequence of Forest
    amplitudes : ndarray of float
        Weight amplitudes a_f.
    grid : PixelGrid
    n_grid : int
        Number of grid pixels.

    Returns
    -------
    ndarray, shape (n_grid,)
    """
    total = np.zeros(n_grid)
    for forest in forests:
        mask = forest.weight > 0
        index = grid.index(forest.log_lambda[mask])
        weight = forest.weight[mask]
        dense = np.zeros(n_grid)
        counts = np.zeros(n_grid)
        keep = (index >= 0) & (index < n_grid)
        np.add.at(dense, index[keep], weight[keep])
        np.add.at(counts, index[keep], 1.0)
        # several pixels of the forest on one grid pixel: their mean
        total += np.divide(dense, counts, out=np.zeros(n_grid), where=counts > 0)
    return total / np.sum(amplitudes)


def neighbour_moments(forests, labels, central_factor, amplitudes, theta_grid, neighbours,
                      n_class, assigned=None, comm=None, log=None, log_interval=60.0):
    """Q_C(α, β) = Σ_{c in C} u_c [h_c(α) h_c(β) - δ_αβ Σ_{a in α} a_a²].

    Parameters
    ----------
    forests : sequence of Forest
    labels : ndarray of int
        Class C of every forest as a central forest.
    central_factor : ndarray of float
        u_c of every forest (a_c² r_c).
    amplitudes : ndarray of float
        a_a of every forest as a neighbour.
    theta_grid : ThetaGrid
    neighbours : SkyNeighbours
        Must return every forest that can pair with a given forest within the grid.
    n_class : int
    assigned : ndarray of bool, optional
        Central forests counted; default all.
    comm : mpi4py communicator, optional
    log : callable, optional
    log_interval : float

    Returns
    -------
    moments : ndarray, shape (n_class, n_theta, n_theta)
        Summed over ranks, identical on every rank.
    n_triples : float
        Number of ordered neighbour pairs (a, b), a != b, summed over central forests.
    """
    from .factorized_auto import _angles

    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    ra = np.array([f.ra for f in forests])
    dec = np.array([f.dec for f in forests])
    amplitudes = np.asarray(amplitudes, dtype=float)
    n_theta = theta_grid.size
    moments = np.zeros((n_class, n_theta, n_theta))
    count = np.zeros(1)
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    owned = np.flatnonzero(assigned)[rank::size]
    start = last = time.perf_counter()
    for n, centre in enumerate(owned):
        candidates = neighbours.candidates(forests[centre])
        candidates = candidates[candidates != centre]
        if len(candidates) < 2:
            continue
        theta_bin = theta_grid.index(_angles(forests[centre], ra[candidates], dec[candidates]))
        inside = theta_bin >= 0
        if inside.sum() < 2:
            continue
        theta_bin, amp = theta_bin[inside], amplitudes[candidates[inside]]
        h1 = np.bincount(theta_bin, amp, minlength=n_theta)
        h2 = np.bincount(theta_bin, amp**2, minlength=n_theta)
        nonzero = np.flatnonzero(h1)
        block = np.outer(h1[nonzero], h1[nonzero])
        block[np.diag_indices_from(block)] -= h2[nonzero]
        moments[labels[centre]][np.ix_(nonzero, nonzero)] += central_factor[centre] * block
        count[0] += len(amp) * (len(amp) - 1)
        now = time.perf_counter()
        if log is not None and now - last > log_interval:
            log(f"neighbour moments: {n + 1}/{len(owned)} forests, {now - start:.0f} s")
            last = now
    if comm is not None:
        from mpi4py import MPI

        comm.Allreduce(MPI.IN_PLACE, moments, op=MPI.SUM)
        comm.Allreduce(MPI.IN_PLACE, count, op=MPI.SUM)
    return moments, float(count[0])


# --------------------------------------------------------------------------------------
# Factorized numerator
# --------------------------------------------------------------------------------------
def factorized_three_forest_numerator(forests, orders, xi1d, xi, binning, distances,
                                      lambda_abs, *, neighbours, grid, weight_model,
                                      reproject=True, z_class_step=0.2, theta_grid=None,
                                      lambda_class_step=60.0, common_mask_threshold=0.5,
                                      kept_fraction=True, mean_coverage=False,
                                      assigned=None, ring_step=1.0,
                                      phi_resolution=0.5, comm=None, log=None,
                                      log_interval=60.0, part=None):
    """Rank-local numerator of the factorized 3-forest term (see the module docstring).

    Parameters
    ----------
    forests, orders, xi1d, binning, distances, lambda_abs, neighbours
        As :func:`picca.wick.factorized_auto.factorized_auto_covariance`.
    xi : MeasuredXi
        Cross-forest correlation.
    grid : PixelGrid
    weight_model : WeightModel
    reproject : bool
    z_class_step : float or None, default=0.2
        z_qso class width of the central forests.
    theta_grid : ThetaGrid, optional
        Neighbour angles; default hybrid 0.0025 deg up to 0.1 deg, then 0.02 deg.
    lambda_class_step, common_mask_threshold, kept_fraction
        Central-forest classes, as the leading terms (no gap classes).
    mean_coverage : bool, default=False
        Mean-coverage model (see the module docstring; requires ``kept_fraction=False``, no
        common mask).
    assigned : ndarray of bool, optional
        Central forests counted; default all.
    ring_step, phi_resolution : float
        Tabulation of the azimuthal average, see :class:`RingAverage`.
    comm, log, log_interval
        As the leading terms.
    part : tuple of int, optional
        ``(k, n)``: without MPI, evaluate only the k-th of n cost-balanced shares of the
        cells (for process pools); sum the numerators of the n shares.

    Returns
    -------
    numerator : ndarray, shape (n_bin, n_bin)
        Rank-local; sum over ranks and divide by W_A W_B.
    diagnostics : dict
    """
    from .factorized_auto import (CoverageShapes, ForestClasses, RepresentativeForests,
                                  ThetaGrid)
    from .mpi_utils import longest_processing_time

    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

    def say(message):
        if log is not None and rank == 0:
            log(message)

    if mean_coverage:
        if kept_fraction:
            raise ValueError("mean_coverage requires kept_fraction=False")
        common_mask_threshold = None
    classes = ForestClasses(forests, orders, grid, lambda_class_step, z_class_step, None,
                            common_mask_threshold)
    coverage_shapes = None
    if mean_coverage:
        coverage_shapes = CoverageShapes(forests, grid, weight_model, classes.labels,
                                         classes.size, comm=comm, members=assigned)
    representatives = RepresentativeForests(classes, weight_model, xi1d, distances,
                                            lambda_abs, reproject, coverage=coverage_shapes)
    # With mean coverage a class without counted central forests has no representative (and
    # no neighbour moments, hence no cell)
    n_rep = np.array([0 if coverage_shapes is not None and coverage_shapes.pixels(c).size == 0
                      else len(representatives.forest(c).weight) for c in range(classes.size)],
                     dtype=float)
    amplitudes = weight_model.amplitudes
    kept = np.ones(len(forests))
    if kept_fraction:
        n_forest = np.array([np.sum(f.weight > 0) for f in forests], dtype=float)
        kept = n_forest / n_rep[classes.labels]
    central_factor = amplitudes**2 * kept

    if theta_grid is None:
        transverse_min = min(float(f.transverse_distance.min()) for f in forests)
        theta_max = 2 * np.arcsin(min(1.0, binning.transverse_edges[-1] / (2 * transverse_min)))
        theta_grid = ThetaGrid.hybrid(theta_max, step=np.radians(0.02))

    # Mean neighbour line: every grid pixel with coverage, weights mw(λ) q(λ), or with mean
    # coverage the mean weight Σ w / Σ a
    n_grid = len(classes.common_mask)
    coverage = coverage_fraction(forests, amplitudes, grid, n_grid)
    line_index = np.flatnonzero(coverage > 0)
    line_log_lambda = grid.log_lambda(grid.origin + grid.step * line_index)
    line_z = 10**line_log_lambda / lambda_abs - 1
    line_distance, line_transverse = (np.asarray(x, dtype=float) for x in distances(line_z))
    if mean_coverage:
        line_weight = mean_line_weight(forests, amplitudes, grid, n_grid)[line_index]
    else:
        line_weight = weight_model.shape(line_log_lambda) * coverage[line_index]
    line_one_plus_z = 1 + line_z

    def line(theta):
        return Forest(-1, 0.0, theta, line_distance, line_transverse, line_weight,
                      line_log_lambda)

    say(f"3-forest: {classes.size} central classes (z step {z_class_step}), "
        f"{theta_grid.size} θ bins, mean line {len(line_index)} pixels "
        f"(coverage max {coverage.max():.3f})")

    moments, n_triples = neighbour_moments(
        forests, classes.labels, central_factor, amplitudes, theta_grid, neighbours,
        classes.size, assigned=assigned, comm=comm, log=say if log is not None else None,
        log_interval=log_interval)

    # Azimuthal-average table, computed once and broadcast
    if rank == 0:
        ring = RingAverage(xi, ring_step=ring_step, phi_resolution=phi_resolution)
        table = ring.table
    else:
        table = None
    if comm is not None:
        table = comm.bcast(table, root=0)
    ring = RingAverage(xi, ring_step=ring_step, table=table)
    say(f"3-forest: {n_triples:.4g} neighbour pairs; ring table {table.shape}")

    # Cells (C, α <= β) with non-zero moment
    label, alpha, beta = np.nonzero(np.triu(moments.reshape(-1, theta_grid.size,
                                                            theta_grid.size)))
    cost = n_rep[label] ** 2
    if part is not None:
        if comm is not None:
            raise ValueError("part is for serial runs only")
        owner = longest_processing_time(cost, part[1])
        mine = np.flatnonzero(owner == part[0])
    else:
        owner = longest_processing_time(cost, size)
        mine = np.flatnonzero(owner == rank)
    mine = mine[np.lexsort((beta[mine], alpha[mine], label[mine]))]
    say(f"3-forest: {len(label)} cells")

    centres = theta_grid.centres
    numerator = np.zeros((binning.size, binning.size))
    cached = {}

    def geometry(c, a):
        """Bins and weights of (representative of c, mean line at θ bin a)."""
        key = (c, a)
        if key not in cached:
            if len(cached) > 64:
                cached.clear()
            central = representatives.forest(c)
            other = line(centres[a])
            bins = pair_bins(central, other, binning)
            # numerator weights of the central representative (1 with mean coverage: M_C is
            # in its S block)
            weights = representatives.numerator_weight(c)[:, None] * other.weight[None, :]
            bins = np.where(weights > 0, bins, -1)
            cached[key] = (bins, weights)
        return cached[key]

    start = last = time.perf_counter()
    for n, cell in enumerate(mine):
        c, a, b = label[cell], alpha[cell], beta[cell]
        bins_a, weights_a = geometry(c, a)
        bins_b, weights_b = geometry(c, b)
        if not (np.any(bins_a >= 0) and np.any(bins_b >= 0)):
            continue
        cross = _mean_line_cross(line_distance, line_transverse, line_one_plus_z,
                                 line_distance, line_transverse, line_one_plus_z,
                                 centres[a], centres[b], ring.table, xi.parallel_step,
                                 xi.parallel_max, ring.ring_step, xi.gamma)
        active_a, active_b, kernel = three_forest_kernel(
            bins_a, weights_a, bins_b, weights_b, representatives.block(c), cross)
        if kernel.size == 0:
            continue
        q = moments[c, a, b]
        numerator[np.ix_(active_a, active_b)] += q * kernel
        if a != b:
            numerator[np.ix_(active_b, active_a)] += q * kernel.T
        now = time.perf_counter()
        if rank == 0 and log is not None and now - last > log_interval:
            log(f"3-forest kernels: rank 0 {n + 1}/{len(mine)} cells, {now - start:.0f} s")
            last = now

    diagnostics = {
        "n_classes": classes.size,
        "n_theta": theta_grid.size,
        "n_cells": len(label),
        "n_triples": n_triples,
        "line_pixels": len(line_index),
        "mean_coverage": bool(mean_coverage),
    }
    return numerator, diagnostics


# --------------------------------------------------------------------------------------
# Brute-force reference
# --------------------------------------------------------------------------------------
def exact_three_forest_numerator(forests, blocks, xi, binning, lambda_abs, neighbours,
                                 centres=None, log=None):
    """Exact 3-forest numerator, by a loop over central forests and neighbour pairs.

    Real forest geometries, weights and azimuths; same kernel and ξ as the factorized term.
    The cost is one kernel per (c, a, b) triple: use a small transverse range.

    Parameters
    ----------
    forests : sequence of Forest
    blocks : callable
        ``blocks(index)`` -> same-forest covariance S̃ of a forest.
    xi : MeasuredXi
    binning : Binning
    lambda_abs : float
    neighbours : SkyNeighbours
    centres : sequence of int, optional
        Central forests; default all.
    log : callable, optional

    Returns
    -------
    ndarray, shape (n_bin, n_bin)
    """
    numerator = np.zeros((binning.size, binning.size))
    if centres is None:
        centres = range(len(forests))
    start = time.perf_counter()
    for n, c in enumerate(centres):
        central = forests[c]
        partners = [int(p) for p in neighbours.candidates(central) if p != c]
        geometry = {}
        for p in partners:
            bins = pair_bins(central, forests[p], binning)
            weights = central.weight[:, None] * forests[p].weight[None, :]
            bins = np.where(weights > 0, bins, -1)
            if np.any(bins >= 0):
                geometry[p] = (bins, weights)
        if len(geometry) < 2:
            continue
        block = blocks(c)
        keys = sorted(geometry)
        for ia, a in enumerate(keys):
            for b in keys[ia:]:
                if a == b:
                    continue
                cross = forest_cross(forests[a], forests[b], xi, lambda_abs)
                if not np.any(cross):
                    continue
                active_a, active_b, kernel = three_forest_kernel(
                    *geometry[a], *geometry[b], block, cross)
                if kernel.size == 0:
                    continue
                numerator[np.ix_(active_a, active_b)] += kernel
                numerator[np.ix_(active_b, active_a)] += kernel.T
        if log is not None:
            log(f"exact 3-forest: {n + 1} central forests, {len(keys)} partners, "
                f"{time.perf_counter() - start:.0f} s")
    return numerator
