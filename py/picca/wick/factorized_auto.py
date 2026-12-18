"""Factorized leading-term Wick covariance of the forest auto-correlation.

The leading terms (T1-T3, see ``picca/wick/README.md``) are a sum over forest pairs (f, g)
of contractions of the same-forest covariances S_f, S_g with the estimator weights
w_ij = w_i w_j. With the Xi1D model, S_f depends only on the wavelengths of the pixels
of f. This module also replaces the weights of each forest by

    w_i ≈ a_f mw(λ_i),

a per-forest amplitude a_f times a weight shape mw(λ) common to all forests, and
replaces each forest by the representative forest of its class (first and last
wavelength, masked fraction, projection order). The contribution of a forest pair then
depends only on its angular separation θ and on the two classes, and scales as
a_f² a_g² (numerator) and a_f a_g (weights). The pair loop becomes a histogram,

    N_AB = Σ_cells n2(cell) K_AB(cell),       W_A = Σ_cells n1(cell) w_A(cell),
    n2 = Σ_pairs a_f² a_g²,  n1 = Σ_pairs a_f a_g,  cell = (θ bin, class_f, class_g),

and the leading-term kernel K is evaluated once per populated cell, for two
representative forests at the θ bin centre, with
:func:`picca.wick.leading_terms.auto_pair_kernels.pair_leading_terms`. The covariance is
C_AB = N_AB / (W_A W_B), the normalization of the exact estimator.

Classes
-------
- Wavelength range: the background-quasar redshift in bins of ``z_class_step`` (default
  0.1), or, for forests without ``z_qso``, the first and last unmasked pixel in bins of
  ``lambda_class_step`` (default 60 A). The representative first and last pixels are the
  means of the class members, on the common pixel grid.
- Masks (configurable, see :class:`ForestClasses`): a common observed-frame mask (grid
  pixels missing in more than ``common_mask_threshold`` of the forests that cover
  them) is removed from every representative forest. By default (``kept_fraction=True``)
  the representative forests are otherwise complete, and each pair is weighted by the
  kept pixel fractions r_f r_g of its two forests. Alternatively (``kept_fraction=False``),
  the remaining masked fraction of each forest is binned with ``mask_fraction_edges``; the
  representative forest of a class has one contiguous gap, at its centre, of the mean
  masked fraction of the class members.
- Continuum-projection order.

θ grid: hybrid, ``theta_fine_step`` up to ``theta_fine_max`` and ``theta_step`` beyond.
The fine steps are needed at the smallest separations, where the transverse bin 0 spans
only a few coarse steps.

Validation on DESI DR3 matterhorn-v2, HEALPix pixel 800 (15,588 forests with partners,
rebin 3, 50 x 50 bins of 4 h⁻¹ Mpc), against the exact leading terms of the same pixel:
with the defaults (``kept_fraction=True``, ``z_class_step=0.1``) the covariance is 0.951 of
the exact one in overall level, with the diagonal shape within 0.977-1.017 (5-95% of the
bins), 98% of the generalized eigenvalues within 0.92-1.10 of the level and estimator
weights within 0.7%. The level offset comes mostly from the weight model a_f mw(λ); see
the README for the other mask models and class widths.

The leading terms are not the full Gaussian covariance; see ``picca/wick/README.md``.
"""

from dataclasses import dataclass
import time

import numpy as np

from .estimator_geometry import Forest, pair_bins
from .exact_covariance import AUTO_TERMS, normalize_numerators, select_terms
from .leading_terms.auto_correlation import forest_partners
from .leading_terms.auto_pair_kernels import pair_leading_terms
from .mpi_utils import longest_processing_time

DEFAULT_MASK_FRACTION_EDGES = (0.0, 0.02, 0.06, 0.12, 0.2, 0.3, 0.45, 0.65, 1.0)


# --------------------------------------------------------------------------------------
# θ grid
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ThetaGrid:
    """Hybrid grid of angular separations, in radians.

    Parameters
    ----------
    edges : ndarray of float, shape (n_theta + 1,)
        Strictly increasing bin edges starting at 0, in radians.
    """

    edges: np.ndarray

    def __post_init__(self):
        """Validate the edges; raise ValueError if invalid."""
        edges = np.asarray(self.edges, dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or edges[0] != 0 or np.any(np.diff(edges) <= 0):
            raise ValueError("θ edges must start at 0 and increase strictly")
        object.__setattr__(self, "edges", edges)

    @classmethod
    def hybrid(cls, theta_max, fine_max=np.radians(0.1), fine_step=np.radians(0.0025),
               step=np.radians(0.01)):
        """Fine steps up to ``fine_max``, coarse steps up to at least ``theta_max``.

        Parameters
        ----------
        theta_max : float
            Largest separation to cover, in radians.
        fine_max, fine_step, step : float
            End of the fine part, fine step and coarse step, in radians.

        Returns
        -------
        ThetaGrid
        """
        if not 0 < fine_step <= fine_max and step > 0 and theta_max > 0:
            raise ValueError("Invalid hybrid θ grid parameters")
        fine_max = min(fine_max, theta_max)
        n_fine = int(np.ceil(fine_max / fine_step - 1e-9))
        fine = fine_step * np.arange(n_fine + 1)
        n_coarse = max(int(np.ceil((theta_max - fine[-1]) / step - 1e-9)), 0)
        coarse = fine[-1] + step * np.arange(1, n_coarse + 1)
        return cls(np.concatenate([fine, coarse]))

    @property
    def size(self):
        """Number of θ bins (int)."""
        return len(self.edges) - 1

    @property
    def centres(self):
        """Bin centres in radians, shape (n_theta,)."""
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def index(self, theta):
        """Bin index of each separation, -1 outside the grid.

        Parameters
        ----------
        theta : array_like of float
            Separations in radians.

        Returns
        -------
        ndarray of int
        """
        theta = np.asarray(theta, dtype=float)
        index = np.searchsorted(self.edges, theta, side="right") - 1
        return np.where((theta >= 0) & (theta < self.edges[-1]), index, -1)


# --------------------------------------------------------------------------------------
# Common pixel grid, weight shape and amplitudes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PixelGrid:
    """Common pixel grid of the catalogue, linear in λ or in log10 λ.

    Parameters
    ----------
    logarithmic : bool
        Pixels uniformly spaced in log10 λ (True) or in λ (False).
    origin, step : float
        Coordinate of grid pixel 0 (the bluest pixel of the catalogue) and pixel spacing,
        in Angstrom or log10 Angstrom.
    """

    logarithmic: bool
    origin: float
    step: float

    @classmethod
    def from_forests(cls, forests):
        """Detect the pixel spacing of the forests.

        The spacing is the median over forests of the smallest pixel separation. The grid
        is linear in λ if these one-pixel separations are constant in λ to 1% within the
        forests, logarithmic otherwise.

        Parameters
        ----------
        forests : sequence of Forest

        Returns
        -------
        PixelGrid
        """
        linear_steps, log_steps, spreads = [], [], []
        for forest in forests[:: max(1, len(forests) // 2000)]:
            if len(forest.log_lambda) < 3:
                continue
            lam = 10**forest.log_lambda
            diff = np.diff(lam)
            single = diff < 1.5 * diff.min()
            linear_steps.append(diff.min())
            log_steps.append(np.diff(forest.log_lambda).min())
            spreads.append(diff[single].max() / diff[single].min())
        if not linear_steps:
            raise ValueError("Forests too short to detect the pixel grid")
        logarithmic = np.median(spreads) > 1.01
        log_lambda_min = min(float(f.log_lambda.min()) for f in forests)
        if logarithmic:
            return cls(True, log_lambda_min, float(np.median(log_steps)))
        return cls(False, 10**log_lambda_min, float(np.median(linear_steps)))

    def coordinate(self, log_lambda):
        """Grid coordinate (λ or log10 λ) of log10 wavelengths."""
        log_lambda = np.asarray(log_lambda, dtype=float)
        return log_lambda if self.logarithmic else 10**log_lambda

    def log_lambda(self, coordinate):
        """log10 wavelength of grid coordinates."""
        coordinate = np.asarray(coordinate, dtype=float)
        return coordinate if self.logarithmic else np.log10(coordinate)

    def index(self, log_lambda):
        """Nearest common-grid pixel index of log10 wavelengths."""
        return np.round((self.coordinate(log_lambda) - self.origin) / self.step).astype(int)


class WeightModel:
    """Weight shape mw(λ) common to all forests and per-forest amplitudes a_f.

    mw is the mean of the weights of all forest pixels in each common-grid pixel (the
    pixels of other grid phases are assigned to the nearest grid pixel), linearly
    interpolated. a_f is the amplitude of w_i ≈ a_f mw(λ_i) over the pixels of forest f
    with non-zero weight:

    - ``"linear"`` (default): a_f = Σ w_i / Σ mw_i, which preserves the sum of the weights of every
      forest, hence the estimator weights (linear in the weights of each forest) of
      every forest pair to first order. The 2-forest numerator, quadratic in the weights
      of each forest, is then underestimated only by the variation of w_i / mw_i within
      the forest (Cauchy-Schwarz), instead of also by the least-squares bias of Σ w_i.
    - ``"least-squares"``: a_f = Σ w_i mw_i / Σ mw_i² (the default before 2026-12-17).

    On pixel 800 the linear amplitude raises the level of the factorized 2-forest terms
    from 0.951 to 0.977 of the exact terms (z_qso classes 0.1; 0.959 to 0.985 with 0.05).

    Parameters
    ----------
    forests : sequence of Forest
    grid : PixelGrid
    amplitude : {"linear", "least-squares"}, default="linear"
        Definition of the per-forest amplitude a_f.
    """

    AMPLITUDES = ("linear", "least-squares")

    def __init__(self, forests, grid, amplitude="linear"):
        if amplitude not in self.AMPLITUDES:
            raise ValueError(f"amplitude must be one of {self.AMPLITUDES}, got {amplitude!r}")
        self.amplitude = amplitude
        self.grid = grid
        index = np.concatenate([grid.index(f.log_lambda) for f in forests])
        weight = np.concatenate([f.weight for f in forests])
        keep = weight > 0
        count = np.bincount(index[keep])
        total = np.bincount(index[keep], weight[keep], minlength=len(count))
        populated = count > 0
        self.grid_index = np.flatnonzero(populated)
        self.mean_weight = total[populated] / count[populated]
        self.amplitudes = np.empty(len(forests))
        for i, forest in enumerate(forests):
            mask = forest.weight > 0
            shape = self.shape(forest.log_lambda[mask])
            if amplitude == "linear":
                norm = np.sum(shape)
                numerator = np.sum(forest.weight[mask])
            else:
                norm = np.sum(shape**2)
                numerator = np.sum(forest.weight[mask] * shape)
            self.amplitudes[i] = numerator / norm if norm > 0 else 0.0

    def shape(self, log_lambda):
        """Common weight shape mw at log10 wavelengths (ndarray)."""
        position = (self.grid.coordinate(log_lambda) - self.grid.origin) / self.grid.step
        return np.interp(position, self.grid_index, self.mean_weight)

    def residual_rms(self, forests):
        """Weight-averaged rms of w / (a_f mw) - 1 over all pixels (float)."""
        num, den = 0.0, 0.0
        for amplitude, forest in zip(self.amplitudes, forests):
            mask = forest.weight > 0
            model = amplitude * self.shape(forest.log_lambda[mask])
            residual = forest.weight[mask] / model - 1
            num += np.sum(forest.weight[mask] * residual**2)
            den += np.sum(forest.weight[mask])
        return float(np.sqrt(num / den))


class CoverageShapes:
    """Mean weights and pair moments of every forest class on the full grid.

    For each class C, every member is padded to the full common grid with zero weights: its
    masked pixels, the pixels removed from the delta file with zero weight and the pixels
    beyond its first and last pixel. Over the members of the class:

    - estimator weights: mw1_C(λ) = Σ_{f∈C} w_f(λ) / Σ_{f∈C} a_f, the mean of u = w / a_f
      weighted by a_f. Then Σ_{f∈C} a_f mw1_C(λ) = Σ_{f∈C} w_f(λ) at every pixel: the
      estimator weights summed over the pairs of any two classes are exact at every
      separation (up to the pairs of a forest with itself);
    - numerators: M_C[i, k] = Σ_{f∈C} w_f(i) w_f(k) / Σ_{f∈C} a_f², the mean of u_i u_k
      weighted by a_f². The leading-term numerators depend on the weights of each forest
      only through w_i w_k S_f[i, k]; with M_C in place of w_i w_k they are exact for the
      second moments of the class at every separation: masks (1 - p for pixels in one
      mask, (1 - p)² far apart), forest ends (M_C = 0 for pixel pairs that no member
      contains) and the spread of the weight shapes.

    The representative forest of C covers the grid pixels where a member has data
    (mw1_C > 0). Weighting the means by a_f and a_f² (the weights of the forests in the
    estimator weights and the numerators) matters: unweighted means overweight the faint
    forests, whose weight shapes are the most extreme.

    Parameters
    ----------
    forests : sequence of Forest
    grid : PixelGrid
    weight_model : WeightModel
        Provides the amplitudes a_f and the present-pixel mean mw (for the summary).
    labels : ndarray of int
        Class of every forest.
    n_class : int
    comm : mpi4py communicator, optional
        The forests are accumulated in shares over the ranks and summed.
    members : ndarray of bool, optional
        Forests accumulated (default all): the 3-forest term uses the central forests of
        the region, whose a_c² factors it sums.
    """

    def __init__(self, forests, grid, weight_model, labels, n_class, comm=None, members=None):
        self.grid = grid
        rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
        amplitudes = np.asarray(weight_model.amplitudes, dtype=float)
        labels = np.asarray(labels, dtype=int)
        n_forest = len(forests)
        first = np.full(n_forest, -1)
        last = np.full(n_forest, -1)
        for i, forest in enumerate(forests):
            index = grid.index(forest.log_lambda[forest.weight > 0])
            if len(index) and amplitudes[i] > 0:
                first[i], last[i] = index.min(), index.max()
        used = first >= 0
        if members is not None:
            used &= np.asarray(members, dtype=bool)
        n_grid = int(last.max()) + 1
        # span of every class on the grid, to store its moment matrix compactly
        self.span_first = np.zeros(n_class, dtype=int)
        span_last = np.zeros(n_class, dtype=int)
        for label in range(n_class):
            members = used & (labels == label)
            if members.any():
                self.span_first[label] = first[members].min()
                span_last[label] = last[members].max()
        sum1 = np.zeros((n_class, n_grid))
        norm1 = np.zeros(n_class)
        norm2 = np.zeros(n_class)
        moments = [np.zeros((span_last[c] - self.span_first[c] + 1,) * 2)
                   for c in range(n_class)]
        for i in np.flatnonzero(used)[rank::size]:
            forest, label = forests[i], labels[i]
            mask = forest.weight > 0
            index = grid.index(forest.log_lambda[mask])
            weight = forest.weight[mask]
            dense = np.zeros(last[i] - first[i] + 1)
            counts = np.zeros(len(dense))
            np.add.at(dense, index - first[i], weight)
            np.add.at(counts, index - first[i], 1.0)
            # several pixels of the forest on one grid pixel: their mean
            dense[counts > 1] /= counts[counts > 1]
            sum1[label, first[i]:last[i] + 1] += dense
            offset = first[i] - self.span_first[label]
            moments[label][offset:offset + len(dense), offset:offset + len(dense)] += (
                np.outer(dense, dense))
            norm1[label] += amplitudes[i]
            norm2[label] += amplitudes[i] ** 2
        if comm is not None:
            from mpi4py import MPI

            for array in [sum1, norm1, norm2] + moments:
                comm.Allreduce(MPI.IN_PLACE, array, op=MPI.SUM)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.mean_linear = np.where(norm1[:, None] > 0, sum1 / norm1[:, None], 0.0)
        self.moments = [m / norm2[c] if norm2[c] > 0 else m for c, m in enumerate(moments)]
        self.norm1 = norm1
        self.norm2 = norm2
        self._present_mean = weight_model

    def pixels(self, label):
        """Grid indices of the representative pixels of a class (mw1_C > 0) (ndarray)."""
        return np.flatnonzero(self.mean_linear[label] > 0)

    def linear(self, label, index):
        """mw1_C at grid indices (ndarray)."""
        return self.mean_linear[label, index]

    def moment(self, label, index):
        """M_C[i, k] for the grid indices i, k in ``index`` (ndarray, shape (n, n))."""
        local = np.asarray(index) - self.span_first[label]
        return self.moments[label][np.ix_(local, local)]

    def summary(self):
        """<mw1_C / mw> over the representative pixels weighted by Σ a_f, and the quadratic
        excess Σ a_f² M_C[i, i] / Σ a_f² mw1_C(i)² (tuple of float)."""
        index = np.arange(self.mean_linear.shape[1])
        log_lambda = self.grid.log_lambda(self.grid.origin + self.grid.step * index)
        present = self._present_mean.shape(log_lambda)
        num1 = den1 = num2 = den2 = 0.0
        for label in range(len(self.norm1)):
            pix = self.pixels(label)
            num1 += self.norm1[label] * self.mean_linear[label, pix].sum()
            den1 += self.norm1[label] * present[pix].sum()
            num2 += self.norm2[label] * np.trace(self.moment(label, pix))
            den2 += self.norm2[label] * (self.mean_linear[label, pix] ** 2).sum()
        return float(num1 / den1), float(num2 / den2)


# --------------------------------------------------------------------------------------
# Forest classes
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ForestClass:
    """Representative forest of a class, on the common grid.

    Parameters
    ----------
    first, last : int
        Common-grid indices of the first and last pixel.
    masked_fraction : float
        Fraction of the pixels between first and last, outside the common mask,
        removed by the central gap.
    order : int
        Continuum-projection order.
    members : int
        Number of catalogue forests in the class.
    """

    first: int
    last: int
    masked_fraction: float
    order: int
    members: int


class ForestClasses:
    """Classification of the forests by wavelength range, masked fraction and order.

    Parameters
    ----------
    forests : sequence of Forest
    orders : sequence of int
        Continuum-projection order of every forest.
    grid : PixelGrid
    lambda_class_step : float, default=60.0
        Bin width in Angstrom of the first and last wavelength of the forests, used when
        ``z_class_step`` is None or a forest has no ``z_qso``.
    z_class_step : float or None, default=0.1
        Bin width of the background-quasar redshift. The wavelength-range class is then
        the z_qso bin (the representative first and last pixels are the means of the
        members).
    mask_fraction_edges : sequence of float or None
        Edges of the masked-fraction classes (first 0, last 1). ``(0, 1)`` is a single
        class: every representative forest has a gap of the catalogue-mean masked
        fraction. None: no gap.
    common_mask_threshold : float or None, default=0.5
        Grid pixels missing in more than this fraction of the forests covering them
        form the common observed-frame mask. None: no common mask.

    Notes
    -----
    Mask models (names of the validation tests, see the README):
    V5 ``common_mask_threshold=None, mask_fraction_edges=None``;
    V8 ``mask_fraction_edges=None``; V9 ``mask_fraction_edges=(0, 1)``;
    V6 the defaults.
    """

    def __init__(self, forests, orders, grid, lambda_class_step=60.0, z_class_step=0.1,
                 mask_fraction_edges=DEFAULT_MASK_FRACTION_EDGES, common_mask_threshold=0.5):
        self.grid = grid
        n_forest = len(forests)
        first = np.empty(n_forest, dtype=int)
        last = np.empty(n_forest, dtype=int)
        spans = []
        for i, forest in enumerate(forests):
            index = grid.index(forest.log_lambda[forest.weight > 0])
            first[i], last[i] = index.min(), index.max()
            present = np.zeros(last[i] - first[i] + 1, dtype=bool)
            present[index - first[i]] = True
            spans.append(present)
        n_grid = last.max() + 1

        # Common observed-frame mask
        self.common_mask = np.zeros(n_grid, dtype=bool)
        if common_mask_threshold is not None:
            covered = np.zeros(n_grid)
            missing = np.zeros(n_grid)
            for i, present in enumerate(spans):
                covered[first[i]:last[i] + 1] += 1
                missing[first[i]:last[i] + 1] += ~present
            with np.errstate(invalid="ignore", divide="ignore"):
                self.common_mask = missing / covered > common_mask_threshold

        # Masked fraction outside the common mask, and its classes
        masked_fraction = np.empty(n_forest)
        for i, present in enumerate(spans):
            outside = ~self.common_mask[first[i]:last[i] + 1]
            masked_fraction[i] = np.sum(~present & outside) / max(np.sum(outside), 1)
        self.use_gaps = mask_fraction_edges is not None
        if self.use_gaps:
            edges = np.asarray(mask_fraction_edges, dtype=float)
            if edges[0] != 0 or edges[-1] < 1 or np.any(np.diff(edges) <= 0):
                raise ValueError("Masked-fraction edges must increase from 0 to 1")
            mask_class = np.clip(np.searchsorted(edges, masked_fraction, side="right") - 1,
                                 0, len(edges) - 2)
        else:
            mask_class = np.zeros(n_forest, dtype=int)

        # Wavelength-range classes: z_qso bins, or bins of the first and last wavelength
        z_qso = [f.z_qso for f in forests]
        self.by_redshift = z_class_step is not None and all(z is not None for z in z_qso)
        if self.by_redshift:
            first_bin = np.floor(np.asarray(z_qso, dtype=float) / z_class_step).astype(int)
            last_bin = np.zeros(n_forest, dtype=int)
        else:
            lam_first = 10**grid.log_lambda(grid.origin + grid.step * first)
            lam_last = 10**grid.log_lambda(grid.origin + grid.step * last)
            lam0 = lam_first.min()
            first_bin = np.floor((lam_first - lam0) / lambda_class_step).astype(int)
            last_bin = np.floor((lam_last - lam0) / lambda_class_step).astype(int)
        orders = np.asarray(orders, dtype=int)
        keys = np.stack([first_bin, last_bin, mask_class, orders], axis=1)
        unique, self.labels = np.unique(keys, axis=0, return_inverse=True)
        self.labels = self.labels.ravel()
        self.first = first
        self.last = last
        self.classes = []
        for c in range(len(unique)):
            members = self.labels == c
            self.classes.append(ForestClass(
                int(np.round(first[members].mean())), int(np.round(last[members].mean())),
                float(masked_fraction[members].mean()) if self.use_gaps else 0.0,
                int(unique[c, 3]),
                int(members.sum())))
        self.masked_fraction = masked_fraction

    @property
    def size(self):
        """Number of classes (int)."""
        return len(self.classes)

    def pixels(self, label):
        """Common-grid indices of the representative pixels of a class (ndarray)."""
        cls = self.classes[label]
        index = np.arange(cls.first, cls.last + 1)
        index = index[~self.common_mask[index]]
        n_gap = int(round(cls.masked_fraction * len(index)))
        if n_gap > 0:
            start = (len(index) - n_gap) // 2
            index = np.delete(index, np.arange(start, start + n_gap))
        return index


def _supported(xi1d, log_lambda):
    """Pixels whose Xi1D bin has a measured, positive variance (Boolean ndarray)."""
    bins = np.floor((log_lambda - xi1d.log_lambda_min) / xi1d.delta_log_lambda + 0.5).astype(int)
    ok = (bins >= 0) & (bins < len(xi1d.variance))
    ok[ok] &= (xi1d.variance_pairs[bins[ok]] > 0) & (xi1d.variance[bins[ok]] > 0)
    ok[ok] &= np.isfinite(xi1d.variance[bins[ok]])
    return ok


class RepresentativeForests:
    """Representative forests of the classes and their S blocks, built on demand.

    Parameters
    ----------
    classes : ForestClasses
    weights : WeightModel
    xi1d : Xi1DCovariance
        Xi1D table (its forests are not used); provides the grid and the table.
    distances : callable
        ``distances(z)`` returning the radial and transverse comoving distances (h⁻¹ Mpc).
    lambda_abs : float
        Rest-frame wavelength of the absorber, Angstrom.
    reproject : bool
        Reproject the Xi1D blocks with the representative weights (as ``--reproject``).
    coverage : CoverageShapes, optional
        Mean-coverage model: the representative pixels and estimator weights are those of
        the class mean mw1_C (also used to reproject S) instead of ``classes.pixels`` and
        ``weights.shape``; the S block is multiplied element-wise by the pair moments M_C
        and the numerator weights are 1. The Xi1D correlation is set to 0 at lags without
        measured pairs (longer than any forest; M_C = 0 there).
    """

    def __init__(self, classes, weights, xi1d, distances, lambda_abs, reproject,
                 coverage=None):
        from .xi1d_covariance import Xi1DCovariance

        self.classes = classes
        self.weights = weights
        self.distances = distances
        self.lambda_abs = lambda_abs
        self.reproject = reproject
        self.coverage = coverage
        self._xi1d = xi1d
        self._xi1d_class = Xi1DCovariance
        self._geometry = {}
        self._numerator = {}
        self._grid_index = {}
        self._blocks = {}

    def forest(self, label, ra=0.0, dec=0.0):
        """Representative Forest of a class at (ra, dec), amplitude 1."""
        if label not in self._geometry:
            grid = self.classes.grid
            if self.coverage is None:
                index = self.classes.pixels(label)
            else:
                index = self.coverage.pixels(label)
            log_lambda = grid.log_lambda(grid.origin + grid.step * index)
            supported = _supported(self._xi1d, log_lambda)
            index, log_lambda = index[supported], log_lambda[supported]
            if len(log_lambda) < 2:
                raise ValueError(f"Class {label} has fewer than two supported pixels")
            z = 10**log_lambda / self.lambda_abs - 1
            distance, transverse = self.distances(z)
            if self.coverage is None:
                weight = self.weights.shape(log_lambda)
                self._numerator[label] = weight
            else:
                weight = self.coverage.linear(label, index)
                self._numerator[label] = np.ones(len(index))
                self._grid_index[label] = index
            self._geometry[label] = (np.asarray(distance, float), np.asarray(transverse, float),
                                     weight, log_lambda)
        distance, transverse, weight, log_lambda = self._geometry[label]
        return Forest(-1 - label, ra, dec, distance, transverse, weight, log_lambda)

    def numerator_weight(self, label):
        """Numerator weights of the representative forest of a class (ndarray)."""
        self.forest(label)
        return self._numerator[label]

    def block(self, label):
        """S block of the representative forest of a class (ndarray)."""
        if label not in self._blocks:
            forest = self.forest(label)
            xi = self._xi1d
            correlation, correlation_pairs = xi.correlation, xi.correlation_pairs
            if self.coverage is not None:
                # lags longer than any forest (pairs of the class union never in one
                # forest, M_C = 0): correlation 0
                unmeasured = ~(np.asarray(correlation_pairs) > 0)
                correlation = np.where(unmeasured, 0.0, correlation)
                correlation_pairs = np.where(unmeasured, 1.0, correlation_pairs)
            provider = self._xi1d_class(
                [forest], xi.log_lambda_min, xi.delta_log_lambda, xi.variance, correlation,
                xi.variance_pairs, correlation_pairs, input_projected=xi.input_projected,
                reproject=self.reproject,
                projection_orders=[self.classes.classes[label].order] if self.reproject else None,
                cache_size=0)
            block = provider(0, 0)
            if self.coverage is not None:
                block = block * self.coverage.moment(label, self._grid_index[label])
            self._blocks[label] = block
        return self._blocks[label]


# --------------------------------------------------------------------------------------
# Pair histogram and covariance
# --------------------------------------------------------------------------------------
def _angles(forest, ra, dec):
    """Great-circle angles between one forest and arrays of positions (radians)."""
    haversine = (np.sin((forest.dec - dec) / 2) ** 2
                 + np.cos(forest.dec) * np.cos(dec) * np.sin((forest.ra - ra) / 2) ** 2)
    return 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def pair_histogram(forests, labels, amplitudes, theta_grid, neighbours, n_class,
                   pair_rule="picca_ra", assigned=None, comm=None, log=None, chunk=2000,
                   second=None):
    """Histogram of the forest pairs in (θ bin, class, class) cells.

    Parameters
    ----------
    forests : sequence of Forest
    labels : ndarray of int
        Class of every forest.
    amplitudes : ndarray of float
        Factor u1_f of every forest in n1 = Σ u1_f u1_g: the weight amplitude a_f, times
        the kept fraction r_f with ``kept_fraction``.
    theta_grid : ThetaGrid
    neighbours : SkyNeighbours
    n_class : int
    pair_rule : {"picca_ra", "index"}
    assigned : ndarray of bool, optional
        Forests whose pairs are counted (as first forest); default all.
    comm : mpi4py communicator, optional
    log : callable, optional
    chunk : int
        Forests between two compressions of the local histogram.
    second : ndarray of float, optional
        Factor u2_f of every forest in n2 = Σ u2_f u2_g; default ``amplitudes**2``
        (a_f² r_f with ``kept_fraction``).

    Returns
    -------
    cells : ndarray of int64
        Cell keys (θ bin x n_class + class_f) x n_class + class_g, class_f <= class_g,
        sorted, identical on every rank.
    n1, n2 : ndarray of float
        Σ u1_f u1_g and Σ u2_f u2_g over the pairs of each cell.
    n_pairs : int
        Number of candidate pairs inside the θ grid.
    """
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)
    ra = np.array([f.ra for f in forests])
    dec = np.array([f.dec for f in forests])
    if assigned is None:
        assigned = np.ones(len(forests), dtype=bool)
    if second is None:
        second = np.asarray(amplitudes, dtype=float) ** 2
    keys, s1, s2 = [np.empty(0, np.int64)], [np.empty(0)], [np.empty(0)]
    local_pairs = 0
    start = time.perf_counter()

    def compress(keys, s1, s2):
        k = np.concatenate(keys)
        u, inverse = np.unique(k, return_inverse=True)
        return ([u], [np.bincount(inverse, np.concatenate(s1), len(u))],
                [np.bincount(inverse, np.concatenate(s2), len(u))])

    owned = np.flatnonzero(assigned)[rank::size]
    for n, first in enumerate(owned):
        partners = forest_partners(forests, neighbours, first, pair_rule, ra)
        if len(partners) == 0:
            continue
        theta_bin = theta_grid.index(_angles(forests[first], ra[partners], dec[partners]))
        inside = theta_bin >= 0
        partners, theta_bin = partners[inside], theta_bin[inside]
        local_pairs += len(partners)
        c1 = np.minimum(labels[first], labels[partners])
        c2 = np.maximum(labels[first], labels[partners])
        keys.append((theta_bin.astype(np.int64) * n_class + c1) * n_class + c2)
        s1.append(amplitudes[first] * amplitudes[partners])
        s2.append(second[first] * second[partners])
        if (n + 1) % chunk == 0:
            keys, s1, s2 = compress(keys, s1, s2)
            if log is not None:
                log(f"pair histogram: {n + 1}/{len(owned)} forests, "
                    f"{time.perf_counter() - start:.0f} s")
    keys, s1, s2 = compress(keys, s1, s2)
    keys, s1, s2 = keys[0], s1[0], s2[0]

    if comm is not None:
        gathered = comm.allgather((keys, s1, s2, local_pairs))
        keys, s1, s2 = compress([g[0] for g in gathered], [g[1] for g in gathered],
                                [g[2] for g in gathered])
        keys, s1, s2 = keys[0], s1[0], s2[0]
        local_pairs = sum(g[3] for g in gathered)
    return keys, s1, s2, int(local_pairs)


def factorized_auto_covariance(forests, orders, xi1d, binning, distances, lambda_abs, *,
                               neighbours, reproject=True, theta_grid=None,
                               lambda_class_step=60.0, z_class_step=0.1,
                               mask_fraction_edges=None,
                               common_mask_threshold=0.5, kept_fraction=True,
                               weight_amplitude="linear", mean_coverage=False,
                               pair_rule="picca_ra",
                               assigned=None, terms=AUTO_TERMS, comm=None, log=None,
                               log_interval=60.0, three_forest=None, four_forest=None):
    """Factorized leading auto Wick terms (see the module docstring).

    Parameters
    ----------
    forests : sequence of Forest
        Identical ordered catalogue on all ranks.
    orders : sequence of int
        Continuum-projection order of every forest.
    xi1d : Xi1DCovariance
        Xi1D table; only its table and grid are used.
    binning : Binning
        Folded estimator binning.
    distances : callable
        ``distances(z)`` -> (radial, transverse) comoving distances in h⁻¹ Mpc, the
        fiducial cosmology of the forests.
    lambda_abs : float
        Absorber rest-frame wavelength in Angstrom.
    neighbours : SkyNeighbours
        Angular index of ``forests``.
    reproject : bool, default=True
        Reproject the representative Xi1D blocks (as ``--reproject``).
    theta_grid : ThetaGrid, optional
        Default: hybrid grid (0.0025 deg to 0.1 deg, 0.01 deg beyond) up to the largest
        separation allowed by the transverse range.
    lambda_class_step, z_class_step, mask_fraction_edges, common_mask_threshold
        Classes; see :class:`ForestClasses`. ``mask_fraction_edges`` (gap classes, for
        example :data:`DEFAULT_MASK_FRACTION_EDGES`) requires ``kept_fraction=False``.
    kept_fraction : bool, default=True
        Masks as per-forest factors instead of gaps (requires ``mask_fraction_edges``
        None): the representative forests are complete (apart from the common mask) and
        the pairs are weighted with the kept fraction r_f = n_f / n_rep, the pixel count
        of the forest over that of its representative, as n1 = Σ a_f a_g r_f r_g and
        n2 = Σ a_f² a_g² r_f r_g. To first order the leading terms and the weights scale
        as the number of pixel pairs, n_f n_g, so this matches both whatever the
        correlation between masks and weight amplitudes; a single gap per class cannot.
    weight_amplitude : {"linear", "least-squares"}, default="linear"
        Per-forest amplitude a_f of the weight model, see :class:`WeightModel`. Also used
        by the 3- and 4-forest terms.
    mean_coverage : bool, default=False
        Mean-coverage mask model (requires ``kept_fraction=False`` and no gap classes; no
        common mask; also for TSX, see :mod:`picca.wick.factorized_three_forest`):
        the representative forest of each class has estimator
        weights mw1_C(λ), the mean of w / a_f over the members of the class on the full
        grid (missing pixels and pixels beyond the forest ends as zero weights), and in
        the numerators the class pair moments M_C[i, k] of w / a_f in place of w_i w_k
        (see :class:`CoverageShapes`). n1 = Σ a_f a_g and n2 = Σ a_f² a_g².
    pair_rule : {"picca_ra", "index"}
        Unique-pair rule, see :func:`picca.wick.leading_terms.auto_correlation.forest_partners`.
    assigned : ndarray of bool, optional
        Forests whose pairs are accumulated (region); default all.
    terms : sequence of str
        Subset of T1-T3, and ``TSX`` for the 3-forest term (requires ``three_forest``).
        Without T1-T3 only the weights of the cells are computed.
    comm : mpi4py communicator, optional
    log : callable, optional
        ``log(message)`` on rank 0.
    log_interval : float
        Seconds between progress messages of the kernel loop.
    three_forest : dict, optional
        Options of the 3-forest term: ``xi`` (:class:`MeasuredXi`, required) and the
        keyword arguments of
        :func:`picca.wick.factorized_three_forest.factorized_three_forest_numerator`
        (``z_class_step``, ``theta_grid``, ``ring_step``, ``phi_resolution``).
    four_forest : dict, optional
        Options of the ξ x ξ term ``TXX``: ``xi`` (:class:`MeasuredXi`, required),
        ``z_step`` (pair-redshift slices, default 0.05), ``nside`` (HEALPix map of the
        effective solid angle, default 16) and the keyword arguments of
        :func:`picca.wick.factorized_four_forest.four_forest_numerator` (``grid_step``,
        ``sub_step``, ``phi_resolution``).

    Returns
    -------
    result : dict
        ``terms``, ``covariance``, ``weights`` and ``valid_bins`` as
        :func:`picca.wick.auto_covariance`, and ``diagnostics`` (dict).
    """
    with_three = "TSX" in terms
    if with_three and three_forest is None:
        raise ValueError("The TSX term needs the three_forest options (measured ξ)")
    with_four = "TXX" in terms
    if with_four and four_forest is None:
        raise ValueError("The TXX term needs the four_forest options (measured ξ)")
    leading = [term for term in terms if term not in ("TSX", "TXX")]
    selected = select_terms(leading, AUTO_TERMS) if leading else []
    rank, size = (0, 1) if comm is None else (comm.rank, comm.size)

    def say(message):
        if log is not None and rank == 0:
            log(message)

    if kept_fraction and mask_fraction_edges is not None:
        raise ValueError("gap classes (mask_fraction_edges) require kept_fraction=False")
    if mean_coverage:
        if kept_fraction or mask_fraction_edges is not None:
            raise ValueError("mean_coverage requires kept_fraction=False and no gap classes")
    if mean_coverage:
        common_mask_threshold = None
    grid = PixelGrid.from_forests(forests)
    weight_model = WeightModel(forests, grid, weight_amplitude)
    classes = ForestClasses(forests, orders, grid, lambda_class_step, z_class_step,
                            mask_fraction_edges, common_mask_threshold)
    coverage = None
    if mean_coverage:
        coverage = CoverageShapes(forests, grid, weight_model, classes.labels, classes.size,
                                  comm=comm)
        representatives = RepresentativeForests(classes, weight_model, xi1d, distances,
                                                lambda_abs, reproject, coverage=coverage)
    else:
        representatives = RepresentativeForests(classes, weight_model, xi1d, distances,
                                                lambda_abs, reproject)
    n_rep = np.array([len(representatives.forest(c).weight) for c in range(classes.size)],
                     dtype=float)
    first_factor = weight_model.amplitudes
    second_factor = weight_model.amplitudes**2
    kept = np.ones(len(forests))
    if kept_fraction:
        n_forest = np.array([np.sum(f.weight > 0) for f in forests], dtype=float)
        kept = n_forest / n_rep[classes.labels]
        first_factor = first_factor * kept
        second_factor = second_factor * kept
    say(f"pixel grid: {'log' if grid.logarithmic else 'linear'}, step {grid.step:.4g}; "
        f"weight model residual rms {weight_model.residual_rms(forests):.3f}; "
        f"{classes.size} classes (by {'z_qso' if classes.by_redshift else 'wavelength'}); "
        f"common mask {classes.common_mask.sum()} grid pixels; "
        f"mean masked fraction {classes.masked_fraction.mean():.3f}"
        + (f"; kept fraction mean {kept.mean():.3f}, 5-95% {np.percentile(kept, 5):.3f}-"
           f"{np.percentile(kept, 95):.3f}" if kept_fraction else ""))
    if mean_coverage:
        mean_coverage_ratio, quadratic_excess = coverage.summary()
        say(f"mean coverage (class means, zero padded): <mw1_C / mw> {mean_coverage_ratio:.4f}, "
            f"quadratic excess <M_C[i,i]> / <mw1_C²> {quadratic_excess:.4f}")

    if theta_grid is None:
        transverse_min = min(float(f.transverse_distance.min()) for f in forests)
        theta_max = 2 * np.arcsin(min(1.0, binning.transverse_edges[-1] / (2 * transverse_min)))
        theta_grid = ThetaGrid.hybrid(theta_max)

    cells, n1, n2, n_pairs = pair_histogram(
        forests, classes.labels, first_factor, theta_grid, neighbours,
        classes.size, pair_rule=pair_rule, assigned=assigned, comm=comm,
        log=say if log is not None else None, second=second_factor)
    say(f"pair histogram: {n_pairs} candidate pairs in {len(cells)} cells "
        f"({theta_grid.size} θ bins)")

    theta_bin, rest = np.divmod(cells, classes.size * classes.size)
    label_f, label_g = np.divmod(rest, classes.size)
    cost = n_rep[label_f] * n_rep[label_g] * np.minimum(n_rep[label_f], n_rep[label_g])
    owner = longest_processing_time(cost, size)

    numerators = {term: np.zeros((binning.size, binning.size)) for term in selected}
    weights = np.zeros(binning.size)
    if with_four:
        from .factorized_four_forest import RedshiftSlices

        four_options = dict(four_forest)
        z_pixels = [10 ** f.log_lambda / lambda_abs - 1 for f in forests]
        slices = RedshiftSlices(min(z.min() for z in z_pixels),
                                max(z.max() for z in z_pixels),
                                four_options.pop("z_step", 0.05))
        slice_weights = np.zeros((binning.size, slices.size))
    centres = theta_grid.centres
    mine = np.flatnonzero(owner == rank)
    start = last_log = time.perf_counter()
    for n, cell in enumerate(mine):
        first = representatives.forest(label_f[cell])
        second = representatives.forest(label_g[cell], dec=centres[theta_bin[cell]])
        bins = pair_bins(first, second, binning)
        pair_weights = first.weight[:, None] * second.weight[None, :]
        bins = np.where(pair_weights > 0, bins, -1)
        valid = bins >= 0
        if not np.any(valid):
            continue
        weights += n1[cell] * np.bincount(bins[valid], weights=pair_weights[valid],
                                          minlength=binning.size)
        if with_four:
            z_pair = 0.5 * (10 ** first.log_lambda[:, None]
                            + 10 ** second.log_lambda[None, :]) / lambda_abs - 1
            index = bins[valid] * slices.size + slices.index(z_pair[valid])
            slice_weights += n1[cell] * np.bincount(
                index, weights=pair_weights[valid],
                minlength=slice_weights.size).reshape(slice_weights.shape)
        if not selected:
            continue
        if mean_coverage:
            numerator_weights = (representatives.numerator_weight(label_f[cell])[:, None]
                                 * representatives.numerator_weight(label_g[cell])[None, :])
        else:
            numerator_weights = pair_weights
        active, kernel = pair_leading_terms(bins, numerator_weights,
                                            representatives.block(label_f[cell]),
                                            representatives.block(label_g[cell]))
        block = np.ix_(active, active)
        for term in selected:
            numerators[term][block] += n2[cell] * kernel[term]
        now = time.perf_counter()
        if rank == 0 and log is not None and now - last_log > log_interval:
            log(f"kernels: rank 0 {n + 1}/{len(mine)} cells, {now - start:.0f} s")
            last_log = now

    if comm is not None:
        from mpi4py import MPI

        comm.Allreduce(MPI.IN_PLACE, weights, op=MPI.SUM)
        if with_four:
            comm.Allreduce(MPI.IN_PLACE, slice_weights, op=MPI.SUM)
    three_diagnostics = None
    if with_three:
        from .factorized_three_forest import factorized_three_forest_numerator

        options = dict(three_forest)
        xi = options.pop("xi")
        numerators["TSX"], three_diagnostics = factorized_three_forest_numerator(
            forests, orders, xi1d, xi, binning, distances, lambda_abs,
            neighbours=neighbours, grid=grid, weight_model=weight_model,
            reproject=reproject, lambda_class_step=lambda_class_step,
            common_mask_threshold=common_mask_threshold, kept_fraction=kept_fraction,
            mean_coverage=mean_coverage, assigned=assigned, comm=comm, log=log, log_interval=log_interval, **options)
    four_diagnostics = None
    if with_four:
        from .factorized_four_forest import effective_solid_angle, four_forest_numerator

        xi = four_options.pop("xi")
        omega = effective_solid_angle(forests, four_options.pop("nside", 16), assigned)
        numerator = np.zeros((binning.size, binning.size))
        if rank == 0:  # the numerators are summed over ranks
            numerator, four_diagnostics = four_forest_numerator(
                xi, binning, slice_weights, slices, distances, omega,
                log=say if log is not None else None, **four_options)
        if comm is not None:
            four_diagnostics = comm.bcast(four_diagnostics, root=0)
        numerators["TXX"] = numerator
    result = normalize_numerators(numerators, weights, comm)
    result["diagnostics"] = {"three_forest": three_diagnostics,
        "four_forest": four_diagnostics,
        "n_classes": classes.size,
        "n_cells": len(cells),
        "n_theta": theta_grid.size,
        "n_pairs": n_pairs,
        "weight_residual_rms": weight_model.residual_rms(forests),
        "mean_masked_fraction": float(classes.masked_fraction.mean()),
        "common_mask_pixels": int(classes.common_mask.sum()),
        "kept_fraction": bool(kept_fraction),
        "weight_amplitude": weight_amplitude,
        "mean_coverage": bool(mean_coverage),
        "coverage_summary": coverage.summary() if mean_coverage else None,
        "mean_kept_fraction": float(kept.mean()),
    }
    return result
