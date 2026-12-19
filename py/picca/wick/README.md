# `picca.wick`: leading-term Wick covariance

Analytical covariance of the Lyα forest auto-correlation and of the Lyα–quasar cross-correlation,
for the picca estimators. The calculation uses Wick's theorem for a Gaussian delta field and keeps
the **leading (same-forest) terms**.

> **Status: development and validation tool, not a production covariance.**
> The leading terms are the full Gaussian covariance only for independent forests. Correlations
> between forests (the interforest terms) also contribute, and they are not in this package. On a
> DR1 pilot pixel, σ(α∥) was 45% and σ(α⊥) 21% larger with the interforest terms than with the
> leading terms alone. Use this package to test and develop the covariance model. Do not use it
> directly for BAO or full-shape fits.

## Estimators and terms

The auto-correlation in bin A is

    ξ_A = Σ_{(i,j)∈A} w_i w_j δ_i δ_j / W_A,       W_A = Σ_{(i,j)∈A} w_i w_j,

over pixel pairs from different forests. The cross-correlation, at a fixed quasar catalogue, is

    ξ_A = Σ_{(i,q)∈A} w_i w_q δ_i / W_A.

Both estimators use the picca weights, separations and binning:
- folded |r∥| for the auto-correlation;
- signed r∥ = r_forest − r_quasar for the cross-correlation;
- parallel-major bin index.

The leading terms keep only the same-forest pixel covariance S_f. For the auto-correlation, the two
covariance factors join the pixels of one measured forest pair (f, g):

| Term | Auto (pixel pairs (i, j) and (k, l) of the forest pair f, g) |
|---|---|
| T1 | same pixel pair: S_f[i,i] S_g[j,j] |
| T2 | one pixel shared, the other different |
| T3 | both pixels different: S_f[i,k] S_g[j,l] |

For the cross-correlation, pixels i, j of forest f are paired with quasars q, r:

| Term | Cross |
|---|---|
| T1 | same quasar, same pixel |
| T2 | same quasar, different pixels |
| T3 | different quasars, same pixel |
| T4 | different quasars, different pixels |

C = T1 + T2 + T3 (auto) or T1 + … + T4 (cross). Pairs of a forest with its own background quasar
are excluded, as in `picca_xcf`.

## Same-forest covariance

The covariance routines take a callable `covariance(f, f) -> S_f`. S_f is the covariance of the
analysis pixels of forest f, including the noise and the continuum projection.

**Default: pixel-grid table** (`PixelGridCovariance`, `picca.wick.pixel_covariance`):

    S_f[i, j] = sqrt(V[n_i] V[n_j]) R[|n_i − n_j|],

with n the index of the pixel on the common grid of the deltas (linear 2.4 Å for DESI rebinned
by 3), V the variance per grid pixel and R the correlation per pixel lag, measured on the deltas
with the estimator weights (`--z-evol`): Σ w w S equals Σ w w δδ at every lag, summed over the
forests. Without `--xi1d`, `picca_wick_leading.py` and `picca_wick_factorized.py` measure it on
the deltas they read and write it to `<out>-cf1d-pixel.fits`; `picca_wick_cf1d_pixel.py`
measures it separately (same reader options), for example once on the survey for runs restricted
with `--region-pixels`, which would otherwise measure it on their own deltas only.

**picca_cf1d table** (`Xi1DCovariance`, `--xi1d` with a `picca_cf1d` output):

    S_f[i, j] = sqrt(V[b_i] V[b_j]) R[|b_i − b_j|],

with b the log-wavelength bin. With linear-λ pixels (DESI), one pixel lag falls in bin lags 1
or 2 depending on λ: on nevis-v0 the lag-1 covariance is ~13% low, the 2-forest terms ~7% low,
and the factorized total variance 0.94 of the sub-sampling (1.01 with the pixel-grid table).

Requirements of the picca_cf1d table:
- Compute the table from the same deltas, with the same rebin factor and projection.
- Use a log-wavelength bin `--dll` no larger than the pixel spacing. Two pixels of one forest in
  the same Xi1D bin are rejected. For DESI deltas rebinned by 3, the runs used
  `--dll 1.625e-4` (3 × 5.42e-5).

**Limitations, measured against a per-forest pixel-covariance model on a subset of forests.** This
is a survey-averaged approximation, not the covariance of an individual forest:
- it is wrong by factors of 2 to 30 for noisy forests (the median per-bin estimator variance is
  still 0.82–1.08 of the model; the inverse-weight diagonal 1/w gives 1.8–3.1);
- most blocks are indefinite (6 of 8 tested), and the weighted aggregate has a minimum eigenvalue
  of −0.17;
- the blocks violate the continuum-projection constraints of individual forests.

`reproject=True` (`--reproject`) applies each forest's own projection, P_f S_f P_fᵀ. On the tested
subset this removed the negative modes. That is not a proof that the blocks are correct.

The indefinite blocks propagate to the estimator covariance. On one DR2 Loa pixel at production
binning (Xi1D blocks without reprojection), the cross covariance had λ_min/λ_max = −0.10 (3
negative eigenvalues out of 5000), while the auto covariance was positive definite
(λ_min/λ_max = 5.8 × 10⁻⁴). With `--reproject`, the cross covariance became positive definite
(λ_min/λ_max = 7.9 × 10⁻⁴). The variances fell by 2% (median ratio 0.981, 5–95% range
0.973–0.992), and the median correlation between bins adjacent in r∥ fell from 0.169 to 0.151.

## Package layout

| Module | Content |
|---|---|
| `estimator_geometry` | `Binning`, `Forest`, `Quasar`, `SkyNeighbours`, pixel-pair bins, cross designs |
| `continuum_projection` | `projection_matrix`: weighted projector of the continuum modes (order 0 or 1) |
| `pixel_pair_kernels` | numba kernels of the pair geometry and the exact contractions |
| `exact_covariance` | `auto_covariance`, `cross_covariance`: exact terms on small patches; reference of the tests |
| `xi1d_covariance` | `Xi1DCovariance` |
| `pixel_covariance` | `PixelGridCovariance`, `measure_pixel_grid_covariance`, `same_forest_table` |
| `catalogues` | `forests_from_deltas`, `quasars_from_objects`, `projection_orders`, `sky_order` |
| `leading_terms/` | sparse pair kernels, `ForestCovarianceCache` (S_f built once, in memory or on disk), serial/MPI auto and cross drivers |
| `mpi_utils` | fail-fast collectives, cost-balanced work split, reductions |
| `run_leading_terms` | command-line entry point `picca_wick_leading.py` |
| `factorized_auto` | factorized leading auto terms: weight model, forest classes, θ grid, pair histogram |
| `factorized_three_forest` | factorized 3-forest (S × ξ) term: measured ξ, azimuthal average, neighbour moments, kernel, brute-force reference |
| `factorized_four_forest` | factorized ξ × ξ (4-forest) term: FFT self-convolution of ξ, bin average, effective solid angle |
| `run_factorized` | command-line entry point `picca_wick_factorized.py` |

`mpi4py` is optional and is not a picca dependency. Without it, or with a single process, the
drivers run serially.

## Usage

```bash
# Same-forest table: measured by the drivers without --xi1d, or separately
picca_wick_cf1d_pixel.py --in-dir deltas/ --rebin-factor 3 --out cf1d_pixel.fits

# Auto-correlation covariance (binning options as picca_cf)
srun -n 64 picca_wick_leading.py --in-dir deltas/ --xi1d cf1d_pixel.fits --reproject \
    --rebin-factor 3 --rp-max 200 --rt-max 200 --np 50 --nt 50 --out wick_cf.fits

# Cross-correlation covariance (binning options as picca_xcf)
srun -n 32 picca_wick_leading.py --in-dir deltas/ --drq catalogue.fits --mode desi \
    --xi1d cf1d_pixel.fits --reproject --rebin-factor 3 --memory-limit-mb 12000 --out wick_xcf.fits

# Use it as the covariance of an exported correlation
picca_export.py --data cf.fits.gz --dmat dmat.fits.gz --cov wick_cf.fits --out cf_exp.fits.gz
```

**Use `--reproject`.** The measured deltas of each forest are projected with that forest's
own weights, so the true pixel covariance has no power along its continuum modes. The
survey-averaged Xi1D blocks do not satisfy this, and without reprojection the covariance can be
indefinite (see *Same-forest covariance*). Reprojection leaves blocks that already satisfy the
constraint unchanged. It does not correct the other limitations of the Xi1D approximation. The
default is off, for reproducibility with earlier results; the tool prints a warning when it is off.

The reader, cosmology and weight options are those of `picca_cf` / `picca_xcf`. Some of their
options are not reproduced: pair redshift cuts, redshift-error cuts, r–μ binning, unfolded
auto-correlations, two-absorber correlations and catalogue shuffles.

Other options:
- `--region-pixels` accumulates the pairs stored in a set of HEALPix pixels; the other forests are
  partners only.
- `--cache DIR` keeps the S_f blocks on disk for reuse.
- `--per-pixel-output DIR` writes the per-pixel weights w_s and numerators N_s.
  Γ^ss = N_s / (W Wᵀ) sums over pixels to `CO`.

Output file:
- HDU 1 `COV`: `CO` (n_bin × n_bin; read by `picca_export --cov` and Vega `[data]
  covariance-file`), `WE` and `VALID`. Empty bins have zero rows and columns.
- HDU 2 `TERMS`: the separate terms.

The headers record the options, the rebin factor, the Xi1D file and its SHA-256, and whether the
blocks were reprojected. Only per-correlation covariances are written. The auto–cross block of a
joint covariance is not computed.

## Resources

Every rank holds dense n_bin × n_bin arrays. For the cross-correlation these are four term
accumulators and a contraction workspace of the same size, plus the per-pixel numerators with
`--per-pixel-output`. Every rank also holds its own copy of the forest and quasar catalogues.
Measured on DR2 Loa (one HEALPix pixel and its partners, 18 297 forests, 2.8 million quasars,
rebin 3):

| Run | Bins | Ranks | Wall time | Memory |
|---|---|---|---|---|
| Auto, 200 h⁻¹ Mpc | 50 × 50 | 128 (one node) | 10 min (8.9 × 10⁵ forest pairs, 0.1 s each) | fits |
| Cross, 200 h⁻¹ Mpc | 100 × 50 | 128 | — | exceeds the 512 GB node |
| Cross, 200 h⁻¹ Mpc | 100 × 50 | 32, `--memory-limit-mb 12000` | 7 min (forest loop 37 s) | peak 155 GB per node |

For the cross-correlation at 5000 bins, allow about 3–5 GB per rank and use fewer ranks than
cores. `--memory-limit-mb` bounds the anonymous memory of each rank (the memory-mapped S_f cache
is excluded) and stops the run cleanly if it is exceeded.

## Factorized auto-correlation covariance

`picca_wick_factorized.py` (module `factorized_auto`) computes the same leading auto terms
without a loop over forest pairs. It approximates each forest so that the contribution of a
forest pair depends only on the angle θ between the two forests and on the classes of the
two forests. The covariance then needs one leading-term kernel per populated
(θ bin, class, class) cell instead of one per forest pair. Development tool, like the rest
of this package.

### Approximations

1. **Weights.** w_i ≈ a_f mw(λ_i): a weight shape mw(λ), common to all forests (the mean
   weight of all forest pixels at each wavelength), times a per-forest amplitude
   a_f = Σ w / Σ mw (`--weight-amplitude linear`, default), which keeps the sum of the
   weights of every forest.
2. **Forest classes.** Each forest is replaced by the representative forest of its class:
   z_qso bin (`--z-class-step`, default 0.1), mask class and continuum-projection order.
   The representative first and last pixels are the means of the class members, on the
   common pixel grid. Forests without `z_qso` are classed by first and last wavelength
   (`--lambda-class-step`, default 60 Å). The S blocks are the Xi1D blocks of the
   representative forests, as measured on projected deltas (default), or reprojected with
   the representative's projection (`--reproject`).
3. **Angles.** Each pair is moved to the centre of its θ bin. The grid is hybrid: steps of
   0.0025° up to 0.1° (`--theta-fine-step`, `--theta-fine-max`), 0.01° beyond
   (`--theta-step`). The fine steps matter only for the smallest transverse bin.

The leading terms scale as a_f² a_g² (numerator) and a_f a_g (weights). The pair loop
becomes a histogram of n1 = Σ a_f a_g and n2 = Σ a_f² a_g² in the cells:

    C_AB = Σ_cells n2 K_AB / (W_A W_B),    W_A = Σ_cells n1 w_A,

where K and w are the kernel and the weights of the two representative forests at the
bin centre.

### Masks

Masked pixels (DLAs, BALs, bad pixels) change the number of pixel pairs, so they change
the covariance level. In every model, grid pixels missing in more than half of the forests
that cover them (`--common-mask-threshold`) form a common observed-frame mask, removed
from all representative forests. `--mask-model` selects how the other masks are handled:

| Model | Options | Representative forests | Classes |
|---|---|---|---|
| kept fraction | `--mask-model kept-fraction` | complete; each pair weighted by r_f r_g, r_f = n_f / n_rep | z_qso |
| gap classes | `--mask-model gaps` | one central gap of the class-mean masked fraction (`--mask-fraction-edges`) | z_qso × masked fraction |
| single gap | `--mask-model gaps --mask-fraction-edges 0 1` | one central gap of the mean masked fraction | z_qso |
| common mask only | `--mask-model common-only` | complete | z_qso |
| mean coverage (default) | `--mask-model mean-coverage` | all pixels of the class members, no common mask; estimator weights mw1_C(λ) and pair moments M_C[i, k] in the numerators, class means with zeros for missing pixels | z_qso |

To first order the leading terms and the weights scale as the number of pixel pairs
n_f n_g, so the kept fraction enters as one more per-forest factor:
n1 = Σ a_f a_g r_f r_g and n2 = Σ a_f² a_g² r_f r_g. This matches the weights and the
numerator at once. A single gap cannot match both when the masks are correlated with the
weight amplitudes, which is the case in the DESI data: forests more than 12% masked have
amplitudes 30% higher than forests less than 2% masked.

Mean coverage (test, 2-forest terms only): within each class C, every member is padded to
the full grid with zero weights (masked pixels, pixels removed from the delta file with
zero weight, pixels beyond its ends). The representative forest covers the pixels where a
member has data.

- Estimator weights: mw1_C = Σ_{f∈C} w_f / Σ_{f∈C} a_f (mean of u = w / a_f weighted by
  a_f). Then Σ_{f∈C} a_f mw1_C(λ) = Σ_{f∈C} w_f(λ) at every pixel: the estimator weights
  summed over the pairs of any two classes are exact at every separation.
- Numerators: they depend on the weights of each forest only through w_i w_k S_f[i, k]
  (all of T1, T2, T3). The representative uses the class pair moments
  M_C[i, k] = Σ_{f∈C} w_f(i) w_f(k) / Σ_{f∈C} a_f² in place of w_i w_k (S block times
  M_C, unit numerator weights): exact for the second moments of the class at every
  separation, masks (1 − p within one mask, (1 − p)² far apart), forest ends (M_C = 0 for
  pairs no member contains) and spread of the weight shapes included. The Xi1D
  correlation is set to 0 at lags longer than any forest (no measured pairs; M_C = 0).

Means weighted by a_f and a_f² matter: unweighted means overweight the faint forests,
whose weight shapes are the most extreme (pixel 800: level 1.44). Remaining
approximations: the classes and the θ grid, and with `--reproject` the continuum projection
of the representative (over the class union) instead of each forest's. This is why the
default is no reprojection: the representative spans the union of its members, longer than
any of them, and its projection leaves part of each forest's mean δ (pixel 800 with
`--reproject`: 50–60 generalized eigenvalues of 1.2–1.8, constant along r∥). The 3-forest
term TSX uses the same model (see below). The header records
<mw1_C / mw> (`COVMW1`) and <M_C[i, i]> / <mw1_C²> (`COVQEXC`).

### Validation

DESI DR3 matterhorn-v2, HEALPix pixel 800 (884 forests in the pixel, 15,588 with
partners, 9.4 × 10⁵ forest pairs), rebin 3, 50 × 50 bins of 4 h⁻¹ Mpc, `--reproject`. The
reference is the exact leading-term covariance of the same pixel (`picca_wick_leading.py`).
The level is the median ratio of the diagonals; the other columns are relative to it.
Mask models, with z_qso classes of 0.05:

| Mask model | Classes | Cells | Level | Weights WE | Diagonal, 5–95% | Gen. eigenvalues, 1–99% |
|---|---|---|---|---|---|---|
| kept fraction | 48 | 155,192 | 0.959 | 1.004 | 0.979–1.014 | 0.92–1.10 |
| gap classes | 315 | 463,914 | 0.962 | 0.992 | 0.978–1.012 | 0.91–1.06 |
| single gap | 48 | 155,192 | 0.928 | 1.037 | 0.975–1.014 | 0.91–1.07 |

In all models the rms difference of the correlation coefficients is ≤ 0.001.

Mean coverage and reprojection (linear amplitudes, z_qso classes of 0.1), each against the
exact terms with the same Xi1D treatment:

| Model | Xi1D blocks | Level | Weights WE | First r⊥ / r∥ bin | Gen. eigenvalues, min / 1–99% / max | rms Δρ |
|---|---|---|---|---|---|---|
| kept fraction | `--reproject` | 0.977 | 0.995 | 1.00 / 0.94 | 0.90 / 0.92–1.10 / 1.13 | 0.0009 |
| mean coverage | `--reproject` | 0.997 | 1.012 | 0.95 / 0.97 | 0.92 / 0.94–1.54 / 1.77 | 0.0012 |
| kept fraction | as measured | 0.965 | 0.995 | 1.01 / 0.93 | 0.57 / 0.86–1.05 / 1.18 | 0.0006 |
| **mean coverage (default)** | as measured | 0.970 | 1.012 | 0.96 / 0.96 | 0.80 / 0.95–1.04 / 1.06 | 0.0001 |

WE is 1.2% high for mean coverage on a single pixel only: its forests cover 92.6% of the
grid, against 93.5% for the class means of the whole region (the class means are exact for
the full survey); WE enters the covariance squared, so about 2.4% of the level. The exact
terms themselves change with the reprojection: without it, the level is 1.034 and some
modes (each forest's mean δ) up to 1.97 times higher.
The tables of this section use the earlier least-squares amplitude a_f = Σ w mw / Σ mw²;
the linear amplitude adds 2.6% to the level (next table).

Class width, kept fraction (`--z-class-step`; kernel time on 128 ranks):

| z_qso step | Classes | Cells | Kernels | Level | Weights WE | Diagonal, 5–95% | Gen. eigenvalues, 1–99% (min) |
|---|---|---|---|---|---|---|---|
| 0.05 | 48 | 155,192 | 129 s | 0.959 | 1.004 | 0.979–1.014 | 0.92–1.10 (0.91) |
| 0.1 (default) | 25 | 60,548 | 64 s | 0.951 | 1.007 | 0.977–1.017 | 0.92–1.10 (0.90) |
| 0.2 | 13 | 20,578 | 28 s | 0.937 | 1.017 | 0.963–1.017 | 0.90–1.11 (0.85) |

0.1 halves the kernel time for a 0.8% change of level; at 0.2 the level, the weights
(5% at the 95th percentile) and the eigenvalue tails degrade.

Weight amplitude (`--weight-amplitude`, kept fraction):

| a_f | z_qso step | Level | Weights WE (5–95%) | Diagonal, 5–95% | Gen. eigenvalues, 1–99% |
|---|---|---|---|---|---|
| least squares | 0.1 | 0.951 | 1.007 (0.995–1.022) | 0.977–1.017 | 0.92–1.10 |
| linear (default) | 0.1 | 0.977 | 0.995 (0.985–1.011) | 0.979–1.014 | 0.92–1.10 |
| least squares | 0.05 | 0.959 | 1.004 (0.995–1.016) | 0.979–1.014 | 0.92–1.10 |
| linear | 0.05 | 0.985 | 0.993 (0.985–1.004) | 0.980–1.012 | 0.92–1.10 |

The covariance is quadratic in the weights of each forest (w_i w_k S_f[i,k]) and the
estimator weights are linear in them. The least-squares a_f biases Σ w of a forest, which
enters W_A twice; the linear a_f keeps it. The remaining level offset, −2.3% (−1.5% with
classes of 0.05), is the variation of w / mw within the forests, which a common shape
cannot follow (Cauchy-Schwarz): the weight shape depends on the signal-to-noise of the
forest (steep for faint forests, whose weights follow the noise; flat for bright ones,
limited by the LSS variance) and on the rest-frame wavelength (higher weights near Lyα).
Tests on 20,000 sampled pairs of the same pixel show that the classes and the θ grid
contribute < 1.5% to the level, and replacing the per-forest weights by mw(λ) alone
(no a_f) halves the covariance. Averaging the masked pixels into mw as zero weights,
instead of the kept fraction, would lower the level to about 0.85: a mask removes runs of
pixels of one forest, so it enters the numerator as 1 − p, not (1 − p)².

### Cost

One kernel per populated cell, at about the cost of one forest pair. For a single pixel
the cells hold a few pairs each (pixel 800: 16 pairs per cell with the default classes). On one 128-rank node, pixel 800
took about 1 min of kernels with the defaults, 2 min with z_qso classes of 0.05 and 4 min
with gap classes, against 16 rank-hours for the exact terms. For the full survey (about
10⁹ pairs) the number of cells saturates at (θ bins) × (class pairs): about 10⁵ cells with
the default classes, 4 × 10⁵ with z_qso classes of 0.05 and about 10⁷ with gap classes.

```bash
srun -n 128 -c 2 picca_wick_factorized.py --in-dir deltas/ \
    --rebin-factor 3 --rp-max 200 --rt-max 200 --np 50 --nt 50 --nforest 2 \
    --out wick_cf_factorized.fits
```

`--nforest` selects the Wick terms by number of distinct forests: 2 (T1 T2 T3, this
section), 3 (TSX) and 4 (TXX), default `2,3,4`; 3 and 4 need the measured 2D
correlation `--xi2d` (sections below).

The output has the format of `picca_wick_leading.py` (HDUs `COV` and `TERMS`). The header
records the factorization options (`MASKMOD`: mask model) and diagnostics (classes, cells, pairs, weight-model
residual, mean masked fraction). `WE` is the factorized estimate of the estimator weights.
Only the auto-correlation is implemented, without per-pixel output.

## Factorized 3-forest term (S × ξ)

Two forest pairs that share exactly one forest c, {c, a} and {c, b} with a ≠ b, contribute
through the same-forest covariance of c and the cross-forest correlation ξ between a and b:

    T_SX[A,B] = 1/(W_A W_B) Σ_c Σ_{a≠b} Σ_{i,k∈c} Σ_{j∈a} Σ_{l∈b} 1_A(i,j) 1_B(k,l) w_i w_k w_j w_l S̃_c[i,k] ξ(r_j − r_l)

The other Wick pairing of the same configuration, ξ(i,l) ξ(j,k), is a ξ × ξ term and goes
with the 4-forest term. ξ is the measured correlation (`cf_exp.fits.gz` of the same
deltas: correlation of projected deltas of different forests), scaled per bin by
(1 + z)^γ (`--xi-gamma`, default 3.8), linearly interpolated and zero beyond its range.
The term is linear in ξ, so the noise of the measurement adds scatter but no bias.

Factorization (`factorized_three_forest`):
- **central forest**: representative of its class, z_qso classes of
  `--three-z-class-step` (default 0.2), weights a_c mw(λ), kept fraction r_c;
- **neighbours**: only their angle to c is kept, in θ bins α, β (default: 0.0025° up to
  0.1°, then `--three-theta-step` 0.02°). With a coverage independent of the angle, every
  neighbour is replaced by a mean line with weights mw(λ) q(λ), where
  q(λ) = Σ_a a_a v_a(λ) / Σ_a a_a is the amplitude-weighted fraction of forests with a
  valid pixel at λ (forest ends and masks);
- **azimuth**: the angle between a and b around c is uniform, so ξ is averaged over the
  azimuth: X_αβ[j,l] = ⟨ξ(|d_j − d_l|, s (D_j + D_l)/2)⟩_φ (1 + z_jl)^γ, with
  s² = θ_α² + θ_β² − 2 θ_α θ_β cos φ, from a table of ring–ring averages
  (`--ring-step`, `--phi-resolution`).

Then N_AB = Σ_C Σ_{α,β} Q_C(α,β) K_AB(C,α,β), with
Q_C(α,β) = Σ_{c∈C} a_c² r_c [h_c(α) h_c(β) − δ_αβ Σ_{a∈α} a_a²], h_c(α) = Σ_{a∈α} a_a
(the a = b pairs removed exactly), and the kernel
K_AB = Σ H^α_A[i,j] S̃_C[i,k] H^β_B[k,l] X_αβ[j,l], H^α_A[i,j] = 1_A(i,j;θ_α) mw_i mw_j q_j,
once per cell (C, α ≤ β). The cos(s/2) factor of r∥ between the two neighbours is omitted
(less than 5 × 10⁻⁴ for s < 3.5°).

Mean coverage (`--mask-model mean-coverage`, default): the central forest enters only
through w_i w_k S̃_c[i, k], as in the 2-forest terms. Its representative covers the union of
its class with the pair moments M_C[i, k] = Σ_{c∈C} w_c(i) w_c(k) / Σ_{c∈C} a_c² in the S
block (unit weights, r_c = 1), over the central forests counted (`--region-pixels`). The
neighbours enter linearly: the mean line has weights Σ_a w_a(λ) / Σ_a a_a over all forests,
zero for missing pixels, in place of mw(λ) q(λ). For identical forests with common masks and
ξ(r∥) only, this is exact (without reprojection); the kept fraction is not.

Tests: the kernel against a naive four-index sum; the factorization is exact (to the
omitted cos(s/2)) for identical forests with θ at the bin centres and a ξ independent of
r⊥. With r⊥ dependence, small lattices give 0.82–0.89 of the exact term: most of their
forests are at an edge, where the two neighbours tend to be on the same side, closer than
for uniform azimuths. `exact_three_forest_numerator` is the brute-force reference
(real geometry and azimuths) for validation on data.

Cost: one kernel per cell, about 0.25 s on one core (central representative of 234 pixels,
mean line window of 363 pixels); about 2.6 × 10⁵ cells with the defaults, about 18
rank-hours for the full survey (estimate). The kernel stage needs no forest catalogue.

```bash
srun -n 128 -c 2 picca_wick_factorized.py ... --nforest 2,3 --xi2d cf_exp.fits.gz
```

`--nforest 3` alone computes only the 3-forest term (and the weights, which are cheap).

## Factorized ξ × ξ term (4-forest)

`TXX` is the covariance term without a same-forest factor,
1/(W_A W_B) Σ_{(i,j)∈A} Σ_{(k,l)∈B} w_i w_j w_k w_l [ξ_ik ξ_jl + ξ_il ξ_jk]: four distinct
forests, plus the ξ × ξ pairing of the 2- and 3-forest configurations.

Continuum approximation (`factorized_four_forest`): every forest is the mean line at a
random transverse position, so the weighted pixel density is smooth and locally constant
over the kernel range (twice the ξ range). Then

    T_XX[A, B] = G_AB Σ_z dW_A(z) dW_B(z) (1 + z)^(2γ) / dV_eff(z) / (W_A W_B),
    G_AB = 2 <Z(s − t)>_{s∈A, t∈B},   Z(d) = ∫ d³u ξ0(u) ξ0(u + d),

- Z: 3D FFT of ξ0 = ξ / (1 + z)^γ (same measured ξ and γ as TSX), 4 h⁻¹ Mpc cells.
- G: bin average on 2 h⁻¹ Mpc sub-cells (r∥ both signs, r⊥ weighted ∝ r⊥, uniform
  relative azimuth); 2500 × 2500 bins in about 1 s.
- dW_A(z): estimator weights by pair-redshift slice (0.05), accumulated in the weight loop
  of the 2-forest cells. dV_eff = Ω_eff D_M² Δχ with Ω_eff = ΔΩ (Σ m²)² / Σ m⁴, m the
  nside-16 HEALPix map of forest weights.
- Neglected: pixels on lines (the same-line part, about ∫ξ² along a line, is also in TSX),
  quasar clustering, footprint edges within the kernel range, redshift dependence of the
  shape of ξ.

Tests: Z against the Gaussian result (< 1%), G against Monte Carlo bin averages (< 3%),
the full formula against the sum over distinct quadruples of Poisson points in a periodic
box (6 seeds: mean ratio 1.00–1.05, ±5–10% per seed), single-slice driver identity.

On nevis-v0 (pixel-1190 region, scaled to the full survey with the 2-forest ratio), in
units of the sub-sampling variance: 2-forest 0.82, 3-forest 0.074 (r⊥ < 40), ξ × ξ 0.019;
sum 0.91. The sum matches the sub-sampling correlation of neighbouring r⊥ bins (Δr∥ = 0,
Δr⊥ = 4: 0.084–0.095 vs 0.103; Δr⊥ = 8–32: within 0.005), and beyond Δr⊥ ≈ 50 the
ξ × ξ term alone matches the sub-sampling covariance.

Cost: the weight loop over the 2-forest cells (no kernel) plus about 2 s; run it alone
with `--nforest 4`, or with the other terms at no extra kernel cost.

    picca_wick_factorized.py ... --nforest 2,3,4 --xi2d cf_exp.fits.gz

Options: `--four-z-step`, `--four-nside`, `--four-grid-step`, `--four-sub-step`,
`--four-phi-resolution`.

## Tests

`py/picca/tests/wick/`:
- exact terms against brute-force quartet sums, trace and linear identities, and Gaussian
  realizations;
- sparse kernels and drivers against the exact covariance;
- per-pixel weights against `picca_cf` / `picca_xcf`;
- the command-line tool end to end, including the `picca_export --cov` round trip;
- the factorized terms against the exact terms for catalogues of representative forests
  (with and without masks), the θ grid, the weight model, the mask models and the pair
  histogram.

`test_mpi_utils.py` and `test_run_leading_terms.py` initialize MPI: on NERSC, run them on
a compute node (for example `srun -n 1 python -m pytest ...`), not on a login node.
