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

`PixelGridCovariance` (`picca.wick.pixel_covariance`) builds it from a pixel-grid table:

    S_f[i, j] = sqrt(V[n_i] V[n_j]) R[|n_i − n_j|],

with n the index of the pixel on the common grid of the deltas (linear 2.4 Å for DESI rebinned
by 3), V the variance per grid pixel and R the correlation per pixel lag, measured on the deltas
with the estimator weights (`--z-evol`): Σ w w S equals Σ w w δδ at every lag, summed over the
forests. Without `--xi1d`, `picca_wick_leading.py` and `picca_wick_factorized.py` measure it on
the deltas they read and write it to `<out>-cf1d-pixel.fits`; `picca_wick_cf1d_pixel.py`
measures it separately (same reader options), for example once on the survey for runs restricted
with `--region-pixels`, which would otherwise measure it on their own deltas only.

`picca_cf1d` tables are not accepted. Their log-wavelength bins alias the pixel lags of
linear-λ deltas (one pixel lag falls in bin lag 1 or 2 depending on λ): on nevis-v0 the lag-1
covariance was ~13% low, the 2-forest terms ~7% low and the factorized total variance 0.94 of
the sub-sampling, against 1.01 with the pixel-grid table.

**Limitations of a survey-averaged table, measured with the earlier picca_cf1d table against a
per-forest pixel-covariance model on a subset of forests.** This is a survey-averaged approximation, not the covariance of an individual forest:
- it is wrong by factors of 2 to 30 for noisy forests (the median per-bin estimator variance is
  still 0.82–1.08 of the model; the inverse-weight diagonal 1/w gives 1.8–3.1);
- most blocks are indefinite (6 of 8 tested), and the weighted aggregate has a minimum eigenvalue
  of −0.17;
- the blocks violate the continuum-projection constraints of individual forests.

With the picca_cf1d tables, the per-forest reprojection P_f S_f P_fᵀ removed these negative
modes; it has been removed with them. The pixel-grid table is measured on projected deltas,
so the continuum projection is in it on average, and the blocks are used as measured.

## Package layout

| Module | Content |
|---|---|
| `estimator_geometry` | `Binning`, `Forest`, `Quasar`, `SkyNeighbours`, pixel-pair bins, cross designs |
| `continuum_projection` | `projection_matrix`: weighted projector of the continuum modes (order 0 or 1) |
| `pixel_pair_kernels` | numba kernels of the pair geometry and the exact contractions |
| `exact_covariance` | `auto_covariance`, `cross_covariance`: exact terms on small patches; reference of the tests |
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
srun -n 64 picca_wick_leading.py --in-dir deltas/ --xi1d cf1d_pixel.fits \
    --rebin-factor 3 --rp-max 200 --rt-max 200 --np 50 --nt 50 --out wick_cf.fits

# Cross-correlation covariance (binning options as picca_xcf)
srun -n 32 picca_wick_leading.py --in-dir deltas/ --drq catalogue.fits --mode desi \
    --xi1d cf1d_pixel.fits --rebin-factor 3 --memory-limit-mb 12000 --out wick_xcf.fits

# Use it as the covariance of an exported correlation
picca_export.py --data cf.fits.gz --dmat dmat.fits.gz --cov wick_cf.fits --out cf_exp.fits.gz
```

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

The headers record the options, the rebin factor and the same-forest table file and its
SHA-256. Only per-correlation covariances are written. The auto–cross block of a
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
   a_f = Σ w / Σ mw, which keeps the sum of the weights of every forest.
2. **Forest classes.** Each forest is replaced by the representative forest of its class:
   z_qso bin (`--z-class-step`, default 0.1) and continuum-projection order. Forests
   without `z_qso` are classed by first and last wavelength (`--lambda-class-step`,
   default 60 Å).
3. **Mean coverage.** Within each class C, every member is padded to the full grid with
   zero weights (masked pixels, pixels removed from the delta file with zero weight,
   pixels beyond its ends). The representative covers the pixels where a member has data.
   - Estimator weights: mw1_C = Σ_{f∈C} w_f / Σ_{f∈C} a_f (mean of w / a_f weighted by
     a_f). Then Σ_{f∈C} a_f mw1_C(λ) = Σ_{f∈C} w_f(λ) at every pixel.
   - Numerators: they depend on the weights of each forest only through
     w_i w_k S_f[i, k] (all of T1, T2, T3). The representative uses the class pair moments
     M_C[i, k] = Σ_{f∈C} w_f(i) w_f(k) / Σ_{f∈C} a_f² in place of w_i w_k (S block times
     M_C, unit numerator weights): exact for the second moments of the class, masks
     (1 − p within one mask, (1 − p)² far apart), forest ends (M_C = 0 for pairs no
     member contains) and spread of the weight shapes included. The correlation is set to
     0 at lags longer than any forest.

   Means weighted by a_f and a_f² matter: unweighted means overweight the faint forests,
   whose weight shapes are the most extreme (pixel 800: level 1.44). The S blocks are the
   pixel-grid blocks of the representative, not reprojected: it spans the union of its
   members, and its own projection would leave part of each forest's mean δ.
4. **Angles.** Each pair is moved to the centre of its θ bin. The grid is hybrid: steps of
   0.0025° up to 0.1° (`--theta-fine-step`, `--theta-fine-max`), 0.01° beyond
   (`--theta-step`). The fine steps matter only for the smallest transverse bin.

The leading terms scale as a_f² a_g² (numerator) and a_f a_g (weights). The pair loop
becomes a histogram of n1 = Σ a_f a_g and n2 = Σ a_f² a_g² in the cells:

    C_AB = Σ_cells n2 K_AB / (W_A W_B),    W_A = Σ_cells n1 w_A,

where K and w are the kernel and the weights of the two representative forests at the
bin centre. The header records <mw1_C / mw> (`COVMW1`) and <M_C[i, i]> / <mw1_C²>
(`COVQEXC`).

### Validation

DESI DR3 matterhorn-v2, HEALPix pixel 800 (884 forests in the pixel, 15,588 with partners,
9.4 × 10⁵ forest pairs), rebin 3, 50 × 50 bins of 4 h⁻¹ Mpc, against the exact leading-term
covariance of the same pixel (`picca_wick_leading.py`) with the same survey pixel-grid table:
level (median ratio of the diagonals) 0.975, weights WE 1.012, diagonal 0.986–1.009 (5–95%),
generalized eigenvalues 0.95–1.04 (1–99%, min 0.86), rms Δρ 0.0001. WE is 1.2% high on a
single pixel only: its forests have higher weights than the class means of the whole region
(sample variance of one pixel; the class means are exact for the full survey), and WE enters
the covariance squared. The remaining offset is the variation of w / mw within the forests,
which a common shape cannot follow (Cauchy-Schwarz).

Full nevis-v0 survey, all terms, against the sub-sampling covariance: median variance ratio
1.007 (5–95% 0.934–1.084), flat in r∥ and r⊥ (0.94 in the first r⊥ bin).

Earlier models (removed): a common observed-frame mask with complete representatives and
per-forest kept-pixel fractions (pixel 800: level 0.959–0.977), central gaps per
masked-fraction class (0.962), least-squares amplitudes a_f = Σ w mw / Σ mw² (2.6% lower
level), reprojected blocks (50–60 generalized eigenvalues of 1.2–1.8 with mean coverage),
and the picca_cf1d table (full survey 0.938).

Class width (pixel 800, kernel time on 128 ranks): z_qso classes of 0.1 give 25 classes
and 60,548 cells (64 s), 0.05 gives 48 and 155,192 (129 s) for a 0.8% higher level, 0.2
degrades the level, the weights and the eigenvalue tails.

### Cost

One kernel per populated cell, at about the cost of one forest pair. For a single pixel
the cells hold a few pairs each (pixel 800: 16 pairs per cell with the default classes). On
one 128-rank node, pixel 800 took about 2 min of kernels, against 16 rank-hours for the
exact terms. For the full survey (about 10⁹ pairs) the number of cells saturates at
(θ bins) × (class pairs): about 10⁵ cells with the default classes.

```bash
srun -n 128 -c 2 picca_wick_factorized.py --in-dir deltas/ \
    --rebin-factor 3 --rp-max 200 --rt-max 200 --np 50 --nt 50 --nforest 2 \
    --out wick_cf_factorized.fits
```

`--nforest` selects the Wick terms by number of distinct forests: 2 (T1 T2 T3, this
section), 3 (TSX) and 4 (TXX), default `2,3,4`; 3 and 4 need the measured 2D
correlation `--xi2d` (sections below).

The output has the format of `picca_wick_leading.py` (HDUs `COV` and `TERMS`). The header
records the factorization options and diagnostics (classes, cells, pairs, weight-model
residual, mean coverage). `WE` is the factorized estimate of the estimator weights.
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
- **central forest**: representative of its class (z_qso classes of
  `--three-z-class-step`, default 0.2), with the mean coverage of the 2-forest terms: it
  enters only through w_i w_k S̃_c[i, k], so the representative covers the union of its
  class with the pair moments M_C[i, k] = Σ_{c∈C} w_c(i) w_c(k) / Σ_{c∈C} a_c² in the S
  block (unit weights), over the central forests counted (`--region-pixels`);
- **neighbours**: only their angle to c is kept, in θ bins α, β (default: 0.0025° up to
  0.1°, then `--three-theta-step` 0.02°). With a coverage independent of the angle, every
  neighbour is replaced by a mean line with weights Σ_a w_a(λ) / Σ_a a_a over all forests,
  zero for missing pixels, which keeps the neighbour weight sums;
- **azimuth**: the angle between a and b around c is uniform, so ξ is averaged over the
  azimuth: X_αβ[j,l] = ⟨ξ(|d_j − d_l|, s (D_j + D_l)/2)⟩_φ (1 + z_jl)^γ, with
  s² = θ_α² + θ_β² − 2 θ_α θ_β cos φ, from a table of ring–ring averages
  (`--ring-step`, `--phi-resolution`).

Then N_AB = Σ_C Σ_{α,β} Q_C(α,β) K_AB(C,α,β), with
Q_C(α,β) = Σ_{c∈C} a_c² [h_c(α) h_c(β) − δ_αβ Σ_{a∈α} a_a²], h_c(α) = Σ_{a∈α} a_a
(the a = b pairs removed exactly), and the kernel
K_AB = Σ H^α_A[i,j] (S̃_C M_C)[i,k] H^β_B[k,l] X_αβ[j,l], H^α_A[i,j] = 1_A(i,j;θ_α) m_j
with m the mean-line weights,
once per cell (C, α ≤ β). The cos(s/2) factor of r∥ between the two neighbours is omitted
(less than 5 × 10⁻⁴ for s < 3.5°).

For identical forests with common masks and ξ(r∥) only, this is exact.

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

`py/picca/tests/wick/` (36 test functions, about 1.5 min):
- exact terms against brute-force quartet sums and Gaussian realizations;
- sparse kernels and drivers against the exact covariance;
- per-pixel weights against `picca_cf` / `picca_xcf`;
- the command-line tool end to end, including the `picca_export --cov` round trip;
- the pixel-grid same-forest table: measurement (lag sums), blocks, file format, the
  measurement by the drivers and the rejection of picca_cf1d tables;
- the factorized terms against the exact terms for classes of identically shaped and
  masked forests, the class mean coverage and pair moments, the weight model and the
  classes; the 3- and 4-forest kernels against direct sums.

`test_run_leading_terms.py` initializes MPI through the driver: on a NERSC login node, run
it on a compute node, or with mpi4py disabled
(`python -c "import sys; sys.modules['mpi4py'] = None; import pytest; pytest.main([...])"`).
