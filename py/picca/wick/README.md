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
`Xi1DCovariance` builds it from a `picca_cf1d` table:

    S_f[i, j] = sqrt(V[b_i] V[b_j]) R[|b_i − b_j|],

where V and R are the measured one-dimensional variance and normalized correlation.

Requirements:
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
| `catalogues` | `forests_from_deltas`, `quasars_from_objects`, `projection_orders`, `sky_order` |
| `leading_terms/` | sparse pair kernels, `ForestCovarianceCache` (S_f built once, in memory or on disk), serial/MPI auto and cross drivers |
| `mpi_utils` | fail-fast collectives, cost-balanced work split, reductions |
| `run_leading_terms` | command-line entry point `picca_wick_leading.py` |

`mpi4py` is optional and is not a picca dependency. Without it, or with a single process, the
drivers run serially.

## Usage

```bash
# Xi1D of the same deltas (rebin 3, projected), with bins finer than the pixel spacing
picca_cf1d.py --in-dir deltas/ --out xi1d.fits.gz --rebin-factor 3 --dll 1.625e-4

# Auto-correlation covariance (binning options as picca_cf)
srun -n 64 picca_wick_leading.py --in-dir deltas/ --xi1d xi1d.fits.gz --reproject \
    --rebin-factor 3 --rp-max 200 --rt-max 200 --np 50 --nt 50 --out wick_cf.fits

# Cross-correlation covariance (binning options as picca_xcf)
srun -n 32 picca_wick_leading.py --in-dir deltas/ --drq catalogue.fits --mode desi \
    --xi1d xi1d.fits.gz --reproject --rebin-factor 3 --memory-limit-mb 12000 --out wick_xcf.fits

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

## Tests

`py/picca/tests/wick/`:
- exact terms against brute-force quartet sums, trace and linear identities, and Gaussian
  realizations;
- sparse kernels and drivers against the exact covariance;
- per-pixel weights against `picca_cf` / `picca_xcf`;
- the command-line tool end to end, including the `picca_export --cov` round trip.
