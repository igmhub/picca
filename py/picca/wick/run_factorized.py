"""Factorized leading-term Wick covariance of the Lyα auto-correlation.

Entry point ``picca_wick_factorized.py``. Same reader, binning, cosmology and output
format as ``picca_wick_leading.py`` (auto-correlation only), but the pair loop is
replaced by a histogram of the forest pairs in (θ, class, class) cells and one
leading-term kernel per cell; see :mod:`picca.wick.factorized_auto` for the method and
its validation. Approximations: per-forest weights a_f mw(λ), representative forests per
class (wavelength range, masked fraction, projection order), θ at the cell centre.
Same-forest covariance: the ``--xi1d`` table, by default measured on the deltas read on
the pixel grid (:mod:`picca.wick.pixel_covariance`) and written to <out>-cf1d-pixel.fits.

Output FITS file: as ``picca_wick_leading.py`` (HDU ``COV`` with ``CO``, ``WE``,
``VALID``; HDU ``TERMS``), with the factorization options and diagnostics in the header.
``WE`` is the factorized estimate of the estimator weights.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from picca import constants, io

from .estimator_geometry import Binning, SkyNeighbours
from .factorized_auto import DEFAULT_MASK_FRACTION_EDGES, ThetaGrid, factorized_auto_covariance
from .mpi_utils import run_or_abort
from .run_leading_terms import file_sha256, read_catalogues, write_covariance
from .pixel_covariance import same_forest_provider


NFOREST_TERMS = {2: ("T1", "T2", "T3"), 3: ("TSX",), 4: ("TXX",)}
"""Wick terms computed for each number of distinct forests (``--nforest``)."""


def parse_nforest(value):
    """Parse ``--nforest``: comma-separated numbers of forests among 2, 3, 4 (sorted tuple)."""
    try:
        numbers = {int(item) for item in value.split(",") if item.strip()}
    except ValueError:
        numbers = None
    if not numbers or not numbers <= set(NFOREST_TERMS):
        raise argparse.ArgumentTypeError(
            f"expected a comma-separated list among 2,3,4, got {value!r}")
    return tuple(sorted(numbers))


def parse_arguments(cmdargs=None):
    """Parse the command-line options (argparse.Namespace)."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--out", type=Path, required=True, help="Output FITS file")
    parser.add_argument("--in-dir", required=True, help="Directory of delta files")
    parser.add_argument("--in-attributes", default=None,
                        help="Delta attributes file (continuum order), as picca_cf")
    parser.add_argument("--xi1d", type=Path, default=None,
                        help="Same-forest covariance table: picca_wick_cf1d_pixel.py (PIXCOV) "
                             "or picca_cf1d (1DCOR) output with the same deltas and rebin "
                             "factor. Default: measured on the deltas read (pixel grid), "
                             "written to <out>-cf1d-pixel.fits")
    parser.add_argument("--reproject", action="store_true",
                        help="Reproject the representative Xi1D blocks with their own "
                             "continuum projection (default: no reprojection, the Xi1D table "
                             "is measured on projected deltas)")

    parser.add_argument("--rp-min", type=float, default=0.0, help="Min r-parallel [h^-1 Mpc]")
    parser.add_argument("--rp-max", type=float, default=200.0, help="Max r-parallel [h^-1 Mpc]")
    parser.add_argument("--rt-max", type=float, default=200.0,
                        help="Max r-transverse [h^-1 Mpc]")
    parser.add_argument("--np", type=int, default=50, help="Number of r-parallel bins")
    parser.add_argument("--nt", type=int, default=50, help="Number of r-transverse bins")

    parser.add_argument("--lambda-abs", default="LYA", help="Absorber of the deltas")
    parser.add_argument("--z-ref", type=float, default=2.25, help="Reference redshift")
    parser.add_argument("--z-evol", "--z-evol-del", dest="z_evol", type=float, default=2.9,
                        help="Redshift-evolution exponent of the delta weights")
    parser.add_argument("--z-min-sources", type=float, default=0.0,
                        help="Min redshift of the forest background quasars")
    parser.add_argument("--z-max-sources", type=float, default=10.0,
                        help="Max redshift of the forest background quasars")
    parser.add_argument("--fid-Om", type=float, default=0.315, help="Fiducial Omega_m")
    parser.add_argument("--fid-Or", type=float, default=0.0, help="Fiducial Omega_r")
    parser.add_argument("--fid-Ok", type=float, default=0.0, help="Fiducial Omega_k")
    parser.add_argument("--fid-wl", type=float, default=-1.0, help="Fiducial w")
    parser.add_argument("--no-project", action="store_true",
                        help="Do not project the deltas (must match the Xi1D table)")
    parser.add_argument("--rebin-factor", type=int, default=None,
                        help="Rebin factor of the deltas (must match the Xi1D table)")
    parser.add_argument("--nside", type=int, default=16, help="HEALPix nside of the pixels")
    parser.add_argument("--nspec", type=int, default=None, help="Maximum number of spectra")
    parser.add_argument("--nproc", type=int, default=1,
                        help="Processes used by the delta reader (rank 0)")
    parser.add_argument("--pair-rule", choices=("picca_ra", "index"), default="picca_ra",
                        help="Auto pair set (see picca_wick_leading.py)")
    parser.add_argument("--region-pixels", type=int, nargs="+", default=None,
                        help="HEALPix pixels whose pairs are accumulated; default all")

    group = parser.add_argument_group("factorization")
    group.add_argument("--theta-fine-max", type=float, default=0.1,
                       help="End of the fine θ steps [deg]")
    group.add_argument("--theta-fine-step", type=float, default=0.0025,
                       help="Fine θ step [deg]")
    group.add_argument("--theta-step", type=float, default=0.01, help="Coarse θ step [deg]")
    group.add_argument("--lambda-class-step", type=float, default=60.0,
                       help="Bin width of the first and last forest wavelength [A]")
    group.add_argument("--z-class-step", type=float, default=0.1,
                       help="Bin width of the quasar redshift classes (<= 0: classes by "
                            "first and last wavelength)")
    group.add_argument("--mask-model",
                       choices=("kept-fraction", "gaps", "common-only", "mean-coverage"),
                       default="mean-coverage",
                       help="2-forest terms. mean-coverage (default): no common mask, per-class "
                            "mean weights (estimator weights) and pair moments (numerators) "
                            "of w / a_f on the full grid, missing pixels as zero weights; "
                            "kept-fraction: common mask and per-forest kept-pixel fractions on "
                            "complete representative forests; gaps: central gaps per "
                            "masked-fraction class (see --mask-fraction-edges); common-only: "
                            "other masks ignored. The 3-forest term TSX uses the same model "
                            "(gaps: kept-fraction off, no gap classes)")
    group.add_argument("--mask-fraction-edges", type=float, nargs="+",
                       default=list(DEFAULT_MASK_FRACTION_EDGES),
                       help="Edges of the masked-fraction classes of --mask-model gaps "
                            "('0 1': one mean gap per class)")
    group.add_argument("--common-mask-threshold", type=float, default=0.5,
                       help="Missing fraction above which a grid pixel is commonly masked")
    group.add_argument("--weight-amplitude", choices=("linear", "least-squares"),
                       default="linear",
                       help="Per-forest amplitude a_f of the weights w ≈ a_f mw(λ): linear "
                            "(Σw / Σmw, preserves the sum of the weights of every forest), "
                            "or least squares (Σ w mw / Σ mw², the earlier default)")
    group.add_argument("--no-common-mask", action="store_true",
                       help="No common observed-frame mask")
    group = parser.add_argument_group("3-forest (S x ξ) and ξ x ξ terms")
    group.add_argument("--nforest", type=parse_nforest, default="2,3,4",
                       help="Comma-separated numbers of distinct forests of the Wick terms: "
                            "2 (S x S, terms T1 T2 T3), 3 (S x ξ, term TSX), 4 (ξ x ξ, term "
                            "TXX). 3 and 4 need --xi2d. Without 2 the 2-forest kernels are "
                            "skipped (the weights are always computed)")
    group.add_argument("--xi2d", type=Path, default=None,
                       help="Measured 2D auto-correlation (picca_export output, "
                            "cf_exp.fits.gz), for --nforest 3 and 4")
    group.add_argument("--xi-column", default=None,
                       help="Correlation column of --xi2d (default DA, else DA_BLIND)")
    group.add_argument("--xi-gamma", type=float, default=3.8,
                       help="Redshift evolution of ξ: (1 + z)^gamma")
    group.add_argument("--three-z-class-step", type=float, default=0.2,
                       help="z_qso class width of the central forests")
    group.add_argument("--three-theta-fine-max", type=float, default=0.1,
                       help="End of the fine neighbour θ steps [deg]")
    group.add_argument("--three-theta-fine-step", type=float, default=0.0025,
                       help="Fine neighbour θ step [deg]")
    group.add_argument("--three-theta-step", type=float, default=0.02,
                       help="Coarse neighbour θ step [deg]")
    group.add_argument("--ring-step", type=float, default=1.0,
                       help="Tabulation step of the azimuthal ξ average [h^-1 Mpc]")
    group.add_argument("--phi-resolution", type=float, default=0.5,
                       help="Arc length between azimuth nodes [h^-1 Mpc]")
    group.add_argument("--four-z-step", type=float, default=0.05,
                       help="TXX pair-redshift slice width")
    group.add_argument("--four-nside", type=int, default=16,
                       help="TXX HEALPix nside of the effective solid angle")
    group.add_argument("--four-grid-step", type=float, default=4.0,
                       help="TXX FFT cell size of the ξ self-convolution [h^-1 Mpc]")
    group.add_argument("--four-sub-step", type=float, default=2.0,
                       help="TXX sub-cell width of the bin average [h^-1 Mpc]")
    group.add_argument("--four-phi-resolution", type=float, default=2.0,
                       help="TXX arc length between azimuth nodes [h^-1 Mpc]")
    parser.add_argument("--log-interval", type=float, default=60.0,
                        help="Seconds between kernel-loop progress messages")
    args = parser.parse_args(cmdargs)
    # Options read by picca.wick.run_leading_terms.read_catalogues
    args.drq = None
    if args.rp_min < 0:
        raise ValueError("The auto-correlation is folded: --rp-min must be non-negative")
    args.terms = [term for n in args.nforest for term in NFOREST_TERMS[n]]
    if {3, 4} & set(args.nforest) and args.xi2d is None:
        raise ValueError("--nforest 3 and 4 need --xi2d (cf_exp.fits.gz); "
                         "use --nforest 2 for the 2-forest terms only")
    return args


def main(cmdargs=None):
    """Compute the factorized covariance; see the module docstring."""
    args = parse_arguments(cmdargs)
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    except ImportError:
        comm = None
    run_or_abort(compute, comm, args, comm)


def compute(args, comm):
    """Collective part of :func:`main`, run on every MPI rank."""
    rank = 0 if comm is None else comm.rank
    start = time.perf_counter()

    def log(message):
        """Print a time-stamped progress message on rank 0."""
        if rank == 0:
            print(f"[{time.perf_counter() - start:8.1f} s] {message}", flush=True)

    catalogues = read_catalogues(args) if rank == 0 else None
    if comm is not None:
        catalogues = comm.bcast(catalogues, root=0)
    forests, pixels, orders, _, measured = catalogues
    log(f"{len(forests)} forests")
    assigned = None if args.region_pixels is None else np.isin(pixels, args.region_pixels)

    # --xi1d table (PIXCOV or 1DCOR), or the pixel-grid table measured on the deltas read
    if args.xi1d is None and args.region_pixels is not None:
        log("WARNING: no --xi1d: the same-forest table is measured on the deltas read only, "
            "not on the survey")
    xi1d, xi1d_file = same_forest_provider(args, measured, [], write=rank == 0)
    log(f"same-forest table: {xi1d_file} ({type(xi1d).__name__})")

    # Fiducial cosmology and blinding exactly as read_catalogues (and picca_cf).
    blinding = io.read_blinding(args.in_dir, lambda_abs=args.lambda_abs)
    cosmo = constants.Cosmo(Om=args.fid_Om, Or=args.fid_Or, Ok=args.fid_Ok, wl=args.fid_wl,
                            blinding=blinding)

    def distances(z):
        """Radial and transverse comoving distances of the fiducial cosmology."""
        return cosmo.get_r_comov(z), cosmo.get_dist_m(z)

    binning = Binning(np.linspace(args.rp_min, args.rp_max, args.np + 1),
                      np.linspace(0.0, args.rt_max, args.nt + 1), folded=True)
    transverse_min = min(float(f.transverse_distance.min()) for f in forests)
    theta_max = 2 * np.arcsin(min(1.0, args.rt_max / (2 * transverse_min)))
    theta_grid = ThetaGrid.hybrid(theta_max, np.radians(args.theta_fine_max),
                                  np.radians(args.theta_fine_step), np.radians(args.theta_step))
    neighbours = SkyNeighbours(forests, args.rt_max)
    kept_fraction = args.mask_model == "kept-fraction"
    edges = args.mask_fraction_edges if args.mask_model == "gaps" else None
    threshold = None if args.no_common_mask else args.common_mask_threshold
    # mean coverage: no common mask in the 2-forest terms (the threshold is used by TSX)
    mean_coverage = args.mask_model == "mean-coverage"

    three_forest = None
    if "TSX" in args.terms:
        from .factorized_three_forest import MeasuredXi

        three_forest = {
            "xi": MeasuredXi.from_fits(args.xi2d, args.xi_column, args.xi_gamma),
            "z_class_step": args.three_z_class_step if args.three_z_class_step > 0 else None,
            "theta_grid": ThetaGrid.hybrid(theta_max, np.radians(args.three_theta_fine_max),
                                           np.radians(args.three_theta_fine_step),
                                           np.radians(args.three_theta_step)),
            "ring_step": args.ring_step,
            "phi_resolution": args.phi_resolution,
        }
    four_forest = None
    if "TXX" in args.terms:
        from .factorized_three_forest import MeasuredXi

        four_forest = {
            "xi": MeasuredXi.from_fits(args.xi2d, args.xi_column, args.xi_gamma),
            "z_step": args.four_z_step,
            "nside": args.four_nside,
            "grid_step": args.four_grid_step,
            "sub_step": args.four_sub_step,
            "phi_resolution": args.four_phi_resolution,
        }
    result = factorized_auto_covariance(
        forests, orders, xi1d, binning, distances, constants.ABSORBER_IGM[args.lambda_abs],
        neighbours=neighbours, reproject=args.reproject, theta_grid=theta_grid,
        lambda_class_step=args.lambda_class_step,
        z_class_step=args.z_class_step if args.z_class_step > 0 else None,
        mask_fraction_edges=edges,
        common_mask_threshold=threshold, kept_fraction=kept_fraction,
        mean_coverage=mean_coverage,
        weight_amplitude=args.weight_amplitude, pair_rule=args.pair_rule, assigned=assigned, terms=args.terms,
        comm=comm, log=log, log_interval=args.log_interval, three_forest=three_forest,
        four_forest=four_forest)

    if rank == 0:
        diag = result["diagnostics"]
        header = [
            {"name": "CORR", "value": "cf", "comment": "Correlation: cf (auto)"},
            {"name": "TERMS", "value": ",".join(args.terms), "comment": "Wick terms"},
            {"name": "NFWICK", "value": ",".join(map(str, args.nforest)),
             "comment": "Numbers of forests of the Wick terms (--nforest)"},
            {"name": "METHOD", "value": "factorized",
             "comment": "Factorized leading terms (picca.wick.factorized_auto)"},
            {"name": "RPMIN", "value": args.rp_min, "comment": "Min r-parallel [h^-1 Mpc]"},
            {"name": "RPMAX", "value": args.rp_max, "comment": "Max r-parallel [h^-1 Mpc]"},
            {"name": "RTMAX", "value": args.rt_max, "comment": "Max r-transverse [h^-1 Mpc]"},
            {"name": "NP", "value": args.np, "comment": "Number of r-parallel bins"},
            {"name": "NT", "value": args.nt, "comment": "Number of r-transverse bins"},
            {"name": "NSIDE", "value": args.nside, "comment": "HEALPix nside"},
            {"name": "REBIN", "value": -1 if args.rebin_factor is None else args.rebin_factor,
             "comment": "Delta rebin factor (-1: none)"},
            {"name": "PROJ", "value": not args.no_project, "comment": "Projected deltas"},
            {"name": "REPROJ", "value": args.reproject,
             "comment": "Representative Xi1D blocks reprojected"},
            {"name": "XI1D", "value": Path(xi1d_file).name,
             "comment": "Same-forest covariance table"},
            {"name": "XI1DSHA", "value": file_sha256(xi1d_file),
             "comment": "SHA-256 of the Xi1D table"},
            {"name": "PAIRRULE", "value": args.pair_rule, "comment": "Pair set"},
            {"name": "NFOREST", "value": len(forests), "comment": "Number of forests"},
            {"name": "ZREF", "value": args.z_ref, "comment": "Reference redshift"},
            {"name": "ZEVOL", "value": args.z_evol, "comment": "Delta weight evolution"},
            {"name": "OMEGAM", "value": args.fid_Om, "comment": "Fiducial Omega_m"},
            {"name": "OMEGAR", "value": args.fid_Or, "comment": "Fiducial Omega_r"},
            {"name": "OMEGAK", "value": args.fid_Ok, "comment": "Fiducial Omega_k"},
            {"name": "WL", "value": args.fid_wl, "comment": "Fiducial w"},
            {"name": "THFMAX", "value": args.theta_fine_max, "comment": "End of fine theta [deg]"},
            {"name": "THFSTEP", "value": args.theta_fine_step, "comment": "Fine theta step [deg]"},
            {"name": "THSTEP", "value": args.theta_step, "comment": "Coarse theta step [deg]"},
            {"name": "LCLSTEP", "value": args.lambda_class_step,
             "comment": "Wavelength class step [A]"},
            {"name": "ZCLSTEP", "value": args.z_class_step,
             "comment": "z_qso class step (<= 0: wavelength classes)"},
            {"name": "MFEDGES", "value": "none" if edges is None else ",".join(map(str, edges)),
             "comment": "Masked-fraction class edges"},
            {"name": "MASKMOD", "value": args.mask_model, "comment": "Mask model"},
            {"name": "KEPTFRAC", "value": kept_fraction,
             "comment": "Masks as per-forest kept fractions"},
            {"name": "WAMPL", "value": args.weight_amplitude,
             "comment": "Per-forest weight amplitude a_f"},
            {"name": "CMTHRESH", "value": -1 if threshold is None else threshold,
             "comment": "Common-mask threshold (-1: none)"},
            {"name": "NCLASS", "value": diag["n_classes"], "comment": "Forest classes"},
            {"name": "NCELL", "value": diag["n_cells"], "comment": "Populated cells"},
            {"name": "NTHETA", "value": diag["n_theta"], "comment": "Theta bins"},
            {"name": "NPAIR", "value": diag["n_pairs"], "comment": "Candidate forest pairs"},
            {"name": "WRESRMS", "value": diag["weight_residual_rms"],
             "comment": "rms of w / (a_f mw) - 1"},
            {"name": "MASKFRAC", "value": diag["mean_masked_fraction"],
             "comment": "Mean masked fraction"},
        ]
        if diag["coverage_summary"] is not None:
            header += [
                {"name": "COVMW1", "value": diag["coverage_summary"][0],
                 "comment": "Mean coverage <mw1 / mw>"},
                {"name": "COVQEXC", "value": diag["coverage_summary"][1],
                 "comment": "Quadratic excess <M_C[i,i]> / <mw1_C^2>"},
            ]
        if args.xi2d is not None and {3, 4} & set(args.nforest):
            header += [
                {"name": "XIFILE", "value": args.xi2d.name, "comment": "Measured ξ"},
                {"name": "XISHA", "value": file_sha256(args.xi2d), "comment": "SHA-256 of ξ"},
                {"name": "XIGAMMA", "value": args.xi_gamma, "comment": "ξ evolution exponent"},
            ]
        three = diag["three_forest"]
        if three is not None:
            header += [
                {"name": "ZCL3STEP", "value": args.three_z_class_step,
                 "comment": "TSX central z_qso class step"},
                {"name": "TH3FMAX", "value": args.three_theta_fine_max,
                 "comment": "TSX end of fine theta [deg]"},
                {"name": "TH3FSTEP", "value": args.three_theta_fine_step,
                 "comment": "TSX fine theta step [deg]"},
                {"name": "TH3STEP", "value": args.three_theta_step,
                 "comment": "TSX coarse theta step [deg]"},
                {"name": "NCLASS3", "value": three["n_classes"], "comment": "TSX classes"},
                {"name": "NCELL3", "value": three["n_cells"], "comment": "TSX cells"},
                {"name": "NTHETA3", "value": three["n_theta"], "comment": "TSX theta bins"},
                {"name": "NTRIPLE", "value": three["n_triples"],
                 "comment": "TSX ordered neighbour pairs"},
            ]
        four = diag["four_forest"]
        if four is not None:
            header += [
                {"name": "Z4STEP", "value": args.four_z_step, "comment": "TXX z slice width"},
                {"name": "NSIDE4", "value": args.four_nside, "comment": "TXX HEALPix nside"},
                {"name": "OMEGAEFF", "value": four["omega_eff"] * (180 / np.pi) ** 2,
                 "comment": "TXX effective solid angle [deg2]"},
                {"name": "GRID4", "value": args.four_grid_step,
                 "comment": "TXX FFT cell [h^-1 Mpc]"},
                {"name": "SUB4", "value": args.four_sub_step,
                 "comment": "TXX bin sub-cell [h^-1 Mpc]"},
                {"name": "PHI4RES", "value": args.four_phi_resolution,
                 "comment": "TXX azimuth resolution [h^-1 Mpc]"},
            ]
        if args.region_pixels is not None:
            header.append({"name": "REGION", "value": ",".join(map(str, args.region_pixels)),
                           "comment": "HEALPix pixels accumulated"})
        write_covariance(args.out, result, args.terms, header)
        log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
