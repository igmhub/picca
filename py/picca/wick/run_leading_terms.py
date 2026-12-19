"""Leading-term Wick covariance of the Lyα auto-correlation or Lyα-quasar cross-correlation.

Entry point ``picca_wick_leading.py``. The deltas, and for the cross-correlation the
quasar catalogue, are read with the picca readers and the options of ``picca_cf`` /
``picca_xcf``. The same-forest pixel covariances S_f are built from a ``picca_cf1d``
table (:class:`picca.wick.Xi1DCovariance`). The leading Wick terms are then evaluated
serially or with MPI: T1-T3 for the auto-correlation, T1-T4 for the cross-correlation
at a fixed quasar catalogue.

The leading terms are the covariance of independent forests. They underestimate the
covariance of the measured correlations, which also has interforest terms; see
``picca/wick/README.md``.

Output FITS file:

- HDU 1 (``COV``): column ``CO`` (n_bin × n_bin covariance, read by ``picca_export
  --cov`` and by Vega ``[data] covariance-file``), ``WE`` (estimator weights) and
  ``VALID`` (bins with pairs). Rows and columns of empty bins are zero, as in
  :func:`picca.utils.compute_cov`. The header records the run options.
- HDU 2 (``TERMS``): the separate normalized terms, one column per term.

Optional per-pixel output (``--per-pixel-output DIR``): ``weights_<pixel>.npy`` (n_bin,)
and ``numerator_<pixel>.npy`` (n_bin, n_bin) of every HEALPix pixel. Here
Γ^ss = N_s / (W Wᵀ), with W the total weights, is the leading covariance of the
weighted pixel correlation (w_s / W) ξ_s, and the sum over pixels of Γ^ss is ``CO``.

Not reproduced from ``picca_cf`` / ``picca_xcf``: pair redshift cuts, redshift-error
cuts, r-μ binning, unfolded auto-correlations, two-absorber correlations and catalogue
shuffles. The removal of the mean delta versus observed wavelength in ``picca_xcf`` is
not part of the covariance.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from picca import constants, io

from .catalogues import forests_from_deltas, projection_orders, quasars_from_objects, sky_order
from .estimator_geometry import Binning
from .exact_covariance import AUTO_TERMS, CROSS_TERMS
from .leading_terms.auto_correlation import assign_first_forests, leading_auto_covariance
from .leading_terms.cross_correlation import assign_cross_forests, leading_cross_covariance
from .leading_terms.forest_covariance_cache import ForestCovarianceCache
from .mpi_utils import run_or_abort
from .pixel_covariance import same_forest_provider

# Variant tag of the Xi1D same-forest covariance in the cache.
TAG = "xi1d"


def parse_arguments(cmdargs=None):
    """Parse the command-line options.

    Parameters
    ----------
    cmdargs : list of str, optional
        Arguments; default ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        Parsed options. Binning defaults follow ``picca_cf`` (auto) or ``picca_xcf``
        (cross, with ``--drq``).
    """
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n\n")[0],
    )
    parser.add_argument("--out", type=Path, required=True, help="Output FITS file")
    parser.add_argument("--in-dir", required=True, help="Directory of delta files")
    parser.add_argument("--in-attributes", default=None,
                        help="Delta attributes file (continuum order), as picca_cf")
    parser.add_argument("--drq", default=None,
                        help="Quasar catalogue; computes the cross-correlation covariance")
    parser.add_argument("--mode", default="sdss", help="Catalogue mode, as picca_xcf")
    parser.add_argument("--xi1d", type=Path, default=None,
                        help="Same-forest covariance table: picca_wick_cf1d_pixel.py (PIXCOV) "
                             "or picca_cf1d (1DCOR) output with the same deltas and rebin "
                             "factor. Default: measured on the deltas read (pixel grid), "
                             "written to <out>-cf1d-pixel.fits")
    parser.add_argument("--reproject", action="store_true",
                        help="Apply each forest's continuum projection to its Xi1D block "
                             "(recommended; see picca/wick/README.md)")

    parser.add_argument("--rp-min", type=float, default=None,
                        help="Min r-parallel [h^-1 Mpc]; default 0 (auto), -200 (cross)")
    parser.add_argument("--rp-max", type=float, default=200.0, help="Max r-parallel [h^-1 Mpc]")
    parser.add_argument("--rt-max", type=float, default=200.0,
                        help="Max r-transverse [h^-1 Mpc]")
    parser.add_argument("--np", type=int, default=None,
                        help="Number of r-parallel bins; default 50 (auto), 100 (cross)")
    parser.add_argument("--nt", type=int, default=50, help="Number of r-transverse bins")

    parser.add_argument("--lambda-abs", default="LYA", help="Absorber of the deltas")
    parser.add_argument("--z-ref", type=float, default=2.25, help="Reference redshift")
    parser.add_argument("--z-evol", "--z-evol-del", dest="z_evol", type=float, default=2.9,
                        help="Redshift-evolution exponent of the delta weights")
    parser.add_argument("--z-evol-obj", type=float, default=1.44,
                        help="Redshift-evolution exponent of the quasar weights")
    parser.add_argument("--z-min-obj", type=float, default=0.0, help="Min quasar redshift")
    parser.add_argument("--z-max-obj", type=float, default=10.0, help="Max quasar redshift")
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
                        help="Auto pair set: picca_cf (pair stored in the pixel of the larger-"
                             "RA forest) or each pair once by catalogue index")
    parser.add_argument("--region-pixels", type=int, nargs="+", default=None,
                        help="HEALPix pixels whose pairs are accumulated; the other forests "
                             "are partners only. Default: all")
    parser.add_argument("--per-pixel-output", type=Path, default=None,
                        help="Directory for per-pixel weights and numerators (.npy)")
    parser.add_argument("--cache", type=Path, default=None,
                        help="Disk cache of the S_f blocks (default: in memory)")
    parser.add_argument("--cache-memory-mb", type=float, default=2048.0,
                        help="Per-rank in-memory budget for blocks read from the disk cache")
    parser.add_argument("--memory-limit-mb", type=float, default=4096.0,
                        help="Per-rank limit on the accumulators and the anonymous resident "
                             "memory (the memory-mapped S_f cache is excluded)")
    parser.add_argument("--log-interval", type=float, default=60.0,
                        help="Seconds between pair-loop progress messages")
    parser.add_argument("--log-all-ranks", action="store_true",
                        help="Pair-loop progress messages from every MPI rank (default rank 0)")
    args = parser.parse_args(cmdargs)

    cross = args.drq is not None
    if args.rp_min is None:
        args.rp_min = -200.0 if cross else 0.0
    if args.np is None:
        args.np = 100 if cross else 50
    if not cross and args.rp_min < 0:
        raise ValueError("The auto-correlation is folded: --rp-min must be non-negative")
    return args


def file_sha256(path):
    """Return the SHA-256 digest of a file.

    Parameters
    ----------
    path : path-like
        File to hash.

    Returns
    -------
    str
        Hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_catalogues(args):
    """Read and convert the deltas and, for the cross-correlation, the quasars.

    Parameters
    ----------
    args : argparse.Namespace
        Options of :func:`parse_arguments`.

    Returns
    -------
    forests : list of Forest
        Forests ordered on the sky (:func:`picca.wick.sky_order`).
    pixels : ndarray of int, shape (n_forest,)
        HEALPix (RING, ``--nside``) pixel of every forest.
    orders : list of int
        Continuum-projection order of every ordered forest.
    quasars : list of Quasar or None
        Quasar catalogue (cross-correlation only).
    same_forest : tuple (table, PixelGrid) or None
        Without ``--xi1d``: same-forest pixel-grid table measured on the deltas read
        (:func:`picca.wick.pixel_covariance.measure_pixel_grid_covariance`).
    """
    # Fiducial cosmology and blinding exactly as picca_cf / picca_xcf.
    blinding = io.read_blinding(args.in_dir, lambda_abs=args.lambda_abs)
    cosmo = constants.Cosmo(Om=args.fid_Om, Or=args.fid_Or, Ok=args.fid_Ok, wl=args.fid_wl,
                            blinding=blinding)
    data, _, _, _ = io.read_deltas(
        args.in_dir, args.nside, constants.ABSORBER_IGM[args.lambda_abs], args.z_evol,
        args.z_ref, cosmo, max_num_spec=args.nspec, no_project=args.no_project,
        nproc=args.nproc, rebin_factor=args.rebin_factor, z_min_qso=args.z_min_sources,
        z_max_qso=args.z_max_sources, delta_attributes=args.in_attributes,
    )
    unordered = forests_from_deltas(data, args.rebin_factor)
    same_forest = None
    if getattr(args, "xi1d", None) is None:
        from .catalogues import _healpix_values
        from .factorized_auto import PixelGrid
        from .pixel_covariance import measure_pixel_grid_covariance

        grid = PixelGrid.from_forests(unordered)
        table = measure_pixel_grid_covariance(
            unordered, [delta.delta for delta in _healpix_values(data)], grid)
        same_forest = (table, grid)
    forests, pixels, order = sky_order(unordered, nside=args.nside)
    unordered_orders = projection_orders(data)
    orders = [unordered_orders[i] for i in order]

    quasars = None
    if args.drq is not None:
        objects, _ = io.read_objects(args.drq, args.nside, args.z_min_obj, args.z_max_obj,
                                     args.z_evol_obj, args.z_ref, cosmo, mode=args.mode)
        quasars = quasars_from_objects(objects)
    return forests, pixels, orders, quasars, same_forest


def write_covariance(filename, result, terms, header):
    """Write the covariance FITS file read by ``picca_export --cov`` and Vega.

    Parameters
    ----------
    filename : path-like
        Output FITS file (overwritten).
    result : dict
        Driver output for one variant: ``covariance`` (n_bin, n_bin), ``terms`` (dict of
        (n_bin, n_bin)), ``weights`` (n_bin,) and ``valid_bins`` (n_bin,).
    terms : sequence of str
        Names of the evaluated terms.
    header : list of dict
        FITS header cards (``name``, ``value``, ``comment``) of HDU 1.

    Returns
    -------
    None
    """
    import fitsio

    valid = np.asarray(result["valid_bins"], dtype=bool)
    empty = ~np.outer(valid, valid)

    # Empty bins have no estimator: zero covariance, as picca compute_cov.
    covariance = np.where(empty, 0.0, result["covariance"])
    term_matrices = [np.where(empty, 0.0, result["terms"][term]) for term in terms]

    with fitsio.FITS(str(filename), "rw", clobber=True) as hdul:
        hdul.write([covariance, np.asarray(result["weights"], dtype=float),
                    valid.astype(np.int16)],
                   names=["CO", "WE", "VALID"], header=header, extname="COV")
        hdul.write(term_matrices, names=list(terms), extname="TERMS")


def main(cmdargs=None):
    """Compute the leading-term Wick covariance; see the module docstring.

    Parameters
    ----------
    cmdargs : list of str, optional
        Command-line arguments; default ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes ``--out`` and, optionally, the per-pixel arrays on rank 0.
    """
    args = parse_arguments(cmdargs)
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None
    except ImportError:
        comm = None
    run_or_abort(compute, comm, args, comm)


def compute(args, comm):
    """Collective part of :func:`main`, run on every MPI rank.

    Parameters
    ----------
    args : argparse.Namespace
        Options of :func:`parse_arguments`.
    comm : mpi4py communicator or None
        Communicator; None runs serially.

    Returns
    -------
    None
    """
    rank = 0 if comm is None else comm.rank
    start = time.perf_counter()

    def log(message):
        """Print a time-stamped progress message on rank 0."""
        if rank == 0:
            print(f"[{time.perf_counter() - start:8.1f} s] {message}", flush=True)

    def progress(message):
        """Print a pair-loop progress message on rank 0, or on every rank."""
        if rank == 0 or args.log_all_ranks:
            print(f"[{time.perf_counter() - start:8.1f} s] rank {rank}: {message}", flush=True)

    # Catalogues: read and converted on rank 0, broadcast to all ranks.
    catalogues = read_catalogues(args) if rank == 0 else None
    if comm is not None:
        catalogues = comm.bcast(catalogues, root=0)
    forests, pixels, orders, quasars, measured = catalogues
    cross = quasars is not None
    log(f"{len(forests)} forests" + (f", {len(quasars)} quasars" if cross else ""))
    assigned = (None if args.region_pixels is None
                else np.isin(pixels, args.region_pixels))

    # Same-forest covariances from Xi1D. The input projection is the PROJ key of the
    # table; picca_cf1d writes it.
    import fitsio

    if not args.reproject:
        log("WARNING: Xi1D blocks are not reprojected (--reproject). The survey-averaged "
            "blocks violate the continuum-projection constraints of individual forests, "
            "and the covariance may be indefinite.")
    # --xi1d table (PIXCOV or 1DCOR), or the pixel-grid table measured on the deltas read
    if args.xi1d is None and args.region_pixels is not None:
        log("WARNING: no --xi1d: the same-forest table is measured on the deltas read only, "
            "not on the survey")
    provider, xi1d_file = same_forest_provider(
        args, measured, forests, reproject=args.reproject,
        projection_orders=orders if args.reproject else None, write=rank == 0,
    )
    if comm is not None:
        comm.Barrier()
    log(f"same-forest table: {xi1d_file} ({type(provider).__name__})")
    metadata = {
        "provider": type(provider).__name__,
        "xi1d": xi1d_file,
        "xi1d_sha256": file_sha256(xi1d_file),
        "reproject": args.reproject,
        "rebin_factor": args.rebin_factor,
        "in_dir": str(args.in_dir),
        "projected_deltas": not args.no_project,
    }
    cache = ForestCovarianceCache([f.targetid for f in forests],
                                  [len(f.weight) for f in forests], (TAG,),
                                  directory=args.cache, cache_memory_mb=args.cache_memory_mb,
                                  metadata=metadata)
    cache.build(lambda index: {TAG: provider(index, index)}, comm=comm, log=log)
    log("S_f built")

    # Per-pixel output, written by rank 0 during the reduction.
    pixel_writer = None
    if args.per_pixel_output is not None:
        if rank == 0:
            args.per_pixel_output.mkdir(parents=True, exist_ok=True)

        def pixel_writer(kind, pixel, array):
            """Save one reduced per-pixel array."""
            name = "weights" if kind == "weights" else "numerator"
            np.save(args.per_pixel_output / f"{name}_{pixel}.npy", array)

    pixel_argument = None if pixel_writer is None else pixels

    # Leading terms.
    if cross:
        binning = Binning(np.linspace(args.rp_min, args.rp_max, args.np + 1),
                          np.linspace(0.0, args.rt_max, args.nt + 1), folded=False)
        terms = CROSS_TERMS
        forest_range, _, quasar_neighbours = assign_cross_forests(
            forests, quasars, binning, comm=comm, assigned=assigned)
        results, _ = leading_cross_covariance(
            forests, quasars, cache, binning, forest_range, quasar_neighbours, comm=comm,
            tags=(TAG,), memory_limit_mb=args.memory_limit_mb, log=progress, assigned=assigned,
            pixels=pixel_argument, pixel_writer=pixel_writer, log_interval=args.log_interval)
    else:
        binning = Binning(np.linspace(args.rp_min, args.rp_max, args.np + 1),
                          np.linspace(0.0, args.rt_max, args.nt + 1), folded=True)
        terms = AUTO_TERMS
        first_range, _, neighbours = assign_first_forests(
            forests, binning, comm=comm, pair_rule=args.pair_rule, assigned=assigned)
        results, _ = leading_auto_covariance(
            forests, cache, binning, first_range, neighbours, comm=comm, tags=(TAG,),
            memory_limit_mb=args.memory_limit_mb, log=progress, pair_rule=args.pair_rule,
            assigned=assigned, pixels=pixel_argument, pixel_writer=pixel_writer,
            log_interval=args.log_interval)

    if rank == 0:
        header = [
            {"name": "CORR", "value": "xcf" if cross else "cf",
             "comment": "Correlation: cf (auto) or xcf (cross)"},
            {"name": "TERMS", "value": ",".join(terms), "comment": "Leading Wick terms"},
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
             "comment": "Xi1D blocks reprojected per forest"},
            {"name": "XI1D", "value": Path(metadata["xi1d"]).name,
             "comment": "Same-forest covariance table"},
            {"name": "XI1DSHA", "value": metadata["xi1d_sha256"],
             "comment": "SHA-256 of the Xi1D table"},
            {"name": "PAIRRULE", "value": "picca_xcf" if cross else args.pair_rule,
             "comment": "Pair set"},
            {"name": "NFOREST", "value": len(forests), "comment": "Number of forests"},
            {"name": "NQSO", "value": len(quasars) if cross else 0,
             "comment": "Number of quasars"},
            {"name": "ZREF", "value": args.z_ref, "comment": "Reference redshift"},
            {"name": "ZEVOL", "value": args.z_evol, "comment": "Delta weight evolution"},
            {"name": "ZEVOLOBJ", "value": args.z_evol_obj, "comment": "Quasar weight evolution"},
            {"name": "OMEGAM", "value": args.fid_Om, "comment": "Fiducial Omega_m"},
            {"name": "OMEGAR", "value": args.fid_Or, "comment": "Fiducial Omega_r"},
            {"name": "OMEGAK", "value": args.fid_Ok, "comment": "Fiducial Omega_k"},
            {"name": "WL", "value": args.fid_wl, "comment": "Fiducial w"},
        ]
        if args.region_pixels is not None:
            header.append({"name": "REGION", "value": ",".join(map(str, args.region_pixels)),
                           "comment": "HEALPix pixels accumulated"})
        write_covariance(args.out, results[TAG], terms, header)
        log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
