#!/usr/bin/env python3
"""Compute the 1D auto or cross-correlation between delta field from the same
forest.
"""

import argparse
import multiprocessing
import sys
from multiprocessing import Lock, Value, cpu_count

import fitsio
import numpy as np

from picca import cf, constants, io
from picca.utils import userprint


def corr_func(p):
    """Compute the 1D auto- or the cross-correlation for a given healpix

    Args:
        healpix: int
            The healpix number

    Returns:
        The correlation function

    The progress counter is advanced once per forest inside cf.compute_xi_1d
    and cf.compute_xi_1d_cross, and compared there with the number of forests,
    so it is not advanced again here.
    """
    if cf.x_correlation:
        return cf.compute_xi_1d_cross(p)
    return cf.compute_xi_1d(p)


def sum_healpix_correlations(healpixs, num_bins, pool=None):
    """Sum the Xi1D measurements of HEALPix pixels as they are computed.

    Parameters
    ----------
    healpixs : sequence of int
        HEALPix pixel numbers, in the order in which their results are summed.
    num_bins : int
        Number of flattened wavelength-pair bins.
    pool : multiprocessing.pool.Pool or None, default=None
        Worker pool. If None, the HEALPix pixels are evaluated serially.

    Returns
    -------
    weights : ndarray of float, shape (num_bins,)
        Sum of pixel-pair weights.
    numerator : ndarray of float, shape (num_bins,)
        Sum of weighted delta products, before normalization.
    num_pairs : ndarray of int64, shape (num_bins,)
        Number of pixel pairs with positive weight.

    Notes
    -----
    Each HEALPix result is added to the running sums as soon as it is received,
    so the parent never stores the dense wavelength-pair tables of all pixels at
    once. ``Pool.imap`` returns the results in the order of ``healpixs``, so the
    sum does not depend on the order in which workers finish, while workers
    proceed to new pixels without waiting for the slowest one.
    """
    weights = np.zeros(num_bins)
    numerator = np.zeros(num_bins)
    num_pairs = np.zeros(num_bins, dtype=np.int64)

    results = map(corr_func, healpixs) if pool is None else pool.imap(corr_func, healpixs)
    for region_weights, region_xi, region_pairs in results:
        weights += region_weights
        numerator += region_xi * region_weights
        num_pairs += region_pairs.astype(np.int64, copy=False)
    return weights, numerator, num_pairs


def main(cmdargs):
    # pylint: disable-msg=too-many-locals,too-many-branches,too-many-statements
    """Compute the 1D auto or cross-correlation between delta field from the same
    forest."""
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Compute the 1D auto or cross-correlation between delta "
            "field from the same forest."
        ),
    )

    parser.add_argument(
        "--out", type=str, default=None, required=True, help="Output file name"
    )

    parser.add_argument(
        "--in-dir",
        type=str,
        default=None,
        required=True,
        help="Directory to delta files",
    )

    parser.add_argument(
        "--in-dir2",
        type=str,
        default=None,
        required=False,
        help="Directory to 2nd delta files",
    )

    parser.add_argument(
        "--rebin-factor",
        type=int,
        default=None,
        required=False,
        help="Rebin factor for deltas. If not None, deltas will be rebinned by "
        "that factor (linear wavelength grids only)",
    )

    parser.add_argument(
        "--lambda-min",
        type=float,
        default=None,
        required=False,
        help="Lower limit on observed wavelength [Angstrom] (default: minimum available in data)",
    )

    parser.add_argument(
        "--lambda-max",
        type=float,
        default=None,
        required=False,
        help="Upper limit on observed wavelength [Angstrom] (default: maximum available in data)",
    )

    parser.add_argument(
        "--z-min-sources",
        type=float,
        default=0.0,
        required=False,
        help=(
            "Limit the minimum redshift of the quasars " "used as sources for spectra"
        ),
    )

    parser.add_argument(
        "--z-max-sources",
        type=float,
        default=10.0,
        required=False,
        help=(
            "Limit the maximum redshift of the quasars " "used as sources for spectra"
        ),
    )

    parser.add_argument(
        "--dll", type=float, default=3.0e-4, required=False, help="Loglam bin size"
    )

    parser.add_argument(
        "--lambda-abs",
        type=str,
        default="LYA",
        required=False,
        help=(
            "Name of the absorption in picca.constants defining the redshift "
            "of the delta"
        ),
    )

    parser.add_argument(
        "--lambda-abs2",
        type=str,
        default=None,
        required=False,
        help=(
            "Name of the absorption in picca.constants defining the redshift "
            "of the 2nd delta (if not give, same as 1st delta)"
        ),
    )

    parser.add_argument(
        "--z-ref", type=float, default=2.25, required=False, help="Reference redshift"
    )

    parser.add_argument(
        "--z-evol",
        type=float,
        default=1.0,
        required=False,
        help="Exponent of the redshift evolution of the delta field",
    )

    parser.add_argument(
        "--z-evol2",
        type=float,
        default=1.0,
        required=False,
        help="Exponent of the redshift evolution of the 2nd delta field",
    )

    parser.add_argument(
        "--no-project",
        action="store_true",
        required=False,
        help="Do not project out continuum fitting modes",
    )

    parser.add_argument(
        "--nside", type=int, default=16, required=False, help="Healpix nside"
    )

    parser.add_argument(
        "--nproc", type=int, default=None, required=False, help="Number of processors"
    )

    parser.add_argument(
        "--nspec",
        type=int,
        default=None,
        required=False,
        help="Maximum number of spectra to read",
    )

    parser.add_argument(
        "--in-attributes",
        type=str,
        default=None,
        required=False,
        help=(
            "Filename for the delta attributes file. This will be used to read the "
            "order of the polynomial used for the continuum fitting, which is needed "
            "for the projection of the delta field. If None, it will look for the file at the "
            "standard location and crash if not found "
        ),
    )

    args = parser.parse_args(cmdargs)
    if args.rebin_factor is not None and args.rebin_factor < 1:
        parser.error("--rebin-factor must be positive")
    # A factor of 1 is the native binning. io.read_deltas rebins whenever a
    # factor is given, which requires the WAVE_SOLUTION header, so no rebinning
    # is requested from the reader in that case.
    rebin_factor = 1 if args.rebin_factor is None else args.rebin_factor
    reader_rebin_factor = None if rebin_factor == 1 else rebin_factor

    if args.nproc is None:
        args.nproc = cpu_count() // 2

    # setup variables in cf
    cf.nside = args.nside
    if args.lambda_min is not None:
        cf.log_lambda_min = np.log10(args.lambda_min)
    if args.lambda_max is not None:
        cf.log_lambda_max = np.log10(args.lambda_max)
    cf.delta_log_lambda = args.dll

    cf.x_correlation = False

    cf.lambda_abs = constants.ABSORBER_IGM[args.lambda_abs]
    if args.lambda_abs2:
        cf.lambda_abs2 = constants.ABSORBER_IGM[args.lambda_abs2]
    else:
        cf.lambda_abs2 = constants.ABSORBER_IGM[args.lambda_abs]

    ### Read data 1
    data, num_data, z_min, z_max = io.read_deltas(
        args.in_dir,
        cf.nside,
        cf.lambda_abs,
        args.z_evol,
        args.z_ref,
        cosmo=None,
        max_num_spec=args.nspec,
        nproc=args.nproc,
        rebin_factor=reader_rebin_factor,
        no_project=args.no_project,
        z_min_qso=args.z_min_sources,
        z_max_qso=args.z_max_sources,
        delta_attributes=args.in_attributes,
    )
    cf.data = data
    cf.num_data = num_data
    del z_min, z_max
    userprint("")
    userprint("done, npix = {}\n".format(len(data)))

    ### Read data 2
    if args.in_dir2:
        cf.x_correlation = True
        data2, num_data2, z_min2, z_max2 = io.read_deltas(
            args.in_dir2,
            cf.nside,
            cf.lambda_abs2,
            args.z_evol2,
            args.z_ref,
            cosmo=None,
            max_num_spec=args.nspec,
            nproc=args.nproc,
            rebin_factor=reader_rebin_factor,
            no_project=args.no_project,
            z_min_qso=args.z_min_sources,
            z_max_qso=args.z_max_sources,
            delta_attributes=args.in_attributes,
        )
        cf.data2 = data2
        cf.num_data2 = num_data2
        del z_min2, z_max2
        userprint("")
        userprint("done, npix = {}\n".format(len(data2)))
    elif cf.lambda_abs != cf.lambda_abs2:
        cf.x_correlation = True
        data2, num_data2, z_min2, z_max2 = io.read_deltas(
            args.in_dir,
            cf.nside,
            cf.lambda_abs2,
            args.z_evol2,
            args.z_ref,
            cosmo=None,
            max_num_spec=args.nspec,
            nproc=args.nproc,
            rebin_factor=reader_rebin_factor,
            no_project=args.no_project,
            z_min_qso=args.z_min_sources,
            z_max_qso=args.z_max_sources,
            delta_attributes=args.in_attributes,
        )
        cf.data2 = data2
        cf.num_data2 = num_data2
        del z_min2, z_max2

    # here we are trying to guess reasonable lambda bounds from the data
    if args.lambda_min is None:
        cf.log_lambda_min = np.min(
            [d.log_lambda[0] for hp in cf.data.values() for d in hp]
        )
        if args.in_dir2:
            log_lambda_min2 = np.min(
                [d.log_lambda[0] for hp in cf.data2.values() for d in hp]
            )
            cf.log_lambda_min = np.min([cf.log_lambda_min, log_lambda_min2])
        print(f"lambda_min={10**cf.log_lambda_min:.3f}")
    if args.lambda_max is None:
        cf.log_lambda_max = np.max(
            [d.log_lambda[-1] for hp in cf.data.values() for d in hp]
        )
        if args.in_dir2:
            log_lambda_max2 = np.max(
                [d.log_lambda[-1] for hp in cf.data2.values() for d in hp]
            )
            cf.log_lambda_max = np.max([cf.log_lambda_max, log_lambda_max2])
        print(f"lambda_max={10**cf.log_lambda_max:.3f}")

    cf.num_pixels = int(
        (cf.log_lambda_max - cf.log_lambda_min) / cf.delta_log_lambda + 1 + 0.5
    )  # +1e-7 to fix cases where the division is an integer, but numerically slightly below that int,

    # Convert lists to arrays
    cf.data = {key: np.array(value) for key, value in cf.data.items()}
    if cf.x_correlation:
        cf.data2 = {key: np.array(value) for key, value in cf.data2.items()}

    # Compute the correlation function, use pool to parallelize
    cf.counter = Value("i", 0)
    cf.lock = Lock()
    context = multiprocessing.get_context("fork")

    if cf.x_correlation:
        healpixs = sorted(
            [key for key in list(cf.data.keys()) if key in list(cf.data2.keys())]
        )
    else:
        healpixs = sorted(list(cf.data.keys()))

    # Compile the pair-accumulation kernel once here, so that forked workers
    # inherit it rather than all compiling it, and writing its cache, at once.
    cf.compile_xi_1d_pairs()

    if args.nproc > 1:
        with context.Pool(processes=args.nproc) as pool:
            weights_list, xi_list, num_pairs_list = sum_healpix_correlations(
                healpixs, cf.num_pixels**2, pool=pool
            )
    else:
        weights_list, xi_list, num_pairs_list = sum_healpix_correlations(
            healpixs, cf.num_pixels**2
        )
    userprint("done")

    xi_list = xi_list.reshape(cf.num_pixels, cf.num_pixels)
    weights_list = weights_list.reshape(cf.num_pixels, cf.num_pixels)
    num_pairs_list = num_pairs_list.reshape(cf.num_pixels, cf.num_pixels)

    w = weights_list > 0
    xi_list[w] /= weights_list[w]

    ### Make copies of the 2D arrays that will be saved in the output file
    xi_list_2d = xi_list.copy()
    weights_list_2d = weights_list.copy()
    num_pairs_list_2d = num_pairs_list.copy()

    # collapse measured correlation into 1D arrays
    variance_1d = np.diag(xi_list).copy()
    weights_variance_1d = np.diag(weights_list).copy()
    num_pairs_variance_1d = np.diag(num_pairs_list).copy()
    xi = xi_list.copy()
    norm = np.sqrt(variance_1d * variance_1d[:, None])
    w = norm > 0
    xi[w] /= norm[w]

    userprint("rebinning")
    xi_1d = np.zeros(cf.num_pixels)
    weights_1d = np.zeros(cf.num_pixels)
    num_pairs1d = np.zeros(cf.num_pixels, dtype=np.int64)
    bins = np.arange(cf.num_pixels)

    dbin = bins - bins[:, None]
    w = dbin >= 0
    dbin = dbin[w]
    xi = xi[w]
    weights_list = weights_list[w]
    num_pairs_list = num_pairs_list[w]

    rebin = np.bincount(dbin, weights=xi * weights_list)
    xi_1d[: len(rebin)] = rebin
    rebin = np.bincount(dbin, weights=weights_list)
    weights_1d[: len(rebin)] = rebin
    rebin = np.bincount(dbin, weights=num_pairs_list)
    num_pairs1d[: len(rebin)] = rebin

    w = weights_1d > 0
    xi_1d[w] /= weights_1d[w]

    # Save results
    userprint("writing")

    results = fitsio.FITS(args.out, "rw", clobber=True)
    header = [
        {"name": "REBIN", "value": rebin_factor, "comment": "Linear-wavelength rebin factor"},
        {"name": "PROJ", "value": not args.no_project, "comment": "Per-forest projection applied"},
        {"name": "ZEVOL", "value": args.z_evol, "comment": "Pixel weight evolution exponent"},
        {"name": "ZREF", "value": args.z_ref, "comment": "Weight reference redshift"},
        {"name": "XCORR", "value": cf.x_correlation, "comment": "Cross-field 1D measurement"},
        {"name": "NSPEC", "value": num_data, "comment": "Number of forests in first sample"},
        {
            "name": "LLMIN",
            "value": cf.log_lambda_min,
            "comment": "Minimum log10 lambda [log Angstrom]",
        },
        {
            "name": "LLMAX",
            "value": cf.log_lambda_max,
            "comment": "Maximum log10 lambda [log Angstrom]",
        },
        {
            "name": "DLL",
            "value": cf.delta_log_lambda,
            "comment": "Loglam bin size [log Angstrom]",
        },
    ]
    comment = [
        "Variance",
        "Sum of weight for variance",
        "Sum of pairs for variance",
        "Correlation",
        "Sum of weight for correlation",
        "Sum of pairs for correlation",
    ]
    results.write(
        [
            variance_1d,
            weights_variance_1d,
            num_pairs_variance_1d,
            xi_1d,
            weights_1d,
            num_pairs1d,
        ],
        names=["v1d", "wv1d", "nv1d", "c1d", "nc1d", "nb1d"],
        header=header,
        comment=comment,
        extname="1DCOR",
    )

    comment = ["Covariance", "Sum of weight", "Number of pairs"]
    results.write(
        [xi_list_2d, weights_list_2d, num_pairs_list_2d],
        names=["DA", "WE", "NB"],
        comment=comment,
        extname="2DCOR",
    )
    results.close()

    userprint("all done")


if __name__ == "__main__":
    cmdargs = sys.argv[1:]
    main(cmdargs)
