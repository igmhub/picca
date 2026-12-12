"""This module defines functions and variables required for the correlation
analysis of two delta fields

This module provides several functions:
    - fill_neighs
    - compute_xi
    - compute_xi_forest_pairs
    - compute_dmat
    - compute_dmat_forest_pairs
    - compute_metal_dmat
    - compute_xi_1d
    - compute_xi_1d_cross
    - compute_wick_terms
    - compute_wickT123_pairs
    - compute_wickT45_pairs
See the respective docstrings for more details
"""

import warnings

import numpy as np
from healpy import query_disc
from numba import int32, njit

from . import constants
from .utils import userprint

num_bins_r_par = None
num_bins_r_trans = None
num_model_bins_r_trans = None
num_model_bins_r_par = None
r_par_max = None
r_par_min = None
z_min_pairs = None
z_max_pairs = None
r_trans_max = None
ang_max = None
nside = None

zerr_cut_deg = None
zerr_cut_kms = None

counter = None
num_data = None
num_data2 = None

z_ref = None
alpha = None
alpha2 = None
alpha_abs = None
lambda_abs = None
lambda_abs2 = None

data = None
data2 = None

cosmo = None

reject = None
# if True, the random pair rejection of the distortion matrices is seeded with the healpix number
# for each healpix, so the result does not depend on how the healpixes are split between processes
seed_per_healpix = False
lock = None
x_correlation = False
rmu_binning = False
ang_correlation = False
remove_same_half_plate_close_pairs = False

# variables for distortion matrix
redshift_evolution_in_distortion_matrix = True

# variables used in the 1D correlation function analysis
num_pixels = None
log_lambda_min = None
log_lambda_max = None
delta_log_lambda = None

# variables used in the wick covariance matrix computation
get_variance_1d = {}
xi_1d = {}
max_diagram = None
xi_wick = {}


def fill_neighs(healpixs):
    """Create and store a list of neighbours for each of the healpix.

    Neighbours are added to the delta objects directly

    Args:
        healpixs: array of ints
            List of healpix numbers
    """
    for healpix in healpixs:
        for delta in data[healpix]:
            healpix_neighbours = query_disc(
                nside,
                [delta.x_cart, delta.y_cart, delta.z_cart],
                ang_max,
                inclusive=True,
            )
            if data2 is not None:
                healpix_neighbours = [
                    other_healpix
                    for other_healpix in healpix_neighbours
                    if other_healpix in data2
                ]
                neighbours = [
                    other_delta
                    for other_healpix in healpix_neighbours
                    for other_delta in data2[other_healpix]
                    if delta.thingid != other_delta.thingid
                ]
            else:
                healpix_neighbours = [
                    other_healpix
                    for other_healpix in healpix_neighbours
                    if other_healpix in data
                ]
                neighbours = [
                    other_delta
                    for other_healpix in healpix_neighbours
                    for other_delta in data[other_healpix]
                    if delta.thingid != other_delta.thingid
                ]
            ang = delta.get_angle_between(neighbours)
            w = ang < ang_max
            neighbours = np.array(neighbours)[w]
            if data2 is not None:
                delta.neighbours = neighbours
            else:
                delta.neighbours = [
                    other_delta
                    for other_delta in neighbours
                    if (
                        delta.ra > other_delta.ra
                    )
                ]


def compute_xi(healpixs):
    """Computes the correlation function for each of the healpixs.

    Args:
        healpixs: array of ints
            List of healpix numbers

    Returns:
        The following variables:
            weights: Total weights in the correlation function pixels
            xi: The correlation function
            r_par: Parallel distance of the correlation function pixels
            r_trans: Transverse distance of the correlation function pixels
            z: Redshift of the correlation function pixels
            num_pairs: Number of pairs in the correlation function pixels
    """
    xi = np.zeros(num_bins_r_par * num_bins_r_trans)
    weights = np.zeros(num_bins_r_par * num_bins_r_trans)
    r_par = np.zeros(num_bins_r_par * num_bins_r_trans)
    r_trans = np.zeros(num_bins_r_par * num_bins_r_trans)
    z = np.zeros(num_bins_r_par * num_bins_r_trans)
    num_pairs = np.zeros(num_bins_r_par * num_bins_r_trans, dtype=np.int64)

    for healpix in healpixs:
        for delta1 in data[healpix]:
            with lock:
                xicounter = round(counter.value * 100.0 / num_data, 2)
                if counter.value % 1000 == 0:
                    userprint(("computing xi: {}%").format(xicounter))
                counter.value += 1

            for delta2 in delta1.neighbours:
                ang = delta1.get_angle_between(delta2)
                if remove_same_half_plate_close_pairs:
                    if isinstance(delta1.fiberid, str) or isinstance(
                        delta2.fiberid, str
                    ):
                        raise RuntimeError(
                            "Trying to figure out if two spectra "
                            "come from the same half plate but "
                            "combined reobservations were given"
                        )
                    same_half_plate = (delta1.plate == delta2.plate) and (
                        (delta1.fiberid <= 500 and delta2.fiberid <= 500)
                        or (delta1.fiberid > 500 and delta2.fiberid > 500)
                    )
                else:
                    same_half_plate = False
                if ang_correlation:
                    compute_xi_forest_pairs_fast(
                        delta1.z,
                        10.0**delta1.log_lambda,
                        10.0**delta1.log_lambda,
                        delta1.weights,
                        delta1.delta,
                        delta1.z_qso,
                        delta2.z,
                        10.0**delta2.log_lambda,
                        10.0**delta2.log_lambda,
                        delta2.weights,
                        delta2.delta,
                        delta2.z_qso,
                        ang,
                        same_half_plate,
                        weights,
                        xi,
                        r_par,
                        r_trans,
                        z,
                        num_pairs,
                    )
                else:
                    compute_xi_forest_pairs_fast(
                        delta1.z,
                        delta1.r_comov,
                        delta1.dist_m,
                        delta1.weights,
                        delta1.delta,
                        delta1.z_qso,
                        delta2.z,
                        delta2.r_comov,
                        delta2.dist_m,
                        delta2.weights,
                        delta2.delta,
                        delta2.z_qso,
                        ang,
                        same_half_plate,
                        weights,
                        xi,
                        r_par,
                        r_trans,
                        z,
                        num_pairs,
                    )

                # -- These were used by compute_xi_forest_pairs (to be deprecated)
                # xi[:len(rebin_xi)] += rebin_xi
                # weights[:len(rebin_weight)] += rebin_weight
                # r_par[:len(rebin_r_par)] += rebin_r_par
                # r_trans[:len(rebin_r_trans)] += rebin_r_trans
                # z[:len(rebin_z)] += rebin_z
                # num_pairs[:len(rebin_num_pairs)] += rebin_num_pairs.astype(int)
            setattr(delta1, "neighbours", None)

    w = weights > 0
    xi[w] /= weights[w]
    r_par[w] /= weights[w]
    r_trans[w] /= weights[w]
    z[w] /= weights[w]
    return weights, xi, r_par, r_trans, z, num_pairs


@njit
def compute_xi_forest_pairs_fast(
    z1,
    r_comov1,
    dist_m1,
    weights1,
    delta1,
    z_qso_1,
    z2,
    r_comov2,
    dist_m2,
    weights2,
    delta2,
    z_qso_2,
    ang,
    same_half_plate,
    rebin_weight,
    rebin_xi,
    rebin_r_par,
    rebin_r_trans,
    rebin_z,
    rebin_num_pairs,
):
    """Computes the contribution of a given pair of forests to the correlation
    function. Fills rebin_* on place.

    Args:
        z1: array of float
            Redshift of pixel 1
        r_comov1: array of float
            Comoving distance for forest 1 (in Mpc/h)
        dist_m1: array of float
            Comoving angular distance for forest 1 (in Mpc/h)
        weights1: array of float
            Pixel weights for forest 1
        delta1: array of float
            Delta field for forest 1
        z_qso_1: float
            Redshift of QSO 1
        z2: array of float
            Redshift of pixel 2
        r_comov2: array of float
            Comoving distance for forest 2 (in Mpc/h)
        dist_m2: array of float
            Comoving angular distance for forest 2 (in Mpc/h)
        weights2: array of float
            Pixel weights for forest 2
        delta2: array of float
            Delta field for forest 2
        z_qso_2: float
            Redshift of QSO 2
        ang: float
            Angular separation between pixels in forests 1 and 2
        same_half_plate: bool
            Flag to determine if the two forests are on the same half plate
        rebin_weight: The weight of the correlation function pixels
            properly rebinned
        rebin_xi: The correlation function properly rebinned
        rebin_r_par: The parallel distance of the correlation function
            pixels properly rebinned
        rebin_r_trans: The transverse distance of the correlation function
            pixels properly rebinned
        rebin_z: The redshift of the correlation function pixels properly
            rebinned
        rebin_num_pairs: The number of pairs of the correlation function
            pixels properly rebinned
    """
    for i in range(z1.size):
        if weights1[i] == 0:
            continue

        if (zerr_cut_deg is not None) and (ang < zerr_cut_deg * np.pi / 180.0):
            # mean redshift of quasar-pixel pair
            z_qF = 0.5 * (z1[i] + z_qso_2)
            # velocity separation between pixel 1 and backgroud quasar 2
            dv_kms = np.abs(z1[i] - z_qso_2) / (1 + z_qF)
            dv_kms *= constants.SPEED_LIGHT
            if dv_kms < zerr_cut_kms:
                continue

        for j in range(z2.size):
            if weights2[j] == 0:
                continue

            z = (z1[i] + z2[j]) / 2

            if (z_min_pairs is not None and z < z_min_pairs) or (
                z_max_pairs is not None and z > z_max_pairs
            ):
                continue

            if (zerr_cut_deg is not None) and (ang < zerr_cut_deg * np.pi / 180.0):
                # mean redshift of quasar-pixel pair
                z_qF = 0.5 * (z2[j] + z_qso_1)
                # velocity separation between pixel 1 and backgroud quasar 2
                dv_kms = np.abs(z2[j] - z_qso_1) / (1 + z_qF)
                dv_kms *= constants.SPEED_LIGHT
                if dv_kms < zerr_cut_kms:
                    continue

            if ang_correlation:
                r_par = r_comov1[i] / r_comov2[j]
                if not x_correlation and r_par < 1.0:
                    r_par = 1.0 / r_par
                r_trans = ang
            else:
                r_par = (r_comov1[i] - r_comov2[j]) * np.cos(ang / 2)
                r_trans = (dist_m1[i] + dist_m2[j]) * np.sin(ang / 2)
                if rmu_binning:
                    r_trans = np.sqrt(r_trans**2 + r_par**2)
                    r_par /= r_trans
                if not x_correlation:
                    r_par = np.abs(r_par)

            if r_par >= r_par_max or r_trans >= r_trans_max or r_par < r_par_min:
                continue

            delta_times_weight1 = delta1[i] * weights1[i]
            delta_times_weight2 = delta2[j] * weights2[j]
            delta_times_weight12 = delta_times_weight1 * delta_times_weight2
            weights12 = weights1[i] * weights2[j]

            bins_r_par = np.floor(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bins_r_trans = np.floor(r_trans / r_trans_max * num_bins_r_trans)
            bins = int(bins_r_trans + num_bins_r_trans * bins_r_par)

            if remove_same_half_plate_close_pairs and same_half_plate:
                if np.abs(r_par) < (r_par_max - r_par_min) / num_bins_r_par:
                    continue

            rebin_xi[bins] += delta_times_weight12
            rebin_weight[bins] += weights12
            rebin_r_par[bins] += r_par * weights12
            rebin_r_trans[bins] += r_trans * weights12
            rebin_z[bins] += z * weights12
            rebin_num_pairs[bins] += 1


def compute_dmat(healpixs):
    """Computes the distortion matrix for each of the healpixs.

    Args:
        healpixs: array of ints
            List of healpix numbers

    Returns:
        The following variables:
            weights_dmat: Total weight in the distortion matrix pixels
            dmat: The distortion matrix
            r_par_eff: Effective parallel distance of the distortion matrix
                pixels
            r_trans_eff: Effective transverse distance of the distortion matrix
                pixels
            z_eff: Effective redshift of the distortion matrix pixels
            weight_eff: Effective weight of the distortion matrix pixels
            num_pairs: Total number of pairs
            num_pairs_used: Number of used pairs
    """
    dmat = np.zeros(
        num_bins_r_par
        * num_bins_r_trans
        * num_model_bins_r_trans
        * num_model_bins_r_par
    )
    weights_dmat = np.zeros(num_bins_r_par * num_bins_r_trans)
    r_par_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    r_trans_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    z_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    weight_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)

    num_pairs = 0
    num_pairs_used = 0
    for healpix in healpixs:
        if seed_per_healpix:
            np.random.seed(healpix)
        for delta1 in data[healpix]:
            with lock:
                xicounter = round(counter.value * 100.0 / num_data, 2)
                if counter.value % 1000 == 0:
                    userprint(("computing xi: {}%").format(xicounter))
                counter.value += 1

            order1 = delta1.order
            if order1 is None:
                raise RuntimeError(
                    "Trying to compute the distortion matrix but "
                    "order is not defined for the deltas. "
                    "Check previous warning to solve this issue"
                )
            r_comov1 = delta1.r_comov
            dist_m1 = delta1.dist_m
            weights1 = delta1.weights
            log_lambda1 = delta1.log_lambda
            z1 = delta1.z
            w = np.random.rand(len(delta1.neighbours)) > reject
            num_pairs += len(delta1.neighbours)
            num_pairs_used += w.sum()
            for delta2 in np.array(delta1.neighbours)[w]:
                if remove_same_half_plate_close_pairs:
                    if isinstance(delta1.fiberid, str) or isinstance(
                        delta2.fiberid, str
                    ):
                        raise RuntimeError(
                            "Trying to figure out if two spectra "
                            "come from the same half plate but "
                            "combined reobservations were given"
                        )
                    same_half_plate = (delta1.plate == delta2.plate) and (
                        (delta1.fiberid <= 500 and delta2.fiberid <= 500)
                        or (delta1.fiberid > 500 and delta2.fiberid > 500)
                    )
                else:
                    same_half_plate = False
                order2 = delta2.order
                if order2 is None:
                    raise RuntimeError(
                        "Trying to compute the distortion matrix but "
                        "order is not defined for the deltas. "
                        "Check previous warning to solve this issue"
                    )
                ang = delta1.get_angle_between(delta2)
                r_comov2 = delta2.r_comov
                dist_m2 = delta2.dist_m
                weights2 = delta2.weights
                log_lambda2 = delta2.log_lambda
                z2 = delta2.z
                z_qso_1 = delta1.z_qso
                z_qso_2 = delta2.z_qso
                compute_dmat_forest_pairs_fast(
                    log_lambda1,
                    log_lambda2,
                    r_comov1,
                    r_comov2,
                    dist_m1,
                    dist_m2,
                    z1,
                    z2,
                    weights1,
                    weights2,
                    z_qso_1,
                    z_qso_2,
                    ang,
                    weights_dmat,
                    dmat,
                    r_par_eff,
                    r_trans_eff,
                    z_eff,
                    weight_eff,
                    same_half_plate,
                    order1,
                    order2,
                )
            setattr(delta1, "neighbours", None)

    dmat = dmat.reshape(
        num_bins_r_par * num_bins_r_trans, num_model_bins_r_par * num_model_bins_r_trans
    )

    return (
        weights_dmat,
        dmat,
        r_par_eff,
        r_trans_eff,
        z_eff,
        weight_eff,
        num_pairs,
        num_pairs_used,
    )


@njit
def compute_dmat_forest_pairs_fast(
    log_lambda1,
    log_lambda2,
    r_comov1,
    r_comov2,
    dist_m1,
    dist_m2,
    z1,
    z2,
    weights1,
    weights2,
    z_qso_1,
    z_qso_2,
    ang,
    weights_dmat,
    dmat,
    r_par_eff,
    r_trans_eff,
    z_eff,
    weight_eff,
    same_half_plate,
    order1,
    order2,
):

    # -- First, determine how many relevant pixel pairs for speed up
    num_pairs = 0
    for i in range(z1.size):
        if weights1[i] == 0:
            continue

        for j in range(z2.size):
            if weights2[j] == 0:
                continue

            r_par = (r_comov1[i] - r_comov2[j]) * np.cos(ang / 2)
            r_trans = (dist_m1[i] + dist_m2[j]) * np.sin(ang / 2)
            if rmu_binning:
                r_trans = np.sqrt(r_trans**2 + r_par**2)
                r_par /= r_trans
            if not x_correlation:
                r_par = np.abs(r_par)
            if r_par >= r_par_max or r_trans >= r_trans_max or r_par < r_par_min:
                continue
            if remove_same_half_plate_close_pairs and same_half_plate:
                if np.abs(r_par) < (r_par_max - r_par_min) / num_bins_r_par:
                    continue
            num_pairs += 1

    if num_pairs == 0:
        return

    # Compute useful auxiliar variables to speed up computation of eta
    # (equation 6 of du Mas des Bourboux et al. 2020)

    # denominator second term in equation 6 of du Mas des Bourboux et al. 2020
    sum_weights1 = weights1.sum()
    sum_weights2 = weights2.sum()

    # mean of log_lambda
    mean_log_lambda1 = np.sum(log_lambda1 * weights1) / sum_weights1
    mean_log_lambda2 = np.sum(log_lambda2 * weights2) / sum_weights2

    # log_lambda minus its mean
    log_lambda_minus_mean1 = log_lambda1 - mean_log_lambda1
    log_lambda_minus_mean2 = log_lambda2 - mean_log_lambda2

    # denominator third term in equation 6 of du Mas des Bourboux et al. 2020
    sum_weights_square_log_lambda_minus_mean1 = (
        weights1 * log_lambda_minus_mean1**2
    ).sum()
    sum_weights_square_log_lambda_minus_mean2 = (
        weights2 * log_lambda_minus_mean2**2
    ).sum()

    # auxiliar variables to loop over distortion matrix bins
    num_pixels1 = len(log_lambda1)
    num_pixels2 = len(log_lambda2)

    eta1 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans * num_pixels1)
    eta2 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans * num_pixels2)
    eta3 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans * num_pixels1)
    eta4 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans * num_pixels2)
    eta5 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans)
    eta6 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans)
    eta7 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans)
    eta8 = np.zeros(num_model_bins_r_par * num_model_bins_r_trans)

    # -- Notice that the dtype is numba.int32

    # set default to -1 to make sure all used entries are well defined
    all_selected_data_bins = -1 * np.ones(num_pairs, dtype=int32)
    all_selected_model_bins = np.zeros(num_pairs, dtype=int32)
    all_selected_i = np.zeros(num_pairs, dtype=int32)
    all_selected_j = np.zeros(num_pairs, dtype=int32)

    # this can be a larger set than all_selected_model_bins
    # when we are considering redshift bins
    all_model_bins = np.zeros(num_pairs, dtype=int32)

    counter_of_selected_pairs = 0
    counter_of_pairs = 0
    for i in range(z1.size):
        if weights1[i] == 0:
            continue

        i_selected = True

        if (zerr_cut_deg is not None) and (ang < zerr_cut_deg * np.pi / 180.0):
            # mean redshift of quasar-pixel pair
            z_qF = 0.5 * (z1[i] + z_qso_2)
            # velocity separation between pixel 1 and backgroud quasar 2
            dv_kms = np.abs(z1[i] - z_qso_2) / (1 + z_qF)
            dv_kms *= constants.SPEED_LIGHT
            if dv_kms < zerr_cut_kms:
                i_selected = False  # keep going because can contribute to continuum

        for j in range(z2.size):
            if weights2[j] == 0:
                continue

            z = (z1[i] + z2[j]) / 2

            j_selected = True

            if (z_min_pairs is not None and z < z_min_pairs) or (
                z_max_pairs is not None and z > z_max_pairs
            ):
                j_selected = False  # keep going because can contribute to continuum

            if (zerr_cut_deg is not None) and (ang < zerr_cut_deg * np.pi / 180.0):
                # mean redshift of quasar-pixel pair
                z_qF = 0.5 * (z2[j] + z_qso_1)
                # velocity separation between pixel 1 and backgroud quasar 2
                dv_kms = np.abs(z2[j] - z_qso_1) / (1 + z_qF)
                dv_kms *= constants.SPEED_LIGHT
                if dv_kms < zerr_cut_kms:
                    j_selected = False  # keep going because can contribute to continuum

            r_par = (r_comov1[i] - r_comov2[j]) * np.cos(ang / 2)
            r_trans = (dist_m1[i] + dist_m2[j]) * np.sin(ang / 2)
            if rmu_binning:
                r_trans = np.sqrt(r_trans**2 + r_par**2)
                r_par /= r_trans
            if not x_correlation:
                r_par = np.abs(r_par)
            if r_par >= r_par_max or r_trans >= r_trans_max or r_par < r_par_min:
                continue  # outside of model range, so not in matrix
            if remove_same_half_plate_close_pairs and same_half_plate:
                if np.abs(r_par) < (r_par_max - r_par_min) / num_bins_r_par:
                    j_selected = False  # keep going because can contribute to continuum

            weights12 = weights1[i] * weights2[j]

            # default cf.alpha = args.z_evol = 2.9
            # cf.alpha2 = cf.alpha for auto-correlation
            # and cf.alpha2 = args.z_evol2 = 2.9 for cross-correlation with other deltas
            # this scale factor applies to all of the eta terms
            # it depends on i and j so it cannot be factored out
            if redshift_evolution_in_distortion_matrix:
                zfac = (((1 + z1[i]) / (1 + z_ref)) ** (alpha - 1)) * (
                    ((1 + z2[j]) / (1 + z_ref)) ** (alpha2 - 1)
                )
            else:
                zfac = 1.0

            bins_r_par = np.floor(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bins_r_trans = np.floor(r_trans / r_trans_max * num_bins_r_trans)
            bins = int32(bins_r_trans + num_bins_r_trans * bins_r_par)
            model_bins_r_par = np.floor(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_model_bins_r_par
            )
            model_bins_r_trans = np.floor(
                r_trans / r_trans_max * num_model_bins_r_trans
            )
            model_bins = int32(
                model_bins_r_trans + num_model_bins_r_trans * model_bins_r_par
            )

            all_model_bins[counter_of_pairs] = model_bins
            counter_of_pairs += 1

            if i_selected and j_selected:
                # -- This will be used later to fill the distortion matrix
                all_selected_model_bins[counter_of_selected_pairs] = model_bins
                all_selected_data_bins[counter_of_selected_pairs] = bins
                all_selected_i[counter_of_selected_pairs] = i
                all_selected_j[counter_of_selected_pairs] = j
                counter_of_selected_pairs += 1

                # -- Fill effective quantities (r_par, r_trans, z_eff, weight_eff)
                r_par_eff[model_bins] += weights12 * r_par
                r_trans_eff[model_bins] += weights12 * r_trans
                z_eff[model_bins] += weights12 * z
                weight_eff[model_bins] += weights12
                weights_dmat[bins] += weights12

            # Combining equation 21 and equation 6 of du Mas des Bourboux et al. 2020
            # we find an equation with 9 terms comming from the product of two eta
            # The variables below stand for 8 of these 9 terms (the first one is
            # pretty trivial)

            """
            We write the full development here (see eq. 20,21,6 of dMdB20)
            xi^{distort}_A = sum_B D_AB xi^{true}_B
            D_AB = 1/W_A sum_{ij in A} w_i w_j sum_{kp in B} ( Eta_ik Eta_jp )
            Eta_ik = deltakron_ik - w_k/sw - w_k dll_i dll_k / swsll

            where dll_i = log_lambda_minus_mean_i
            and swsll   = sum_weights_square_log_lambda_minus_mean
            and sw      = sum_all_weight
            The eta terms in the following do not correspond to the Eta of dMdB20
            but come from the following development

            Ignoring the z factor for now, and only for order1==1 and order2==1

            W_A D_AB
            = sum_{ij} w_i*w_j*
                sum_{kp} ( deltakron_ik - w1_k/sw1 - w1_k*dll1_i*dll1_k / swsll1)
                       * ( deltakron_jp - w2_p/sw2 - w2_p*dll2_j*dll2_p / swsll2)
            = sum_{ij} w_i*w_j*(
                1  (identity term)
                - sum_p w2_p/sw2                            = - sum_p eta1_p
                - sum_k w1_k/sw1                            = - sum_p eta2_p
                + sum_kp (w1_k*w2_p)/(sw1*sw2)              = + sum_kp eta5_kp
                - sum_p w2_p*dll2_j*dll2_p/swsll2           = - sum_p eta3_p*dll2_j
                + sum_kp w1_k/sw1*w2_p*dll2_j*dll2_p/swsll2 = + sum_kp eta6_kp*dll2_j
                - sum_k w1_k*dll1_i*dll1_k/swsll1           = - sum_k eta4_k*dll1_i
                + sum_kp w2_p/sw2*w1_k*dll1_i*dll1_k/swsll1 = + sum_kp eta7_kp*dll1_i
                + sum_kp w1_k*dll1_i*dll1_k/swsll1
                         * w2_p*dll2_j*dll2_p/swsll2        = + sum_kp eta8_kp
                                                                  *dll1_i*dll1_j
            in case of a selection of pairs per redshift bin,
            we want to select on i,j (indices of the deltas of the pairs)
            but NOT k,p (indices of all the pairs in the forests used for continuum
            fitting).
            however the algorithm loops only once through the indices, so
            we have to keep track of which term to keep and which term to discard
            when outside of the selection

            """

            # first eta, first term: kronecker delta
            # second eta, second term: weight/sum(weights)
            eta1[i + num_pixels1 * model_bins] += zfac * weights2[j] / sum_weights2

            # first eta, second term: weight/sum(weights)
            # second eta, first term: kronecker delta
            eta2[j + num_pixels2 * model_bins] += zfac * weights1[i] / sum_weights1

            # first eta, second term: weight/sum(weights)
            # second eta, second term: weight/sum(weights)
            eta5[model_bins] += zfac * weights12 / sum_weights1 / sum_weights2

            if order2 == 1:
                # first eta, first term: kronecker delta
                # second eta, third term: (non-zero only for order=1)
                #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                #   sum(weight*(Lambda-bar(Lambda)**2))
                eta3[i + num_pixels1 * model_bins] += (
                    zfac
                    * weights2[j]
                    * log_lambda_minus_mean2[j]
                    / sum_weights_square_log_lambda_minus_mean2
                )

                # first eta, second term: weight/sum(weights)
                # second eta, third term: (non-zero only for order=1)
                #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                #   sum(weight*(Lambda-bar(Lambda)**2))
                eta6[model_bins] += (
                    zfac
                    * weights1[i]
                    / sum_weights1
                    * (
                        weights2[j]
                        * log_lambda_minus_mean2[j]
                        / sum_weights_square_log_lambda_minus_mean2
                    )
                )
            if order1 == 1:
                # first eta, third term: (non-zero only for order=1)
                #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                #   sum(weight*(Lambda-bar(Lambda)**2))
                # second eta, first term: kronecker delta
                eta4[j + num_pixels2 * model_bins] += (
                    zfac
                    * weights1[i]
                    * log_lambda_minus_mean1[i]
                    / sum_weights_square_log_lambda_minus_mean1
                )
                # first eta, third term: (non-zero only for order=1)
                #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                #   sum(weight*(Lambda-bar(Lambda)**2))
                # second eta, second term: weight/sum(weights)
                eta7[model_bins] += (
                    zfac
                    * weights2[j]
                    / sum_weights2
                    * (
                        weights1[i]
                        * log_lambda_minus_mean1[i]
                        / sum_weights_square_log_lambda_minus_mean1
                    )
                )
                if order2 == 1:
                    # first eta, third term: (non-zero only for order=1)
                    #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                    #   sum(weight*(Lambda-bar(Lambda)**2))
                    # second eta, third term: (non-zero only for order=1)
                    #   weight*(Lambda-bar(Lambda))*(Lambda-bar(Lambda))/
                    #   sum(weight*(Lambda-bar(Lambda)**2)
                    eta8[model_bins] += (
                        zfac
                        * weights1[i]
                        * log_lambda_minus_mean1[i]
                        * weights2[j]
                        * log_lambda_minus_mean2[j]
                        / sum_weights_square_log_lambda_minus_mean1
                        / sum_weights_square_log_lambda_minus_mean2
                    )

    # Now add all the contributions together
    unique_bins_model = np.unique(
        all_model_bins
    )  # includes bins outside of redshift bin

    num_selected_pairs = counter_of_selected_pairs
    for pair in range(num_selected_pairs):
        i = all_selected_i[pair]
        j = all_selected_j[pair]
        bins = all_selected_data_bins[pair]
        if bins < 0:
            raise IndexError("negative bin index")
        model_bins = all_selected_model_bins[pair]
        weights12 = weights1[i] * weights2[j]
        # first eta, first term: kronecker delta
        # second eta, first term: kronecker delta
        dmat_bin = model_bins + num_model_bins_r_par * num_model_bins_r_trans * bins
        # default cf.alpha = args.z_evol = 2.9
        # cf.alpha2 = cf.alpha for auto-correlation
        # and cf.alpha2 = args.z_evol2 = 2.9 for cross-correlation with other deltas
        # this scale factor was applied to all of the eta terms above
        # but not yet to the first term
        if redshift_evolution_in_distortion_matrix:
            zfac = (((1 + z1[i]) / (1 + z_ref)) ** (alpha - 1)) * (
                ((1 + z2[j]) / (1 + z_ref)) ** (alpha2 - 1)
            )
        else:
            zfac = 1
        dmat[dmat_bin] += weights12 * zfac

        # rest of the terms
        for k in unique_bins_model:  # includes bins outside of redshift bin
            dmat_bin = k + num_model_bins_r_par * num_model_bins_r_trans * bins
            dmat[dmat_bin] += weights12 * (
                eta5[k]
                + +eta6[k] * log_lambda_minus_mean2[j]
                + +eta7[k] * log_lambda_minus_mean1[i]
                + +eta8[k] * log_lambda_minus_mean1[i] * log_lambda_minus_mean2[j]
                - eta1[i + num_pixels1 * k]
                - eta2[j + num_pixels2 * k]
                - eta3[i + num_pixels1 * k] * log_lambda_minus_mean2[j]
                - eta4[j + num_pixels2 * k] * log_lambda_minus_mean1[i]
            )


def compute_metal_dmat(healpixs, abs_igm1="LYA", abs_igm2="SiIII(1207)"):
    """Computes the metal distortion matrix for each of the healpixs.

    Args:
        healpixs: array of ints
            List of healpix numbers
        abs_igm1: str - default: "LYA"
            Name of the absorption in picca.constants defining the
            redshift of the forest pixels
        abs_igm2: str - default: "SiIII(1207)"
            Name of the second absorption in picca.constants defining the
            redshift of the forest pixels


    Returns:
        The following variables:
            weights_dmat: Total weight in the distortion matrix pixels
            dmat: The distortion matrix
            r_par_eff: Effective parallel distance of the distortion matrix
                pixels
            r_trans_eff: Effective transverse distance of the distortion matrix
                pixels
            z_eff: Effective redshift of the distortion matrix pixels
            weight_eff: Effective weight of the distortion matrix pixels
            num_pairs: Total number of pairs
            num_pairs_used: Number of used pairs
    """
    dmat = np.zeros(
        num_bins_r_par
        * num_bins_r_trans
        * num_model_bins_r_trans
        * num_model_bins_r_par
    )
    weights_dmat = np.zeros(num_bins_r_par * num_bins_r_trans)
    r_par_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    r_trans_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    z_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)
    weight_eff = np.zeros(num_model_bins_r_trans * num_model_bins_r_par)

    num_pairs = 0
    num_pairs_used = 0
    for healpix in healpixs:
        if seed_per_healpix:
            np.random.seed(healpix)
        for delta1 in data[healpix]:
            with lock:
                dmatcounter = round(counter.value * 100.0 / num_data, 2)
                if counter.value % 1000 == 0:
                    userprint(
                        "computing metal dmat {} {}: {}%".format(
                            abs_igm1, abs_igm2, dmatcounter
                        )
                    )
                counter.value += 1

            w = np.random.rand(len(delta1.neighbours)) > reject
            num_pairs += len(delta1.neighbours)
            num_pairs_used += w.sum()
            for delta2 in np.array(delta1.neighbours)[w]:
                r_comov1 = delta1.r_comov
                dist_m1 = delta1.dist_m
                z1_abs1 = 10**delta1.log_lambda / constants.ABSORBER_IGM[abs_igm1] - 1
                r_comov1_abs1 = cosmo.get_r_comov(z1_abs1)
                dist_m1_abs1 = cosmo.get_dist_m(z1_abs1)
                weights1 = delta1.weights

                # filter cases where the absorption from the metal is
                # inconsistent with the quasar redshift
                w = z1_abs1 < delta1.z_qso
                r_comov1 = r_comov1[w]
                dist_m1 = dist_m1[w]
                weights1 = weights1[w]
                r_comov1_abs1 = r_comov1_abs1[w]
                dist_m1_abs1 = dist_m1_abs1[w]
                z1_abs1 = z1_abs1[w]

                if remove_same_half_plate_close_pairs:
                    if isinstance(delta1.fiberid, str) or isinstance(
                        delta2.fiberid, str
                    ):
                        raise RuntimeError(
                            "Trying to figure out if two spectra "
                            "come from the same half plate but "
                            "combined reobservations were given"
                        )
                    same_half_plate = (delta1.plate == delta2.plate) and (
                        (delta1.fiberid <= 500 and delta2.fiberid <= 500)
                        or (delta1.fiberid > 500 and delta2.fiberid > 500)
                    )
                else:
                    same_half_plate = False
                ang = delta1.get_angle_between(delta2)
                r_comov2 = delta2.r_comov
                dist_m2 = delta2.dist_m
                z2_abs2 = 10**delta2.log_lambda / constants.ABSORBER_IGM[abs_igm2] - 1
                r_comov2_abs2 = cosmo.get_r_comov(z2_abs2)
                dist_m2_abs2 = cosmo.get_dist_m(z2_abs2)
                weights2 = delta2.weights

                # filter cases where the absorption from the metal is
                # inconsistent with the quasar redshift
                w = z2_abs2 < delta2.z_qso
                r_comov2 = r_comov2[w]
                dist_m2 = dist_m2[w]
                weights2 = weights2[w]
                r_comov2_abs2 = r_comov2_abs2[w]
                dist_m2_abs2 = dist_m2_abs2[w]
                z2_abs2 = z2_abs2[w]

                # compute bins the pairs contribute to
                r_par = (r_comov1[:, None] - r_comov2) * np.cos(ang / 2)
                if not x_correlation:
                    r_par = abs(r_par)

                r_trans = (dist_m1[:, None] + dist_m2) * np.sin(ang / 2)
                weights12 = weights1[:, None] * weights2

                bins_r_par = np.floor(
                    (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
                ).astype(int)
                bins_r_trans = (r_trans / r_trans_max * num_bins_r_trans).astype(int)

                if remove_same_half_plate_close_pairs and same_half_plate:
                    weights12[abs(r_par) < (r_par_max - r_par_min) / num_bins_r_par] = (
                        0.0
                    )

                bins = bins_r_trans + num_bins_r_trans * bins_r_par
                w = (
                    (bins_r_par < num_bins_r_par)
                    & (bins_r_trans < num_bins_r_trans)
                    & (bins_r_par >= 0)
                )
                rebin = np.bincount(bins[w], weights=weights12[w])
                weights_dmat[: len(rebin)] += rebin

                r_par_abs1_abs2 = (r_comov1_abs1[:, None] - r_comov2_abs2) * np.cos(
                    ang / 2
                )

                if not x_correlation:
                    r_par_abs1_abs2 = abs(r_par_abs1_abs2)

                r_trans_abs1_abs2 = (dist_m1_abs1[:, None] + dist_m2_abs2) * np.sin(
                    ang / 2
                )
                z_weight_evol = (
                    (1 + z1_abs1[:, None]) ** (alpha_abs[abs_igm1] - 1)
                    * (1 + z2_abs2) ** (alpha_abs[abs_igm2] - 1)
                    / (1 + z_ref) ** (alpha_abs[abs_igm1] + alpha_abs[abs_igm2] - 2)
                )

                model_bins_r_par = np.floor(
                    (r_par_abs1_abs2 - r_par_min)
                    / (r_par_max - r_par_min)
                    * num_model_bins_r_par
                ).astype(int)
                model_bins_r_trans = (
                    r_trans_abs1_abs2 / r_trans_max * num_model_bins_r_trans
                ).astype(int)
                model_bins = (
                    model_bins_r_trans + num_model_bins_r_trans * model_bins_r_par
                )
                w &= (
                    (model_bins_r_par < num_model_bins_r_par)
                    & (model_bins_r_trans < num_model_bins_r_trans)
                    & (model_bins_r_par >= 0)
                )
                rebin = np.bincount(
                    (
                        model_bins[w]
                        + num_model_bins_r_par * num_model_bins_r_trans * bins[w]
                    ),
                    weights=weights12[w] * z_weight_evol[w],
                )
                dmat[: len(rebin)] += rebin
                rebin = np.bincount(
                    model_bins[w],
                    weights=(r_par_abs1_abs2[w] * weights12[w] * z_weight_evol[w]),
                )
                r_par_eff[: len(rebin)] += rebin
                rebin = np.bincount(
                    model_bins[w],
                    weights=(r_trans_abs1_abs2[w] * weights12[w] * z_weight_evol[w]),
                )
                r_trans_eff[: len(rebin)] += rebin
                rebin = np.bincount(
                    model_bins[w],
                    weights=(
                        (z1_abs1[:, None] + z2_abs2)[w]
                        / 2
                        * weights12[w]
                        * z_weight_evol[w]
                    ),
                )
                z_eff[: len(rebin)] += rebin
                rebin = np.bincount(
                    model_bins[w], weights=weights12[w] * z_weight_evol[w]
                )
                weight_eff[: len(rebin)] += rebin

                if ((not x_correlation) and (abs_igm1 != abs_igm2)) or (
                    x_correlation and (lambda_abs == lambda_abs2)
                ):
                    r_comov1 = delta1.r_comov
                    dist_m1 = delta1.dist_m
                    weights1 = delta1.weights
                    z1_abs2 = (
                        10**delta1.log_lambda / constants.ABSORBER_IGM[abs_igm2] - 1
                    )
                    r_comov1_abs2 = cosmo.get_r_comov(z1_abs2)
                    dist_m1_abs2 = cosmo.get_dist_m(z1_abs2)

                    w = z1_abs2 < delta1.z_qso
                    r_comov1 = r_comov1[w]
                    dist_m1 = dist_m1[w]
                    weights1 = weights1[w]
                    z1_abs2 = z1_abs2[w]
                    r_comov1_abs2 = r_comov1_abs2[w]
                    dist_m1_abs2 = dist_m1_abs2[w]

                    r_comov2 = delta2.r_comov
                    dist_m2 = delta2.dist_m
                    weights2 = delta2.weights
                    z2_abs1 = (
                        10**delta2.log_lambda / constants.ABSORBER_IGM[abs_igm1] - 1
                    )
                    r_comov2_abs1 = cosmo.get_r_comov(z2_abs1)
                    dist_m2_abs1 = cosmo.get_dist_m(z2_abs1)

                    w = z2_abs1 < delta2.z_qso
                    r_comov2 = r_comov2[w]
                    dist_m2 = dist_m2[w]
                    weights2 = weights2[w]
                    z2_abs1 = z2_abs1[w]
                    r_comov2_abs1 = r_comov2_abs1[w]
                    dist_m2_abs1 = dist_m2_abs1[w]

                    r_par = (r_comov1[:, None] - r_comov2) * np.cos(ang / 2)
                    if not x_correlation:
                        r_par = abs(r_par)

                    r_trans = (dist_m1[:, None] + dist_m2) * np.sin(ang / 2)
                    weights12 = weights1[:, None] * weights2

                    bins_r_par = np.floor(
                        (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
                    ).astype(int)
                    bins_r_trans = (r_trans / r_trans_max * num_bins_r_trans).astype(
                        int
                    )
                    if remove_same_half_plate_close_pairs and same_half_plate:
                        weights12[
                            abs(r_par) < (r_par_max - r_par_min) / num_bins_r_par
                        ] = 0.0
                    bins = bins_r_trans + num_bins_r_trans * bins_r_par
                    w = (
                        (bins_r_par < num_bins_r_par)
                        & (bins_r_trans < num_bins_r_trans)
                        & (bins_r_par >= 0)
                    )
                    rebin = np.bincount(bins[w], weights=weights12[w])
                    weights_dmat[: len(rebin)] += rebin
                    r_par_abs2_abs1 = (r_comov1_abs2[:, None] - r_comov2_abs1) * np.cos(
                        ang / 2
                    )
                    if not x_correlation:
                        r_par_abs2_abs1 = abs(r_par_abs2_abs1)

                    r_trans_abs2_abs1 = (dist_m1_abs2[:, None] + dist_m2_abs1) * np.sin(
                        ang / 2
                    )
                    z_weight_evol = (
                        (1 + z1_abs2[:, None]) ** (alpha_abs[abs_igm2] - 1)
                        * (1 + z2_abs1) ** (alpha_abs[abs_igm1] - 1)
                        / (1 + z_ref) ** (alpha_abs[abs_igm1] + alpha_abs[abs_igm2] - 2)
                    )

                    model_bins_r_par = np.floor(
                        (r_par_abs2_abs1 - r_par_min)
                        / (r_par_max - r_par_min)
                        * num_model_bins_r_par
                    ).astype(int)
                    model_bins_r_trans = (
                        r_trans_abs2_abs1 / r_trans_max * num_model_bins_r_trans
                    ).astype(int)
                    model_bins = (
                        model_bins_r_trans + num_model_bins_r_trans * model_bins_r_par
                    )
                    w &= (
                        (model_bins_r_par < num_model_bins_r_par)
                        & (model_bins_r_trans < num_model_bins_r_trans)
                        & (model_bins_r_par >= 0)
                    )

                    rebin = np.bincount(
                        model_bins[w],
                        weights=(r_par_abs2_abs1[w] * weights12[w] * z_weight_evol[w]),
                    )
                    r_par_eff[: len(rebin)] += rebin
                    rebin = np.bincount(
                        model_bins[w],
                        weights=(
                            r_trans_abs2_abs1[w] * weights12[w] * z_weight_evol[w]
                        ),
                    )
                    r_trans_eff[: len(rebin)] += rebin
                    rebin = np.bincount(
                        model_bins[w],
                        weights=(
                            (z1_abs2[:, None] + z2_abs1)[w]
                            / 2
                            * weights12[w]
                            * z_weight_evol[w]
                        ),
                    )
                    z_eff[: len(rebin)] += rebin
                    rebin = np.bincount(
                        model_bins[w], weights=weights12[w] * z_weight_evol[w]
                    )
                    weight_eff[: len(rebin)] += rebin

                    rebin = np.bincount(
                        (
                            model_bins[w]
                            + num_model_bins_r_par * num_model_bins_r_trans * bins[w]
                        ),
                        weights=weights12[w] * z_weight_evol[w],
                    )
                    dmat[: len(rebin)] += rebin
            setattr(delta1, "neighbours", None)

    dmat = dmat.reshape(
        num_bins_r_par * num_bins_r_trans, num_model_bins_r_par * num_model_bins_r_trans
    )
    return (
        weights_dmat,
        dmat,
        r_par_eff,
        r_trans_eff,
        z_eff,
        weight_eff,
        num_pairs,
        num_pairs_used,
    )


@njit(cache=True)
def compute_xi_1d_pairs(
    row_bins,
    row_weighted_delta,
    row_weights,
    column_bins,
    column_weighted_delta,
    column_weights,
    numerator,
    weight_sum,
    count,
    num_bins,
):
    """Accumulate all pixel pairs of two forests in the 1D wavelength-pair table.

    Every ordered pair (i, j), with pixel i from the row forest and pixel j from
    the column forest, is added to the flattened bin
    ``row_bins[i] * num_bins + column_bins[j]``. Pairs are summed one by one, so
    several pixels of the same forest falling in one wavelength bin (e.g. for
    linear-wavelength pixels in log-wavelength bins) are all accumulated, and no
    dense pixel-pair temporaries are allocated. For the autocorrelation, pass the
    same forest as rows and columns.

    Parameters
    ----------
    row_bins : ndarray of int, shape (n_row,)
        Wavelength bin of each pixel of the row forest; repeated bins are allowed.
    row_weighted_delta : ndarray of float, shape (n_row,)
        Weight times delta for each pixel of the row forest.
    row_weights : ndarray of float, shape (n_row,)
        Weight of each pixel of the row forest.
    column_bins : ndarray of int, shape (n_column,)
        Wavelength bin of each pixel of the column forest.
    column_weighted_delta : ndarray of float, shape (n_column,)
        Weight times delta for each pixel of the column forest.
    column_weights : ndarray of float, shape (n_column,)
        Weight of each pixel of the column forest.
    numerator : ndarray of float, shape (num_bins**2,)
        Sum of weighted delta products, updated in place.
    weight_sum : ndarray of float, shape (num_bins**2,)
        Sum of pair weights, updated in place.
    count : ndarray of int64, shape (num_bins**2,)
        Number of pairs with positive weight, updated in place.
    num_bins : int
        Number of wavelength bins.

    Raises
    ------
    IndexError
        If any row or column bin lies outside [0, num_bins). numba does not
        check array bounds, so without this check such a bin would write
        outside the accumulation arrays instead of failing.
    """
    # Check the bins before accumulating: the cost is linear in the number of
    # pixels, against the quadratic cost of the pair sum below.
    for i in range(row_bins.size):
        if row_bins[i] < 0 or row_bins[i] >= num_bins:
            raise IndexError("Xi1D row wavelength bin outside [0, num_bins)")
    for j in range(column_bins.size):
        if column_bins[j] < 0 or column_bins[j] >= num_bins:
            raise IndexError("Xi1D column wavelength bin outside [0, num_bins)")

    for i in range(row_bins.size):
        row_offset = row_bins[i] * num_bins
        for j in range(column_bins.size):
            index = row_offset + column_bins[j]
            pair_weight = row_weights[i] * column_weights[j]
            numerator[index] += row_weighted_delta[i] * column_weighted_delta[j]
            weight_sum[index] += pair_weight
            count[index] += pair_weight > 0.0


def compile_xi_1d_pairs():
    """Compile compute_xi_1d_pairs for the argument types of the loaded forests.

    The kernel is called once, on the first forest of each field, with
    throw-away accumulation arrays. Calling this in the parent process before a
    fork-based pool is created lets every worker inherit the compiled kernel,
    instead of all workers compiling it, and writing the on-disk numba cache,
    at the same time.

    Notes
    -----
    Reads the module variables data, data2, x_correlation, num_pixels,
    log_lambda_min, log_lambda_max and delta_log_lambda, which must be set
    beforehand. numba compiles one specialization per set of argument types,
    so the arrays are built exactly as in compute_xi_1d and
    compute_xi_1d_cross. Does nothing if a field holds no forest.
    """
    first_forests = [forests[0] for forests in data.values() if len(forests) > 0]
    if len(first_forests) == 0:
        return
    row_inputs = column_inputs = select_xi_1d_pixels(first_forests[0])

    if x_correlation:
        first_forests2 = [forests[0] for forests in data2.values() if len(forests) > 0]
        if len(first_forests2) == 0:
            return
        # As in compute_xi_1d_cross, rows come from the second field.
        row_inputs = select_xi_1d_pixels(first_forests2[0])

    compute_xi_1d_pairs(
        *row_inputs,
        *column_inputs,
        np.zeros(num_pixels**2),
        np.zeros(num_pixels**2),
        np.zeros(num_pixels**2, dtype=np.int64),
        num_pixels,
    )


def select_xi_1d_pixels(delta):
    """Select the pixels of a forest within the Xi1D wavelength range.

    Parameters
    ----------
    delta : picca.delta.Delta
        Forest with attributes log_lambda, weights and delta.

    Returns
    -------
    bins : ndarray of int, shape (n_selected,)
        Log-wavelength bin of each selected pixel, rounded to the nearest bin
        centre on the grid log_lambda_min + k * delta_log_lambda.
    delta_times_weight : ndarray of float, shape (n_selected,)
        Weight times delta of each selected pixel.
    weights : ndarray of float, shape (n_selected,)
        Weight of each selected pixel.
    """
    select = delta.log_lambda <= log_lambda_max
    select &= delta.log_lambda >= log_lambda_min
    bins = (
        (delta.log_lambda[select] - log_lambda_min) / delta_log_lambda + 0.5
    ).astype(int)
    delta_times_weight = delta.weights[select] * delta.delta[select]
    weights = delta.weights[select]
    return bins, delta_times_weight, weights


def compute_xi_1d(healpix):
    """Computes the 1D autocorrelation from deltas from the same forest

    Args:
        healpix: ints
            A healpix number

    Returns:
        The following variables:
            weights1d: Total weights for the 1d correlation function
            xi1d: The 1d correlation function
            num_pairs1d: Number of pairs for the 1d correlation function
    """
    xi1d = np.zeros(num_pixels**2)
    weights1d = np.zeros(num_pixels**2)
    num_pairs1d = np.zeros(num_pixels**2, dtype=np.int64)

    for delta in data[healpix]:
        with lock:
            xicounter = round(counter.value * 100.0 / num_data, 2)
            if counter.value % 1000 == 0:
                userprint(("computing xi: {}%").format(xicounter))
            counter.value += 1

        bins, delta_times_weight, weights = select_xi_1d_pixels(delta)
        compute_xi_1d_pairs(
            bins,
            delta_times_weight,
            weights,
            bins,
            delta_times_weight,
            weights,
            xi1d,
            weights1d,
            num_pairs1d,
            num_pixels,
        )

    w = weights1d > 0
    xi1d[w] /= weights1d[w]
    return weights1d, xi1d, num_pairs1d


def compute_xi_1d_cross(healpix):
    """Computes the 1D cross-correlation from deltas from the same forest

    Args:
        healpix: ints
            A healpix number

    Returns:
        The following variables:
            weights1d: Total weights for the 1d correlation function
            xi1d: The 1d correlation function
            num_pairs1d: Number of pairs for the 1d correlation function
    """
    xi1d = np.zeros(num_pixels**2)
    weights1d = np.zeros(num_pixels**2)
    num_pairs1d = np.zeros(num_pixels**2, dtype=np.int64)

    for delta1 in data[healpix]:
        with lock:
            xicounter = round(counter.value * 100.0 / num_data, 2)
            if counter.value % 1000 == 0:
                userprint(("computing xi: {}%").format(xicounter))
            counter.value += 1

        bins1, delta_times_weight1, weights1 = select_xi_1d_pixels(delta1)

        thingids = [delta2.thingid for delta2 in data2[healpix]]
        neighbours = data2[healpix][np.isin(thingids, [delta1.thingid])]
        for delta2 in neighbours:
            bins2, delta_times_weight2, weights2 = select_xi_1d_pixels(delta2)
            # Rows are wavelength bins of the second forest and columns those of
            # the first, as in the original flattened index bins1 + num_pixels * bins2.
            compute_xi_1d_pairs(
                bins2,
                delta_times_weight2,
                weights2,
                bins1,
                delta_times_weight1,
                weights1,
                xi1d,
                weights1d,
                num_pairs1d,
                num_pixels,
            )

    w = weights1d > 0
    xi1d[w] /= weights1d[w]
    return weights1d, xi1d, num_pairs1d


def compute_wick_terms(healpixs):
    """
    Computes the Wick expansion terms of the covariance matrix for the auto-
    correlation analysis

    Each of the terms represents the contribution of different type of pairs as
    illustrated in figure A.1 from Delubac et al. 2015

    Args:
        healpixs: array of ints
            List of healpix numbers

    Returns:
        The following variables:
            weights_wick: Total weight in the covariance matrix pixels from all
                terms in the Wick expansion
            num_pairs_wick: Number of pairs in the covariance matrix pixels
            num_pairs: Total number of pairs
            num_pairs_used: Total number of used pairs
            t1: Wick expansion, term 1
            t2: Wick expansion, term 2
            t3: Wick expansion, term 3
            t4: Wick expansion, term 4
            t5: Wick expansion, term 5
            t6: Wick expansion, term 6
    """
    t1 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    t2 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    t3 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    t4 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    t5 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    t6 = np.zeros(
        (num_bins_r_par * num_bins_r_trans, num_bins_r_par * num_bins_r_trans)
    )
    weights_wick = np.zeros(num_bins_r_par * num_bins_r_trans)
    num_pairs_wick = np.zeros(num_bins_r_par * num_bins_r_trans, dtype=np.int64)
    num_pairs = 0
    num_pairs_used = 0

    for healpix in healpixs:
        w = np.random.rand(len(data[healpix])) > reject
        num_pairs += len(data[healpix])
        num_pairs_used += w.sum()
        if w.sum() == 0:
            continue

        for delta1 in [delta for index, delta in enumerate(data[healpix]) if w[index]]:
            with lock:
                xicounter = round(counter.value * 100.0 / num_data / (1.0 - reject), 2)
                if counter.value % 1000 == 0:
                    userprint(("computing xi: {}%").format(xicounter))
                counter.value += 1

            if len(delta1.neighbours) == 0:
                continue

            variance_1d_1 = get_variance_1d[delta1.fname](delta1.log_lambda)
            weights1 = delta1.weights
            weighted_xi_1d_1 = (
                (weights1 * weights1[:, None])
                * xi_1d[delta1.fname](
                    abs(delta1.log_lambda - delta1.log_lambda[:, None])
                )
                * np.sqrt(variance_1d_1 * variance_1d_1[:, None])
            )
            r_comov1 = delta1.r_comov
            z1 = delta1.z

            for index2, delta2 in enumerate(delta1.neighbours):
                ang12 = delta1.get_angle_between(delta2)

                variance_1d_2 = get_variance_1d[delta2.fname](delta2.log_lambda)
                weights2 = delta2.weights
                weighted_xi_1d_2 = (
                    (weights2 * weights2[:, None])
                    * xi_1d[delta2.fname](
                        abs(delta2.log_lambda - delta2.log_lambda[:, None])
                    )
                    * np.sqrt(variance_1d_2 * variance_1d_2[:, None])
                )
                r_comov2 = delta2.r_comov
                z2 = delta2.z

                compute_wickT123_pairs(
                    r_comov1,
                    r_comov2,
                    ang12,
                    weights1,
                    delta2.weights,
                    z1,
                    z2,
                    weighted_xi_1d_1,
                    weighted_xi_1d_2,
                    weights_wick,
                    num_pairs_wick,
                    t1,
                    t2,
                    t3,
                )
                if max_diagram <= 3:
                    continue

                ### delta3 and delta2 have the same 'fname'
                for delta3 in delta1.neighbours[:index2]:
                    ang13 = delta1.get_angle_between(delta3)
                    ang23 = delta2.get_angle_between(delta3)

                    variance_1d_3 = get_variance_1d[delta3.fname](delta3.log_lambda)
                    weights3 = delta3.weights
                    weighted_xi_1d_3 = (
                        (weights3 * weights3[:, None])
                        * xi_1d[delta3.fname](
                            abs(delta3.log_lambda - delta3.log_lambda[:, None])
                        )
                        * np.sqrt(variance_1d_3 * variance_1d_3[:, None])
                    )
                    r_comov3 = delta3.r_comov
                    z3 = delta3.z

                    compute_wickT45_pairs(
                        r_comov1,
                        r_comov2,
                        r_comov3,
                        ang12,
                        ang13,
                        ang23,
                        weights1,
                        weights2,
                        weights3,
                        z1,
                        z2,
                        z3,
                        weighted_xi_1d_1,
                        weighted_xi_1d_2,
                        weighted_xi_1d_3,
                        delta1.fname,
                        delta2.fname,
                        delta3.fname,
                        t4,
                        t5,
                    )

                ### TODO: when there is two different catalogs
                ### delta3 and delta1 have the same 'fname'

    return (
        weights_wick,
        num_pairs_wick,
        num_pairs,
        num_pairs_used,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
    )


@njit
def compute_wickT123_pairs(
    r_comov1,
    r_comov2,
    ang,
    weights1,
    weights2,
    z1,
    z2,
    weighted_xi_1d_1,
    weighted_xi_1d_2,
    weights_wick,
    num_pairs_wick,
    t1,
    t2,
    t3,
):
    """
    Computes the Wick expansion terms 1, 2, and 3 of a given pair of forests

    Each of the terms represents the contribution of different type of pairs as
    illustrated in figure A.1 from Delubac et al. 2015

    Args:
        r_comov1: array of floats
            Comoving distance (in Mpc/h) for forest 1
        r_comov2: array of floats
            Comoving distance (in Mpc/h) for forest 2
        ang: array of floats
            Angular separation between pixels in forests 1 and 2
        weights1: array of floats
            Weights for forest 1
        weights2: array of floats
            Weights for forest 2
        z1: array of floats
            Redshifts for forest 1
        z2: array of floats
            Redshifts for forest 2
        weighted_xi_1d_1: array of floats
            Weighted 1D correlation function for forest 1
        weighted_xi_1d_2: array of floats
            Weighted 1D correlation function for forest 2
        weights_wick: array of floats
            Total weight in the covariance matrix pixels
        num_pairs_wick: array of floats
            Total number of pairs in the covariance matrix pixels
        t1: array of floats
            Wick expansion, term 1
        t2: array of floats
            Wick expansion, term 2
        t3: array of floats
            Wick expansion, term 3
    """
    num_pixels1 = len(r_comov1)
    num_pixels2 = len(r_comov2)
    i1 = np.arange(num_pixels1)
    i2 = np.arange(num_pixels2)
    z_weight_evol1 = ((1 + z1) / (1 + z_ref)) ** (alpha - 1)
    z_weight_evol2 = ((1 + z2) / (1 + z_ref)) ** (alpha2 - 1)
    w = np.zeros((num_pixels1, num_pixels2))

    wsum = 0
    for ind2 in i2:  # first figure out how many elements there are
        for ind1 in i1:
            r_par = (r_comov1[ind1] - r_comov2[ind2]) * np.cos(ang / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov2[ind2]) * np.sin(ang / 2)
            w[ind1, ind2] = (
                (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
            )
            if w[ind1, ind2] > 0:
                wsum += 1
    if wsum == 0:
        return

    bins = np.zeros(wsum, dtype=np.int64)
    bins_forest = np.zeros(wsum, dtype=np.int64)
    weights12 = np.zeros(wsum)
    weight1 = np.zeros(wsum)
    weight2 = np.zeros(wsum)
    z_weight_evol = np.zeros(wsum)

    ind = 0
    for ind2 in i2:
        for ind1 in i1:
            if w[ind1, ind2] == 0:
                continue
            bins[ind] = ind1 + num_pixels1 * ind2
            r_par = (r_comov1[ind1] - r_comov2[ind2]) * np.cos(ang / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov2[ind2]) * np.sin(ang / 2)
            bin_r_par = int(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bin_r_trans = int(r_trans / r_trans_max * num_bins_r_trans)
            bins_forest[ind] = bin_r_trans + num_bins_r_trans * bin_r_par
            weights12[ind] = weights1[ind1] * weights2[ind2]
            weight1[ind] = weights1[ind1]
            weight2[ind] = weights2[ind2]
            z_weight_evol[ind] = z_weight_evol1[ind1] * z_weight_evol2[ind2]
            ind += 1

    for index1 in range(bins_forest.size):
        p1 = bins_forest[index1]
        i1 = bins[index1] % num_pixels1
        j1 = (bins[index1] - i1) // num_pixels1
        weights_wick[p1] += weights12[index1]
        num_pairs_wick[p1] += 1
        t1[p1, p1] += weights12[index1] * z_weight_evol[index1]

        for index2 in range(index1 + 1, bins_forest.size):
            p2 = bins_forest[index2]
            i2 = bins[index2] % num_pixels1
            j2 = (bins[index2] - i2) // num_pixels1
            if i1 == i2:
                prod = weighted_xi_1d_2[j1, j2] * weight1[index1] * z_weight_evol1[i1]
                t2[p1, p2] += prod
                t2[p2, p1] += prod
            elif j1 == j2:
                prod = weighted_xi_1d_1[i1, i2] * weight2[index2] * z_weight_evol2[j1]
                t2[p1, p2] += prod
                t2[p2, p1] += prod
            else:
                prod = weighted_xi_1d_1[i1, i2] * weighted_xi_1d_2[j1, j2]
                t3[p1, p2] += prod
                t3[p2, p1] += prod

    return


@njit
def compute_wickT45_pairs(
    r_comov1,
    r_comov2,
    r_comov3,
    ang12,
    ang13,
    ang23,
    weights1,
    weights2,
    weights3,
    z1,
    z2,
    z3,
    weighted_xi_1d_1,
    weighted_xi_1d_2,
    weighted_xi_1d_3,
    fname1,
    fname2,
    fname3,
    t4,
    t5,
):
    """
    Computes the Wick expansion terms 4 and 5 of a given set of 3 forests

    Each of the terms represents the contribution of different type of pairs as
    illustrated in figure A.1 from Delubac et al. 2015

    Args:
        r_comov1: array of floats
            Comoving distance (in Mpc/h) for forest 1
        r_comov2: array of floats
            Comoving distance (in Mpc/h) for forest 2
        r_comov3: array of floats
            Comoving distance (in Mpc/h) for forest 3
        ang12: array of floats
            Angular separation between pixels in forests 1 and 2
        ang13: array of floats
            Angular separation between pixels in forests 1 and 3
        ang23: array of floats
            Angular separation between pixels in forests 2 and 3
        weights1: array of floats
            Weights for forest 1
        weights2: array of floats
            Weights for forest 2
        weights3: array of floats
            Weights for forest 3
        weighted_xi_1d_1: array of floats
            Weighted 1D correlation function for forest 1
        weighted_xi_1d_2: array of floats
            Weighted 1D correlation function for forest 2
        weighted_xi_1d_3: array of floats
            Weighted 1D correlation function for forest 3
        fname1: string
            Flag name identifying the group of deltas for forest 1
        fname2: string
            Flag name identifying the group of deltas for forest 2
        fname3: string
            Flag name identifying the group of deltas for forest 3
        t4: array of floats
            Wick expansion, term 4
        t5: array of floats
            Wick expansion, term 5
    """
    warnings.warn(
        "Currently using a slow non-jit compiled function compute_wickT45_pairs, this will be deprecated as a faster one exists!"
    )

    ### forest-1 x forest-2
    r_par = (r_comov1[:, None] - r_comov2) * np.cos(ang12 / 2.0)
    if not x_correlation:
        r_par = np.absolute(r_par)
    r_trans = (r_comov1[:, None] + r_comov2) * np.sin(ang12 / 2.0)
    bins1_12 = (np.arange(r_comov1.size)[:, None] * np.ones(r_comov2.size)).astype(int)
    bins2_12 = (np.ones(r_comov1.size)[:, None] * np.arange(r_comov2.size)).astype(int)
    w = (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
    if w.sum() == 0:
        return
    bins_r_par = np.floor(
        (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
    ).astype(int)
    bins_r_trans = (r_trans / r_trans_max * num_bins_r_trans).astype(int)
    bins_forest12 = bins_r_trans + num_bins_r_trans * bins_r_par
    bins_forest12[~w] = 0
    xi12 = xi_wick["{}_{}".format(fname1, fname2)][bins_forest12]
    xi12[~w] = 0.0

    bins_forest12 = bins_forest12[w]
    bins1_12 = bins1_12[w]
    bins2_12 = bins2_12[w]

    ### forest-1 x forest-3
    r_par = (r_comov1[:, None] - r_comov3) * np.cos(ang13 / 2.0)
    if not x_correlation:
        r_par = np.absolute(r_par)
    r_trans = (r_comov1[:, None] + r_comov3) * np.sin(ang13 / 2.0)
    bins1_13 = (np.arange(r_comov1.size)[:, None] * np.ones(r_comov3.size)).astype(int)
    bins3_13 = (np.ones(r_comov1.size)[:, None] * np.arange(r_comov3.size)).astype(int)
    w = (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
    if w.sum() == 0:
        return
    bins_r_par = np.floor(
        (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
    ).astype(int)
    bins_r_trans = (r_trans / r_trans_max * num_bins_r_trans).astype(int)
    bins_forest13 = bins_r_trans + num_bins_r_trans * bins_r_par
    bins_forest13[~w] = 0
    xi13 = xi_wick["{}_{}".format(fname1, fname3)][bins_forest12]
    xi13[~w] = 0.0

    bins_forest12 = bins_forest12[w]
    bins1_13 = bins1_13[w]
    bins3_13 = bins3_13[w]

    ### forest-2 x forest-3
    r_par = (r_comov2[:, None] - r_comov3) * np.cos(ang23 / 2.0)
    if not x_correlation:
        r_par = np.absolute(r_par)
    r_trans = (r_comov2[:, None] + r_comov3) * np.sin(ang23 / 2.0)
    bins2_23 = (np.arange(r_comov2.size)[:, None] * np.ones(r_comov3.size)).astype(int)
    bins3_23 = (np.ones(r_comov2.size)[:, None] * np.arange(r_comov3.size)).astype(int)
    w = (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
    if w.sum() == 0:
        return
    bins_r_par = np.floor(
        (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
    ).astype(int)
    bins_r_trans = (r_trans / r_trans_max * num_bins_r_trans).astype(int)
    bins_forest23 = bins_r_trans + num_bins_r_trans * bins_r_par
    bins_forest23[~w] = 0
    xi23 = xi_wick["{}_{}".format(fname2, fname3)][bins_forest23]
    xi23[~w] = 0.0

    bins_forest23 = bins_forest23[w]
    bins2_23 = bins2_23[w]
    bins3_23 = bins3_23[w]

    ### Wick t4 and t5
    for index1, p1 in enumerate(bins_forest12):
        selected_bin1_12 = bins1_12[index1]
        selected_bin2_12 = bins2_12[index1]

        for index2, p2 in enumerate(bins_forest12):
            selected_bin1_13 = bins1_13[index2]
            selected_bin3_13 = bins3_13[index2]

            select_xi23 = xi23[selected_bin2_12, selected_bin3_13]
            if selected_bin1_12 == selected_bin1_13:
                # TODO: work on the good formula
                prod = weights1[selected_bin1_12] * select_xi23
                t4[p1, p2] += prod
                t4[p2, p1] += prod
            else:
                # TODO: work on the good formula
                prod = (
                    weighted_xi_1d_1[selected_bin1_12, selected_bin1_13] * select_xi23
                )
                t5[p1, p2] += prod
                t5[p2, p1] += prod

    return


# TODO: this should be completed at some point, the function above did not work either, and numba-ing the output dict is not simple
@njit
def compute_wickT45_pairs_fast(
    r_comov1,
    r_comov2,
    r_comov3,
    ang12,
    ang13,
    ang23,
    weights1,
    weights2,
    weights3,
    z1,
    z2,
    z3,
    weighted_xi_1d_1,
    weighted_xi_1d_2,
    weighted_xi_1d_3,
    fname1,
    fname2,
    fname3,
    t4,
    t5,
):
    """
    Computes the Wick expansion terms 4 and 5 of a given set of 3 forests

    Each of the terms represents the contribution of different type of pairs as
    illustrated in figure A.1 from Delubac et al. 2015

    Args:
        r_comov1: array of floats
            Comoving distance (in Mpc/h) for forest 1
        r_comov2: array of floats
            Comoving distance (in Mpc/h) for forest 2
        r_comov3: array of floats
            Comoving distance (in Mpc/h) for forest 3
        ang12: array of floats
            Angular separation between pixels in forests 1 and 2
        ang13: array of floats
            Angular separation between pixels in forests 1 and 3
        ang23: array of floats
            Angular separation between pixels in forests 2 and 3
        weights1: array of floats
            Weights for forest 1
        weights2: array of floats
            Weights for forest 2
        weights3: array of floats
            Weights for forest 3
        weighted_xi_1d_1: array of floats
            Weighted 1D correlation function for forest 1
        weighted_xi_1d_2: array of floats
            Weighted 1D correlation function for forest 2
        weighted_xi_1d_3: array of floats
            Weighted 1D correlation function for forest 3
        fname1: string
            Flag name identifying the group of deltas for forest 1
        fname2: string
            Flag name identifying the group of deltas for forest 2
        fname3: string
            Flag name identifying the group of deltas for forest 3
        t4: array of floats
            Wick expansion, term 4
        t5: array of floats
            Wick expansion, term 5
    """
    ### forest-1 x forest-2
    num_pixels1 = len(r_comov1)
    num_pixels2 = len(r_comov2)
    num_pixels3 = len(r_comov3)

    i1 = np.arange(num_pixels1)
    i2 = np.arange(num_pixels2)
    i3 = np.arange(num_pixels3)

    w = np.zeros((num_pixels1, num_pixels2))

    wsum = 0
    for ind2 in i2:  # first figure out how many elements there are
        for ind1 in i1:
            r_par = (r_comov1[ind1] - r_comov2[ind2]) * np.cos(ang12 / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov2[ind2]) * np.sin(ang12 / 2)
            w[ind1, ind2] = (
                (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
            )
            if w[ind1, ind2] > 0:
                wsum += 1
    if wsum == 0:
        return

    bins1_12 = np.zeros(wsum, dtype=np.int64)
    bins2_12 = np.zeros(wsum, dtype=np.int64)
    bins_forest12 = np.zeros(wsum, dtype=np.int64)

    ind = 0
    for ind2 in i2:
        for ind1 in i1:
            if w[ind1, ind2] == 0:
                continue
            r_par = (r_comov1[ind1] - r_comov2[ind2]) * np.cos(ang12 / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov2[ind2]) * np.sin(ang12 / 2)
            bins1_12[ind] = ind1
            bins2_12[ind] = ind2
            bin_r_par = int(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bin_r_trans = int(r_trans / r_trans_max * num_bins_r_trans)
            bins_forest12[ind] = bin_r_trans + num_bins_r_trans * bin_r_par
            ind += 1

    ### forest-1 x forest-3
    w = np.zeros((num_pixels1, num_pixels3))

    wsum = 0
    for ind3 in i3:  # first figure out how many elements there are
        for ind1 in i1:
            r_par = (r_comov1[ind1] - r_comov3[ind3]) * np.cos(ang13 / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov3[ind3]) * np.sin(ang13 / 2)
            w[ind1, ind2] = (
                (r_par < r_par_max) & (r_trans < r_trans_max) & (r_par >= r_par_min)
            )
            if w[ind1, ind3] > 0:
                wsum += 1
    if wsum == 0:
        return

    bins1_13 = np.zeros(wsum, dtype=np.int64)
    bins3_13 = np.zeros(wsum, dtype=np.int64)
    bins_forest13 = np.zeros(wsum, dtype=np.int64)

    ind = 0
    for ind3 in i3:
        for ind1 in i1:
            if w[ind1, ind3] == 0:
                continue
            r_par = (r_comov1[ind1] - r_comov3[ind3]) * np.cos(ang13 / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind1] + r_comov3[ind3]) * np.sin(ang13 / 2)
            bins1_13[ind] = ind1
            bins3_13[ind] = ind3
            bin_r_par = int(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bin_r_trans = int(r_trans / r_trans_max * num_bins_r_trans)
            bins_forest13[ind] = bin_r_trans + num_bins_r_trans * bin_r_par
            ind += 1

    ### forest-2 x forest-3

    bins2_23 = np.zeros(wsum, dtype=np.int64)
    bins3_23 = np.zeros(wsum, dtype=np.int64)
    bins_forest23 = np.zeros(wsum, dtype=np.int64)
    xi23 = np.zeros(wsum, dtype=np.int64)

    ind = 0
    for ind3 in i3:
        for ind2 in i2:
            if w[ind2, ind3] == 0:
                continue
            r_par = (r_comov1[ind2] - r_comov3[ind3]) * np.cos(ang23 / 2)
            if not x_correlation:
                r_par = abs(r_par)
            r_trans = (r_comov1[ind2] + r_comov3[ind3]) * np.sin(ang23 / 2)
            bins2_23[ind] = ind2
            bins3_23[ind] = ind3
            bin_r_par = int(
                (r_par - r_par_min) / (r_par_max - r_par_min) * num_bins_r_par
            )
            bin_r_trans = int(r_trans / r_trans_max * num_bins_r_trans)
            bins_forest23[ind] = bin_r_trans + num_bins_r_trans * bin_r_par
            ind += 1
            xi23 = xi_wick["{}_{}".format(fname2, fname3)][bins_forest23[ind]]

    ### Wick t4 and t5
    for index1, p1 in enumerate(bins_forest12):
        selected_bin1_12 = bins1_12[index1]
        selected_bin2_12 = bins2_12[index1]

        for index2, p2 in enumerate(bins_forest13):
            selected_bin1_13 = bins1_13[index2]
            selected_bin3_13 = bins3_13[index2]

            select_xi23 = xi23[selected_bin2_12, selected_bin3_13]
            if selected_bin1_12 == selected_bin1_13:
                # TODO: work on the good formula
                prod = weights1[selected_bin1_12] * select_xi23
                t4[p1, p2] += prod
                t4[p2, p1] += prod
            else:
                # TODO: work on the good formula
                prod = (
                    weighted_xi_1d_1[selected_bin1_12, selected_bin1_13] * select_xi23
                )
                t5[p1, p2] += prod
                t5[p2, p1] += prod

    return
