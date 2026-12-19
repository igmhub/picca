"""Conversion of picca deltas and quasar catalogues to Wick forest and quasar containers.

The inputs are read with the standard picca readers, :func:`picca.io.read_deltas` and
:func:`picca.io.read_objects`, with the same options as ``picca_cf`` / ``picca_xcf``,
including a fiducial cosmology. The readers have already applied the rebinning, the
redshift evolution of the weights and, by default, the continuum projection of the
deltas. The converters copy the geometry and the estimator weights; the delta values
themselves are not used by the covariance.

The covariance drivers assign contiguous forest ranges to MPI ranks, so the forests are
ordered on the sky: by subsample HEALPix pixel (``nside`` RING, as the ``picca_cf``
pixels), then by a finer NESTED HEALPix index, then by TARGETID.
"""

import healpy
import numpy as np

from .estimator_geometry import Forest, Quasar


def _healpix_values(healpix_dict):
    """Flatten a picca HEALPix dictionary in increasing pixel order.

    Parameters
    ----------
    healpix_dict : dict of int to list
        Output of :func:`picca.io.read_deltas` or :func:`picca.io.read_objects`.

    Returns
    -------
    values : list
        Entries of all pixels, concatenated in increasing pixel order.
    """
    return [value for healpix in sorted(healpix_dict) for value in healpix_dict[healpix]]


def forests_from_deltas(deltas, rebin_factor=None):
    """Convert picca deltas to Wick forests.

    Parameters
    ----------
    deltas : dict of int to list of picca.data.Delta, or sequence of picca.data.Delta
        Deltas from :func:`picca.io.read_deltas`, called with a cosmology so that
        ``r_comov`` and ``dist_m`` are set. A dictionary is flattened in increasing
        HEALPix order.
    rebin_factor : int, optional
        Rebin factor used by the reader, recorded in every forest and checked against
        the ``REBIN`` key of the same-forest table. Default None (unrecorded).

    Returns
    -------
    forests : list of Forest
        One forest per delta, in input order: TARGETID (``thingid``), RA and DEC in
        radians, comoving radial and transverse distances in h^-1 Mpc, estimator weights,
        log10 wavelengths of the pixels and the background-quasar redshift.

    Raises
    ------
    ValueError
        A delta without comoving distances (reader called without a cosmology).
    """
    if isinstance(deltas, dict):
        deltas = _healpix_values(deltas)
    forests = []
    for delta in deltas:
        if delta.r_comov is None or delta.dist_m is None:
            raise ValueError("Read the deltas with a cosmology to set their distances")
        forests.append(
            Forest(
                int(delta.thingid),
                float(delta.ra),
                float(delta.dec),
                delta.r_comov,
                delta.dist_m,
                delta.weights,
                delta.log_lambda,
                rebin_factor=rebin_factor,
                z_qso=float(delta.z_qso) if getattr(delta, "z_qso", None) is not None else None,
            )
        )
    return forests


def projection_orders(deltas):
    """Return the continuum-projection order of every delta.

    Parameters
    ----------
    deltas : dict of int to list of picca.data.Delta, or sequence of picca.data.Delta
        Same input as :func:`forests_from_deltas`.

    Returns
    -------
    orders : list of int
        ``Delta.order`` (0 or 1) of every delta, in the order of
        :func:`forests_from_deltas`. Use it as ``projection_orders`` of
        :class:`picca.wick.PixelGridCovariance`.

    Raises
    ------
    ValueError
        A delta without a projection order.
    """
    if isinstance(deltas, dict):
        deltas = _healpix_values(deltas)
    orders = [delta.order for delta in deltas]
    if any(order not in (0, 1) for order in orders):
        raise ValueError("Every delta needs a continuum order of 0 or 1")
    return [int(order) for order in orders]


def quasars_from_objects(objects):
    """Convert a picca quasar catalogue to Wick quasars.

    Parameters
    ----------
    objects : dict of int to list of picca.data.QSO, or sequence of picca.data.QSO
        Quasars from :func:`picca.io.read_objects`, called with a cosmology. A
        dictionary is flattened in increasing HEALPix order.

    Returns
    -------
    quasars : list of Quasar
        TARGETID (``thingid``), RA and DEC in radians, comoving radial and transverse
        distances in h^-1 Mpc and the estimator weight
        ((1 + z_q) / (1 + z_ref))^(alpha_q - 1) set by the reader.

    Raises
    ------
    ValueError
        A quasar without comoving distances (reader called without a cosmology).
    """
    if isinstance(objects, dict):
        objects = _healpix_values(objects)
    quasars = []
    for quasar in objects:
        if quasar.r_comov is None or quasar.dist_m is None:
            raise ValueError("Read the quasars with a cosmology to set their distances")
        quasars.append(
            Quasar(
                int(quasar.thingid),
                float(quasar.ra),
                float(quasar.dec),
                float(quasar.r_comov),
                float(quasar.dist_m),
                float(quasar.weights),
            )
        )
    return quasars


def sky_order(forests, nside=16, fine_nside=256):
    """Order forests on the sky for contiguous MPI work ranges.

    Parameters
    ----------
    forests : sequence of Forest
        Forests to order.
    nside : int, default=16
        Subsample HEALPix resolution (RING), the pixels of ``picca_cf`` and of the
        per-pixel output.
    fine_nside : int, default=256
        Resolution of the NESTED index that orders forests within a subsample pixel,
        so that contiguous forest ranges are compact on the sky.

    Returns
    -------
    ordered_forests : list of Forest
        Forests sorted by subsample pixel, fine NESTED index, then TARGETID.
    pixels : ndarray of int, shape (n_forest,)
        Subsample (RING) pixel of every ordered forest.
    order : ndarray of int, shape (n_forest,)
        Indices of the input forests in the returned order, for reordering parallel
        lists such as :func:`projection_orders`.
    """
    ra = np.array([forest.ra for forest in forests], dtype=float)
    dec = np.array([forest.dec for forest in forests], dtype=float)
    targetid = np.array([forest.targetid for forest in forests])

    # Colatitude and RA wrapped to [0, 2 pi), as in the picca readers.
    theta, phi = np.pi / 2 - dec, ra % (2 * np.pi)
    pixels = healpy.ang2pix(nside, theta, phi)
    fine = healpy.ang2pix(fine_nside, theta, phi, nest=True)

    order = np.lexsort((targetid, fine, pixels))
    return [forests[i] for i in order], pixels[order], order
