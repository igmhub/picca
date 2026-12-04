"""Converters from picca readers, sky ordering and per-pixel weights against picca_cf.

The pixel-weight test reads the picca test deltas exactly as the ``picca_cf`` run that
produced ``test_cor/cf_image_rebinned.fits.gz`` (rebin factor 3, nside 16, default
fiducial cosmology and redshift evolution). The leading-term driver, without any S_f
variant, then reproduces the per-HEALPix weights ``WE`` of that file. This checks the
converters, the pixel assignment of the ``picca_ra`` pair rule, the separation geometry
and the estimator weights. The tolerance (relative 1e-12) allows for summation order.
"""

from pathlib import Path

import fitsio
import healpy
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from picca import constants, io
from picca.wick import (
    Binning,
    forests_from_deltas,
    projection_orders,
    quasars_from_objects,
    sky_order,
)
from picca.wick.leading_terms.auto_correlation import (
    assign_first_forests,
    leading_auto_covariance,
)
from picca.wick.leading_terms.forest_covariance_cache import ForestCovarianceCache

DATA = Path(__file__).resolve().parents[1] / "data"
LYA_WAVELENGTH = constants.ABSORBER_IGM["LYA"]


def fiducial_cosmology():
    """Return the ``picca_cf`` default fiducial cosmology (Om 0.315, flat, w = -1).

    Returns
    -------
    picca.constants.Cosmo
    """
    return constants.Cosmo(Om=0.315, Or=0.0, Ok=0.0, wl=-1.0)


def read_test_deltas():
    """Read the picca test image deltas as the rebinned ``picca_cf`` test.

    Returns
    -------
    dict of int to list of picca.data.Delta
        Projected deltas with evolved weights, by nside-16 RING pixel.
    """
    data, _, _, _ = io.read_deltas(
        str(DATA / "test_delta" / "Delta_LYA_image") + "/",
        16,
        LYA_WAVELENGTH,
        2.9,
        2.25,
        fiducial_cosmology(),
        nproc=1,
        rebin_factor=3,
        delta_attributes=str(DATA / "test_delta" / "delta_attributes.fits.gz"),
    )
    return data


def test_forest_conversion_and_sky_order():
    """Forest fields copy the reader output; sky order and pixels as picca."""
    data = read_test_deltas()
    deltas = [delta for healpix in sorted(data) for delta in data[healpix]]
    forests = forests_from_deltas(data, rebin_factor=3)
    assert len(forests) == len(deltas) > 0
    for forest, delta in zip(forests, deltas):
        assert forest.targetid == delta.thingid
        assert (forest.ra, forest.dec) == (delta.ra, delta.dec)
        assert_array_equal(forest.distance, delta.r_comov)
        assert_array_equal(forest.transverse_distance, delta.dist_m)
        assert_array_equal(forest.weight, delta.weights)
        assert_array_equal(forest.log_lambda, delta.log_lambda)
        assert forest.rebin_factor == 3
    assert projection_orders(data) == [delta.order for delta in deltas]

    ordered, pixels, order = sky_order(forests)
    assert [forests[i] for i in order] == ordered
    reader_pixel = {id(delta): healpix for healpix in data for delta in data[healpix]}
    assert_array_equal(pixels, [reader_pixel[id(deltas[i])] for i in order])
    assert np.all(np.diff(pixels) >= 0)
    fine = healpy.ang2pix(256, np.pi / 2 - np.array([f.dec for f in ordered]),
                          np.array([f.ra for f in ordered]) % (2 * np.pi), nest=True)
    same_pixel = np.diff(pixels) == 0
    assert np.all(np.diff(fine)[same_pixel] >= 0)


def test_pixel_weights_match_picca_cf():
    """Driver per-HEALPix weights reproduce ``WE`` of the rebinned picca_cf test."""
    forests, pixels, _ = sky_order(forests_from_deltas(read_test_deltas(), rebin_factor=3))
    with fitsio.FITS(str(DATA / "test_cor" / "cf_image_rebinned.fits.gz")) as hdul:
        header = hdul["ATTRI"].read_header()
        table = hdul["COR"].read()
    binning = Binning(
        np.linspace(header["RPMIN"], header["RPMAX"], header["NP"] + 1),
        np.linspace(0, header["RTMAX"], header["NT"] + 1),
        folded=True,
    )

    # Geometry and weights only: no S_f variant is evaluated.
    cache = ForestCovarianceCache([f.targetid for f in forests],
                                  [len(f.weight) for f in forests], ())
    first_range, _, neighbours = assign_first_forests(forests, binning, pair_rule="picca_ra")
    driver = {}
    leading_auto_covariance(
        forests, cache, binning, first_range, neighbours, tags=(), pair_rule="picca_ra",
        pixels=pixels,
        pixel_writer=lambda kind, pixel, array: driver.__setitem__(int(pixel), array.copy()),
    )

    picca = {int(pixel): weight for pixel, weight in zip(table["HEALPID"], table["WE"])}
    # Every pixel, including one whose single forest has no partner (zero weights).
    assert set(driver) == set(picca)
    assert sum(weight.sum() > 0 for weight in picca.values()) >= 3
    for pixel, weight in picca.items():
        assert_allclose(driver[pixel], weight, rtol=1e-12, atol=1e-12 * max(weight.max(), 1))


def test_quasar_conversion():
    """Quasar fields copy ``picca.io.read_objects``; a reader without cosmology fails."""
    objects, _ = io.read_objects(
        str(DATA / "test_delta" / "cat.fits"), 16, 0.0, 10.0, 1.44, 2.25,
        fiducial_cosmology(),
    )
    catalogue = [quasar for healpix in sorted(objects) for quasar in objects[healpix]]
    quasars = quasars_from_objects(objects)
    assert len(quasars) == len(catalogue) > 0
    for quasar, entry in zip(quasars, catalogue):
        assert quasar.targetid == entry.thingid
        assert (quasar.ra, quasar.dec) == (entry.ra, entry.dec)
        assert (quasar.distance, quasar.transverse_distance) == (entry.r_comov, entry.dist_m)
        assert quasar.weight == pytest.approx(((1 + entry.z_qso) / 3.25) ** 0.44, rel=1e-14)

    objects, _ = io.read_objects(
        str(DATA / "test_delta" / "cat.fits"), 16, 0.0, 10.0, 1.44, 2.25, None
    )
    with pytest.raises(ValueError, match="cosmology"):
        quasars_from_objects(objects)
