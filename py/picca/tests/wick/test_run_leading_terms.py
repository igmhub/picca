"""End-to-end tests of ``picca_wick_leading.py`` on the picca test deltas.

The Xi1D tables are computed with ``picca_cf1d`` from the same deltas. Checks:

- the output weights ``WE`` equal the total weights of ``picca_cf`` / ``picca_xcf`` run
  with the same options;
- ``CO`` equals the sum of the terms in HDU 2, the sum of the per-pixel Γ^ss and the
  exact covariance of :func:`picca.wick.auto_covariance`;
- ``picca_export --cov`` copies ``CO`` unchanged into the exported correlation.

Tolerances (relative 1e-12) allow for the summation order only.
"""

import importlib
from pathlib import Path

import fitsio
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import picca.cf
from picca.bin import picca_cf, picca_cf1d, picca_export
from picca.tests.wick.test_catalogues import read_test_deltas
from picca.wick import Binning, Xi1DCovariance, auto_covariance, forests_from_deltas, sky_order
from picca.wick.run_leading_terms import main

DATA = Path(__file__).resolve().parents[1] / "data"
DELTAS = DATA / "test_delta"
ATTRIBUTES = str(DELTAS / "delta_attributes.fits.gz")
# Auto binning of the rebinned picca_cf test, cross binning of the picca_xcf test.
AUTO_BINNING = ["--rp-min", "0", "--rp-max", "60", "--rt-max", "60", "--np", "15", "--nt", "15"]
CROSS_BINNING = ["--rp-min", "-60", "--rp-max", "60", "--rt-max", "60", "--np", "30",
                 "--nt", "15"]


def run_xi1d(out, in_dir, extra):
    """Run picca_cf1d on test deltas.

    Parameters
    ----------
    out : Path
        Output FITS file.
    in_dir : Path
        Delta directory.
    extra : list of str
        Additional options (rebin factor, log-wavelength bin).

    Returns
    -------
    Path
        ``out``.
    """
    importlib.reload(picca.cf)
    picca_cf1d.main(["--in-dir", f"{in_dir}/", "--in-attributes", ATTRIBUTES, "--out", str(out),
                     "--nproc", "1"] + extra)
    return out


@pytest.fixture(scope="module")
def auto_run(tmp_path_factory):
    """Leading auto covariance of the rebinned image deltas, with per-pixel output.

    Returns
    -------
    dict of str to Path
        ``xi1d``, ``cov`` and ``pixels``.
    """
    directory = tmp_path_factory.mktemp("wick_auto")
    # Xi1D bins finer than the rebinned pixel spacing, so that no two pixels of a
    # forest share a bin.
    xi1d = run_xi1d(directory / "xi1d.fits.gz", DELTAS / "Delta_LYA_image",
                    ["--rebin-factor", "3", "--dll", "1e-4"])
    paths = {"xi1d": xi1d, "cov": directory / "cov.fits", "pixels": directory / "pixels"}
    main(["--in-dir", f"{DELTAS / 'Delta_LYA_image'}/", "--in-attributes", ATTRIBUTES,
          "--rebin-factor", "3", "--xi1d", str(xi1d), "--out", str(paths["cov"]),
          "--per-pixel-output", str(paths["pixels"])] + AUTO_BINNING)
    paths["directory"] = directory
    return paths


def test_auto_output(auto_run):
    """Output layout, header, weights against picca_cf and the per-pixel sum."""
    with fitsio.FITS(str(auto_run["cov"])) as hdul:
        header = hdul["COV"].read_header()
        table = hdul["COV"].read()
        terms = hdul["TERMS"].read()
    covariance, weights = table["CO"], table["WE"]
    assert covariance.shape == (225, 225)
    assert header["TERMS"] == "T1,T2,T3" and header["REBIN"] == 3 and header["CORR"] == "cf"
    assert header["PROJ"] and not header["REPROJ"]
    assert_allclose(covariance, terms["T1"] + terms["T2"] + terms["T3"], rtol=1e-12)
    assert_allclose(covariance, covariance.T, rtol=1e-12, atol=0)

    # Total weights of picca_cf with the same deltas and options.
    picca_file = auto_run["directory"] / "cf.fits.gz"
    importlib.reload(picca.cf)
    picca_cf.main(["--in-dir", f"{DELTAS / 'Delta_LYA_image'}/", "--in-attributes", ATTRIBUTES,
                   "--rebin-factor", "3", "--nproc", "1", "--out", str(picca_file)]
                  + AUTO_BINNING)
    picca_weights = fitsio.read(str(picca_file), ext="COR")["WE"].sum(axis=0)
    assert_allclose(weights, picca_weights, rtol=1e-12)
    assert_array_equal(table["VALID"] > 0, picca_weights > 0)

    # Gamma^ss = N_s / (W W^T) sums to the covariance.
    pixel_weights = sum(np.load(path) for path in auto_run["pixels"].glob("weights_*.npy"))
    numerators = sum(np.load(path) for path in auto_run["pixels"].glob("numerator_*.npy"))
    assert_allclose(pixel_weights, weights, rtol=1e-12)
    assert_allclose(numerators / np.outer(weights, weights), covariance, rtol=1e-12)

    # picca_export --cov writes CO unchanged.
    exported = auto_run["directory"] / "exported.fits.gz"
    picca_export.main(["--data", str(picca_file), "--cov", str(auto_run["cov"]),
                       "--out", str(exported)])
    assert_array_equal(fitsio.read(str(exported), ext=1)["CO"], covariance)


def test_auto_matches_exact_covariance(auto_run):
    """The MPI-capable driver equals the exact covariance on the same forests."""
    forests, _, _ = sky_order(forests_from_deltas(read_test_deltas(), rebin_factor=3))
    provider = Xi1DCovariance.from_fits(auto_run["xi1d"], forests, input_projected=True)
    binning = Binning(np.linspace(0, 60, 16), np.linspace(0, 60, 16))
    exact = auto_covariance(forests, provider, binning)
    covariance = fitsio.read(str(auto_run["cov"]), ext="COV")["CO"]
    assert_allclose(covariance, exact["covariance"], rtol=1e-12,
                    atol=1e-12 * np.abs(covariance).max())


def test_cross_output(tmp_path):
    """Cross covariance: terms, header and weights against the picca_xcf test output."""
    xi1d = run_xi1d(tmp_path / "xi1d.fits.gz", DELTAS / "Delta_LYA", [])
    output = tmp_path / "xcov.fits"
    main(["--in-dir", f"{DELTAS / 'Delta_LYA'}/", "--in-attributes", ATTRIBUTES,
          "--drq", str(DELTAS / "cat.fits"), "--z-evol-obj", "1", "--xi1d", str(xi1d),
          "--out", str(output)] + CROSS_BINNING)
    with fitsio.FITS(str(output)) as hdul:
        header = hdul["COV"].read_header()
        table = hdul["COV"].read()
        terms = hdul["TERMS"].read()
    assert header["TERMS"] == "T1,T2,T3,T4" and header["CORR"] == "xcf"
    assert_allclose(table["CO"], sum(terms[name] for name in ("T1", "T2", "T3", "T4")),
                    rtol=1e-12)
    # test_cor/xcf.fits.gz is the reference output of the picca_xcf test.
    picca_weights = fitsio.read(str(DATA / "test_cor" / "xcf.fits.gz"), ext="COR")["WE"].sum(0)
    assert_allclose(table["WE"], picca_weights, rtol=1e-12)


def test_rejects_unresolved_xi1d_bins(tmp_path):
    """A Xi1D grid coarser than the pixel spacing is rejected, not silently merged."""
    xi1d = run_xi1d(tmp_path / "xi1d.fits.gz", DELTAS / "Delta_LYA_image",
                    ["--rebin-factor", "3"])
    with pytest.raises(ValueError, match="share a Xi1D bin"):
        main(["--in-dir", f"{DELTAS / 'Delta_LYA_image'}/", "--in-attributes", ATTRIBUTES,
              "--rebin-factor", "3", "--xi1d", str(xi1d), "--out", str(tmp_path / "c.fits")]
             + AUTO_BINNING)
