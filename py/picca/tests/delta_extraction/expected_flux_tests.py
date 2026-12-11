"""This file contains tests related to ExpectedFlux and its childs"""
from configparser import ConfigParser
import copy
import os
import unittest

import fitsio
import numpy as np
from scipy.interpolate import interp1d

from picca.delta_extraction.errors import ExpectedFluxError
from picca.delta_extraction.astronomical_objects.forest import Forest
from picca.delta_extraction.data_catalogues.desi_healpix import DesiHealpix
from picca.delta_extraction.data_catalogues.desi_healpix import defaults as defaults_desi_healpix
from picca.delta_extraction.data_catalogues.sdss_data import SdssData
from picca.delta_extraction.data_catalogues.sdss_data import defaults as defaults_sdss_data
from picca.delta_extraction.data_catalogues.desisim_mocks import DesisimMocks
from picca.delta_extraction.data_catalogues.desisim_mocks import defaults as defaults_desisim_data
from picca.delta_extraction.expected_flux import ExpectedFlux
from picca.delta_extraction.expected_fluxes.dr16_expected_flux import (
    Dr16ExpectedFlux, compute_continuum)
from picca.delta_extraction.expected_fluxes.dr16_expected_flux import (
    defaults as defaults_dr16_expected_flux)
from picca.delta_extraction.expected_fluxes.true_continuum import (
    TrueContinuum, defaults as defaults_true_continuum)
from picca.delta_extraction.expected_fluxes.mean_continuum_interp_expected_flux import (
    MeanContinuumInterpExpectedFlux, defaults as defaults_mean_cont)
from picca.tests.delta_extraction.abstract_test import AbstractTest
from picca.tests.delta_extraction.test_utils import forest1
from picca.tests.delta_extraction.test_utils import setup_forest, reset_forest
from picca.tests.delta_extraction.test_utils import desi_healpix_kwargs
from picca.tests.delta_extraction.test_utils import sdss_data_kwargs
from picca.tests.delta_extraction.test_utils import desi_mock_data_kwargs

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

class ExpectedFluxTest(AbstractTest):
    """Test class ExpectedFlux and its childs.
    Methods
    -------
    compare_ascii (from AbstractTest)
    compare_fits (from AbstractTest)
    setUp
    tearDown
    test_expected_flux
    test_dr16_expected_flux
    test_dr16_expected_flux_compute_continuum
    test_dr16_expected_flux_compute_delta_stack
    test_dr16_expected_flux_compute_expected_flux
    test_dr16_expected_flux_compute_mean_cont_lin
    test_dr16_expected_flux_compute_mean_cont_log
    test_dr16_expected_flux_compute_var_stats
    test_dr16_expected_flux_populate_los_ids
    test_dr16_expected_flux_save_iteration_step
    """
    def test_dr16_expected_flux(self):
        """Test constructor for class Dr16ExpectedFlux
        Load an Dr16ExpectedFlux instance.
        """
        config = ConfigParser()
        config.read_dict(
            {"expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            }})
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        # this should raise an error as Forest variables are not defined
        expected_message = (
            "Forest class variables need to be set before initializing "
            "variables here.")
        with self.assertRaises(ExpectedFluxError) as context_manager:
            expected_flux = Dr16ExpectedFlux(config["expected flux"])
        self.compare_error_message(context_manager, expected_message)

        # setup Forest variables; case: logarithmic wavelength solution
        setup_forest("log", rebin=3)
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        self.assertTrue(isinstance(expected_flux.get_eta, interp1d))
        self.assertTrue(isinstance(expected_flux.get_fudge, interp1d))
        self.assertTrue(isinstance(expected_flux.get_mean_cont, interp1d))
        self.assertTrue(isinstance(expected_flux.get_var_lss, interp1d))
        self.assertTrue(isinstance(expected_flux.log_lambda_var_func_grid, np.ndarray))

        # setup Forest variables; case: linear wavelength solution
        reset_forest()
        setup_forest("lin")
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        self.assertTrue(isinstance(expected_flux.get_eta, interp1d))
        self.assertTrue(isinstance(expected_flux.get_fudge, interp1d))
        self.assertTrue(isinstance(expected_flux.get_mean_cont, interp1d))
        self.assertTrue(isinstance(expected_flux.get_var_lss, interp1d))
        self.assertTrue(isinstance(expected_flux.log_lambda_var_func_grid, np.ndarray))

    def test_dr16_expected_flux_compute_continuum_lin(self):
        """Test method compute_continuum for class Dr16ExpectedFlux for
        linear wavelength solution"""
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/continua_lin.txt"
        test_file = f"{THIS_DIR}/data/continua_lin.txt"

        # initialize DesiHealpix and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # save the results
        f = open(out_file, "w")
        f.write("# thingid cont[0] ... cont[N]\n")
        for forest in data.forests:
            f.write(f"{forest.los_id} ")
            if forest.continuum is not None:
                for item in forest.continuum:
                    f.write(f"{item} ")
            f.write("\n")
        f.close()

        # load expected forest continua
        continua = {}
        f = open(test_file)
        for line in f.readlines():
            if line.startswith("#"):
                continue
            cols = line.split()
            los_id = int(cols[0])
            if len(cols) == 1:
                continuum = None
            else:
                continuum = np.array([float(item) for item in cols[1:]])
            continua[los_id] = continuum
        f.close()

        # compare the results
        correct_forests = 0
        for forest in data.forests:
            if forest.continuum is None:
                if continua.get(forest.los_id) is not None:
                    print(f"For forest with los_id {forest.los_id}, new continuum "
                          "is None. Expected continua:")
                    print(continua.get(forest.los_id))
                self.assertTrue(continua.get(forest.los_id) is None)
            elif continua.get(forest.los_id) is None:
                self.assertTrue(forest.continuum is None)
            else:
                if not np.allclose(forest.continuum, continua.get(forest.los_id)):
                    print("Difference found in forest.continuum")
                    print(f"forest.los_id: {forest.los_id}")
                    print(f"result test are_close result-test")
                    for i1, i2 in zip(forest.continuum, continua.get(forest.los_id)):
                        print(i1, i2, np.isclose(i1, i2), i1-i2)
                self.assertTrue(
                    np.allclose(forest.continuum, continua.get(forest.los_id)))
            correct_forests += 1

        # check that we loaded all quasars
        self.assertTrue(correct_forests == len(continua))

    def test_dr16_expected_flux_compute_continuum_log(self):
        """Test method compute_continuum for class Dr16ExpectedFlux for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/continua_log.txt"
        test_file = f"{THIS_DIR}/data/continua_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # save the results
        f = open(out_file, "w")
        f.write("# thingid cont[0] ... cont[N]\n")
        for forest in data.forests:
            f.write(f"{forest.los_id} ")
            for item in forest.continuum:
                f.write(f"{item} ")
            f.write("\n")
        f.close()

        # load expected forest continua
        continua = {}
        f = open(test_file)
        for line in f.readlines():
            if line.startswith("#"):
                continue
            cols = line.split()
            los_id = int(cols[0])
            continuum = np.array([float(item) for item in cols[1:]])
            continua[los_id] = continuum
        f.close()

        # compare the results
        correct_forests = 0
        for forest in data.forests:
            if not np.allclose(forest.continuum, continua.get(forest.los_id)):
                print("Difference found in forest.continuum")
                print(f"forest.los_id: {forest.los_id}")
                print(f"result test are_close result-test")
                for i1, i2 in zip(forest.continuum, continua.get(forest.los_id)):
                    print(i1, i2, np.isclose(i1, i2), i1-i2)
            self.assertTrue(
                np.allclose(forest.continuum, continua.get(forest.los_id)))
            correct_forests += 1

        # check that we loaded all quasars
        self.assertTrue(correct_forests == len(continua))

    def test_dr16_expected_flux_compute_delta_stack_lin(self):
        """Test method compute_delta_stack for class Dr16ExpectedFlux for
        linear wavelength solution"""
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/delta_stack_lin.txt"
        test_file = f"{THIS_DIR}/data/delta_stack_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
                "var lss mod": 1.0,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_delta_stack(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda delta\n")
        for log_lambda in np.arange(3.5563025, 3.7123025 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_stack_delta(log_lambda)}\n")
        f.close()

        # load expected delta stack
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        stack_delta = expected_flux.get_stack_delta(expectations["log_lambda"])
        if not np.allclose(stack_delta, expectations["delta"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in delta stack")
            print(f"result test are_close result-test")
            for i1, i2 in zip(stack_delta, expectations["delta"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(stack_delta, expectations["delta"]))

    def test_dr16_expected_flux_compute_delta_stack_log(self):
        """Test method compute_delta_stack for class Dr16ExpectedFlux for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/delta_stack_log.txt"
        test_file = f"{THIS_DIR}/data/delta_stack_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_delta_stack(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda delta\n")
        for log_lambda in np.arange(3.5563025, 3.7123025 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_stack_delta(log_lambda)}\n")
        f.close()

        # load expected delta stack
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        stack_delta = expected_flux.get_stack_delta(expectations["log_lambda"])
        if not np.allclose(stack_delta, expectations["delta"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in delta stack")
            print(f"result test are_close result-test")
            for i1, i2 in zip(stack_delta, expectations["delta"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(stack_delta, expectations["delta"]))

    def test_dr16_expected_flux_compute_expected_flux_lin(self):
        """Test method compute_var_stats for class Dr16ExpectedFlux for
        linear wavelength solution"""
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/Log/iter_out_prefix_compute_expected_flux_lin.fits.gz"
        test_file = f"{THIS_DIR}/data/iter_out_prefix_compute_expected_flux_lin.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix_compute_expected_flux_lin",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the expected flux
        expected_flux.compute_expected_flux(data.forests)

        # check the results
        for iteration in range(1, 5):
            self.compare_fits(
                test_file.replace(".fits", f"_iteration{iteration}.fits"),
                out_file.replace(".fits", f"_iteration{iteration}.fits"))
        self.compare_fits(test_file, out_file)

    def test_dr16_expected_flux_compute_expected_flux_log(self):
        """Test method compute_var_stats for class Dr16ExpectedFlux for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/Log/iter_out_prefix_compute_expected_flux_log.fits.gz"
        test_file = f"{THIS_DIR}/data/iter_out_prefix_compute_expected_flux_log.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix_compute_expected_flux_log",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the expected flux
        expected_flux.compute_expected_flux(data.forests)

        # check the results
        for iteration in range(1, 5):
            self.compare_fits(
                test_file.replace(".fits", f"_iteration{iteration}.fits"),
                out_file.replace(".fits", f"_iteration{iteration}.fits"))
        self.compare_fits(test_file, out_file)

    def test_dr16_expected_flux_compute_mean_cont_lin(self):
        """Test method compute_mean_cont_lin for class Dr16ExpectedFlux
        for linear wavelength solution"""
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/mean_cont_lin.txt"
        test_file = f"{THIS_DIR}/data/mean_cont_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute mean quasar continuum
        expected_flux.compute_mean_cont(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda mean_cont\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_mean_cont(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        mean_cont = expected_flux.get_mean_cont(expectations["log_lambda"])
        if not np.allclose(mean_cont, expectations["mean_cont"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont, expectations["mean_cont"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont, expectations["mean_cont"]))

    def test_dr16_expected_flux_compute_mean_cont_log(self):
        """Test method compute_mean_cont_log for class Dr16ExpectedFlux for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/mean_cont_log.txt"
        test_file = f"{THIS_DIR}/data/mean_cont_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute mean quasar continuum
        expected_flux.compute_mean_cont(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda mean_cont\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_mean_cont(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        mean_cont = expected_flux.get_mean_cont(expectations["log_lambda"])
        if not np.allclose(mean_cont, expectations["mean_cont"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont, expectations["mean_cont"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont, expectations["mean_cont"]))

    def test_dr16_expected_flux_compute_var_stats_lin(self):
        """Test method compute_var_stats for class Dr16ExpectedFlux with
        linear wavelength solution
        """
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/var_stats_lin.txt"
        test_file = f"{THIS_DIR}/data/var_stats_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_var_stats(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("#log_lambda eta var_lss fudge num_pixels valid_fit\n")
        for log_lambda in expected_flux.log_lambda_var_func_grid:
            f.write(f"{log_lambda} ")
            f.write(f"{expected_flux.get_eta(log_lambda)} ")
            f.write(f"{expected_flux.get_var_lss(log_lambda)} ")
            f.write(f"{expected_flux.get_fudge(log_lambda)} ")
            f.write(f"{expected_flux.get_num_pixels(log_lambda)} ")
            f.write(f"{expected_flux.get_valid_fit(log_lambda)} ")
            f.write("\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        eta = expected_flux.get_eta(expectations["log_lambda"])
        var_lss = expected_flux.get_var_lss(expectations["log_lambda"])
        fudge = expected_flux.get_fudge(expectations["log_lambda"])
        num_pixels = expected_flux.get_num_pixels(expectations["log_lambda"])
        valid_fit = expected_flux.get_valid_fit(expectations["log_lambda"])
        self.assertTrue(np.allclose(eta, expectations["eta"]))
        self.assertTrue(np.allclose(var_lss, expectations["var_lss"]))
        self.assertTrue(np.allclose(fudge, expectations["fudge"]))
        self.assertTrue(np.allclose(num_pixels, expectations["num_pixels"]))
        self.assertTrue(np.allclose(valid_fit, expectations["valid_fit"]))

    def test_dr16_expected_flux_compute_var_stats_log(self):
        """Test method compute_var_stats for class Dr16ExpectedFlux with
        logarithmic wavelength solution
        """
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/var_stats_log.txt"
        test_file = f"{THIS_DIR}/data/var_stats_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_var_stats(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("#log_lambda eta var_lss fudge num_pixels valid_fit\n")
        for log_lambda in expected_flux.log_lambda_var_func_grid:
            f.write(f"{log_lambda} ")
            f.write(f"{expected_flux.get_eta(log_lambda)} ")
            f.write(f"{expected_flux.get_var_lss(log_lambda)} ")
            f.write(f"{expected_flux.get_fudge(log_lambda)} ")
            f.write(f"{expected_flux.get_num_pixels(log_lambda)} ")
            f.write(f"{expected_flux.get_valid_fit(log_lambda)} ")
            f.write("\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare with obtained results
        eta = expected_flux.get_eta(expectations["log_lambda"])
        var_lss = expected_flux.get_var_lss(expectations["log_lambda"])
        fudge = expected_flux.get_fudge(expectations["log_lambda"])
        num_pixels = expected_flux.get_num_pixels(expectations["log_lambda"])
        valid_fit = expected_flux.get_valid_fit(expectations["log_lambda"])
        self.assertTrue(np.allclose(eta, expectations["eta"]))
        self.assertTrue(np.allclose(var_lss, expectations["var_lss"]))
        self.assertTrue(np.allclose(fudge, expectations["fudge"]))
        self.assertTrue(np.allclose(num_pixels, expectations["num_pixels"]))
        self.assertTrue(np.allclose(valid_fit, expectations["valid_fit"]))

    def test_dr16_expected_flux_parse_config(self):
        """Test method __parse_config for class Dr16ExpectedFlux"""
        # Forest variables need to be initialize to finish ExpectedFlux.__init__
        setup_forest("log", rebin=3)

        # create a Dr16ExpectedFlux with missing ExpectedFlux Options
        config = ConfigParser()
        config.read_dict({"expected_flux": {
        }})
        expected_message = (
            "Missing argument 'iter out prefix' required by ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing 'force stack delta to zero'
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
        }})
        expected_message = (
            "Missing argument 'force stack delta to zero' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing 'limit eta'
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
        }})
        expected_message = (
            "Missing argument 'limit eta' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing 'limit var lss'
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
        }})
        expected_message = (
            "Missing argument 'limit var lss' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing num_iterations
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.0, 1.90",
        }})
        expected_message = (
            "Missing argument 'min qso in fit' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing num_iterations
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.0, 1.90",
            "min num qso in fit": 100,
        }})
        expected_message = (
            "Missing argument 'num iterations' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing order
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.0, 1.90",
            "min num qso in fit": 100,
            "num iterations": 5,
        }})
        expected_message = (
            "Missing argument 'order' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing use_constant_weight
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.0, 1.90",
            "min num qso in fit": 100,
            "num iterations": 5,
            "order": 1,
        }})
        expected_message = (
            "Missing argument 'use constant weight' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux with missing use_ivar_as_weight
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.0, 1.90",
            "min num qso in fit": 100,
            "num iterations": 5,
            "order": 1,
            "use constant weight": False,
        }})
        expected_message = (
            "Missing argument 'use ivar as weight' required by Dr16ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            Dr16ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a Dr16ExpectedFlux instance; case: limit eta and limit var_lss with ()
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "(0.0, 1.90)",
            "limit var lss": "(0.5, 1.40)",
            "min num qso in fit": 100,
            "num iterations": 5,
            "order": 1,
            "use constant weight": False,
            "use ivar as weight": False,
        }})
        expected_flux = Dr16ExpectedFlux(config["expected_flux"])
        self.assertTrue(np.allclose(expected_flux.limit_eta, (0.0, 1.9)))
        self.assertTrue(np.allclose(expected_flux.limit_var_lss, (0.5, 1.4)))

        # create a Dr16ExpectedFlux instance; case: limit eta and limit var_lss with []
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "[0.0, 1.90]",
            "limit var lss": "[0.5, 1.40]",
            "min num qso in fit": 100,
            "num iterations": 5,
            "order": 1,
            "use constant weight": False,
            "use ivar as weight": False,
        }})
        expected_flux = Dr16ExpectedFlux(config["expected_flux"])
        self.assertTrue(np.allclose(expected_flux.limit_eta, (0.0, 1.9)))
        self.assertTrue(np.allclose(expected_flux.limit_var_lss, (0.5, 1.4)))

        # create a Dr16ExpectedFlux instance; case: limit eta and limit var_lss
        # without parenthesis
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out prefix": f"iter_out_prefix",
            "out dir": f"{THIS_DIR}/results/",
            "num bins variance": 20,
            "num processors": 1,
            "var lss mod": 1.0,
            "force stack delta to zero": True,
            "limit eta": "0.0, 1.90",
            "limit var lss": "0.5, 1.40",
            "min num qso in fit": 100,
            "num iterations": 5,
            "order": 1,
            "use constant weight": False,
            "use ivar as weight": False,
        }})
        expected_flux = Dr16ExpectedFlux(config["expected_flux"])
        self.assertTrue(np.allclose(expected_flux.limit_eta, (0.0, 1.9)))
        self.assertTrue(np.allclose(expected_flux.limit_var_lss, (0.5, 1.4)))

    def test_dr16_expected_flux_populate_los_ids(self):
        """Test method populate_los_ids for class Dr16ExpectedFlux"""
        # setup Forest variables; case: logarithmic wavelength solution
        setup_forest("log", rebin=3)

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix_log",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_delta_stack(data.forests)

        # save iter_out_prefix for iteration 0
        expected_flux.populate_los_ids(data.forests)

    def test_dr16_expected_flux_save_iteration_step_lin(self):
        """Test method save_iteration_step for class Dr16ExpectedFlux for
        linear wavelength solution"""
        setup_forest("lin")

        out_file = f"{THIS_DIR}/results/Log/iter_out_prefix_lin_iteration1.fits.gz"
        out_file2 = f"{THIS_DIR}/results/Log/iter_out_prefix_lin.fits.gz"
        test_file = f"{THIS_DIR}/data/iter_out_prefix_lin_iteration1.fits.gz"
        test_file2 = f"{THIS_DIR}/data/iter_out_prefix_lin.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_healpix_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix_lin",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desi_healpix.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesiHealpix(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        continuum_fit_parameters_dict = {}
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model
            continuum_fit_parameters_dict[forest.los_id] = continuum_fit_parameters
        expected_flux.continuum_fit_parameters = continuum_fit_parameters_dict

        # compute variance functions and statistics
        expected_flux.compute_delta_stack(data.forests)

        # save iter_out_prefix for iteration 0
        expected_flux.save_iteration_step(0)
        self.compare_fits(test_file, out_file)


        # save iter_out_prefix for final iteration
        expected_flux.save_iteration_step(-1)
        self.compare_fits(test_file2, out_file2)

    def test_dr16_expected_flux_save_iteration_step_log(self):
        """Test method save_iteration_step for class Dr16ExpectedFlux for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/Log/iter_out_prefix_log_iteration1.fits.gz"
        out_file2 = f"{THIS_DIR}/results/Log/iter_out_prefix_log.fits.gz"
        test_file = f"{THIS_DIR}/data/iter_out_prefix_log_iteration1.fits.gz"
        test_file2 = f"{THIS_DIR}/data/iter_out_prefix_log.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": sdss_data_kwargs,
            "expected flux": {
                "iter out prefix": "iter_out_prefix_log",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1
            },
        })
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_sdss_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = SdssData(config["data"])
        expected_flux = Dr16ExpectedFlux(config["expected flux"])

        # compute the forest continua
        for forest in data.forests:
            (cont_model, bad_continuum_reason,
             continuum_fit_parameters) = compute_continuum(forest,
                                                           expected_flux.get_mean_cont,
                                                           expected_flux.get_eta,
                                                           expected_flux.get_var_lss,
                                                           expected_flux.get_fudge,
                                                           expected_flux.use_constant_weight,
                                                           expected_flux.order)
            forest.bad_continuum_reason = bad_continuum_reason
            forest.continuum = cont_model

        # compute variance functions and statistics
        expected_flux.compute_delta_stack(data.forests)

        # save iter_out_prefix for iteration 0
        expected_flux.save_iteration_step(0)
        self.compare_fits(test_file, out_file)

        # save iter_out_prefix for final iteration
        expected_flux.save_iteration_step(-1)
        self.compare_fits(test_file2, out_file2)

    def test_expected_flux(self):
        """Test Abstract class ExpectedFlux
        Load an ExpectedFlux instance.
        """
        # initialize ExpectedFlux instance
        config = ConfigParser()
        config.read_dict({
            "expected flux": {
                "iter out prefix": "delta_attributes",
                "out dir": f"{THIS_DIR}/results/",
                "num bins variance": 20,
                "num processors": 1,
                "var lss mod": 1.0,
            },
        })
        # this should raise an error as Forest variables are not defined
        expected_message = (
            "Forest class variables need to be set before initializing "
            "variables here.")
        with self.assertRaises(ExpectedFluxError) as context_manager:
            expected_flux = ExpectedFlux(config["expected flux"])
        self.compare_error_message(context_manager, expected_message)

        # setup Forest variables; case: logarithmic wavelength solution
        setup_forest("log", rebin=3)
        expected_flux = ExpectedFlux(config["expected flux"])

        # compute_expected_flux should not be defined
        expected_message = ("Function 'compute_expected_flux' was not "
                            "overloaded by child class")
        with self.assertRaises(ExpectedFluxError) as context_manager:
            expected_flux.compute_expected_flux([])
        self.compare_error_message(context_manager, expected_message)

        forest = copy.deepcopy(forest1)
        self.assertTrue(forest.deltas is None)

        # los_id not in dictionary: extract deltas does nothing
        expected_flux.extract_deltas(forest)
        self.assertTrue(forest.deltas is None)

        # los_id in dictionary: extract deltas
        expected_flux.los_ids = {
            forest1.los_id: {
                "mean expected flux": np.ones_like(forest1.flux),
                "weights": np.ones_like(forest1.flux)
            }
        }
        expected_flux.extract_deltas(forest)
        self.assertTrue(all(forest.deltas == np.zeros_like(forest1.flux)))

    def test_expected_flux_parse_config(self):
        """Test method __parse_config for class Dr16ExpectedFlux"""
        # create a ExpectedFlux with missing iter_out_prefix
        config = ConfigParser()
        config.read_dict({"expected_flux": {
        }})
        expected_message = (
            "Missing argument 'iter out prefix' required by ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a ExpectedFlux with invalid iter_out_prefix
        config = ConfigParser()
        config.read_dict({"expected flux": {
            "iter out prefix": f"{THIS_DIR}/results/iter_out_prefix",
        }})
        for key, value in defaults_dr16_expected_flux.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        expected_message = (
            "Error constructing ExpectedFlux. 'iter out prefix' should not "
            f"incude folders. Found: {THIS_DIR}/results/iter_out_prefix")
        with self.assertRaises(ExpectedFluxError) as context_manager:
            ExpectedFlux(config["expected flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a ExpectedFlux with missing num_bins_variance
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out Prefix": f"delta_attributes",
        }})
        expected_message = (
            "Missing argument 'num bins variance' required by ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a ExpectedFlux with missing num_processors
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out Prefix": f"delta_attributes",
            "num bins variance": 20,
        }})
        expected_message = (
            "Missing argument 'num processors' required by ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

        # create a ExpectedFlux with missing out_dir
        config = ConfigParser()
        config.read_dict({"expected_flux": {
            "iter out Prefix": f"delta_attributes",
            "num bins variance": 20,
            "num processors": 1,
        }})
        expected_message = (
            "Missing argument 'out dir' required by ExpectedFlux"
        )
        with self.assertRaises(ExpectedFluxError) as context_manager:
            ExpectedFlux(config["expected_flux"])
        self.compare_error_message(context_manager, expected_message)

    def test_true_continuum(self):
        """Test constructor for class TrueContinuum
        Load a TrueContinuum instance.
        """
        config = ConfigParser()
        config.read_dict(
            {"expected flux": {
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            }})
        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        # this should also raise an error as Forest variables are not defined
        with self.assertRaises(ExpectedFluxError) as context_manager:
            expected_flux = TrueContinuum(config["expected flux"])
        expected_message = (
            "Forest class variables need to be set before initializing variables here."
        )
        self.compare_error_message(context_manager, expected_message)

        # setup Forest variables; case: logarithmic wavelength solution
        setup_forest("log", rebin=3)
        expected_flux = TrueContinuum(config["expected flux"])

        self.assertTrue(isinstance(expected_flux.get_var_lss, interp1d))

        # setup Forest variables; case: linear wavelength solution
        reset_forest()
        setup_forest("lin", pixel_step=2.4)
        expected_flux = TrueContinuum(config["expected flux"])

        self.assertTrue(isinstance(expected_flux.get_var_lss, interp1d))

        # Assert invalid binning raises ExpectedFluxError
        reset_forest()
        setup_forest("lin", pixel_step=0.4)
        with self.assertRaises(ExpectedFluxError) as context_manager:
            expected_flux = TrueContinuum(config["expected flux"])
        expected_message = (
            "Couldn't find compatible raw satistics file. Provide a custom one using"
            " 'raw statistics file' field."
            )
        self.compare_error_message(context_manager, expected_message)

    def test_true_continuum_compute_mean_cont_lin(self):
        """Test method compute_mean_cont for class TrueContinuum using
        linear wave solution"""
        setup_forest("lin", pixel_step=2.4)

        out_file = f"{THIS_DIR}/results/true_continuum_mean_cont_lin.txt"
        test_file = f"{THIS_DIR}/data/true_continuum_mean_cont_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_mock_data_kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "num processors": 1,
                "out dir": f"{THIS_DIR}/results/",
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        expected_flux.compute_expected_flux(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda mean_cont mean_cont_weight\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_mean_cont(log_lambda)} "
                    f"{expected_flux.get_mean_cont_weight(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare mean_cont data with obtained results
        mean_cont = expected_flux.get_mean_cont(expectations["log_lambda"])
        if not np.allclose(mean_cont, expectations["mean_cont"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont, expectations["mean_cont"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont, expectations["mean_cont"]))

        # compare mean_flux data with obtained results
        mean_cont_weight = expected_flux.get_mean_cont_weight(expectations["log_lambda"])
        if not np.allclose(mean_cont_weight, expectations["mean_cont_weight"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont_weight")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont_weight, expectations["mean_cont_weight"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont_weight, expectations["mean_cont_weight"]))

    def test_true_continuum_compute_mean_cont_log(self):
        """Test method compute_mean_cont for class TrueContinuum using
        logarithmic wave solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/true_continuum_mean_cont_log.txt"
        test_file = f"{THIS_DIR}/data/true_continuum_mean_cont_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        kwargs = desi_mock_data_kwargs.copy()
        kwargs["wave solution"] = "log"
        config.read_dict({
            "data": kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        # compute the expected flux
        expected_flux.compute_expected_flux(data.forests)

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda mean_cont mean_cont_weight\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_mean_cont(log_lambda)} "
                    f"{expected_flux.get_mean_cont_weight(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare mean_cont data with obtained results
        mean_cont = expected_flux.get_mean_cont(expectations["log_lambda"])
        if not np.allclose(mean_cont, expectations["mean_cont"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont, expectations["mean_cont"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont, expectations["mean_cont"]))

        # compare mean_flux data with obtained results
        mean_cont_weight = expected_flux.get_mean_cont_weight(expectations["log_lambda"])
        if not np.allclose(mean_cont_weight, expectations["mean_cont_weight"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_cont_weight")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont_weight, expectations["mean_cont_weight"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_cont_weight, expectations["mean_cont_weight"]))

    def test_true_continuum_expected_flux_lin(self):
        """Test method compute expected flux for class TrueContinuum for
        linear wavelength solution"""
        setup_forest("lin", pixel_step=2.4)

        out_file = f"{THIS_DIR}/results/Log/true_iter_out_prefix_compute_expected_flux_lin.fits.gz"
        test_file = f"{THIS_DIR}/data/true_iter_out_prefix_compute_expected_flux_lin.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_mock_data_kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "true_iter_out_prefix_compute_expected_flux_lin",
                "num processors": 1,
                "out dir": f"{THIS_DIR}/results/",
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        expected_flux.compute_expected_flux(data.forests)

        # check the results
        self.compare_fits(test_file, out_file)

    def test_true_continuum_expected_flux_log(self):
        """Test method compute expected flux for class TrueContinuum for
        logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/Log/true_iter_out_prefix_compute_expected_flux_log.fits.gz"
        test_file = f"{THIS_DIR}/data/true_iter_out_prefix_compute_expected_flux_log.fits.gz"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        kwargs = desi_mock_data_kwargs.copy()
        kwargs["wave solution"] = "log"
        config.read_dict({
            "data": kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "true_iter_out_prefix_compute_expected_flux_log",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        # compute the expected flux
        expected_flux.compute_expected_flux(data.forests)

        # check the results
        self.compare_fits(test_file, out_file)

    def test_true_continuum_read_raw_statistics_lin(self):
        """Test reading raw statistics files for linear wavelength solution"""
        setup_forest("lin", pixel_step=2.4)

        out_file = f"{THIS_DIR}/results/true_continuum_raw_stats_lin.txt"
        test_file = f"{THIS_DIR}/data/true_continuum_raw_stats_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_mock_data_kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        expected_flux = TrueContinuum(config["expected flux"])

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda var_lss mean_flux\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_var_lss(log_lambda)} "
                    f"{expected_flux.get_mean_flux(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare var_lss data with obtained results
        var_lss = expected_flux.get_var_lss(expectations["log_lambda"])
        if not np.allclose(var_lss, expectations["var_lss"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in var_lss")
            print(f"result test are_close result-test")
            for i1, i2 in zip(var_lss, expectations["var_lss"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(var_lss, expectations["var_lss"]))

        # compare mean_flux data with obtained results
        mean_flux = expected_flux.get_mean_flux(expectations["log_lambda"])
        if not np.allclose(mean_flux, expectations["mean_flux"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_flux")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_cont, expectations["mean_flux"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_flux, expectations["mean_flux"]))

    def test_true_continuum_read_raw_statistics_log(self):
        """Test reading raw statistics files for logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/true_continuum_raw_stats_log.txt"
        test_file = f"{THIS_DIR}/data/true_continuum_raw_stats_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        kwargs = desi_mock_data_kwargs.copy()
        kwargs["wave solution"] = "log"
        config.read_dict({
            "data": kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data/data",
                "iter out prefix": "iter_out_prefix",
                "num processors": 1,
                "out dir": f"{THIS_DIR}/results/",
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        expected_flux = TrueContinuum(config["expected flux"])

        # save results
        f = open(out_file, "w")
        f.write("# log_lambda var_lss mean_flux\n")
        for log_lambda in np.arange(3.0171, 3.079 + 3e-4, 3e-4):
            f.write(f"{log_lambda} {expected_flux.get_var_lss(log_lambda)} "
                    f"{expected_flux.get_mean_flux(log_lambda)}\n")
        f.close()

        # load the expected results
        expectations = np.genfromtxt(test_file, names=True)

        # compare var_lss data with obtained results
        var_lss = expected_flux.get_var_lss(expectations["log_lambda"])
        if not np.allclose(var_lss, expectations["var_lss"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in var_lss")
            print(f"result test are_close result-test")
            for i1, i2 in zip(var_lss, expectations["var_lss"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(var_lss, expectations["var_lss"]))

        # compare mean_flux data with obtained results
        mean_flux = expected_flux.get_mean_flux(expectations["log_lambda"])
        if not np.allclose(mean_flux, expectations["mean_flux"]):
            print(f"\nOriginal file: {test_file}")
            print(f"New file: {out_file}")
            print("Difference found in mean_flux")
            print(f"result test are_close result-test")
            for i1, i2 in zip(mean_flux, expectations["mean_flux"]):
                print(i1, i2, np.isclose(i1, i2), i1-i2)
        self.assertTrue(np.allclose(mean_flux, expectations["mean_flux"]))

    def test_true_continuum_read_true_continuum_lin(self):
        """Test reading true continuum from mocks for linear wavelength solution"""
        setup_forest("lin", pixel_step=2.4)

        out_file = f"{THIS_DIR}/results/continua_true_lin.txt"
        test_file = f"{THIS_DIR}/data/continua_true_lin.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        config.read_dict({
            "data": desi_mock_data_kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        # save the results
        f = open(out_file, "w")
        f.write("# thingid cont[0] ... cont[N]\n")
        for forest in data.forests:
            expected_flux.read_true_continuum_one_healpix([forest])
            f.write(f"{forest.los_id} ")
            if forest.continuum is not None:
                for item in forest.continuum:
                    f.write(f"{item} ")
            f.write("\n")
        f.close()

        # load test results
        continua = {}
        f = open(test_file)
        for line in f.readlines():
            if line.startswith("#"):
                continue
            cols = line.split()
            los_id = int(cols[0])
            if len(cols) == 1:
                continuum = None
            else:
                continuum = np.array([float(item) for item in cols[1:]])
            continua[los_id] = continuum
        f.close()

        # compare the results
        correct_forests = 0
        for forest in data.forests:
            if forest.continuum is None:
                if continua.get(forest.los_id) is not None:
                    print(f"For forest with los_id {forest.los_id}, new continuum "
                          "is None. Expected continua:")
                    print(continua.get(forest.los_id))
                self.assertTrue(continua.get(forest.los_id) is None)
            elif continua.get(forest.los_id) is None:
                self.assertTrue(forest.continuum is None)
            else:
                if not np.allclose(forest.continuum, continua.get(forest.los_id)):
                    print("Difference found in forest.continuum")
                    print(f"forest.los_id: {forest.los_id}")
                    print(f"result test are_close result-test")
                    for i1, i2 in zip(forest.continuum, continua.get(forest.los_id)):
                        print(i1, i2, np.isclose(i1, i2), i1-i2)
                self.assertTrue(
                    np.allclose(forest.continuum, continua.get(forest.los_id)))
            correct_forests += 1

        # check that we loaded all quasars
        self.assertTrue(correct_forests == len(continua))

    def test_true_continuum_read_true_continuum_log(self):
        """Test reading true continuum from mocks for logarithmic wavelength solution"""
        setup_forest("log", rebin=3)

        out_file = f"{THIS_DIR}/results/continua_true_log.txt"
        test_file = f"{THIS_DIR}/data/continua_true_log.txt"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        kwargs = desi_mock_data_kwargs.copy()
        kwargs["wave solution"] = "log"
        config.read_dict({
            "data": kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        # save the results
        f = open(out_file, "w")
        f.write("# thingid cont[0] ... cont[N]\n")
        for forest in data.forests:
            expected_flux.read_true_continuum_one_healpix([forest])
            f.write(f"{forest.los_id} ")
            if forest.continuum is not None:
                for item in forest.continuum:
                    f.write(f"{item} ")
            f.write("\n")
        f.close()

        # load the test results
        continua = {}
        f = open(test_file)
        for line in f.readlines():
            if line.startswith("#"):
                continue
            cols = line.split()
            los_id = int(cols[0])
            if len(cols) == 1:
                continuum = None
            else:
                continuum = np.array([float(item) for item in cols[1:]])
            continua[los_id] = continuum
        f.close()

        # compare the results
        correct_forests = 0
        for forest in data.forests:
            if forest.continuum is None:
                if continua.get(forest.los_id) is not None:
                    print(f"For forest with los_id {forest.los_id}, new continuum "
                          "is None. Expected continua:")
                    print(continua.get(forest.los_id))
                self.assertTrue(continua.get(forest.los_id) is None)
            elif continua.get(forest.los_id) is None:
                self.assertTrue(forest.continuum is None)
            else:
                if not np.allclose(forest.continuum, continua.get(forest.los_id)):
                    print("Difference found in forest.continuum")
                    print(f"forest.los_id: {forest.los_id}")
                    print(f"result test are_close result-test")
                    for i1, i2 in zip(forest.continuum, continua.get(forest.los_id)):
                        print(i1, i2, np.isclose(i1, i2), i1-i2)
                self.assertTrue(
                    np.allclose(forest.continuum, continua.get(forest.los_id)))
            correct_forests += 1

        # check that we loaded all quasars
        self.assertTrue(correct_forests == len(continua))

    def test_true_continuum_populate_los_ids(self):
        """Test method populate_los_ids for class TrueContinuum"""
        # setup Forest variables; case: logarithmic wavelength solution
        setup_forest("log", rebin=3)

        test_folder = f"{THIS_DIR}/data"

        # initialize Data and Dr16ExpectedFlux instances
        config = ConfigParser()
        kwargs = desi_mock_data_kwargs.copy()
        kwargs["wave solution"] = "log"
        config.read_dict({
            "data": kwargs,
            "expected flux": {
                "type": "TrueContinuum",
                "input directory": f"{THIS_DIR}/data",
                "iter out prefix": "iter_out_prefix",
                "out dir": f"{THIS_DIR}/results/",
                "num processors": 1,
            },
        })

        for key, value in defaults_true_continuum.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        for key, value in defaults_desisim_data.items():
            if key not in config["data"]:
                config["data"][key] = str(value)
        data = DesisimMocks(config["data"])
        expected_flux = TrueContinuum(config["expected flux"])

        # compute the forest continua
        data.forests = expected_flux.read_all_true_continua(data.forests)

        # run populate_los_ids
        expected_flux.populate_los_ids(data.forests)

        

        for i, key in enumerate(("mean expected flux", "weights", "continuum")):
            out_file = f"{THIS_DIR}/results/los_ids_{i}.txt"
            np.savetxt(out_file,expected_flux.los_ids[59152][key])

        for i, key in enumerate(("mean expected flux", "weights", "continuum")):
            test_file = f"{test_folder}/los_ids_{i}.txt"
            self.assertTrue(np.allclose(
                expected_flux.los_ids[59152][key],
                np.loadtxt(test_file)
            ))

    def test_mean_continuum_interp_remove_slope(self):
        """Test _remove_mean_cont_slope for MeanContinuumInterpExpectedFlux"""
        setup_forest("log")
        grid = Forest.log_lambda_rest_frame_grid

        test_dir = f"{THIS_DIR}/results/"
        config = ConfigParser()
        config.read_dict(
            {"expected flux": {
                "iter out prefix": "test",
                "out dir": test_dir,
                "num processors": 1,
                "interpolation type": "2D",
                "limit z": "(2.1, 2.5)",
                "num z bins": 2,
                "slope buffer bins": 5,
            }})
        for key, value in defaults_mean_cont.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)
        expected_flux = MeanContinuumInterpExpectedFlux(config["expected flux"])

        # 1D test: linear continuum with buffer
        slope = 0.5
        intercept = 2.0
        mean_cont_1d = intercept + slope * (grid - np.mean(grid))
        expected_flux.mean_cont = mean_cont_1d
        result_1d, slope_params_1d = expected_flux._remove_mean_cont_slope()

        # check that slope is removed over the fitted region
        fit_mask = np.zeros(grid.size, dtype=bool)
        fit_mask[5:-5] = True
        p_res = np.polyfit(grid[fit_mask], result_1d[fit_mask], 1)
        self.assertAlmostEqual(p_res[0], 0.0, places=10)
        # check that mean over fitted region is normalized to 1.0
        self.assertAlmostEqual(np.mean(result_1d[fit_mask]), 1.0, places=10)
        # check slope params
        self.assertEqual(len(slope_params_1d), 1)
        self.assertAlmostEqual(slope_params_1d[0]["slope"], 0.5, places=5)
        self.assertAlmostEqual(slope_params_1d[0]["mean_y"], 2.0, places=5)
        self.assertAlmostEqual(slope_params_1d[0]["mean_x"], np.mean(grid[5:-5]), places=5)

        # 1D test with partial coverage: zeros only at blue end (beginning)
        mean_cont_blue_zeros = mean_cont_1d.copy()
        mean_cont_blue_zeros[:10] = 0.0
        expected_flux.mean_cont = mean_cont_blue_zeros
        result_blue_zeros, _ = expected_flux._remove_mean_cont_slope()

        # check that zero values are preserved
        self.assertTrue(np.all(result_blue_zeros[:10] == 0.0))
        self.assertTrue(np.all(result_blue_zeros[10:] != 0.0))

        # check that slope is removed over the effective fitted region [10+5 : -5]
        effective_fit_blue = np.zeros(grid.size, dtype=bool)
        effective_fit_blue[15:-5] = True
        p_res_blue = np.polyfit(grid[effective_fit_blue], result_blue_zeros[effective_fit_blue], 1)
        self.assertAlmostEqual(p_res_blue[0], 0.0, places=10)

        # 1D test with partial coverage: zeros only at red end
        mean_cont_red_zeros = mean_cont_1d.copy()
        mean_cont_red_zeros[-15:] = 0.0
        expected_flux.mean_cont = mean_cont_red_zeros
        result_red_zeros, _ = expected_flux._remove_mean_cont_slope()

        # check that zero values are preserved
        self.assertTrue(np.all(result_red_zeros[-15:] == 0.0))
        self.assertTrue(np.all(result_red_zeros[:-15] != 0.0))

        # check that slope is removed over the effective fitted region [5 : -15-5]
        effective_fit_red = np.zeros(grid.size, dtype=bool)
        effective_fit_red[5:-20] = True
        p_res_red = np.polyfit(grid[effective_fit_red], result_red_zeros[effective_fit_red], 1)
        self.assertAlmostEqual(p_res_red[0], 0.0, places=10)

        # 1D test with zeros at both ends and an internal gap
        mean_cont_gaps = mean_cont_1d.copy()
        mean_cont_gaps[:10] = 0.0
        mean_cont_gaps[-15:] = 0.0
        mean_cont_gaps[40:50] = 0.0
        expected_flux.mean_cont = mean_cont_gaps
        result_gaps, _ = expected_flux._remove_mean_cont_slope()

        # check that zero values are preserved and all covered bins are normalized
        covered_gaps = mean_cont_gaps != 0
        self.assertTrue(np.all(result_gaps[~covered_gaps] == 0.0))
        np.testing.assert_allclose(result_gaps[covered_gaps], 1.0, rtol=1e-10)

        # 2D test: array of shape (num_z, num_lambda) with partial coverage at one end
        num_z = 3
        mean_cont_2d = np.zeros((num_z, grid.size))
        # z bin 0: zeros at blue end
        mean_cont_2d[0] = 1.0 + 0.2 * (grid - np.mean(grid))
        mean_cont_2d[0, :10] = 0.0
        # z bin 1: full coverage
        mean_cont_2d[1] = 2.0 + 0.3 * (grid - np.mean(grid))
        # z bin 2: zeros at red end
        mean_cont_2d[2] = 3.0 + 0.4 * (grid - np.mean(grid))
        mean_cont_2d[2, -20:] = 0.0

        z_nodes = expected_flux.z_bin_edges
        expected_flux.mean_cont = mean_cont_2d
        result_2d, slope_params = expected_flux._remove_mean_cont_slope()
        self.assertEqual(result_2d.shape, mean_cont_2d.shape)
        self.assertEqual(len(slope_params), 3)

        # verify common overlap grid is [15:-25], full range grid is [5:-5]
        expected_common_mean_x = float(np.mean(grid[15:-25]))
        expected_full_mean_x = float(np.mean(grid[5:-5]))
        for i, expected_slope in enumerate([0.2, 0.3, 0.4]):
            self.assertEqual(slope_params[i]["z"], z_nodes[i])
            self.assertAlmostEqual(slope_params[i]["mean_x_meas"], expected_common_mean_x, places=5)
            self.assertAlmostEqual(slope_params[i]["mean_x"], expected_full_mean_x, places=5)
            self.assertAlmostEqual(slope_params[i]["slope_meas"], expected_slope, places=5)
            self.assertAlmostEqual(slope_params[i]["slope"], expected_slope, places=5)
        self.assertTrue(slope_params[1]["is_anchor"])
        self.assertFalse(slope_params[0]["is_anchor"])
        self.assertFalse(slope_params[2]["is_anchor"])

        # verify bin 0
        self.assertTrue(np.all(result_2d[0, :10] == 0.0))
        p0 = np.polyfit(grid[15:-5], result_2d[0, 15:-5], 1)
        self.assertAlmostEqual(p0[0], 0.0, places=4)

        # verify bin 1 (anchor: exact full range normalization)
        p1 = np.polyfit(grid[5:-5], result_2d[1, 5:-5], 1)
        self.assertAlmostEqual(p1[0], 0.0, places=10)

        # verify bin 2
        self.assertTrue(np.all(result_2d[2, -20:] == 0.0))
        p2 = np.polyfit(grid[5:-25], result_2d[2, 5:-25], 1)
        self.assertAlmostEqual(p2[0], 0.0, places=4)

        # A curved anchor produces a nonzero common-to-full slope shift.
        curved_cont = mean_cont_2d.copy()
        x = (grid - np.mean(grid)) / np.ptp(grid)
        curved_cont[1] = 2.0 + 0.2 * x**2
        common_grid = grid[15:-25]
        anchor_common_slope = np.polyfit(common_grid, curved_cont[1, 15:-25], 1)[0]
        anchor_full_slope = np.polyfit(grid[5:-5], curved_cont[1, 5:-5], 1)[0]
        slope_shift = anchor_full_slope - anchor_common_slope
        self.assertGreater(abs(slope_shift), 1e-8)

        expected_flux.mean_cont = curved_cont
        curved_result, curved_params = expected_flux._remove_mean_cont_slope()
        for i in range(3):
            common_slope = np.polyfit(common_grid, curved_cont[i, 15:-25], 1)[0]
            mapped_slope = anchor_full_slope if i == 1 else common_slope + slope_shift
            self.assertAlmostEqual(curved_params[i]["slope"], mapped_slope, places=10)
            common_mean = np.mean(curved_cont[i, 15:-25])
            norm_line = common_mean + mapped_slope * (grid - np.mean(common_grid))
            covered = curved_cont[i] != 0
            np.testing.assert_allclose(
                curved_result[i, covered], curved_cont[i, covered] / norm_line[covered])
            self.assertTrue(np.all(curved_result[i, ~covered] == 0.0))

        # 2D test with one zero node (no coverage)
        mean_cont_with_zero = mean_cont_2d.copy()
        mean_cont_with_zero[1] = 0.0
        expected_flux.mean_cont = mean_cont_with_zero
        result_with_zero, params_zero = expected_flux._remove_mean_cont_slope()
        self.assertTrue(np.all(result_with_zero[1] == 0.0))
        self.assertTrue(np.isnan(params_zero[1]["slope"]))
        self.assertTrue(np.isnan(params_zero[1]["mean_x"]))
        self.assertTrue(np.isnan(params_zero[1]["mean_y"]))
        self.assertAlmostEqual(params_zero[0]["slope"], 0.2, places=5)
        self.assertAlmostEqual(params_zero[2]["slope"], 0.4, places=5)

        # 2D test with no common overlap
        mean_cont_no_overlap = np.zeros((2, grid.size))
        mean_cont_no_overlap[0, :20] = 1.0
        mean_cont_no_overlap[1, 50:70] = 1.0
        expected_flux.mean_cont = mean_cont_no_overlap
        result_no_overlap, params_no_overlap = expected_flux._remove_mean_cont_slope()
        np.testing.assert_array_equal(result_no_overlap, mean_cont_no_overlap)
        self.assertTrue(np.isnan(params_no_overlap[0]["slope"]))

        # Test invalid dimensions
        expected_flux.mean_cont = np.ones((2, 2, 2))
        with self.assertRaises(ExpectedFluxError):
            expected_flux._remove_mean_cont_slope()

    def test_mean_continuum_interp_slope_logging_and_fits(self):
        """Test logging and CONT HDU column storage for MeanContinuumInterpExpectedFlux slope parameters"""
        setup_forest("log")
        test_dir = f"{THIS_DIR}/results/"
        os.makedirs(test_dir, exist_ok=True)
        test_file = f"{test_dir}/test_cont_slope.fits.gz"

        config = ConfigParser()
        config.read_dict(
            {"expected flux": {
                "iter out prefix": "test_cont_slope",
                "out dir": test_dir,
                "num processors": 1,
                "interpolation type": "2D",
                "limit z": "(2.0, 3.0)",
                "num z bins": 2,
            }})
        for key, value in defaults_mean_cont.items():
            if key not in config["expected flux"]:
                config["expected flux"][key] = str(value)

        expected_flux = MeanContinuumInterpExpectedFlux(config["expected flux"])
        expected_flux._initialize_mean_continuum_arrays()

        expected_flux.slope_params = [
            {"z": 2.0, "is_anchor": False, "mean_x_meas": 3.06, "mean_y_meas": 1.15, "slope_meas": 0.06,
             "mean_x": 3.05, "mean_y": 1.2, "slope": 0.05},
            {"z": 2.5, "is_anchor": True, "mean_x_meas": 3.06, "mean_y_meas": 1.1, "slope_meas": 0.08,
             "mean_x": 3.05, "mean_y": 1.1, "slope": 0.08},
            {"z": 3.0, "is_anchor": False, "mean_x_meas": np.nan, "mean_y_meas": np.nan, "slope_meas": np.nan,
             "mean_x": np.nan, "mean_y": np.nan, "slope": np.nan},
        ]

        expected_flux._log_slope_params()

        with fitsio.FITS(test_file, 'rw', clobber=True) as results:
            expected_flux.hdu_cont(results)

        with fitsio.FITS(test_file) as results:
            cont_data = results['CONT'].read()
            self.assertIn('SLOPE', cont_data.dtype.names)
            self.assertIn('MEANX', cont_data.dtype.names)
            self.assertIn('MEANY', cont_data.dtype.names)
            self.assertIn('SLOPE_MEAS', cont_data.dtype.names)
            self.assertIn('MEANX_MEAS', cont_data.dtype.names)
            self.assertIn('MEANY_MEAS', cont_data.dtype.names)
            self.assertAlmostEqual(cont_data['SLOPE'][0], 0.05, places=5)
            self.assertAlmostEqual(cont_data['MEANX'][0], 3.05, places=5)
            self.assertAlmostEqual(cont_data['MEANY'][0], 1.2, places=5)
            self.assertAlmostEqual(cont_data['SLOPE_MEAS'][0], 0.06, places=5)
            self.assertAlmostEqual(cont_data['SLOPE'][1], 0.08, places=5)
            self.assertAlmostEqual(cont_data['MEANX'][1], 3.05, places=5)
            self.assertAlmostEqual(cont_data['MEANY'][1], 1.1, places=5)
            self.assertTrue(np.isnan(cont_data['SLOPE'][2]))
            self.assertTrue(np.isnan(cont_data['MEANX'][2]))
            self.assertTrue(np.isnan(cont_data['MEANY'][2]))

        # Test case when slope_params is None
        expected_flux.slope_params = None
        with fitsio.FITS(test_file, 'rw', clobber=True) as results:
            expected_flux.hdu_cont(results)

        with fitsio.FITS(test_file) as results:
            cont_data_none = results['CONT'].read()
            self.assertTrue(np.all(np.isnan(cont_data_none['SLOPE'])))
            self.assertTrue(np.all(np.isnan(cont_data_none['MEANX'])))
            self.assertTrue(np.all(np.isnan(cont_data_none['MEANY'])))

        if os.path.exists(test_file):
            os.remove(test_file)

if __name__ == '__main__':
    unittest.main()
