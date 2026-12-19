#!/usr/bin/env python3
"""Same-forest 1D correlation of the deltas on the pixel grid, for the Wick covariance.

V per grid pixel and R per pixel lag, with the estimator weights; the output is the
--xi1d table of picca_wick_factorized.py and picca_wick_leading.py. Thin wrapper of
:func:`picca.wick.pixel_covariance.main`; see that module for the definitions.
"""
import sys

from picca.wick.pixel_covariance import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
