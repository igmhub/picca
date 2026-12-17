#!/usr/bin/env python3
"""Factorized Wick covariance of the Lyα auto-correlation (2-, 3- and 4-forest terms).

Thin wrapper of :func:`picca.wick.run_factorized.main`; see that module and
py/picca/wick/README.md for the options and the method.
"""
import sys

from picca.wick.run_factorized import main

if __name__ == "__main__":
    cmdargs = sys.argv[1:]
    sys.exit(main(cmdargs))
