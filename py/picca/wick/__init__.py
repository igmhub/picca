"""Leading-term Wick covariance of the Lyman-alpha forest correlation estimators.

The covariance of the Picca forest autocorrelation and forest-quasar
cross-correlation is computed from the same-forest pixel covariances S_f with Wick's
theorem, keeping the leading (same-forest) terms: T1-T3 for the autocorrelation and
T1-T4 for the cross-correlation. See ``picca/wick/README.md``.

Modules
-------
estimator_geometry
    Separation grid, forest and quasar containers, sky neighbours, pixel-pair bins.
continuum_projection
    Weighted projector of the continuum modes of a forest.
pixel_pair_kernels
    Numba kernels of the pixel-pair geometry and of the exact contractions.
exact_covariance
    Exact leading terms on small patches; definition of the terms and test reference.

This ``__init__`` imports numba (through the kernels) but never ``mpi4py``.
"""

from .continuum_projection import projection_matrix
from .estimator_geometry import (
    Binning,
    EstimatorEdge,
    Forest,
    Quasar,
    SkyNeighbours,
    cross_design,
    estimator_edges,
    pair_bins,
)
from .exact_covariance import (
    AUTO_TERMS,
    CROSS_TERMS,
    auto_covariance,
    cross_covariance,
)

__all__ = [
    "AUTO_TERMS",
    "CROSS_TERMS",
    "Binning",
    "EstimatorEdge",
    "Forest",
    "Quasar",
    "SkyNeighbours",
    "auto_covariance",
    "cross_covariance",
    "cross_design",
    "estimator_edges",
    "pair_bins",
    "projection_matrix",
]
