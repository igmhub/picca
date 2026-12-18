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
xi1d_covariance
    Same-forest pixel covariance from the ``picca_cf1d`` tables.
catalogues
    Conversion of picca deltas and quasars; sky ordering of the forests.
leading_terms
    Sparse kernels, S_f cache and serial/MPI drivers of the leading terms.
mpi_utils
    MPI helpers (optional ``mpi4py``).

This ``__init__`` imports numba (through the kernels) but never ``mpi4py``.
"""

from .catalogues import (
    forests_from_deltas,
    projection_orders,
    quasars_from_objects,
    sky_order,
)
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
from .pixel_covariance import PixelGridCovariance, same_forest_table
from .xi1d_covariance import Xi1DCovariance

__all__ = [
    "AUTO_TERMS",
    "CROSS_TERMS",
    "Binning",
    "EstimatorEdge",
    "Forest",
    "Quasar",
    "SkyNeighbours",
    "Xi1DCovariance",
    "PixelGridCovariance",
    "same_forest_table",
    "auto_covariance",
    "cross_covariance",
    "cross_design",
    "estimator_edges",
    "forests_from_deltas",
    "pair_bins",
    "projection_matrix",
    "projection_orders",
    "quasars_from_objects",
    "sky_order",
]
