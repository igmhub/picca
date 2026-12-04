"""Leading Wick terms at survey scale: auto T1-T3 and forest-quasar cross T1-T4.

Modules
-------
auto_pair_kernels
    Numba kernels of the auto terms T1-T3 of one forest pair from sparse pixel-pair
    lists, and a serial wrapper with the interface of the exact implementation.
forest_covariance_cache
    Same-forest covariances S_f of several variants, built once, in memory or on disk.
auto_correlation
    MPI driver of the auto terms (Picca pair rule, per-HEALPix-pixel output).
cross_correlation
    MPI driver of the cross terms (quasar catalogue pruned per forest).

The package ``__init__`` imports nothing, so that importing one module stays cheap.
"""
