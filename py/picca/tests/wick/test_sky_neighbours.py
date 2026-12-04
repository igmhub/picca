"""Completeness of the HEALPix neighbour candidates, and indexed leading terms."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from picca.wick import (
    Binning,
    Forest,
    Quasar,
    SkyNeighbours,
    auto_covariance,
    cross_covariance,
    projection_matrix,
)


@pytest.mark.parametrize("nside", [1, 8, 32])
def test_candidate_completeness(nside):
    """Retain all transverse pairs at angular boundaries, poles and RA wraps."""
    rng = np.random.default_rng(812)
    quasars = [
        Quasar(
            i,
            rng.uniform(-np.pi, 3 * np.pi),
            np.arcsin(rng.uniform(-1, 1)),
            1000.0,
            rng.uniform(500, 2000),
        )
        for i in range(80)
    ]
    angle = 2 * np.arcsin(150 / 2000)
    quasars += [
        Quasar(100 + i, ra, dec, 1000.0, 1000.0)
        for i, (ra, dec) in enumerate(
            [
                (angle - 1e-12, 0),
                (angle + 1e-12, 0),
                (2 * np.pi - 1e-10, 0),
                (3.0, np.pi / 2 - 1e-10),
                (2.0, -np.pi / 2 + 1e-10),
            ]
        )
    ]
    index = SkyNeighbours(quasars, 150.0, nside=nside)
    for ra, dec in [
        (0.0, 0.0),
        (2 * np.pi, 0.0),
        (0.4, np.pi / 2 - 1e-10),
        (0.7, -np.pi / 2 + 1e-10),
    ]:
        forest = Forest(
            999,
            ra,
            dec,
            np.array([1000.0, 1300.0]),
            np.array([1000.0, 1300.0]),
            np.ones(2),
            np.array([3.5, 3.6]),
        )
        candidates = set(index.candidates(forest))
        expected = set()
        for i, quasar in enumerate(quasars):
            sine_half = np.sqrt(
                np.sin((dec - quasar.dec) / 2) ** 2
                + np.cos(dec) * np.cos(quasar.dec) * np.sin((ra - quasar.ra) / 2) ** 2
            )
            if np.any(
                (forest.transverse_distance + quasar.transverse_distance) * sine_half
                < 150
            ):
                expected.add(i)
        assert expected <= candidates
    assert len(list(index)) == len(set(index))
    assert SkyNeighbours([], 150.0, nside=nside).candidates(forest).size == 0


def test_indexed_leading_terms():
    """Match brute-force projected terms and bound designs by nearby quasars."""
    forests = [
        Forest(
            i,
            i * 0.005,
            0.0,
            np.array([1000.0, 1004.0, 1008.0]),
            np.array([1000.0, 1004.0, 1008.0]),
            np.array([1.0, 2.0, 3.0]),
            np.array([3.5, 3.51, 3.52]),
        )
        for i in range(3)
    ]
    quasars = [
        Quasar(10, 0.002, 0.0, 1003.0, 1003.0),
        Quasar(11, 0.008, 0.0, 1007.0, 1007.0),
    ]
    quasars += [Quasar(100 + i, np.pi, 0.0, 1000.0, 1000.0) for i in range(3000)]
    blocks = []
    for forest in forests:
        projection = projection_matrix(forest.log_lambda, forest.weight, order=1)
        blocks.append(projection @ np.diag([0.5, 0.8, 1.2]) @ projection.T)

    def covariance(first, second):
        """Return a same-forest projected block; interforest access is forbidden."""
        assert first == second
        return blocks[first]

    auto_grid = Binning([0, 5, 20], [0, 5, 20])
    cross_grid = Binning([-20, 0, 20], [0, 5, 20], folded=False)
    forest_index = SkyNeighbours(forests, 20.0)
    quasar_index = SkyNeighbours(quasars, 20.0)
    for actual, expected in [
        (
            auto_covariance(forests, covariance, auto_grid, neighbours=forest_index),
            auto_covariance(forests, covariance, auto_grid),
        ),
        (
            cross_covariance(
                forests,
                quasars,
                covariance,
                cross_grid,
                quasar_neighbours=quasar_index,
                memory_limit_mb=0.1,
            ),
            cross_covariance(
                forests, quasars, covariance, cross_grid, memory_limit_mb=10
            ),
        ),
    ]:
        assert_allclose(actual["weights"], expected["weights"], rtol=1e-13, atol=1e-13)
        for term in actual["terms"]:
            assert_allclose(
                actual["terms"][term], expected["terms"][term], rtol=2e-12, atol=1e-13
            )
    with pytest.raises(MemoryError):
        cross_covariance(forests, quasars, covariance, cross_grid, memory_limit_mb=0.1)
    with pytest.raises(ValueError, match="does not cover"):
        cross_covariance(
            forests,
            quasars,
            covariance,
            cross_grid,
            quasar_neighbours=SkyNeighbours(quasars, 10.0),
        )


def test_full_sky_and_exact_radius():
    """Retain antipodal zero-distance pairs and a tight angular-boundary pair."""
    origin = Quasar(1, 0.0, 0.0, 0.0, 0.0)
    opposite = Quasar(2, np.pi, 0.0, 0.0, 0.0)
    assert SkyNeighbours([opposite], 150.0).candidates(origin).tolist() == [0]
    origin = Quasar(1, 0.0, 0.0, 1000.0, 1000.0)
    radius = 2 * np.arcsin(150 / 2000)
    objects = [
        Quasar(2, radius - 1e-12, 0.0, 1000.0, 1000.0),
        Quasar(3, radius + 1e-12, 0.0, 1000.0, 1000.0),
    ]
    assert 0 in SkyNeighbours(objects, 150.0).candidates(origin)
