"""Completeness of the HEALPix neighbour candidates, and indexed leading terms."""

import numpy as np
import pytest

from picca.wick import Forest, Quasar, SkyNeighbours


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
