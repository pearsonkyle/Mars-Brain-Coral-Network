"""Tests for site/scripts/polygon_stress.py against exact states of an elastic block and a handbook crack."""

from __future__ import annotations

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import polygon_stress as ps

POISSON = 0.4
YOUNGS = 1.0e10


def test_uncracked_ground_keeps_its_stress() -> None:
    z = ps.graded(0.0, 20.0, 40, 0.1)
    before = 3.0e6 * np.exp(-z / 2.0)
    out = ps.relieve(ps.graded(0.0, 10.0, 30, 0.2), z, before, crack_depth=0.0, poisson=POISSON, youngs=YOUNGS)
    assert np.allclose(out.centre, before)


def test_a_block_cut_through_carries_nothing() -> None:
    # Uniform stress, crack to the base, base free to slide: the block shrinks freely and all stress goes.
    z = ps.graded(0.0, 10.0, 30, 0.2)
    before = np.full_like(z, 2.5e6)
    out = ps.relieve(ps.graded(0.0, 6.0, 30, 0.1), z, before, crack_depth=10.0, poisson=POISSON, youngs=YOUNGS)
    assert np.abs(out.centre).max() < 1e-3 * 2.5e6


def test_crack_mouth_opens_as_the_handbook_says() -> None:
    # Edge crack of depth a in a half plane under uniform tension: mouth opening 4 * 1.454 * sigma a / E',
    # E' = E / (1 - nu^2) in plane strain (Tada, Paris & Irwin). Half of it is one face's movement.
    a, sigma = 1.0, 2.0e6
    x = ps.graded(0.0, 30.0, 90, 0.04)
    z = ps.graded(0.0, 30.0, 90, 0.04)
    out = ps.relieve(x, z, np.full_like(z, sigma), crack_depth=a, poisson=POISSON, youngs=YOUNGS)
    expected = 0.5 * 4 * 1.454 * sigma * a / (YOUNGS / (1 - POISSON**2))
    assert out.mouth_opening == pytest.approx(expected, rel=0.05)


def test_wide_polygons_feel_no_crack_and_narrow_ones_are_relieved() -> None:
    z = ps.graded(0.0, 30.0, 60, 0.05)
    before = 3.0e6 * np.exp(-z / 1.5)
    share = [ps.centre_share(width, z, before, crack_depth=2.0, poisson=POISSON) for width in (2.0, 6.0, 20.0, 80.0)]
    assert all(b > a for a, b in pairwise(share))
    assert share[0] < 0.3
    assert share[-1] == pytest.approx(1.0, abs=0.03)


def test_polygon_size_is_where_the_centre_just_reaches_the_strength() -> None:
    z = ps.graded(0.0, 30.0, 60, 0.05)
    before = 3.0e6 * np.exp(-z / 1.5)
    size = ps.polygon_size(z, before, crack_depth=2.0, strength=2.0e6, poisson=POISSON)
    assert size is not None
    assert ps.centre_share(size, z, before, crack_depth=2.0, poisson=POISSON) * 3.0e6 == pytest.approx(2.0e6, rel=0.02)
    # Stress closer to the strength: larger polygons. Below the strength: none.
    closer = ps.polygon_size(z, before * 2.2 / 3.0, crack_depth=2.0, strength=2.0e6, poisson=POISSON)
    assert closer is not None and closer > size
    assert ps.polygon_size(z, before * 0.5, crack_depth=2.0, strength=2.0e6, poisson=POISSON) is None


def test_graded_mesh_and_bad_input() -> None:
    g = ps.graded(0.0, 10.0, 20, 0.1)
    assert g[0] == 0.0 and g[-1] == pytest.approx(10.0) and np.all(np.diff(g) > 0)
    assert g[1] - g[0] == pytest.approx(0.1, rel=0.01)
    with pytest.raises(ValueError, match="crack"):
        ps.relieve(g, g, np.ones_like(g), crack_depth=-1.0, poisson=POISSON, youngs=YOUNGS)
    with pytest.raises(ValueError, match="Poisson"):
        ps.relieve(g, g, np.ones_like(g), crack_depth=1.0, poisson=0.5, youngs=YOUNGS)
    with pytest.raises(ValueError, match="match"):
        ps.relieve(g, g, np.ones(3), crack_depth=1.0, poisson=POISSON, youngs=YOUNGS)
