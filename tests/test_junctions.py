"""brainterrain.junctions: do ridge or trough networks meet like cracks (Y or T) or wander like a labyrinth?

References are synthetic patterns whose junctions are known by construction: a Voronoi tessellation
(every vertex three-way, angles of a Poisson-Voronoi net average 120°), a brick wall (every junction a T
with a 180° gap), parallel stripes (no junctions) and a band-limited labyrinth (ends and few junctions).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import junctions as jn


def voronoi_troughs(
    n: int, spacing: float, jitter: float = 0.25, seed: int = 1
) -> np.ndarray:
    """Troughs along the edges of the Voronoi cells of a jittered hexagonal lattice (a mature crack net).

    Heights are the distance to the nearest edge, capped at a quarter spacing: V troughs, flat cell tops.
    """
    rng = np.random.default_rng(seed)
    pts = np.array(
        [
            (i * spacing * 0.866, j * spacing + (i % 2) * spacing / 2)
            for i in range(-2, int(n / (spacing * 0.866)) + 3)
            for j in range(-2, int(n / spacing) + 3)
        ]
    )
    pts = pts + rng.normal(scale=jitter * spacing, size=pts.shape)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    d = np.sqrt((yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2)
    two = np.partition(d, 1, axis=-1)[..., :2]
    return np.minimum((two[..., 1] - two[..., 0]) / 2, spacing / 4)


def brick_troughs(n: int, spacing: float) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    row = np.floor(yy / spacing)
    dy = np.abs(((yy + spacing / 2) % spacing) - spacing / 2)
    xs = xx + (row % 2) * spacing / 2
    dx = np.abs(((xs + spacing / 2) % spacing) - spacing / 2)
    return np.minimum(np.minimum(dx, dy), spacing / 4)


def labyrinth(n: int, lam: float, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    f = np.fft.ifft2(
        np.exp(-(((kr - 1 / lam) * lam / 0.12) ** 2))
        * np.fft.fft2(rng.normal(size=(n, n)))
    ).real
    return np.tanh(f / f.std())


def red_noise(n: int, beta: float, seed: int = 1) -> np.ndarray:
    """Heights with a power-law spectrum P ~ k^-beta and no pattern."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    kr[0, 0] = 1.0
    return np.fft.ifft2(kr ** (-beta / 2) * np.fft.fft2(rng.normal(size=(n, n)))).real


def test_thin_leaves_a_one_pixel_line() -> None:
    m = np.zeros((40, 40), bool)
    m[18:23, 5:35] = True
    sk = jn.thin(m)
    assert sk[:, 10:30].sum(axis=0).max() == 1
    assert 24 <= sk.sum() <= 32


def test_a_plus_and_a_y_are_found_with_their_angles() -> None:
    m = np.zeros((101, 101), bool)
    m[50, 10:91] = True
    m[50:91, 50] = True  # a T: arms west, east, south
    st = jn.junction_stats(m, arm_px=20)
    assert st.junctions == 1 and st.three_way == 1
    assert st.t_like == 1 and st.y_like == 0
    m = np.zeros((101, 101), bool)
    for ang in (90, 210, 330):
        a = np.radians(ang)
        for r in np.arange(0, 40, 0.3):
            m[round(50 - r * np.sin(a)), round(50 + r * np.cos(a))] = True
    st = jn.junction_stats(jn.thin(m), arm_px=20)
    assert st.junctions == 1 and st.y_like == 1


def test_voronoi_cracks_meet_in_ys_two_per_cell() -> None:
    # Cells 21.4 m centre to centre: a hexagonal net's Fourier wavelength is its row spacing, about 20 m.
    for jitter, y_min in ((0.1, 0.85), (0.25, 0.65)):
        r = jn.network(voronoi_troughs(256, 21.4, jitter), 1.0, 20.0, which="trough")
        assert r.y_share > y_min
        assert r.t_share < 0.25
        assert r.junctions_per_cell > 1.5  # 2 for a perfect hexagonal net
        assert r.ends_per_junction < 0.1


def test_brick_cracks_meet_in_ts() -> None:
    r = jn.network(brick_troughs(256, 20.0), 1.0, 20.0, which="trough")
    assert r.t_share > 0.9
    assert r.ends_per_junction < 0.1


@pytest.mark.parametrize("seed", [3, 4, 5])
@pytest.mark.parametrize("which", ["trough", "ridge"])
def test_a_labyrinth_has_ends_and_few_junctions(seed: int, which: str) -> None:
    r = jn.network(labyrinth(256, 18.0, seed), 1.0, 18.0, which=which)
    assert r.ends_per_junction > 0.5
    assert r.junctions_per_cell < 0.6


def test_stripes_have_no_junctions() -> None:
    x = np.arange(256)
    z = np.tile(np.cos(2 * np.pi * x / 20.0), (256, 1))
    r = jn.network(z, 1.0, 20.0, which="ridge")
    assert r.junctions == 0


def test_bad_input_fails_clearly() -> None:
    with pytest.raises(ValueError, match="wavelength"):
        jn.network(np.zeros((128, 128)), 1.0, 1.0)
    with pytest.raises(ValueError, match="which"):
        jn.network(np.zeros((128, 128)), 1.0, 20.0, which="both")


def test_red_noise_without_a_pattern_looks_like_neither_net() -> None:
    """A surface with no pattern, band-passed the same way: ends as in a labyrinth, Ts and Ys alike.

    This is the null the measurements are read against: junction angles alone do not show cracks.
    """
    r = [jn.network(red_noise(256, 3.0, s), 1.0, 20.0, "trough") for s in (1, 2, 3)]
    ends = sum(x.ends for x in r) / sum(x.junctions for x in r)
    t = sum(x.t_like for x in r) / sum(x.three_way for x in r)
    assert 0.5 < ends < 1.2
    assert 0.4 < t < 0.75
