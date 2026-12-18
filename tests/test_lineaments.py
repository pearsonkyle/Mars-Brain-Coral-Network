"""brainterrain.lineaments: thin dark lines at full resolution, and whether they make a crack net.

References are images whose lines are known by construction: a crack net drawn as dark lines along the
edges of a jittered hexagonal Voronoi tessellation (spacing known, closed, three-way junctions), the same
net over a strong 20 m pattern and noise, scattered short dark segments (open ends), white noise (no
lines), and a smooth relief lit from a low sun (lines only from shading, across the light).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import lineaments as ln

PX = 0.25


def edge_distance(
    n: int, spacing_px: float, jitter: float = 0.2, seed: int = 1
) -> np.ndarray:
    """Distance (px) to the nearest edge of a jittered hexagonal Voronoi net, row block by row block."""
    rng = np.random.default_rng(seed)
    pts = np.array(
        [
            (i * spacing_px * 0.866, j * spacing_px + (i % 2) * spacing_px / 2)
            for i in range(-2, int(n / (spacing_px * 0.866)) + 3)
            for j in range(-2, int(n / spacing_px) + 3)
        ]
    )
    pts = pts + rng.normal(scale=jitter * spacing_px, size=pts.shape)
    out = np.empty((n, n))
    xx = np.arange(n, dtype=float)
    for r0 in range(0, n, 32):
        yy = np.arange(r0, min(r0 + 32, n), dtype=float)
        near = pts[np.abs(pts[:, 0] - yy.mean()) < 32 + 2 * spacing_px]
        d = np.sqrt(
            (yy[:, None, None] - near[:, 0]) ** 2
            + (xx[None, :, None] - near[:, 1]) ** 2
        )
        two = np.partition(d, 1, axis=-1)[..., :2]
        out[r0 : r0 + len(yy)] = (two[..., 1] - two[..., 0]) / 2
    return out


def crack_image(
    n: int, spacing_m: float, width_m: float = 0.4, seed: int = 1
) -> np.ndarray:
    d = edge_distance(n, spacing_m / PX, seed=seed)
    return 100 - 40 * np.exp(-((d * PX / (width_m / 2)) ** 2))


def big_pattern(n: int, lam_m: float, amp: float, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, PX)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    f = np.fft.ifft2(
        np.exp(-(((kr - 1 / lam_m) * lam_m / 0.15) ** 2))
        * np.fft.fft2(rng.normal(size=(n, n)))
    ).real
    return amp * f / f.std()


def segments(n: int, count: int, length_m: float, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 100.0)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    for _ in range(count):
        y0, x0 = rng.uniform(0, n, 2)
        a = rng.uniform(0, math.pi)
        dy, dx = math.sin(a), math.cos(a)
        t = np.clip((yy - y0) * dy + (xx - x0) * dx, 0, length_m / PX)
        d = np.hypot(yy - (y0 + t * dy), xx - (x0 + t * dx))
        img -= 40 * np.exp(-((d * PX / 0.2) ** 2))
    return img


def lit_relief(
    n: int, lam_m: float, sun_az_deg: float, incidence_deg: float = 60
) -> np.ndarray:
    """Lambertian brightness of a smooth labyrinth relief (rounded troughs, no cracks)."""
    z = big_pattern(n, lam_m, 1.5)  # metres
    gr, gc = np.gradient(z, PX)
    a, i = math.radians(sun_az_deg), math.radians(incidence_deg)
    sun = np.array([math.sin(i) * math.sin(a), math.sin(i) * math.cos(a), math.cos(i)])
    nr, nc, nz = -gr, -gc, np.ones_like(z)
    norm = np.sqrt(nr**2 + nc**2 + 1)
    return 100 * np.clip((nr * sun[0] + nc * sun[1] + nz * sun[2]) / norm, 0, None)


def test_a_crack_net_returns_its_spacing_and_is_closed() -> None:
    img = crack_image(512, 5.0)
    r, _ = ln.lines(img, PX, sun_azimuth_deg=30)
    assert r.spacing_m == pytest.approx(5.0, rel=0.2)
    assert r.ends_per_junction < 0.15
    assert 1.6 < r.junctions_per_cell < 3.0  # hexagonal net: 2.31
    assert abs(r.sun_alignment) < 0.15


def test_the_net_is_found_under_a_cell_pattern_and_noise() -> None:
    rng = np.random.default_rng(7)
    img = (
        crack_image(512, 4.0)
        + big_pattern(512, 20.0, 15.0)
        + rng.normal(0, 4, (512, 512))
    )
    r, _ = ln.lines(img, PX)
    assert r.spacing_m == pytest.approx(4.0, rel=0.25)
    assert r.ends_per_junction < 0.4


def test_scattered_segments_have_ends() -> None:
    img = segments(512, 40, 6.0) + np.random.default_rng(5).normal(0, 3, (512, 512))
    r, _ = ln.lines(img, PX)
    assert r.ends_per_junction > 1.5
    assert r.spacing_m > 15


def test_white_noise_gives_few_lines() -> None:
    img = np.random.default_rng(2).normal(100, 5, (512, 512))
    r, _ = ln.lines(img, PX)
    assert r.spacing_m > 20
    assert r.junctions_per_cell < 0.5 or r.ends_per_junction > 1.0


@pytest.mark.parametrize("sun", [30.0, 120.0])
def test_lines_from_shading_lie_across_the_light(sun: float) -> None:
    r, _ = ln.lines(lit_relief(512, 12.0, sun), PX, sun_azimuth_deg=sun)
    assert r.sun_alignment > 0.3
    r_off, _ = ln.lines(lit_relief(512, 12.0, sun), PX, sun_azimuth_deg=sun + 90)
    assert r_off.sun_alignment < -0.3


def test_hysteresis_keeps_only_weak_pixels_joined_to_a_strong_one() -> None:
    weak = np.zeros((10, 10), bool)
    weak[2, 1:8] = True
    weak[6, 1:8] = True
    strong = np.zeros_like(weak)
    strong[2, 4] = True
    out = ln.hysteresis(strong, weak)
    assert out[2, 1:8].all() and not out[6].any()


def test_bad_arguments_are_refused() -> None:
    img = np.random.default_rng(0).normal(size=(128, 128))
    with pytest.raises(ValueError):
        ln.lines(img, PX, high_sigma=1.0, low_sigma=2.0)
    with pytest.raises(ValueError):
        ln.lines(img, -1.0)
    with pytest.raises(ValueError):
        ln.lines(np.ones((128, 128)), PX)
