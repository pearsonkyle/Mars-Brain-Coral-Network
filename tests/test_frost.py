"""Tests for brainterrain.frost: CTX footprint geometry, sun direction, shading, registration, frost contrast."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import frost as fr


def test_corner_geometry_round_trip_and_corners() -> None:
    # a skewed footprint, longitudes east, as from a CTX index row (UL, UR, LR, LL)
    # P15_007057: UL, UR, LR, LL; the image starts in the south and its samples run east
    corners = [(15.98, 35.31), (16.58, 35.37), (15.82, 40.56), (15.17, 40.50)]
    g = fr.CornerGeometry.from_corners(corners, lines=52224, samples=5056)
    lon, lat = g.forward(
        np.array([0.0, 0.0, 52223.0, 52223.0]), np.array([0.0, 5055.0, 5055.0, 0.0])
    )
    # UL is line 0 sample 0, UR sample end, LR both ends, LL line end
    assert lon == pytest.approx([15.98, 16.58, 15.82, 15.17])
    assert lat == pytest.approx([35.31, 35.37, 40.56, 40.50])
    rng = np.random.default_rng(0)
    line, sample = rng.uniform(0, 52223, 50), rng.uniform(0, 5055, 50)
    lon, lat = g.forward(line, sample)
    l2, s2 = g.inverse(lon, lat)
    assert np.abs(l2 - line).max() < 1e-4 and np.abs(s2 - sample).max() < 1e-4


def test_corner_geometry_validates() -> None:
    with pytest.raises(ValueError):
        fr.CornerGeometry.from_corners([(0, 0)] * 3, 10, 10)
    with pytest.raises(ValueError):
        fr.CornerGeometry.from_corners([(0, 0), (1, 0), (1, 1), (0, 1)], 1, 10)


def test_equirectangular_matches_hirise_convention() -> None:
    # y = R lat, x = R cos(lat0) (lon - lon0), lat0 the standard parallel (40 deg for HiRISE above 40N... any)
    r, lat0, lon0 = 3_396_190.0, 40.0, 15.5
    lon, lat = fr.map_to_lonlat(
        np.array([0.0, 1000.0]), np.array([r * math.radians(40.2)] * 2), r, lat0, lon0
    )
    assert lat == pytest.approx([40.2, 40.2])
    assert lon[0] == pytest.approx(15.5)
    assert lon[1] - lon0 == pytest.approx(
        math.degrees(1000.0 / (r * math.cos(math.radians(lat0))))
    )


def test_sun_direction_from_subsolar_point() -> None:
    # sun overhead 30 deg north on the same meridian: azimuth 0 (north), incidence 30
    az, inc = fr.sun_direction(40.0, 15.0, 70.0, 15.0)
    assert az == pytest.approx(0.0, abs=1e-9) and inc == pytest.approx(30.0)
    # sun on the equator 90 deg east of a point on the equator: due east, on the horizon
    az, inc = fr.sun_direction(0.0, 0.0, 0.0, 90.0)
    assert az == pytest.approx(90.0) and inc == pytest.approx(90.0)
    # sun to the south-west
    az, _ = fr.sun_direction(40.0, 15.0, -20.0, -10.0)
    assert 180.0 < az < 270.0


def test_shading_of_a_plane_is_the_cosine_of_local_incidence() -> None:
    # a plane facing the sun at its incidence angle is lit straight on: cos = 1
    scale, inc, az = 6.0, 60.0, 135.0  # sun to the south-east
    n = 32
    rows, cols = np.mgrid[0:n, 0:n] * scale  # rows run south, cols east
    t = math.tan(math.radians(inc))
    east, south = math.sin(math.radians(az)), -math.cos(math.radians(az))
    z = t * (east * cols + south * rows)  # rises toward the sun
    z = -z  # falls toward the sun: faces it
    shade = fr.hillshade(z, scale, az, inc)
    assert np.median(shade) == pytest.approx(1.0, abs=1e-6)
    flat = fr.hillshade(np.zeros((n, n)), scale, az, inc)
    assert np.median(flat) == pytest.approx(math.cos(math.radians(inc)))


def test_register_recovers_a_known_shift() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(200, 200))
    from numpy.fft import fft2, ifft2

    k = np.hypot(*np.meshgrid(np.fft.fftfreq(200), np.fft.fftfreq(200)))
    ref = np.real(
        ifft2(fft2(ref) * np.exp(-((k / 0.08) ** 2)))
    )  # smooth, like shaded relief
    big = np.pad(ref, 30, mode="reflect")
    moved = big[
        30 + 7 : 30 + 7 + 200, 30 - 12 : 30 - 12 + 200
    ]  # image content shifted by (7, -12)
    dr, dc, peak = fr.register(ref, np.pad(moved, 30, mode="edge"), max_shift=30)
    assert (dr, dc) == (
        -7,
        12,
    )  # the window of img at (max_shift + dr, max_shift + dc) is ref
    assert peak > 0.9


def test_block_median() -> None:
    a = np.arange(16, dtype=float).reshape(4, 4)
    m = fr.block_median(a, 2)
    assert m.tolist() == [[2.5, 4.5], [10.5, 12.5]]
    a[0, 0] = np.nan
    assert fr.block_median(a, 2)[0, 0] == pytest.approx(4.0)


def test_areographic_to_planetocentric() -> None:
    # at 45 deg graphic, tan(centric) = (b/a)^2; equator and pole unchanged
    assert fr.graphic_to_centric(45.0) == pytest.approx(
        math.degrees(math.atan((3376.2 / 3396.19) ** 2))
    )
    assert fr.graphic_to_centric([0.0, 90.0]) == pytest.approx([0.0, 90.0])
    # about a third of a degree at 40 deg: 20 km, far beyond a CTX pixel
    assert 40.0 - fr.graphic_to_centric(40.0) == pytest.approx(0.334, abs=0.01)


def test_band_pass_keeps_middle_scales() -> None:
    n = 256
    x = np.arange(n)
    fine = np.sin(2 * np.pi * x / 2.0)  # below the small box: removed
    mid = np.sin(2 * np.pi * x / 20.0)  # kept
    broad = np.sin(2 * np.pi * x / 1000.0) * 50  # above the large box: removed
    a = np.tile(fine + mid + broad, (n, 1))
    out = fr.band_pass(a, 3, 63)[:, 64:-64]
    assert (
        np.corrcoef(out.ravel(), np.tile(mid, (n, 1))[:, 64:-64].ravel())[0, 1] > 0.95
    )
    assert np.abs(out).max() < 1.5
    with pytest.raises(ValueError):
        fr.box_mean(a, 4)


def test_edge_strength_ignores_the_sign_of_shading() -> None:
    rng = np.random.default_rng(4)
    a = fr.box_mean(rng.normal(size=(128, 128)), 9)
    e1, e2 = fr.edge_strength(a), fr.edge_strength(-a)
    assert np.allclose(e1, e2)


def test_seasonal_excess_removes_the_sun_angle_and_finds_an_added_offset() -> None:
    rng = np.random.default_rng(2)
    ls = np.r_[rng.uniform(0, 180, 30), rng.uniform(180, 360, 10)]
    inc = np.where(ls < 180, rng.uniform(38, 58, 40), rng.uniform(58, 74, 40))
    contrast = (
        0.45 + 0.003 * inc + rng.normal(0, 0.01, 40)
    )  # shading alone: the cold images follow the same line
    e = fr.seasonal_excess(ls, inc, contrast, n_perm=2000)
    assert e.slope_per_deg == pytest.approx(0.003, abs=0.001)
    assert abs(e.cold_median) < 0.01 and e.p > 0.05
    assert e.rms == pytest.approx(0.01, rel=0.4)
    frosted = contrast + np.where(
        ls >= 180, 0.05, 0.0
    )  # frost brightens brain coral in the cold season
    f = fr.seasonal_excess(ls, inc, frosted, n_perm=2000)
    assert f.cold_median == pytest.approx(0.05, abs=0.015) and f.p < 0.01
    with pytest.raises(ValueError):
        fr.seasonal_excess([200, 210], [60, 61], [0.5, 0.5])


def test_cast_shadow_of_a_wall_has_the_analytic_length() -> None:
    # a 5 m wall, sun due west (azimuth 270) at 60 deg incidence: shadow runs east for 5 tan(60) = 8.66 m
    z = np.zeros((20, 80))
    z[:, 20] = 5.0
    sh = fr.cast_shadow(z, 1.0, 270.0, 60.0)
    row = sh[10]
    assert not row[:21].any()
    assert row[21:29].all() and not row[30:].any()
    # sun from the east: the shadow falls west of the wall instead
    assert fr.cast_shadow(z, 1.0, 90.0, 60.0)[10, 12:20].all()
    # high sun: shorter shadow (5 tan 20 = 1.8 m)
    assert fr.cast_shadow(z, 1.0, 270.0, 20.0)[10, 21:].sum() == 1


def test_lambert_image_of_flat_ground() -> None:
    img = fr.lambert_image(np.zeros((10, 10)), 1.0, 180.0, 60.0)
    assert np.allclose(img, 0.5)
