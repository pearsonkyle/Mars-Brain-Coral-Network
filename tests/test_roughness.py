"""Tests for brainterrain.roughness: the RMS height difference at a lag (deviogram) and slope-matched ratios.

References are analytic: a plane has no roughness once the plane is removed, white noise of standard deviation
sigma gives sigma * sqrt(2) at every lag, and a sinusoid of amplitude A and wavelength lambda gives
A * |sin(pi L / lambda)| when the two directions are pooled (2 A^2 sin^2 along it, 0 across it).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain.roughness import (
    deviogram,
    plane_slope_deg,
    slope_matched_ratio,
    tile_rows,
)


def test_plane_has_no_roughness_and_its_slope() -> None:
    _y, x = np.mgrid[0:64, 0:64].astype(float)
    z = 0.1 * x + 3.0  # 0.1 m per 1 m pixel
    assert plane_slope_deg(z, 1.0) == pytest.approx(
        math.degrees(math.atan(0.1)), rel=1e-9
    )
    nu = deviogram(z, 1.0, [2, 8, 32])
    assert np.allclose(nu, 0.0, atol=1e-9)


def test_white_noise_is_flat_at_sigma_sqrt2() -> None:
    rng = np.random.default_rng(1)
    z = rng.normal(0, 0.5, (256, 256))
    nu = deviogram(z, 1.0, [1, 4, 16, 64])
    assert np.allclose(nu, 0.5 * math.sqrt(2), rtol=0.03)


def test_sinusoid_matches_analytic_deviogram() -> None:
    amp, lam = 0.4, 16.0
    _y, x = np.mgrid[0:256, 0:256].astype(float)
    z = amp * np.sin(2 * np.pi * x / lam)
    lags = np.array([2.0, 4.0, 8.0, 16.0])
    nu = deviogram(z, 1.0, lags)
    want = amp * np.abs(np.sin(np.pi * lags / lam))
    assert np.allclose(nu, want, atol=0.01)


def test_scale_converts_lags_to_pixels_and_nans_are_skipped() -> None:
    amp, lam = 0.4, 16.0
    _y, x = np.mgrid[0:256, 0:256].astype(float)
    z = amp * np.sin(2 * np.pi * (x * 2.0) / lam)  # 2 m pixels
    z[10:20, 10:20] = np.nan
    nu = deviogram(z, 2.0, [4.0, 16.0])
    assert nu[0] == pytest.approx(amp * math.sin(math.pi * 4 / lam), abs=0.01)
    assert nu[1] == pytest.approx(0.0, abs=0.01)
    # a lag below one pixel is refused
    with pytest.raises(ValueError):
        deviogram(z, 2.0, [1.0])


def test_tile_rows_regions_and_shapes() -> None:
    rng = np.random.default_rng(2)
    dem = rng.normal(0, 0.1, (256, 512)).astype(np.float32)
    dem[:, 256:] *= 3  # right half three times rougher
    dem[0:5, 0:5] = np.nan

    def region(r0: int, c0: int, size: int) -> str:
        return "inside" if c0 >= 256 else "outside"

    rows = tile_rows(dem, 1.0, 128.0, [2.0, 8.0], region, max_nan=0.01)
    assert len(rows) == 8
    df = pd.DataFrame(rows)
    assert set(df["region"]) == {"inside", "outside"}
    ratio = (
        df[df.region == "inside"]["nu_8m"].median()
        / df[df.region == "outside"]["nu_8m"].median()
    )
    assert ratio == pytest.approx(3.0, rel=0.05)


def test_slope_matched_ratio() -> None:
    rng = np.random.default_rng(3)
    n = 400
    outside = pd.DataFrame({"slope_deg": rng.uniform(0, 10, n), "v": 1.0})
    # outside is rougher on steep ground; inside sits on flat ground with the same roughness as flat outside
    outside.loc[outside.slope_deg > 5, "v"] = 4.0
    inside = pd.DataFrame({"slope_deg": rng.uniform(0, 4.9, n), "v": 1.0})
    r = slope_matched_ratio(inside, outside, "v", [0, 2, 5, 10, 90])
    assert r["ratio"] == pytest.approx(1.0)
    raw = inside["v"].median() / outside["v"].median()
    assert raw < 1.0 or outside["v"].median() == 1.0
    inside["v"] = 2.0
    assert slope_matched_ratio(inside, outside, "v", [0, 2, 5, 10, 90])[
        "ratio"
    ] == pytest.approx(2.0)
    empty = slope_matched_ratio(inside.iloc[:0], outside, "v", [0, 2, 5, 10, 90])
    assert empty["ratio"] is None
