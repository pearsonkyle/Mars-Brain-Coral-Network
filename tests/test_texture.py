"""Tests for brainterrain.texture: plane direction, Hurst exponent and the fake-patch null."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import texture as tx
from brainterrain.design import strata


def fbm_surface(n: int, hurst: float, seed: int = 0) -> np.ndarray:
    """Fractional Brownian surface by spectral synthesis: power ~ k^-(2H+2), so RMS height difference ~ L^H."""
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n)[None, :]
    ky = np.fft.fftfreq(n)[:, None]
    k = np.hypot(kx, ky)
    k[0, 0] = np.inf
    amp = k ** (-(hurst + 1.0))
    phase = np.exp(2j * np.pi * rng.random((n, n)))
    return np.real(np.fft.ifft2(amp * phase * rng.normal(size=(n, n))))


def test_plane_has_no_roughness_and_its_slope() -> None:
    y, x = np.mgrid[0:128, 0:128] * 0.5
    z = 3.0 + math.tan(math.radians(4.0)) * x + 0.0 * y
    res, slope, downhill = tx.detrend_plane(z, 0.5)
    assert slope == pytest.approx(4.0, abs=1e-9)
    assert downhill == pytest.approx(
        180.0, abs=1e-6
    )  # rises to the east, so downhill is west (+x is east)
    assert np.abs(res).max() < 1e-9
    assert tx.tile_texture(z, 0.5, (2.0, 4.0))["nu_2m"] < 1e-9


@pytest.mark.parametrize("hurst", [0.3, 0.6, 0.9])
def test_hurst_exponent_of_fractional_surface(hurst: float) -> None:
    z = fbm_surface(512, hurst, seed=3)
    lags = [4.0, 8.0, 16.0, 32.0]
    nu = tx.deviogram(
        z, 1.0, lags
    )  # brainterrain.roughness, tested in test_roughness.py
    assert tx.hurst_exponent(lags, nu) == pytest.approx(hurst, abs=0.08)


def test_tile_texture_removes_the_plane_first() -> None:
    rough = fbm_surface(128, 0.7, seed=2)
    _, x = np.mgrid[0:128, 0:128]
    tilted = rough + 0.2 * x
    a = tx.tile_texture(rough, 1.0, (4.0, 8.0))
    b = tx.tile_texture(tilted, 1.0, (4.0, 8.0))
    assert b["nu_4m"] == pytest.approx(a["nu_4m"], rel=1e-6)
    assert b["slope_deg"] == pytest.approx(math.degrees(math.atan(0.2)), abs=0.5)
    assert tx.tile_texture(np.full((128, 128), np.nan), 1.0, (4.0,)) is None


def test_patch_null_is_centred_on_one_for_uniform_ground() -> None:
    rng = np.random.default_rng(5)
    rows, cols = np.mgrid[0:40, 0:40]
    v = rng.lognormal(0, 0.3, rows.size)
    s = strata(rng.uniform(0, 8, rows.size), rng.uniform(0, 360, rows.size))
    ratios = tx.patch_null(
        v, s, rows.ravel(), cols.ravel(), share=0.3, block=8, reps=200, seed=1
    )
    assert len(ratios) == 200
    assert np.median(np.log(ratios)) == pytest.approx(0.0, abs=0.03)


def test_geo_mean_tail() -> None:
    # observed geometric mean far below every fake one: the tail share is 0, bounded by 1/(draws+1)
    fake = np.exp(np.random.default_rng(0).normal(0, 0.05, 500))
    p = tx.geo_mean_tail([0.5, 0.6, 0.55], fake, draws=2000, seed=0)
    assert p == pytest.approx(1 / 2001)
    p_hi = tx.geo_mean_tail([2.0, 1.9], fake, draws=2000, seed=0, lower=False)
    assert p_hi == pytest.approx(1 / 2001)
