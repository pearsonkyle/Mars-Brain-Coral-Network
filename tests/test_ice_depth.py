"""cellsize/ice_depth.py: reading the climate model's ice-table grid at a place, and the slope estimate."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellsize import ice_depth as idp


def test_bilinear_is_exact_on_a_plane() -> None:
    a0, a1 = np.array([-1000.0, 0.0, 1000.0]), np.array([30.0, 31.0, 32.0, 33.0])
    t = 0.1 + 1e-4 * a0[:, None] - 0.02 * a1[None, :]
    for x0, x1 in [(-250.0, 31.3), (0.0, 30.0), (1000.0, 33.0), (999.0, 32.999)]:
        assert idp.bilinear(t, a0, a1, x0, x1) == pytest.approx(
            0.1 + 1e-4 * x0 - 0.02 * x1
        )


def test_bilinear_is_nan_off_the_grid_and_where_no_ice_is_stable() -> None:
    a0, a1 = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    t = np.array([[1.0, 2.0], [np.nan, 4.0]])
    assert math.isnan(idp.bilinear(t, a0, a1, 0.5, 0.5))
    t = np.ones((2, 2))
    assert math.isnan(idp.bilinear(t, a0, a1, 1.5, 0.5))
    assert idp.bilinear(t, a0, a1, 1.0, 1.0) == 1.0


def test_loglog_slope_recovers_a_power_law() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0.05, 0.3, 200)
    y = 20 * (x / 0.1) ** 0.6 * np.exp(rng.normal(0, 0.05, 200))
    s = idp.loglog_slope(x, y, n_boot=300)
    assert s["lo"] < 0.6 < s["hi"] and abs(s["slope"] - 0.6) < 0.05


def test_spearman_and_permutation_p() -> None:
    x = np.arange(30.0)
    assert idp.spearman(x, x**3) == pytest.approx(1.0)
    assert idp.perm_p(x, x, n=200) < 0.01
    rng = np.random.default_rng(2)
    assert idp.perm_p(rng.normal(size=40), rng.normal(size=40), n=500) > 0.01


def test_band_permutation_sees_only_what_is_left_within_bands() -> None:
    rng = np.random.default_rng(3)
    lat = rng.uniform(40, 50, 120)
    band = np.floor(lat / 2.5)
    # depth and size both follow the band only: nothing is left inside a band
    depth = 0.05 * (band - 15) + rng.normal(0, 0.005, 120)
    size = 2.0 * band + rng.normal(0, 0.1, 120)
    assert idp.perm_p(depth, size, n=500) < 0.01
    assert idp.band_perm_p(depth, size, lat, 2.5, n=500) > 0.05
    # size follows depth within the bands too
    size2 = 100 * depth + rng.normal(0, 0.2, 120)
    assert idp.band_perm_p(depth, size2, lat, 2.5, n=500) < 0.01


def test_band_permutation_rejects_bad_width() -> None:
    x = np.arange(10.0)
    with pytest.raises(ValueError):
        idp.band_perm_p(x, x, x, 0.0)
