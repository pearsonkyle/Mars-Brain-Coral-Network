"""Tests for site/scripts/freeze_depth.py against the damped thermal wave's closed form."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import freeze_depth as fd

YEAR = 5.9355e7


def test_skin_depth_of_the_annual_wave() -> None:
    # sqrt(kappa P / pi) for 1e-6 m2/s over a Mars year.
    assert fd.skin_depth(1e-6, YEAR) == pytest.approx(math.sqrt(1e-6 * YEAR / math.pi))
    assert fd.skin_depth(1e-6, YEAR) == pytest.approx(4.35, abs=0.01)
    with pytest.raises(ValueError, match="positive"):
        fd.skin_depth(0.0, YEAR)


def test_depth_reached_matches_a_sampled_wave() -> None:
    mean, peak, skin = 210.0, 280.0, 4.0
    z = np.linspace(0, 30, 30001)
    envelope = mean + (peak - mean) * np.exp(-z / skin)
    sampled = z[envelope >= 250.0].max()
    assert fd.depth_reached(mean, peak, 250.0, skin) == pytest.approx(sampled, abs=2e-3)
    # A surface that never reaches the threshold thaws nothing; a mean above it thaws everything.
    assert fd.depth_reached(210.0, 240.0, 250.0, skin) == 0.0
    assert fd.depth_reached(255.0, 280.0, 250.0, skin) == math.inf


def test_mean_needed_inverts_depth_reached() -> None:
    skin = 4.35
    mean = fd.mean_needed(depth=12.0, swing=70.0, threshold=250.0, skin=skin)
    assert fd.depth_reached(mean, mean + 70.0, 250.0, skin) == pytest.approx(12.0, rel=1e-9)
    with pytest.raises(ValueError, match="negative"):
        fd.mean_needed(-1.0, 70.0, 250.0, skin)


def test_grid_summary_takes_the_deepest_case() -> None:
    lat = np.array([-40.0, 0.0, 40.0])
    obliquity = np.array([25.0, 45.0])
    mean = np.array([[[210.0, 220.0, 205.0], [200.0, 215.0, 215.0]]])
    peak = mean + np.array([[[60.0, 70.0, 70.0], [80.0, 60.0, 75.0]]])
    s = fd.summarise(lat, obliquity, mean, peak, band=(30.0, 50.0), threshold=250.0, skin=4.0)
    best = max(fd.depth_reached(m, p, 250.0, 4.0) for m, p in ((210, 270), (205, 275), (200, 280), (215, 290)))
    assert s["deepest_m"] == pytest.approx(best, abs=1e-3)
    assert s["at"] == {"lat": 40.0, "obliquity": 45.0}
    assert s["warmest_mean_K"] == 215.0


def test_contraction_spacing_from_crack_depth() -> None:
    assert fd.contraction_spacing(5.0, (3.0, 4.0)) == (15.0, 20.0)
    with pytest.raises(ValueError, match="positive"):
        fd.contraction_spacing(0.0, (3.0, 4.0))
