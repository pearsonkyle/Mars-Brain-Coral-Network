"""Tests for brainterrain.marci: the MRO ground track across latitude and forward binning of image pixels."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))
from brainterrain.marci import forward_bin, track_longitude


def test_track_longitude_is_the_reference_at_the_reference_latitude() -> None:
    assert track_longitude(12.0, 12.0, 100.0) == pytest.approx(100.0)


def test_track_longitude_of_a_polar_orbit_is_the_planets_rotation_alone() -> None:
    # i = 90: the track stays on one inertial meridian; 60 degrees of orbit is a sixth of the period,
    # in which Mars turns 360 * (P / 6) / sol degrees east, so the track moves that far west
    period, sol = 6720.0, 88775.244
    lon = track_longitude(60.0, 0.0, 50.0, inclination=90.0, period_s=period, sol_s=sol)
    assert lon == pytest.approx(50.0 - 360.0 * (period / 6.0) / sol)


def test_track_longitude_matches_spice_for_a_marci_swath() -> None:
    # MARCI K12_058049_3063_MA_00N344W, centre sample of the swath through ISIS and SPICE (campt):
    # 18.284E at 18.686S and 10.299E at 42.421N
    assert track_longitude(42.421, -18.686, 18.284) == pytest.approx(10.299, abs=0.2)


def test_track_longitude_validates_latitude() -> None:
    with pytest.raises(ValueError):
        track_longitude(
            89.9, 0.0, 0.0
        )  # beyond the orbit's reach (inclination 92.65: up to 87.35)


def test_forward_bin_means_values_per_cell_and_leaves_empty_cells_nan() -> None:
    x = np.array([0.1, 0.4, 1.5, 1.6, 9.0])
    y = np.array([0.2, 0.3, 0.5, 0.6, 0.5])
    v = np.array([1.0, 3.0, 10.0, 20.0, 99.0])
    img, n = forward_bin(v, x, y, cell=1.0, shape=(1, 3))
    np.testing.assert_allclose(img[0, :2], [2.0, 15.0])
    assert np.isnan(img[0, 2]) and n.tolist() == [
        [2, 2, 0]
    ]  # the point at x = 9 is off the grid
    with pytest.raises(ValueError):
        forward_bin(v, x[:2], y, cell=1.0, shape=(1, 3))
    with pytest.raises(ValueError):
        forward_bin(v, x, y, cell=0.0, shape=(1, 3))
