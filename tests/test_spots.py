"""Tests for climate.spots (elevation-aware freeze-thaw and water maps)."""
import numpy as np
import pytest

from climate.history import OrbitalHistory
from climate.spots import (
    ICE_DENSITY,
    POROSITY,
    elevation_totals,
    pore_ice_water_cm,
    to_map,
)


def test_pore_ice_water_cm() -> None:
    z = np.array([0.0, 0.5, 1.0, 3.0, np.nan])
    w = pore_ice_water_cm(z)
    assert w[0] == pytest.approx(100 * POROSITY * ICE_DENSITY / 1000.0)
    assert w[1] == pytest.approx(w[0] / 2)
    np.testing.assert_allclose(w[2:], 0.0)


def test_elevation_totals_lower_ground_keeps_more_ice() -> None:
    h = OrbitalHistory(time_kyr=np.array([-2.0, -1.0, 0.0]), eccentricity=np.full(3, 0.0934),
                       obliquity=np.full(3, 30.0), ls_perihelion=np.full(3, 71.0))
    obl = np.array([20.0, 40.0])
    # (perihelion, obliquity, elevation, lat): low ground (index 0) has shallow ice, high ground none.
    z = np.empty((2, 2, 2, 1))
    z[:, :, 0] = 0.2
    z[:, :, 1] = np.nan
    cyc = np.full((2, 2, 1), 10.0)
    out = elevation_totals(h, obl, z, cyc, years_per_step=1.0)
    assert out["cycles"].shape == (2, 1)
    assert out["cycles"][0, 0] == pytest.approx(30.0)
    assert out["cycles"][1, 0] == 0.0
    assert out["water_cm"][0, 0] > 0.0 == out["water_cm"][1, 0]


def test_to_map_interpolates_in_elevation() -> None:
    table = np.array([[0.0, 10.0], [100.0, 20.0]])  # (elevation, lat)
    elev_axis = np.array([-1000.0, 1000.0])
    lat_axis = np.array([-45.0, 45.0])
    elevation = np.array([[0.0, 1000.0], [-1000.0, 5000.0]])
    map_lat = np.array([45.0, -45.0])
    out = to_map(table, elev_axis, lat_axis, elevation, map_lat)
    np.testing.assert_allclose(out, [[15.0, 20.0], [0.0, 100.0]])
