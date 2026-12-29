"""Tests for climate.ice (vapour pressure, ice-table and freeze-thaw metrics)."""
import itertools

import numpy as np
import pytest

from climate.ice import (
    atmospheric_vapor_pressure,
    count_crossings,
    equilibrium_ice_depth,
    saturation_pressure,
    water_column_for_obliquity,
)


def test_saturation_pressure_triple_point() -> None:
    assert saturation_pressure(273.16) == pytest.approx(611.7, rel=0.01)
    assert saturation_pressure(200.0) < saturation_pressure(210.0)


def test_atmospheric_vapor_pressure_frost_point_is_reasonable() -> None:
    p = atmospheric_vapor_pressure(10.0)  # 10 precipitable microns
    assert 0.05 < p < 0.15
    with pytest.raises(ValueError):
        atmospheric_vapor_pressure(-1.0)


def test_wet_table_increases_with_obliquity() -> None:
    """The earlier assumption, kept as a sensitivity case."""
    w = [water_column_for_obliquity(o, "wet") for o in (15, 25, 35, 45)]
    assert all(a < b for a, b in itertools.pairwise(w))
    assert water_column_for_obliquity(25.19, "wet") == pytest.approx(15.0, rel=0.1)


@pytest.mark.parametrize(("obl", "column"), [(10, 0.0087), (15, 0.33), (20, 4.0), (30, 100.0), (35, 128.0),
                                            (40, 110.0), (45, 94.0)])
def test_default_follows_chamberlain_boynton_table_2(obl: float, column: float) -> None:
    """Chamberlain & Boynton (2007, JGR 112, E06009) Table 2, rows ob10-ob45."""
    assert water_column_for_obliquity(obl) == pytest.approx(column, rel=1e-9)


def test_default_today_is_cb2007_present_orbit_and_near_observed() -> None:
    # C&B's present-orbit case (14.1 pr-um) sits inside the observed 10-20 pr-um annual mean (Smith 2002)
    assert water_column_for_obliquity(25.19) == pytest.approx(14.1)
    assert 10 <= water_column_for_obliquity(25.19) <= 20


def test_default_peaks_at_35_degrees() -> None:
    w = {o: water_column_for_obliquity(o) for o in (30, 35, 40, 45)}
    assert max(w, key=w.get) == 35


def test_unknown_humidity_table_is_rejected() -> None:
    with pytest.raises(ValueError, match="humidity"):
        water_column_for_obliquity(25.0, "damp")


def test_equilibrium_ice_depth() -> None:
    z = np.array([0.0, 0.1, 0.2, 0.3])
    rho_sat_mean = np.array([4.0, 3.0, 1.5, 1.0])
    # first depth where mean saturation density falls to atmosphere, interpolated
    assert equilibrium_ice_depth(z, rho_sat_mean, 2.0) == pytest.approx(0.1 + 0.1 * (1 / 1.5))
    assert equilibrium_ice_depth(z, rho_sat_mean, 5.0) == 0.0
    assert np.isnan(equilibrium_ice_depth(z, rho_sat_mean, 0.5))


def test_count_crossings() -> None:
    t = np.array([[260, 280, 270, 275, 260, 260]], dtype=float).T  # time x columns
    ups, downs = count_crossings(t, 273.0)
    assert ups[0] == 2 and downs[0] == 2
