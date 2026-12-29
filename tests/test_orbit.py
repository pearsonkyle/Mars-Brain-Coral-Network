"""Tests for climate.orbit."""
import numpy as np
import pytest

from climate.orbit import Orbit, cos_zenith, solar_declination


def test_declination_at_solstice_equals_obliquity() -> None:
    assert solar_declination(90.0, 25.19) == pytest.approx(np.radians(25.19))
    assert solar_declination(0.0, 35.0) == pytest.approx(0.0, abs=1e-12)


def test_distance_extremes() -> None:
    orb = Orbit(obliquity=25.19, eccentricity=0.0934, ls_perihelion=251.0)
    ls = np.linspace(0, 360, 3601)
    r = orb.distance_au(ls)
    assert r.min() == pytest.approx(1.52366 * (1 - 0.0934), rel=1e-4)
    assert r.max() == pytest.approx(1.52366 * (1 + 0.0934), rel=1e-4)
    assert ls[np.argmin(r)] == pytest.approx(251.0, abs=0.2)


def test_ls_is_monotonic_over_a_year() -> None:
    orb = Orbit(obliquity=25.19, eccentricity=0.0934, ls_perihelion=251.0)
    t = np.linspace(0, orb.year_seconds, 2000, endpoint=False)
    ls = np.unwrap(np.radians(orb.ls_at(t)))
    assert np.all(np.diff(ls) > 0)
    assert ls[-1] - ls[0] == pytest.approx(2 * np.pi, abs=0.01)


def test_cos_zenith_noon_equator_equinox() -> None:
    assert cos_zenith(0.0, 0.0, 0.0) == pytest.approx(1.0)
    # sun below horizon at midnight
    assert cos_zenith(0.0, 0.0, np.pi) == pytest.approx(0.0)
