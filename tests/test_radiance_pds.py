"""Radiance (ported from Exoplanet-Science-Lab's phasecurve.js) and PDS label geometry, against independent references."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import pds, radiance

LABEL = (ROOT / "tests" / "fixtures" / "ESP_016287_2205_RED.LBL").read_text(
    encoding="latin-1"
)
SIGMA = 5.670374419e-8  # W m^-2 K^-4


def test_planck_rayleigh_jeans_and_wien_limits() -> None:
    k, c = 1.380649e-23, 2.99792458e8
    lam_um, t = 1e5, 300.0  # long wavelength: B = 2 c k T / lambda^4
    rj = 2 * c * k * t / (lam_um * 1e-6) ** 4 * 1e-6  # per micron
    assert radiance.planck(lam_um, t) == pytest.approx(rj, rel=0.01)
    lam_um = 1.0  # short: B = 2 h c^2 / lambda^5 exp(-hc / lambda k T)
    h = 6.62607015e-34
    wien = 2 * h * c**2 / (1e-6) ** 5 * np.exp(-h * c / (1e-6 * k * t)) * 1e-6
    assert radiance.planck(lam_um, t) == pytest.approx(wien, rel=1e-6)


def test_wide_band_integrates_to_stefan_boltzmann() -> None:
    t = 250.0
    total = radiance.band_radiance(t, (1.0, 1000.0), n=4096)
    assert total * np.pi == pytest.approx(SIGMA * t**4, rel=2e-3)


@pytest.mark.parametrize("band", [12.57, radiance.THEMIS_BAND9, (8.0, 14.0)])
@pytest.mark.parametrize("t", [150.0, 210.0, 290.0])
def test_brightness_temperature_inverts_band_radiance(band, t: float) -> None:
    assert radiance.brightness_temperature(
        radiance.band_radiance(t, band), band
    ) == pytest.approx(t, abs=1e-6)


def test_emissivity_raises_kinetic_above_brightness_temperature() -> None:
    band = radiance.THEMIS_BAND9
    l_obs = 0.95 * radiance.band_radiance(220.0, band)
    bt = radiance.brightness_temperature(l_obs, band)
    assert bt < 220.0
    assert radiance.kinetic_temperature(bt, 0.95, band) == pytest.approx(
        220.0, abs=1e-6
    )
    with pytest.raises(ValueError):
        radiance.kinetic_temperature(bt, 1.2, band)


def test_label_keywords_and_units() -> None:
    lab = pds.parse_label(LABEL)
    assert lab["MAP_PROJECTION_TYPE"] == "EQUIRECTANGULAR"
    assert lab["MAP_SCALE"] == pytest.approx(0.25)
    assert lab["LINES"] == 61919
    assert lab["CENTER_LATITUDE"] == pytest.approx(40.0)


def test_hirise_corners_match_the_labels_own_bounds() -> None:
    g = pds.HiriseGeometry.from_label(LABEL)
    lat, lon = g.pixel_to_latlon(np.array([0.0, g.lines]), np.array([0.0, g.samples]))
    # the label's bounds are given to within a pixel (0.25 m): allow 1.5 pixels
    res = g.label["MAP_RESOLUTION"]
    dlat, dlon = 1.5 / res, 1.5 / (res * np.cos(np.radians(40.0)))
    assert lat[0] == pytest.approx(g.label["MAXIMUM_LATITUDE"], abs=dlat)
    assert lat[1] == pytest.approx(g.label["MINIMUM_LATITUDE"], abs=dlat)
    assert lon[0] == pytest.approx(g.label["WESTERNMOST_LONGITUDE"], abs=dlon)
    assert lon[1] == pytest.approx(g.label["EASTERNMOST_LONGITUDE"], abs=dlon)
    line, sample = g.latlon_to_pixel(lat, lon)
    assert line == pytest.approx([0.0, g.lines], abs=1e-4)
    assert sample == pytest.approx([0.0, g.samples], abs=1e-4)


def test_sun_azimuth_follows_the_repos_convention() -> None:
    # (SUB_SOLAR_AZIMUTH - NORTH_AZIMUTH) mod 360, as the crater classifier converts HiRISE labels
    assert pds.sun_azimuth(LABEL) == pytest.approx((157.184777 - 270.0) % 360.0)


def test_dn_to_reflectance_uses_the_label_scaling() -> None:
    lab = pds.parse_label(LABEL)
    i_f = pds.dn_to_if(np.array([0, 1000]), LABEL)
    assert i_f[0] == pytest.approx(lab["OFFSET"])
    assert i_f[1] == pytest.approx(1000 * lab["SCALING_FACTOR"] + lab["OFFSET"])


def test_themis_sinusoidal_round_trip_and_scale() -> None:
    lab = {
        "MAP_RESOLUTION": 592.747,
        "CENTER_LONGITUDE": 15.0,
        "LINE_PROJECTION_OFFSET": 24000.5,
        "SAMPLE_PROJECTION_OFFSET": 100.5,
    }
    g = pds.SinusoidalGeometry(lab)
    lat, lon = g.pixel_to_latlon(np.array([0.0, 500.0]), np.array([0.0, 300.0]))
    assert lat[0] == pytest.approx(24000.5 / 592.747)
    line, sample = g.latlon_to_pixel(lat, lon)
    assert line == pytest.approx([0.0, 500.0], abs=1e-6)
    assert sample == pytest.approx([0.0, 300.0], abs=1e-6)
    # one degree of longitude spans cos(lat) as many pixels as one of latitude
    _, s1 = g.latlon_to_pixel(np.array([40.0]), np.array([16.0]))
    _, s0 = g.latlon_to_pixel(np.array([40.0]), np.array([15.0]))
    assert (s1 - s0)[0] == pytest.approx(592.747 * np.cos(np.radians(40.0)))
