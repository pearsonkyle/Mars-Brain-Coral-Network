"""Tests for brainterrain.themis: THEMIS map-projected labels and pixels, frost points, matched temperature differences."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))
from brainterrain.themis import (
    SinusoidalGrid,
    co2_frost_point,
    decode_image,
    ice_vapour_pressure,
    label_value,
    matched_difference,
    period_of,
    sign_test,
    water_frost_point,
)

LABEL_V2 = """PDS_VERSION_ID = PDS3
RECORD_BYTES = 5164
^IMAGE = 2
OBJECT = IMAGE_MAP_PROJECTION
    MAP_PROJECTION_TYPE = "SINUSOIDAL"
    A_AXIS_RADIUS = 3396.190 <KM>
    POSITIVE_LONGITUDE_DIRECTION = "EAST"
    CENTER_LATITUDE = 0.000
    CENTER_LONGITUDE = 15.433
    MINIMUM_LATITUDE = 32.813
    MAXIMUM_LATITUDE = 44.796
    MAP_RESOLUTION = 592.747 <PIX/DEG>
    SAMPLE_PROJECTION_OFFSET = 692.500
    LINE_PROJECTION_OFFSET = 26553.500
END_OBJECT = IMAGE_MAP_PROJECTION
OBJECT = IMAGE
    LINES = 7103
    LINE_SAMPLES = 1291
    SAMPLE_TYPE = PC_REAL
    SAMPLE_BITS = 32
    NULL_CONSTANT = 0
    OFFSET = 0.0
    SCALING_FACTOR = 1.0
END_OBJECT = IMAGE
END
"""


def test_label_value_reads_numbers_strings_and_objects() -> None:
    assert label_value(LABEL_V2, "MAP_RESOLUTION") == pytest.approx(592.747)
    assert label_value(LABEL_V2, "MAP_PROJECTION_TYPE") == "SINUSOIDAL"
    assert label_value(LABEL_V2, "LINES", obj="IMAGE") == 7103
    assert label_value(LABEL_V2, "CENTER_LATITUDE", obj="IMAGE_MAP_PROJECTION") == 0.0
    with pytest.raises(KeyError):
        label_value(LABEL_V2, "NOT_A_KEY")


def test_sinusoidal_grid_top_row_is_the_maximum_latitude() -> None:
    g = SinusoidalGrid.from_label(LABEL_V2)
    line, _ = g.pixel(np.array([15.433]), np.array([44.796]))
    assert abs(line[0]) < 1.0
    line, _ = g.pixel(np.array([15.433]), np.array([32.813]))
    assert abs(line[0] - (g.lines - 1)) < 2.0


def test_sinusoidal_grid_round_trip_and_distances() -> None:
    g = SinusoidalGrid.from_label(LABEL_V2)
    lon = np.array([14.5, 15.0, 16.2])
    lat = np.array([35.0, 40.0, 43.0])
    line, sample = g.pixel(lon, lat)
    lon2, lat2 = g.lonlat(line, sample)
    np.testing.assert_allclose(lon2, lon, atol=1e-9)
    np.testing.assert_allclose(lat2, lat, atol=1e-9)
    # one degree of longitude at 40N spans cos(40) * resolution samples (sinusoidal: equal area)
    _, s0 = g.pixel(np.array([15.0]), np.array([40.0]))
    _, s1 = g.pixel(np.array([16.0]), np.array([40.0]))
    assert s1[0] - s0[0] == pytest.approx(592.747 * math.cos(math.radians(40.0)))


def test_sinusoidal_grid_with_negative_offsets_flips_the_sign() -> None:
    text = LABEL_V2.replace("26553.500", "-26553.500").replace(
        "SAMPLE_PROJECTION_OFFSET = 692.500", "SAMPLE_PROJECTION_OFFSET = -692.500"
    )
    a, b = SinusoidalGrid.from_label(LABEL_V2), SinusoidalGrid.from_label(text)
    lon, lat = np.array([15.2]), np.array([40.1])
    np.testing.assert_allclose(a.pixel(lon, lat), b.pixel(lon, lat))


def test_sinusoidal_grid_rejects_other_projections() -> None:
    with pytest.raises(ValueError, match="SINUSOIDAL"):
        SinusoidalGrid.from_label(
            LABEL_V2.replace('"SINUSOIDAL"', '"POLAR_STEREOGRAPHIC"')
        )


def test_decode_image_float_and_scaled_integers() -> None:
    raw = np.array([[0.0, 180.5], [210.25, 0.0]], dtype="<f4").tobytes()
    img = decode_image(raw, LABEL_V2.replace("LINES = 7103", "LINES = 2"), 2, 2)
    assert np.isnan(img[0, 0]) and np.isnan(img[1, 1])
    assert img[0, 1] == pytest.approx(180.5)
    text = (
        LABEL_V2.replace("PC_REAL", "UNSIGNED_INTEGER")
        .replace("SAMPLE_BITS = 32", "SAMPLE_BITS = 8")
        .replace("OFFSET = 0.0", "OFFSET = 100.0")
        .replace("SCALING_FACTOR = 1.0", "SCALING_FACTOR = 0.5")
    )
    img = decode_image(bytes([0, 10, 200, 255]), text, 2, 2)
    assert np.isnan(img[0, 0])
    np.testing.assert_allclose(img.ravel()[1:], [105.0, 200.0, 227.5])
    with pytest.raises(ValueError, match="bytes"):
        decode_image(bytes(3), text, 2, 2)


def test_ice_vapour_pressure_at_the_triple_point_and_against_clausius_clapeyron() -> (
    None
):
    assert ice_vapour_pressure(273.16) == pytest.approx(611.657, rel=1e-3)
    # an independent two-constant fit (ln p = 28.9074 - 6143.7 / T, Pa) agrees within a few per cent at Mars temperatures
    for t in (180.0, 200.0, 220.0):
        assert ice_vapour_pressure(t) == pytest.approx(
            math.exp(28.9074 - 6143.7 / t), rel=0.05
        )


def test_frost_points_invert_and_match_known_values() -> None:
    for p in (0.05, 0.1, 0.2, 1.0):
        assert ice_vapour_pressure(water_frost_point(p)) == pytest.approx(p, rel=1e-6)
    assert 190.0 < water_frost_point(0.05) < 195.0
    # CO2 sublimates at 194.7 K at one atmosphere and near 148 K at Mars surface pressure
    assert co2_frost_point(101_325.0) == pytest.approx(194.7, abs=0.5)
    assert co2_frost_point(600.0) == pytest.approx(148.0, abs=1.0)
    with pytest.raises(ValueError):
        water_frost_point(0.0)
    with pytest.raises(ValueError):
        co2_frost_point(-1.0)


def test_matched_difference_removes_a_strata_effect() -> None:
    rng = np.random.default_rng(1)
    n = 4000
    stratum = rng.integers(0, 4, n)
    target = rng.random(n) < np.where(
        stratum >= 2, 0.8, 0.2
    )  # inside mostly in the warm strata
    values = 200.0 + 5.0 * stratum - 1.5 * target + rng.normal(0.0, 0.3, n)
    d = matched_difference(values, target, stratum)
    assert d.difference == pytest.approx(-1.5, abs=0.1)
    assert d.n_strata == 4
    naive = values[target].mean() - values[~target].mean()
    assert naive > 0  # the plain difference has the wrong sign here


def test_matched_difference_skips_thin_strata_and_nans() -> None:
    values = np.array([1.0, 2.0, np.nan, 5.0, 6.0, 7.0, 8.0])
    target = np.array([True, False, True, True, True, False, False])
    stratum = np.array([0, 0, 0, 1, 1, 1, 1])
    d = matched_difference(values, target, stratum, min_n=2)
    assert d.n_strata == 1 and d.difference == pytest.approx(5.5 - 7.5)
    empty = matched_difference(values, target, stratum, min_n=5)
    assert empty.n_strata == 0 and math.isnan(empty.difference)
    with pytest.raises(ValueError):
        matched_difference(values[:3], target, stratum)


def test_sinusoidal_grid_reads_version_1_labels_with_the_projection_at_the_top() -> (
    None
):
    body = LABEL_V2.split("OBJECT = IMAGE_MAP_PROJECTION")[1].split(
        "END_OBJECT = IMAGE_MAP_PROJECTION"
    )[0]
    flat = LABEL_V2.replace("OBJECT = IMAGE_MAP_PROJECTION", "").replace(
        "END_OBJECT = IMAGE_MAP_PROJECTION", ""
    )
    assert "MAP_RESOLUTION" in body
    a, b = SinusoidalGrid.from_label(LABEL_V2), SinusoidalGrid.from_label(flat)
    assert a == b


def test_sign_test_matches_binomial_tails() -> None:
    assert sign_test(1, 10) == pytest.approx(22 / 1024)  # 2 * (1 + 10) / 2**10
    assert sign_test(9, 10) == pytest.approx(22 / 1024)
    assert sign_test(5, 10) == 1.0
    assert sign_test(0, 0) == 1.0
    with pytest.raises(ValueError):
        sign_test(4, 3)


def test_period_of_uses_the_sun_then_the_clock() -> None:
    assert period_of(60.0, 15.5) == "afternoon"
    assert period_of(80.0, 7.2) == "morning"
    assert period_of(95.0, 17.9) == "evening"
    assert period_of(110.0, 4.0) == "predawn"
    with pytest.raises(ValueError):
        period_of(60.0, 24.0)
