"""Tests for brainterrain.ice: distances, ring sampling and catalogue matching for the ground-ice checks.

References are analytic: arc lengths on a sphere, ring areas, and grids built so the answer is known.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain.ice import (
    MARS_RADIUS_KM,
    classify_exposure_title,
    cluster_sites,
    count_within,
    disc_ring_sample,
    great_circle_km,
    grid_lookup,
    nearest_km,
    ring_offsets,
)


def test_great_circle_quarter_meridian_and_equator_degree() -> None:
    d = great_circle_km(0.0, 0.0, 90.0, 0.0)
    assert d == pytest.approx(math.pi / 2 * MARS_RADIUS_KM, rel=1e-12)
    d = great_circle_km(0.0, 10.0, 0.0, 11.0)
    assert d == pytest.approx(MARS_RADIUS_KM * math.pi / 180, rel=1e-12)
    # longitude wraps: 359 and 1 are two degrees apart
    d = great_circle_km(0.0, 359.0, 0.0, 1.0)
    assert d == pytest.approx(2 * MARS_RADIUS_KM * math.pi / 180, rel=1e-9)


def test_great_circle_shrinks_with_cos_latitude_for_short_arcs() -> None:
    d = great_circle_km(60.0, 0.0, 60.0, 0.01)
    assert d == pytest.approx(MARS_RADIUS_KM * math.radians(0.01) * 0.5, rel=1e-6)


def test_nearest_km_finds_closest_target() -> None:
    lat = np.array([40.0, -40.0])
    lon = np.array([100.0, 200.0])
    tlat = np.array([0.0, 41.0, -39.0, 80.0])
    tlon = np.array([0.0, 100.0, 200.0, 10.0])
    d, i = nearest_km(lat, lon, tlat, tlon)
    assert list(i) == [1, 2]
    assert d[0] == pytest.approx(MARS_RADIUS_KM * math.radians(1.0), rel=1e-9)


def test_nearest_km_empty_targets() -> None:
    d, i = nearest_km(np.array([1.0]), np.array([1.0]), np.array([]), np.array([]))
    assert np.isnan(d[0]) and i[0] == -1


def test_count_within() -> None:
    tlat = np.array([40.0, 40.5, 42.0])
    tlon = np.array([10.0, 10.0, 10.0])
    one_deg = MARS_RADIUS_KM * math.radians(1.0)
    n = count_within(np.array([40.0]), np.array([10.0]), tlat, tlon, 0.6 * one_deg)
    assert list(n) == [2]


def test_ring_offsets_area_matches_annulus() -> None:
    px = 1.0  # km
    dr, dc = ring_offsets(px, 0.0, 10.0, 30.0)
    area = math.pi * (30.0**2 - 10.0**2)
    assert len(dr) == pytest.approx(area, rel=0.02)
    # at 60 deg a pixel spans half the distance east-west: twice the columns
    dr60, dc60 = ring_offsets(px, 60.0, 10.0, 30.0)
    assert np.abs(dc60).max() == pytest.approx(2 * np.abs(dc).max(), abs=2)
    assert np.abs(dr60).max() == np.abs(dr).max()
    # a disc
    dr, dc = ring_offsets(px, 0.0, 0.0, 5.0)
    assert len(dr) == pytest.approx(math.pi * 25, rel=0.1)
    with pytest.raises(ValueError):
        ring_offsets(px, 0.0, 5.0, 2.0)


def test_disc_ring_sample_constant_ring_and_nodata() -> None:
    arr = np.full((200, 400), 0.25)
    arr[95:106, 195:206] = 1.0  # the site, 11 px across
    arr[0:10, :] = -9.0  # nodata band far away
    centre, ring, n_ring = disc_ring_sample(
        arr,
        np.array([100]),
        np.array([200]),
        np.array([0.0]),
        pixel_km=1.0,
        disc_km=3.0,
        ring_km=(10.0, 30.0),
        nodata=lambda a: a < -1,
    )
    assert centre[0] == pytest.approx(1.0)
    assert ring[0] == pytest.approx(0.25)
    assert n_ring[0] > 2000
    # off the grid: nan, no crash; ring partly off the edge still counts what is on
    c2, r2, _n2 = disc_ring_sample(
        arr,
        np.array([-50, 5]),
        np.array([10, 2]),
        np.array([0.0, 0.0]),
        pixel_km=1.0,
        disc_km=3.0,
        ring_km=(10.0, 30.0),
        nodata=lambda a: a < -1,
    )
    assert np.isnan(c2[0]) and np.isnan(r2[0])
    assert np.isnan(c2[1])  # centre in the nodata band
    assert r2[1] == pytest.approx(0.25)


def test_grid_lookup_regular_table() -> None:
    lats = np.arange(-89.0, 90.0, 2.0)
    lons = np.arange(1.0, 360.0, 2.0)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    vals = LA * 1000 + LO  # each bin has its own value
    tab = pd.DataFrame({"lat": LA.ravel(), "lon": LO.ravel(), "value": vals.ravel()})
    tab.loc[0, "value"] = np.nan
    v = grid_lookup(
        tab, 2.0, np.array([40.3, -0.5, -89.5]), np.array([100.9, 359.9, 0.5])
    )
    assert v[0] == 41 * 1000 + 101
    assert v[1] == -1 * 1000 + 359
    assert np.isnan(v[2])
    # longitudes given as -180..180 map onto 0..360
    v = grid_lookup(tab, 2.0, np.array([40.3]), np.array([-1.0]))
    assert v[0] == 41 * 1000 + 359


def test_classify_exposure_title() -> None:
    assert classify_exposure_title("Monitor impact-exposed ice") == "impact"
    assert classify_exposure_title("New impact site with fading ice") == "impact"
    assert (
        classify_exposure_title("Candidate new impact site with possible ice")
        == "impact_possible"
    )
    assert classify_exposure_title("Icy scarp monitoring") == "scarp"
    assert classify_exposure_title("Ice-exposing scarp") == "scarp"
    assert (
        classify_exposure_title("Possible icy scarp in northern plains crater")
        == "scarp_possible"
    )
    assert classify_exposure_title("Polar crater with summer ice") is None
    assert classify_exposure_title("Scarp monitoring") is None
    assert classify_exposure_title("Ice-rich terrain near Milankovic Crater") is None
    assert classify_exposure_title(None) is None


def test_cluster_sites_merges_repeat_images() -> None:
    one_km_deg = math.degrees(1.0 / MARS_RADIUS_KM)
    lat = np.array([40.0, 40.0 + one_km_deg, 40.0 + 20 * one_km_deg, -45.0])
    lon = np.array([10.0, 10.0, 10.0, 200.0])
    lab = cluster_sites(lat, lon, radius_km=5.0)
    assert lab[0] == lab[1]
    assert len(set(lab)) == 3


def test_disc_ring_sample_ring_mean_option() -> None:
    arr = np.zeros((100, 100))
    arr[::2, :] = 1.0  # half the ring is 1: the median sits on a class, the mean is 0.5
    _, ring, _ = disc_ring_sample(
        arr,
        np.array([50]),
        np.array([50]),
        np.array([0.0]),
        1.0,
        2.0,
        (10.0, 20.0),
        nodata=lambda a: a < -1,
        ring_stat=np.mean,
    )
    assert ring[0] == pytest.approx(0.5, abs=0.02)


def test_exposure_catalogue_merges_scarps_craters_and_extra() -> None:
    from brainterrain.ice import exposure_catalogue

    s1 = pd.DataFrame(
        {
            "Site ID": ["A", "B", "C"],
            "Latitude": [-56.6, 54.1, 55.2],
            "Longitude": [114.0, 212.1, -147.2],
            "Status": ["C", "CM", "P"],
        }
    )
    s4 = pd.DataFrame(
        {
            "Site ID": ["N1", "N2", "N3", "N4", "N5"],
            "Latitude": [39.11, 40.1, 50.67, 45.0, 60.0],
            "Longitude": [190.25, -202.07, 10.0, 20.0, 30.0],
            "Ice exposure?": ["Yes", "No", "Yes (CTX)", "Possible", "Probable"],
        }
    )
    extra = pd.DataFrame(
        {
            "lat": [35.1],
            "lon": [189.82],
            "kind": ["impact"],
            "icy": ["yes"],
            "source": ["D23"],
        }
    )
    c = exposure_catalogue(s1, s4, extra)
    assert len(c) == 3 + 5 + 1
    assert list(c.loc[c.kind == "scarp", "icy"]) == ["yes", "yes", "possible"]
    imp = c[c.kind == "impact"].set_index("site")
    assert imp.loc["N1", "icy"] == "yes" and imp.loc["N2", "icy"] == "no"
    assert (
        imp.loc["N3", "icy"] == "yes"
        and imp.loc["N4", "icy"] == "possible"
        and imp.loc["N5", "icy"] == "possible"
    )
    # longitudes onto 0..360
    assert (c["lon"] >= 0).all() and (c["lon"] < 360).all()
    assert imp.loc["N2", "lon"] == pytest.approx(157.93)
    with pytest.raises(ValueError):
        exposure_catalogue(s1, s4.assign(**{"Ice exposure?": "Maybe"}), extra)


def test_icy_share_within() -> None:
    from brainterrain.ice import icy_share_within

    one_deg = MARS_RADIUS_KM * math.radians(1.0)
    clat = np.array([40.0, 40.5, 41.0, 60.0])
    clon = np.array([10.0, 10.0, 10.0, 10.0])
    icy = np.array([True, False, True, True])
    s = icy_share_within(
        np.array([40.0, -40.0]), np.array([10.0, 10.0]), clat, clon, icy, 1.2 * one_deg
    )
    assert s[0] == pytest.approx(2 / 3)
    assert np.isnan(s[1])


def test_parse_diameters() -> None:
    from brainterrain.ice import parse_diameters

    assert parse_diameters("12;11.5;8") == [12.0, 11.5, 8.0]
    assert parse_diameters("x") == []
    assert parse_diameters(" 6 ") == [6.0]
    assert parse_diameters(float("nan")) == []
    with pytest.raises(ValueError):
        parse_diameters("6;big")


def test_ice_depth_bounds() -> None:
    from brainterrain.ice import ice_depth_bounds

    # icy 6 m, ice-free 2.5 m: ice between 0.25 and 0.6 m at depth/diameter 0.1
    lo, hi = ice_depth_bounds([6.0], [2.5], 0.1)
    assert lo == pytest.approx(0.25) and hi == pytest.approx(0.6)
    # an ice-free crater larger than the smallest icy one says the ice is patchy: it sets no lower bound
    lo, hi = ice_depth_bounds([7.5, 12.0], [8.5, 5.0], 0.1)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.75)
    # no ice seen: if ice is there, it is deeper than the largest crater reached
    lo, hi = ice_depth_bounds([], [4.0, 9.0], 0.1)
    assert lo == pytest.approx(0.9) and np.isnan(hi)
    lo, hi = ice_depth_bounds([16.0], [], 0.1)
    assert np.isnan(lo) and hi == pytest.approx(1.6)
    with pytest.raises(ValueError):
        ice_depth_bounds([1.0], [], 0.0)


def test_equatorward_edge() -> None:
    from brainterrain.ice import equatorward_edge

    lat = np.arange(-89.0, 90.0, 1.0)
    z = np.where(np.abs(lat) >= 50, 0.2, np.nan)
    z[(lat >= 40) & (lat < 50)] = 0.8  # deeper ice between 40 and 50 N
    z[lat == 30] = 0.1  # an isolated cell south of the edge does not count
    assert equatorward_edge(lat, z, 1.0, north=True) == 40.0
    assert equatorward_edge(lat, z, 0.5, north=True) == 50.0
    assert equatorward_edge(lat, z, 1.0, north=False) == -50.0
    assert np.isnan(equatorward_edge(lat, np.full_like(lat, np.nan), 1.0, north=True))
