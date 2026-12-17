"""Tests for the ground-ice story scripts: statistics helpers, label parsing and seasons."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "story"))
sys.path.insert(0, str(ROOT / "python" / "src"))

import dtm_roughness
import frost_coverage
import make_ice


def test_holm_matches_hand_values() -> None:
    assert make_ice.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_sign_p_exact() -> None:
    # 11 of 11 one way: 2 / 2^11
    assert make_ice.sign_p(11, 11) == pytest.approx(2 / 2**11)
    assert make_ice.sign_p(5, 10) == 1.0
    assert make_ice.sign_p(0, 0) == 1.0


def test_cell_collapse_one_row_per_cell_and_class() -> None:
    f = pd.DataFrame(
        {
            "lat": [40.1, 40.5, 40.9, 40.2],
            "lon": [10.1, 10.5, 10.9, 10.3],
            "v": [1.0, 3.0, 5.0, 7.0],
        }
    )
    t = pd.Series([True, True, False, False])
    cf, ct = make_ice.cell_collapse(f, "v", t)
    assert len(cf) == 2
    assert sorted(cf["v"]) == [2.0, 6.0]
    assert ct.sum() == 1


def test_season_bins() -> None:
    assert frost_coverage.season(0) == "spring"
    assert frost_coverage.season(179.9) == "summer"
    assert frost_coverage.season(200) == "autumn"
    assert frost_coverage.season(360) == "winter"
    with pytest.raises(ValueError):
        frost_coverage.season(400)


LABEL = """
  LINES            = 100
  LINE_SAMPLES     = 50
  A_AXIS_RADIUS                = 3396.19 <KM>
  CENTER_LATITUDE              = 40.0 <DEG>
  CENTER_LONGITUDE             = 180.0 <DEG>
  MAP_SCALE                    = {scale} <METERS/PIXEL>
  LINE_PROJECTION_OFFSET       = {lo}
  SAMPLE_PROJECTION_OFFSET     = {so}
"""


def test_parse_proj_and_to_grid_round_trip() -> None:
    dtm = dtm_roughness.parse_proj(LABEL.format(scale=1.0, lo=1000.0, so=20.0))
    ortho = dtm_roughness.parse_proj(LABEL.format(scale=0.25, lo=4000.0, so=80.0))
    assert dtm.lines == 100 and dtm.scale == 1.0
    line, samp = dtm_roughness.to_grid(np.array([10.0]), np.array([5.0]), dtm, ortho)
    # same map point: 4x the pixels at a quarter of the scale
    assert line[0] == pytest.approx(40.0)
    assert samp[0] == pytest.approx(20.0)
    # a different centre longitude shifts east by the arc of the difference
    shifted = dtm_roughness.parse_proj(
        LABEL.format(scale=1.0, lo=1000.0, so=20.0).replace("180.0", "180.001")
    )
    _, s2 = dtm_roughness.to_grid(np.array([10.0]), np.array([5.0]), shifted, dtm)
    m_per_deg = 3396190.0 * math.cos(math.radians(40.0)) * math.pi / 180
    assert s2[0] - 5.0 == pytest.approx(0.001 * m_per_deg, rel=1e-9)


def test_calibrated_edges_interpolates_crossing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ice at 0.2 m poleward of an edge that moves 4° of latitude per degree of obliquity,
    # edge(obl) = 60 - 4 (obl - 25), and at 10 m equatorward of it.
    lat = np.arange(20.0, 67.0, 1.0)
    obl = np.array([25.19, 30.0, 35.0])
    z = np.full((1, obl.size, 1, lat.size), 10.0)
    for io, o in enumerate(obl):
        edge = 60.0 - 4.0 * (o - 25.0)
        z[0, io, 0, lat >= edge] = 0.2
    np.savez(
        tmp_path / "ice_edge_grid.npz",
        lat=lat,
        z_ice=z,
        obliquity=obl,
        ls_perihelion=np.array([251.0]),
        surfaces=np.array(["toy"]),
        surface_inertia=np.array([100.0]),
        climate_commit=np.array("abcdef0123"),
    )
    monkeypatch.setattr(make_ice, "DATA", tmp_path)
    c = make_ice.calibrated_edges(35.0)
    sd = c["surfaces"]["toy"]
    # Edges on the grid: 60 (ceil of 59.24), 40, 20; the 35°N crossing lies between 30° and 35° obliquity.
    assert sd["today_1m_ls251"] == 60.0
    assert sd["obliquity_1m_ls251"] == pytest.approx(
        30.0 + 5.0 * 5.0 / 20.0, abs=0.06
    )  # rounded to 0.1°
    assert c["max_obliquity"] == 35.0
    assert (
        make_ice.calibrated_edges(10.0)["surfaces"]["toy"]["obliquity_1m_ls251"] is None
    )
