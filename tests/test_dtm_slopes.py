"""Tests for site/scripts/dtm_slopes.py against surfaces whose slope and ridge direction are known."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import dtm_slopes as ds

LABEL = """
RECORD_BYTES              = 28740
^IMAGE                    = 2
  LINES            = 10656
  LINE_SAMPLES     = 7185
  SAMPLE_TYPE      = PC_REAL
  CENTER_LATITUDE              = 40.0 <DEG>
  CENTER_LONGITUDE             = 15.52 <DEG>
  A_AXIS_RADIUS                = 3387.887658234 <KM>
  MAP_SCALE                    = 1.0019523020625 <METERS/PIXEL>
  LINE_PROJECTION_OFFSET       = 2370908.5 <PIXEL>
  SAMPLE_PROJECTION_OFFSET     = 3460.5 <PIXEL>
"""


def surface(
    slope_deg: float,
    downhill_deg: float,
    ridge_axis_deg: float,
    n: int = 256,
    scale: float = 1.0,
) -> np.ndarray:
    """A plane falling towards `downhill_deg` with 12 m ridges running along `ridge_axis_deg` (angles from +x, y down)."""
    y, x = np.mgrid[0:n, 0:n] * scale
    a = np.radians(downhill_deg)
    plane = -np.tan(np.radians(slope_deg)) * (x * np.cos(a) + y * np.sin(a))
    r = np.radians(ridge_axis_deg)
    across = -x * np.sin(r) + y * np.cos(r)
    return plane + 0.5 * np.cos(2 * np.pi * across / 12.0)


def test_label_values_are_read() -> None:
    meta = ds.parse_label(LABEL)
    assert meta.lines == 10656 and meta.samples == 7185
    assert meta.record_bytes == 28740 and meta.image_record == 2
    assert meta.scale == pytest.approx(1.0019523)
    assert meta.center_lon == pytest.approx(15.52)
    assert meta.radius_m == pytest.approx(3387887.658)


def test_label_without_a_key_is_refused() -> None:
    with pytest.raises(ValueError, match="MAP_SCALE"):
        ds.parse_label(LABEL.replace("MAP_SCALE", "MAP_SCALEX"))


def test_pixel_mapping_between_two_projections() -> None:
    dtm = ds.parse_label(LABEL)
    # The same grid maps onto itself.
    s, line = ds.map_pixel(100.0, 200.0, dtm, dtm)
    assert (s, line) == (pytest.approx(100.0), pytest.approx(200.0))
    # A grid four times finer, centred 1 degree of longitude further east:
    # one degree is R cos(40 deg) pi/180 metres.
    fine = ds.Meta(
        **{
            **dtm.__dict__,
            "scale": dtm.scale / 4,
            "center_lon": dtm.center_lon + 1.0,
            "line_offset": dtm.line_offset * 4,
            "sample_offset": 0.0,
        }
    )
    s2, l2 = ds.map_pixel(dtm.sample_offset, 200.0, dtm, fine)
    metres_per_degree = dtm.radius_m * np.cos(np.radians(40.0)) * np.pi / 180.0
    assert s2 == pytest.approx(-metres_per_degree / fine.scale)
    assert l2 == pytest.approx(800.0)


@pytest.mark.parametrize(
    ("slope", "downhill", "ridges"),
    [(5.0, 0.0, 0.0), (8.0, 90.0, 30.0), (3.0, 200.0, 110.0), (12.0, 315.0, 60.0)],
)
def test_slope_and_ridge_direction_are_recovered(
    slope: float, downhill: float, ridges: float
) -> None:
    got = ds.tile_stats(surface(slope, downhill, ridges), scale=1.0)
    assert got["slope_deg"] == pytest.approx(slope, abs=0.1)
    assert ds.angle_between(got["downhill_deg"], downhill, period=360.0) < 1.0
    assert ds.angle_between(got["ridge_axis_deg"], ridges, period=180.0) < 3.0
    assert got["coherence"] > 0.9
    # A 0.5 m cosine has a standard deviation of 0.354 m; the high-pass filter keeps most of it.
    assert got["relief_m"] == pytest.approx(0.354, rel=0.25)
    expected = ds.angle_between(ridges, downhill, period=180.0)
    assert got["ridge_to_downhill_deg"] == pytest.approx(expected, abs=3.0)


def test_coarser_grid_gives_the_same_answer() -> None:
    got = ds.tile_stats(surface(6.0, 40.0, 100.0, n=128, scale=2.0), scale=2.0)
    assert got["slope_deg"] == pytest.approx(6.0, abs=0.1)
    assert ds.angle_between(got["ridge_axis_deg"], 100.0, period=180.0) < 4.0


def test_isotropic_bumps_have_low_coherence() -> None:
    rng = np.random.default_rng(0)
    got = ds.tile_stats(rng.normal(0.0, 0.3, (256, 256)), scale=1.0)
    assert got["coherence"] < 0.2
    assert got["slope_deg"] < 0.2


def test_tiles_with_gaps_are_skipped() -> None:
    dem = surface(5.0, 0.0, 0.0)
    dem[10, 10] = np.nan
    assert ds.tile_stats(dem, scale=1.0) is None


def test_summary_counts_alignment_by_slope_bin() -> None:
    tiles = [
        {
            "slope_deg": 1.0,
            "ridge_to_downhill_deg": 80.0,
            "coherence": 0.5,
            "relief_m": 0.3,
        },
        {
            "slope_deg": 1.5,
            "ridge_to_downhill_deg": 10.0,
            "coherence": 0.5,
            "relief_m": 0.3,
        },
        {
            "slope_deg": 7.0,
            "ridge_to_downhill_deg": 5.0,
            "coherence": 0.5,
            "relief_m": 0.3,
        },
        {
            "slope_deg": 7.0,
            "ridge_to_downhill_deg": 20.0,
            "coherence": 0.5,
            "relief_m": 0.3,
        },
        {
            "slope_deg": 7.0,
            "ridge_to_downhill_deg": 20.0,
            "coherence": 0.05,
            "relief_m": 0.3,
        },
    ]
    got = ds.summarise(tiles, min_coherence=0.2)
    assert got["tiles"] == 5
    assert got["slope_median_deg"] == pytest.approx(7.0)
    bins = {b["slope_lo"]: b for b in got["alignment"]}
    assert bins[0.0]["tiles"] == 2 and bins[0.0]["aligned_share"] == pytest.approx(0.5)
    assert bins[5.0]["tiles"] == 2 and bins[5.0]["aligned_share"] == pytest.approx(1.0)
    assert bins[10.0]["tiles"] == 0 and bins[10.0]["aligned_share"] is None


def test_edge_step_is_brain_coral_minus_the_outside_tiles_it_touches() -> None:
    def tile(row: int, col: int, region: str, mean: float) -> dict[str, object]:
        return {"row": row, "col": col, "region": region, "mean_m": mean}

    tiles = [
        tile(0, 0, "brain_coral", 10.0),
        tile(0, 1, "outside", 14.0),  # touches (0, 0): step -4
        tile(1, 0, "outside", 12.0),  # touches (0, 0): step -2
        tile(5, 5, "brain_coral", 3.0),  # touches nothing
        tile(5, 7, "outside", 9.0),
        tile(1, 1, "unknown", 99.0),
    ]
    got = ds.edge_steps(tiles)
    assert got["pairs"] == 2
    assert got["median_m"] == pytest.approx(-3.0)
    assert got["share_lower"] == pytest.approx(1.0)
    assert ds.edge_steps([tile(0, 0, "outside", 1.0)]) == {"pairs": 0}
