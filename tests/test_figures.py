"""Tests for story/make_figures.py: the tables written beside each publication figure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "story"))

import make_figures as mf

STORY = ROOT / "site" / "public" / "data" / "story.json"


@pytest.fixture(scope="module")
def story() -> dict:
    with STORY.open() as f:
        return json.load(f)


def test_latitude_table_keeps_every_bin(story: dict) -> None:
    t = mf.latitude_table(story)
    rows = story["latitude"]["rows"]
    assert len(t) == len(rows)
    assert list(t.columns) == [
        "lat_lo_deg",
        "lat_hi_deg",
        "n_images",
        "rate",
        "rate_err",
        "model_thaw_share_20myr",
        "model_ice_table_today_m",
    ]
    assert t["rate"].tolist() == [r["rate"] for r in rows]


def test_factor_table_divides_by_the_band_rate(story: dict) -> None:
    t = mf.factor_table(story)
    row = t[(t["hemisphere"] == "N") & (t["factor"] == "slope_deg_2km")].iloc[-1]
    band = story["factors"]["N"]["band_rate"]
    assert row["ratio_to_band"] == pytest.approx(row["rate"] / band)
    assert set(t["hemisphere"]) == {"N", "S"}


def test_timeline_table_is_in_ma_and_oldest_first(story: dict) -> None:
    t = mf.timeline_table(story)
    assert t["t_ma"].iloc[0] == pytest.approx(story["timeline"]["t_kyr"][0] / 1000)
    assert t["t_ma"].is_monotonic_increasing
    assert {"obliquity_mean_deg", "active_share_N", "active_share_S"} <= set(t.columns)


def test_ages_table_has_the_young_fresh_crater_ages(story: dict) -> None:
    t = mf.ages_table(story)
    young = sorted(t.loc[(t["fit"] == 1) & (t["age_ma"] <= 20), "age_ma"])
    assert young == [2.6, 2.9, 3.3, 4.6]


def test_map_classes_put_vetting_before_the_tiers() -> None:
    assert mf.map_class("vetted_yes", 0.0) == "Brain coral (vetted)"
    assert mf.map_class("vetted_maybe", 5.0) == "Possible (vetted)"
    assert mf.map_class("vetted_no", 5.0) == "Not brain coral (vetted)"
    assert mf.map_class("flagged", 5.0) == "Candidate, not vetted"
    assert mf.map_class("searched", 0.01) == "Searched, no segmented area"
