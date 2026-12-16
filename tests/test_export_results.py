"""Tests for site/scripts/export_results.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import export_results as er


@pytest.mark.parametrize(
    ("comment", "status"),
    [
        ("Yes", er.VETTED_YES),
        ("Partially", er.VETTED_YES),
        ("yes but not everywhere that it thinks", er.VETTED_YES),
        ("Maybe (Alex: definitely yes for some samples)", er.VETTED_MAYBE),
        ("no - image artifact", er.VETTED_NO),
        ("mostly no", er.VETTED_NO),
        ("(no samples identified)", er.VETTED_NO),
        ("unclear", er.VETTED_MAYBE),
    ],
)
def test_vetting_status(comment: str, status: int) -> None:
    assert er.vetting_status(comment) == status


def test_east_lon_wraps() -> None:
    assert er.east_lon(190.0) == pytest.approx(-170.0)
    assert er.east_lon(15.5) == pytest.approx(15.5)
    assert er.east_lon(359.9) == pytest.approx(-0.1)


def test_build_table_orders_and_merges() -> None:
    sv = {
        "empty": {
            "ESP_000001_1000_RED": {
                "lat": 1.0,
                "lon": 10.0,
                "scale": 0.5,
                "mask_sum": 0,
                "title": "a",
            }
        },
        "data": {
            "ESP_000002_2000_RED": {
                "lat": 40.0,
                "lon": 200.0,
                "scale": 0.25,
                "mask_sum": 12,
                "segmentation_percent": 0.5,
                "acq_date": "2016-01-24T08:16:05",
                "title": "b",
            },
            "ESP_000003_2000_RED": {
                "lat": 41.0,
                "lon": 20.0,
                "scale": 0.25,
                "mask_sum": 7,
                "title": "c",
            },
        },
    }
    vet = {
        "ESP_000002_2000": {"comment": "Yes", "commenter": "K", "status": er.VETTED_YES}
    }
    t = er.build_table(sv, vet, masks={"ESP_000002_2000"})
    cols = t["columns"]
    assert t["count"] == 3
    assert cols["id"] == ["ESP_000001_1000", "ESP_000003_2000", "ESP_000002_2000"]
    assert cols["status"] == [er.SEARCHED, er.FLAGGED, er.VETTED_YES]
    assert cols["lon"][2] == pytest.approx(-160.0)
    assert cols["coverage"][2] == 0.5
    assert cols["date"][2] == "2016-01-24"
    assert cols["mask"] == [0, 0, 1]
    assert cols["comment"][2] == "Yes"
