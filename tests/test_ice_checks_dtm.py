"""The season pairing of story/ice_checks_dtm.py on a table small enough to work by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))

from ice_checks_dtm import season_pairs


def _row(site: str, period: str, ls: float, diff: float, **over: object) -> dict:
    return {
        "site": site,
        "kind": "brain_coral",
        "vetted": True,
        "dust_storm": False,
        "period": period,
        "ls": ls,
        "diff_k": diff,
        **over,
    }


def test_season_pairs_keeps_sites_with_both_halves_at_one_time_of_night() -> None:
    images = pd.DataFrame(
        [
            _row("A", "evening", 200.0, -1.0),
            _row("A", "evening", 300.0, -3.0),  # cooling median -2
            _row("A", "evening", 50.0, -4.0),  # warming -4: change +2
            _row("B", "evening", 250.0, 1.0),
            _row(
                "B", "predawn", 100.0, 5.0
            ),  # halves at different times of night: no pair
            _row("C", "afternoon", 200.0, 9.0),
            _row("C", "afternoon", 20.0, 0.0),  # day: not used
            _row("D", "predawn", 200.0, 9.0, dust_storm=True),
            _row("D", "predawn", 20.0, 0.0),  # storm image dropped: no pair
            _row("E", "predawn", 200.0, 9.0, vetted=False),
            _row("E", "predawn", 20.0, 0.0, vetted=False),
        ]
    )
    pairs = season_pairs(images)
    assert pairs.site.tolist() == ["A"]
    r = pairs.iloc[0]
    assert (r.images_cooling, r.images_warming) == (2, 1)
    assert r.cooling_k == pytest.approx(-2.0) and r.change_k == pytest.approx(2.0)
    with pytest.raises(ValueError):
        season_pairs(pd.DataFrame([_row("A", "evening", 400.0, 1.0)]))
