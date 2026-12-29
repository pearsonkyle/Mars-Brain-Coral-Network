"""Tests for climate.validation."""
from pathlib import Path

import numpy as np
import pytest

from climate.validation import Benchmark, ice_edge, run_benchmarks, to_markdown

GRID = Path(__file__).resolve().parents[1] / "climate" / "results" / "freeze_thaw_grid.npz"


def test_ice_edge() -> None:
    lat = np.array([-60.0, -40.0, 0.0, 40.0, 60.0])
    z = np.array([0.1, 0.5, np.nan, 2.0, 0.3])
    assert ice_edge(z, lat) == 60.0
    assert ice_edge(z, lat, north=False) == -40.0
    assert np.isnan(ice_edge(np.full(5, np.nan), lat))


def test_benchmark_pass_flag() -> None:
    assert Benchmark("a", "b", "c", 1.0, 2.0, 1.5).passes
    assert not Benchmark("a", "b", "c", 1.0, 2.0, 3.0).passes
    assert "| a | b | c | 1.5 | yes |" in to_markdown([Benchmark("a", "b", "c", 1.0, 2.0, 1.5)])


@pytest.mark.skipif(not GRID.exists(), reason="run scripts/run_freeze_thaw.py first")
def test_model_reproduces_published_ice_margins() -> None:
    with np.load(GRID) as d:
        rows = run_benchmarks({k: d[k] for k in d.files})
    margins = [r for r in rows if "margin" in r.quantity]
    assert len(margins) == 3
    assert all(r.passes for r in margins), to_markdown(margins)
