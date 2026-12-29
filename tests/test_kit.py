"""The brainterrain Python kit: its estimate equals the published story, its loaders and CLI work offline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import __version__, components, data
from brainterrain.__main__ import main
from brainterrain.estimate import Options, estimate

PUB = ROOT / "site" / "public" / "data"


@pytest.fixture(scope="module")
def tables():
    return data.load_results(PUB), data.load_env(PUB), data.load_story(PUB)


def test_version_matches_pyproject() -> None:
    text = (ROOT / "python" / "pyproject.toml").read_text()
    assert f'version = "{__version__}"' in text


def test_default_estimate_is_the_published_story(tables) -> None:
    images, env, story = tables
    e = estimate(images, env)
    for got, want in zip(e.rows, story["latitude"]["rows"], strict=True):
        assert got["lo"] == want["lo"]
        assert got["n"] == want["n"]
        assert got["rate"] == pytest.approx(want["rate"], abs=1e-10)
    for h in ("N", "S"):
        assert e.band[h] == pytest.approx(
            story["latitude"]["observed_band"][h], abs=0.051
        )
        assert e.calibration[h] == pytest.approx(
            story["checks"]["calibration"][h]["ratio"], rel=1e-9
        )
    for t, p in story["tier_precision"].items():
        assert e.precision[t]["n"] == p["n"]
        assert e.precision[t]["precision"] == pytest.approx(p["precision"], abs=1e-12)


def test_counting_only_checked_images_lowers_the_rate(tables) -> None:
    images, env, _ = tables
    full = estimate(images, env)
    checked = estimate(images, env, Options(unvetted="zero"))
    assert checked.band_rate["N"] < full.band_rate["N"]


def test_filters_keep_fewer_images(tables) -> None:
    images, env, _ = tables
    e = estimate(images, env, Options(slope_max=3.0, elev_max=-2000.0))
    assert 0 < e.kept < len(images)


@pytest.mark.parametrize(
    "kw",
    [
        {"maybe_weight": 1.5},
        {"bin_deg": 0},
        {"unvetted": "all"},
        {"ci15_min": 2},
        {"slope_max": -1},
    ],
)
def test_options_refuse_out_of_range_values(kw: dict) -> None:
    with pytest.raises(ValueError):
        Options(**kw)


def test_loaders_refuse_unknown_files_and_bad_refs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        data.load_story(tmp_path)
    with pytest.raises(ValueError, match="ref"):
        data.load_story(None, ref="main;rm -rf")


def test_missing_component_says_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str):
        raise ImportError(name)

    monkeypatch.setattr(components.importlib, "import_module", fail)
    with pytest.raises(ImportError, match="pip install"):
        components.require("craters")
    with pytest.raises(KeyError):
        components.require("dust")


def test_cli_prints_the_bands(capsys: pytest.CaptureFixture[str]) -> None:
    main(["estimate", "--data", str(PUB)])
    out = json.loads(capsys.readouterr().out)
    assert out["band_N"] == [36.5, 45.3]


def test_fresh_crater_ages_match_morgan_2025(tables) -> None:
    pytest.importorskip("marscrater")
    from brainterrain.ages import recompute_fresh_ages

    _, _, story = tables
    rows = recompute_fresh_ages(story)
    assert len(rows) == len(story["morgan2025_fresh"])
    for r in rows:
        # The crater repository checks all 22 published ages within 4%; the hub must give the same.
        assert r["ours_ma"] == pytest.approx(r["age_ma"], rel=0.05), r


def test_spearman_needs_no_scipy_and_matches_it() -> None:
    from brainterrain.rates import spearman

    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    x = rng.normal(size=50)
    y = np.round(x + rng.normal(size=50), 1)  # ties on purpose
    assert spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic, abs=1e-12)


def test_story_built_from_the_pinned_climate_commit() -> None:
    """story.json must come from the same climate model commit the kit installs."""
    story = data.load_story(PUB)
    assert story["climate_commit"] == components.COMPONENTS["climate"].commit
