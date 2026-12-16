"""Tests for story/make_story.py: the numbers behind the Story page."""

from __future__ import annotations

import base64
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "story"))

import make_story as ms

DATA = Path(__file__).resolve().parents[1] / "story" / "data"


def _images(rows: list[tuple[float, str, float]]) -> pd.DataFrame:
    """(lat, status, coverage %) rows as the joined image table."""
    return pd.DataFrame(
        {
            "id": [f"I{i}" for i in range(len(rows))],
            "lat": [r[0] for r in rows],
            "status": [r[1] for r in rows],
            "coverage": [r[2] for r in rows],
        }
    )


def test_tier_follows_the_segmented_area() -> None:
    assert ms.tier_of(0.0) == "none"
    assert ms.tier_of(0.049) == "none"
    assert ms.tier_of(0.05) == "weak"
    assert ms.tier_of(0.5) == "moderate"
    assert ms.tier_of(2.0) == "moderate"
    assert ms.tier_of(2.01) == "strong"


def test_tier_precision_counts_maybe_as_half() -> None:
    df = _images(
        [
            (40, "vetted_yes", 3.0),
            (40, "vetted_maybe", 3.0),
            (40, "vetted_no", 3.0),
            (40, "vetted_no", 3.0),
            (40, "vetted_yes", 1.0),
        ]
    )
    prec = ms.tier_precision(df)
    assert prec["strong"]["precision"] == pytest.approx(1.5 / 4)
    assert prec["strong"]["n"] == 4
    assert prec["moderate"]["precision"] == pytest.approx(1.0)


def test_weights_use_vetting_first_then_tier_precision() -> None:
    df = _images(
        [
            (40, "vetted_yes", 0.0),
            (40, "vetted_maybe", 0.0),
            (40, "vetted_no", 9.0),
            (40, "flagged", 3.0),
            (40, "searched", 0.0),
        ]
    )
    prec = {
        "strong": {"precision": 0.8},
        "moderate": {"precision": 0.6},
        "weak": {"precision": 0.5},
    }
    w = ms.image_weights(df, prec)
    assert list(w) == pytest.approx([1.0, 0.5, 0.0, 0.8, 0.0])


def test_rate_by_bin_and_its_error() -> None:
    lat = np.array([1.0, 1.5, 3.0, 3.5])
    w = np.array([1.0, 0.0, 0.5, 0.5])
    rows = ms.rate_by(lat, w, [0, 2, 4])
    assert rows[0]["n"] == 2 and rows[0]["rate"] == pytest.approx(0.5)
    assert rows[1]["rate"] == pytest.approx(0.5)
    # Error of a sum of Bernoulli trials with p = w: sqrt(sum w(1-w)) / n.
    assert rows[1]["err"] == pytest.approx(np.sqrt(0.5) / 2)
    assert rows[0]["err"] == pytest.approx(0.0)


def test_half_maximum_band_of_a_known_profile() -> None:
    centres = np.arange(0.5, 90, 1.0)
    rate = np.exp(-0.5 * ((centres - 40.0) / 3.0) ** 2)
    lo, hi = ms.half_max_band(centres, rate)
    # Full width at half maximum of a Gaussian is 2.3548 sigma.
    assert hi - lo == pytest.approx(2.3548 * 3.0, abs=1.0)
    assert (lo + hi) / 2 == pytest.approx(40.0, abs=0.6)


def test_activity_timeline_reads_the_explorer_codes() -> None:
    # Codes: 0 no ice, 1 ice that never warms past the threshold, 2 + n for n cycles a year.
    lat = [30.0, 40.0, 50.0]
    frames = []
    for t, codes in [(-2000, [0, 5, 1]), (-1995, [0, 2, 1]), (-1000, [0, 1, 1])]:
        frames.append(
            {"t": t, "obl": 30.0, "s": base64.b64encode(bytes(codes)).decode()}
        )
    hist = {"lat": lat, "frames": frames}
    out = ms.activity_timeline(hist, {"N": (35.0, 45.0)}, bin_kyr=1000)
    # Only the 40° cell is in the band; code 5 is active, codes 2 and 1 are not.
    assert out["t_kyr"] == [-2000, -1000]
    assert out["N"] == pytest.approx([0.5, 0.0])


def test_last_active_time() -> None:
    t = [-5000, -4000, -3000, -2000]
    frac = [0.3, 0.2, 0.01, 0.0]
    assert ms.last_active(t, frac, 0.05, bin_kyr=1000) == -3000


def test_morgan_table_matches_the_paper() -> None:
    """Spot-check the transcription of Morgan et al. (2025) Table 1."""
    with (DATA / "morgan2025_table1.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 22
    fresh = {
        (r["region"], r["landform"]): float(r["age_ma"])
        for r in rows
        if r["crater_types"] == "fresh" and r["fit"] == "1"
    }
    assert fresh == {
        ("Ismenius Lacus", "CCF"): 3.3,
        ("Ismenius Lacus", "LDA"): 2.9,
        ("Ismenius Lacus", "LVF"): 2.6,
        ("Arcadia Planitia", "LDA"): 4.6,
    }


def test_env_table_covers_the_swim_footprint() -> None:
    env = pd.read_csv(DATA / "images_env.csv.gz")
    assert len(env) == 45382
    assert set(env.columns) == {
        "id",
        "ci_0_1",
        "ci_1_5",
        "ci_5",
        "elev_m",
        "slope_deg_2km",
    }
    ci = env["ci_1_5"].dropna()
    assert ci.between(-1, 1).all()


def test_ice_depth_interpolation_is_bilinear() -> None:
    lat = np.array([30.0, 40.0])
    elev = np.array([-4000.0, -2000.0])
    z = np.array([[1.0, 2.0], [3.0, 4.0]])  # [elev, lat]
    assert ms.interp_ice(z, elev, lat, -3000.0, 35.0) == pytest.approx(2.5)
    assert ms.interp_ice(z, elev, lat, -4000.0, 40.0) == pytest.approx(2.0)


def test_equatorward_edge_interpolates_and_reads_nan_as_absent() -> None:
    lat = np.array([30.0, 35.0, 40.0, 45.0])
    assert ms.equatorward_edge(
        lat, np.array([0.0, 0.1, 0.3, 0.4]), 0.2
    ) == pytest.approx(37.5)
    depth = np.array([np.nan, np.nan, 1.2, 0.8])
    # A step from no ice to ice puts the edge at the first latitude with ice.
    assert ms.equatorward_edge(
        lat, np.isfinite(depth).astype(float), 1.0
    ) == pytest.approx(40.0)
    assert ms.equatorward_edge(lat, np.zeros(4), 1.0) is None


def test_mann_whitney_against_a_hand_computed_case() -> None:
    # U = 0 for complete separation of 3 and 3: z = -4.5 / sqrt(3*3*7/12) = -1.964, p = 0.0495.
    assert ms.mann_whitney_p(np.array([1, 2, 3]), np.array([4, 5, 6])) == pytest.approx(
        0.0495, abs=2e-4
    )
    assert ms.mann_whitney_p(np.array([1, 2, 3]), np.array([1, 2, 3])) == pytest.approx(
        1.0
    )


def test_calibration_compares_vetting_with_tier_precision() -> None:
    df = _images(
        [
            (40.0, "vetted_yes", 3.0),  # strong, expected 0.8
            (40.0, "vetted_no", 3.0),  # strong, expected 0.8
            (40.0, "vetted_maybe", 0.1),  # weak, expected 0.4
            (40.0, "vetted_yes", 0.0),  # no tier: not part of the calibration
            (40.0, "flagged", 3.0),  # unvetted: ignored
        ]
    )
    prec = {
        "strong": {"n": 2, "precision": 0.8},
        "moderate": {"n": 0, "precision": 0.0},
        "weak": {"n": 1, "precision": 0.4},
    }
    out = ms.calibration(df, prec)
    assert out["n"] == 3
    assert out["observed"] == pytest.approx(1.5)
    assert out["expected"] == pytest.approx(2.0)
    assert out["ratio"] == pytest.approx(0.75)


def test_calibration_of_nothing_has_no_ratio() -> None:
    out = ms.calibration(
        _images([(40.0, "flagged", 3.0)]), {"strong": {"n": 0, "precision": 0.5}}
    )
    assert out == {"n": 0, "observed": 0.0, "expected": 0.0, "ratio": None}


def test_missed_counts_vetted_brain_coral_the_segmentation_left_empty() -> None:
    df = _images(
        [
            (40.0, "vetted_yes", 0.0),
            (40.0, "vetted_yes", 3.0),
            (40.0, "vetted_maybe", 0.01),
            (40.0, "vetted_no", 0.0),
            (40.0, "flagged", 0.0),
        ]
    )
    assert ms.missed_by_segmentation(df) == {"yes": 1, "maybe": 1, "vetted_yes": 2}


def test_setting_compares_brain_coral_with_the_searched_band() -> None:
    df = _images(
        [
            (40.0, "vetted_yes", 3.0),
            (41.0, "vetted_yes", 3.0),
            (40.0, "searched", 0.0),
            (40.0, "searched", 0.0),
            (60.0, "searched", 0.0),  # outside the band
        ]
    )
    df["elev_m"] = [-2000.0, -3000.0, -4000.0, -3500.0, 0.0]
    df["slope_deg_2km"] = [1.0, 4.0, 0.5, 0.7, 9.0]
    out = ms.setting(df, (35.0, 46.0), max_slope=3.0)
    assert out["brain_coral"] == {
        "n": 2,
        "elev_median_m": -2500.0,
        "slope_median_deg": 2.5,
        "share_slope_le_max": 0.5,
    }
    assert out["searched_band"]["n"] == 2
    assert out["searched_band"]["elev_median_m"] == -3750.0
    assert out["searched_band"]["share_slope_le_max"] == 1.0


def test_scale_unvetted_keeps_vetting_and_caps_at_one() -> None:
    w = np.array([1.0, 0.5, 0.8, 0.0])
    status = pd.Series(["vetted_yes", "flagged", "searched", "vetted_no"])
    out = ms.scale_unvetted(w, status, 1.5)
    assert out.tolist() == [1.0, 0.75, 1.0, 0.0]


def test_weight_sigma_is_the_tier_precision_error_for_unvetted_images() -> None:
    df = _images(
        [(40.0, "vetted_yes", 3.0), (40.0, "flagged", 3.0), (40.0, "searched", 0.0)]
    )
    prec = {
        "strong": {"n": 100, "precision": 0.8},
        "moderate": {"n": 0, "precision": 0.0},
        "weak": {"n": 0, "precision": 0.0},
    }
    tier, sigma = ms.weight_sigma(df, prec)
    assert tier.tolist() == ["vetted", "strong", "none"]
    assert sigma.tolist() == pytest.approx([0.0, np.sqrt(0.8 * 0.2 / 100), 0.0])


def test_rate_error_adds_the_shared_precision_error_of_each_tier() -> None:
    # Two unvetted strong images share one precision 0.8 +- 0.04: their errors add linearly.
    lat = np.array([1.0, 1.5])
    w = np.array([0.8, 0.8])
    tier = np.array(["strong", "strong"])
    sigma = np.array([0.04, 0.04])
    row = ms.rate_by(lat, w, [0, 2], tier=tier, sigma=sigma)[0]
    counting = 2 * 0.8 * 0.2
    shared = (2 * 0.04) ** 2
    assert row["err"] == pytest.approx(np.sqrt(counting + shared) / 2)
    assert row["err_counting"] == pytest.approx(np.sqrt(counting) / 2)


def test_env_columns_follow_the_image_order_and_mark_gaps() -> None:
    images = pd.DataFrame({"id": ["A", "B", "C"]})
    env = pd.DataFrame(
        {
            "id": ["C", "A"],
            "ci_0_1": [0.12345, 0.5],
            "ci_1_5": [0.2, 0.9],
            "ci_5": [0.0, 0.1],
            "elev_m": [-3000.4, 120.6],
            "slope_deg_2km": [1.23456, 0.5],
        }
    )
    out = ms.env_columns(images, env)
    assert out["count"] == 3
    assert out["columns"]["ci_0_1"] == [0.5, None, 0.123]
    assert out["columns"]["elev_m"] == [121, None, -3000]
    assert out["columns"]["slope_deg_2km"] == [0.5, None, 1.23]


def test_blind_labels_give_the_share_per_stratum_with_wilson_interval(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.csv").write_text(
        "id,label,stratum,labeler,date\n"
        "ESP_000001_2200,yes,S30-50/weak,kp,2026-12-16\n"
        "ESP_000002_2200,maybe,S30-50/weak,kp,2026-12-16\n"
        "ESP_000003_2200,skip,S30-50/weak,kp,2026-12-16\n"
        "ESP_000004_2200,no,recall,kp,2026-12-16\n"
    )
    out = ms.blind_labels(tmp_path)
    weak = out["strata"]["S30-50/weak"]
    assert weak["n"] == 2 and weak["value"] == pytest.approx(0.75)
    # Wilson at z = 1 for 1.5 of 2, by hand: centre (0.75 + 0.25) / 1.5, half-width sqrt(0.75 * 0.25 / 2 + 1 / 16) / 1.5.
    assert weak["lo"] == pytest.approx(2 / 3 - np.sqrt(0.09375 + 0.0625) / 1.5)
    assert out["strata"]["recall"]["value"] == 0
    assert out["files"] == 1 and out["labels"] == 4


def test_blind_labels_refuse_a_bad_label(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text(
        "id,label,stratum,labeler,date\nESP_000001_2200,perhaps,x,kp,d\n"
    )
    with pytest.raises(ValueError, match="label"):
        ms.blind_labels(tmp_path)


def test_blind_labels_of_an_empty_folder() -> None:
    assert ms.blind_labels(Path("/nonexistent-folder")) == {
        "files": 0,
        "labels": 0,
        "strata": {},
    }


def test_last_time_at_or_above_uses_every_frame() -> None:
    t = np.array([-300.0, -200.0, -100.0, 0.0])
    o = np.array([30.0, 40.0, 33.0, 25.0])
    assert ms.last_time_at_or_above(t, o, 32.5) == -100.0
    assert ms.last_time_at_or_above(t, o, 50.0) is None


def test_obliquity_for_ice_depth_interpolates_in_log_depth() -> None:
    rows = [
        {"obliquity": 30.0, "ice_table_m": None},
        {"obliquity": 35.0, "ice_table_m": 0.4},
        {"obliquity": 40.0, "ice_table_m": 0.1},
    ]
    # log(0.2) is halfway between log(0.4) and log(0.1).
    assert ms.obliquity_for_ice_depth(rows, 0.2) == pytest.approx(37.5)
    assert ms.obliquity_for_ice_depth(rows, 0.05) is None


def test_polygon_scale_window_and_its_last_time() -> None:
    rows = [
        {"obliquity": 35.0, "ice_table_m": 0.4},
        {"obliquity": 40.0, "ice_table_m": 0.1},
    ]
    t = np.arange(-1000.0, 1.0, 100.0)
    o = np.where(t == -600.0, 38.0, 30.0)
    out = ms.polygon_scale(rows, t, o, depth_m=(0.1, 0.2))
    assert out["obliquity_range"] == pytest.approx([37.5, 40.0])
    assert out["last_kyr"] == -600.0
    assert out["share_20myr"] == pytest.approx(1 / 11)


def test_training_transfer_compares_coverage_across_cell_size_and_region() -> None:
    images = pd.DataFrame(
        {"id": list("abcdef"), "coverage": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    )
    cells = pd.DataFrame(
        {
            "id": list("abcdef"),
            "measured": [True] * 6,
            "wavelength_m": [30.0, 25.0, 20.0, 18.0, 15.0, 12.0],
            "region": ["Mensae"] * 3 + ["Arcadia (160–240°E)"] * 3,
        }
    )
    out = ms.training_transfer(images, cells)
    assert out["n"] == 6
    assert out["spearman_coverage_wavelength"] == pytest.approx(-1.0)
    assert out["median_coverage"] == {"Arcadia": 5.0, "other": 2.0}
    assert 0 < out["mann_whitney_p"] < 1


def test_polygon_scale_with_a_model_depth_bias_reads_deeper_model_ice() -> None:
    rows = [
        {"obliquity": 35.0, "ice_table_m": 0.4},
        {"obliquity": 40.0, "ice_table_m": 0.1},
    ]
    t = np.arange(-1000.0, 1.0, 100.0)
    o = np.full_like(t, 30.0)
    # A model whose ice sits twice too deep: real 10-20 cm is model 20-40 cm.
    out = ms.polygon_scale(rows, t, o, depth_m=(0.1, 0.2), model_bias=2.0)
    assert out["obliquity_range"] == pytest.approx([35.0, 37.5])
    assert out["model_bias"] == 2.0
