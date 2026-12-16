"""Tests for site/scripts/rock_patches.py: per-scene rock measures and patches placed at random."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "site" / "scripts"))

import rock_patches as rp


def cells(seed: int = 2) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """A 30 x 30 grid, brain coral in a 6 x 6 block holding half the rocks per cell of the rest."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((30, 30), dtype=bool)
    mask[4:10, 4:10] = True
    valid = np.ones((30, 30), dtype=bool)
    n = rng.poisson(np.where(mask, 200, 400)).astype(float)
    sums = {"n": n, "n_dtm": n, "highs": n * np.where(mask, 0.6, 0.5), "aspect": n * 0.9}
    return mask, valid, sums


def test_measures_inside_and_outside() -> None:
    mask, valid, sums = cells()
    inside = rp.measures(sums, mask & valid, cell_km2=0.01)
    outside = rp.measures(sums, ~mask & valid, cell_km2=0.01)
    assert inside["rock_density_per_km2"] == pytest.approx(20000, rel=0.03)
    assert outside["rock_density_per_km2"] == pytest.approx(40000, rel=0.03)
    assert inside["share_above_local_surface"] == pytest.approx(0.6)
    assert outside["shadow_aspect"] == pytest.approx(0.9)


def test_random_patches_keep_the_shape_and_stay_outside() -> None:
    mask, valid, _ = cells()
    rng = np.random.default_rng(0)
    patches = [rp.random_patch(mask, valid, rng) for _ in range(50)]
    for patch in patches:
        assert not (patch & mask).any()
        assert patch.sum() >= 0.5 * mask.sum()
    assert len({patch.tobytes() for patch in patches}) > 10


def test_random_patches_on_even_ground_match_the_outside() -> None:
    mask, valid, sums = cells()
    rows = rp.scene_rows("s", mask, valid, sums, cell_km2=0.01, draws=100, seed=1)
    density = next(r for r in rows if r["factor"] == "rock_density_per_km2")
    assert density["random"] == pytest.approx(density["outside"], rel=0.03)
    assert density["random_lo"] < density["random"] < density["random_hi"]
    # The brain coral block lies far outside what a patch gives by chance.
    assert density["inside"] < density["random_lo"]
    assert density["n_inside"] == pytest.approx(36 * 200, rel=0.05)


def test_no_room_for_a_patch_is_reported() -> None:
    mask = np.ones((4, 4), dtype=bool)
    with pytest.raises(ValueError, match="no room"):
        rp.random_patch(mask, np.ones((4, 4), dtype=bool), np.random.default_rng(0), tries=50)


def test_a_borrowed_mask_is_cut_or_padded_to_the_grid() -> None:
    mask = np.zeros((6, 4), dtype=bool)
    mask[1:5, 1:3] = True
    wide = rp.fit_mask(mask, (8, 8))
    assert wide.shape == (8, 8) and wide.sum() == mask.sum()
    small = rp.fit_mask(mask, (3, 3))
    assert small.shape == (3, 3) and small.sum() == 6  # the middle rows, columns from the left


def test_a_stand_in_is_placed_on_imaged_ground() -> None:
    mask, _, _ = cells()
    valid = np.ones((30, 30), dtype=bool)
    valid[:, :5] = False
    stand_in = rp.random_patch(mask, valid, np.random.default_rng(3), avoid=np.zeros((30, 30), dtype=bool))
    assert stand_in.sum() >= 0.5 * mask.sum()
    assert not (stand_in & ~valid).any()


def test_nearest_scene_by_image_area() -> None:
    catalog = {"a": {"image_shape": [100, 100], "scale_m": 1.0}, "b": {"image_shape": [300, 100], "scale_m": 1.0}}
    assert rp.nearest_by_area({"image_shape": [250, 100], "scale_m": 1.0}, catalog) == "b"
    with pytest.raises(ValueError, match="no brain coral scene"):
        rp.nearest_by_area({"image_shape": [1, 1], "scale_m": 1.0}, {})
