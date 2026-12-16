"""brainterrain.tiles (numpy port of eval_classifier.py's tiling and mask clean-up) and classify's input checks."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from brainterrain import classify, tiles


def test_tiles_match_view_as_windows() -> None:
    util = pytest.importorskip("skimage.util.shape")
    img = np.arange(10 * 13, dtype=np.float32).reshape(10, 13)
    t = tiles.extract_tiles(img, 4)
    ref = util.view_as_windows(img, 4, step=4)
    assert t.shape == (2 * 3, 4, 4)
    np.testing.assert_array_equal(t, ref.reshape(-1, 4, 4))


def test_mask_takes_argmax_and_drops_isolated_tiles_as_scipy_label_does() -> None:
    ndi = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    scores = rng.random((9, 11, 2)).astype(np.float32)
    mask = tiles.coral_mask(scores)
    ref = scores.argmax(axis=2) == 0
    groups, n = ndi.label(ref, structure=np.ones((3, 3)))
    for i in range(1, n + 1):
        if (groups == i).sum() < 2:
            ref[groups == i] = False
    np.testing.assert_array_equal(mask, ref)


def test_isolated_tile_on_the_edge_is_dropped_and_a_pair_is_kept() -> None:
    m = np.zeros((3, 3), bool)
    m[0, 0] = True
    m[2, 1] = m[2, 2] = True
    out = tiles.remove_isolated(m)
    assert not out[0, 0] and out[2, 1] and out[2, 2]


def test_coverage_is_the_share_of_tiles() -> None:
    m = np.zeros((4, 5), bool)
    m[1:3, 1:3] = True
    assert tiles.coverage(m) == pytest.approx(4 / 20)


def test_classify_checks_its_input_before_loading_a_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        classify.TileClassifier(tmp_path / "missing.onnx")


def test_valid_tiles_need_image_data_over_most_of_the_tile() -> None:
    img = np.full((8, 12), 100.0)
    img[:, :5] = 0  # no-data strip: tile 0 empty, tile 1 has 1 of 4 columns empty
    v = tiles.valid_tiles(img, 4, min_fraction=0.95)
    assert v.shape == (2, 3)
    assert not v[:, 0].any() and not v[:, 1].any() and v[:, 2].all()
    assert tiles.valid_tiles(img, 4, min_fraction=0.7)[:, 1].all()


def test_tile_mean_equals_a_loop_over_points() -> None:
    rng = np.random.default_rng(3)
    rows, cols = rng.uniform(-50, 1100, 500), rng.uniform(-50, 700, 500)
    vals = rng.normal(180, 2, 500)
    mean, count = tiles.tile_mean(rows, cols, vals, (3, 2), 512)
    for i in range(3):
        for j in range(2):
            sel = (rows >= i * 512) & (rows < (i + 1) * 512) & (cols >= j * 512) & (cols < (j + 1) * 512)
            assert count[i, j] == sel.sum()
            if sel.any():
                assert mean[i, j] == pytest.approx(vals[sel].mean())
            else:
                assert np.isnan(mean[i, j])


def test_tile_mean_ignores_nan_values() -> None:
    mean, count = tiles.tile_mean(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0, np.nan]), (1, 1), 10)
    assert count[0, 0] == 1 and mean[0, 0] == 1.0
