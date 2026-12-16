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
