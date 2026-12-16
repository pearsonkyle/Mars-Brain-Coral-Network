"""Tests for export_classifier_onnx: the ONNX model must match Keras."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from export_classifier_onnx import ModelSpec

WEIGHTS = ROOT / "models" / "mobilenet_128_spatial_2_1.weights.h5"


def test_spec_from_weights_name() -> None:
    spec = ModelSpec.from_weights("models/mobilenet_128_spatial_2_1.weights.h5")
    assert spec == ModelSpec("mobilenet", 128, "spatial", 2)


@pytest.mark.parametrize(
    "name", ["mobilenet_128_dct_2_1.h5", "unet_512.h5", "foo_128_spatial_2.h5"]
)
def test_spec_rejects_unsupported(name: str) -> None:
    with pytest.raises(ValueError):
        ModelSpec.from_weights(name)


def _weights_available() -> bool:
    # Git LFS pointers are ~130 bytes; real weights are megabytes.
    return WEIGHTS.exists() and WEIGHTS.stat().st_size > 10_000


@pytest.mark.skipif(
    not _weights_available(), reason="run `git lfs pull` for the weights"
)
def test_export_matches_keras(tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    pytest.importorskip("tf2onnx")
    ort = pytest.importorskip("onnxruntime")
    from export_classifier_onnx import build_model, export

    out = tmp_path / "model.onnx"
    meta = export(WEIGHTS, out)
    assert meta["max_abs_diff_vs_keras"] < 1e-4
    assert json.loads(out.with_suffix(".json").read_text())["size"] == 128

    model, _ = build_model(WEIGHTS)
    rng = np.random.default_rng(1)
    tiles = rng.normal(500, 80, (4, 128, 128)).astype(np.float32)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(
        session.run(None, {"tiles": tiles})[0],
        model.predict(tiles, verbose=0),
        atol=1e-4,
    )
