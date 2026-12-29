"""Run the brain coral tile classifier (the site's ONNX export) on an image: ``pip install "brainterrain[classify]"``.

The model takes raw HiRISE DN values (its own LayerNormalization scales them), tiles of 128 x 128 at rlevel 2,
and returns sigmoid scores (brain coral, background). The ONNX file and its JSON settings ship with the site:
``site/public/models/mobilenet_128_spatial_2.onnx`` (and on GitHub Pages under ``models/``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from brainterrain import tiles


class TileClassifier:
    """An ONNX tile classifier and its settings (size, rlevel), loaded once."""

    def __init__(self, model: str | Path) -> None:
        path = Path(model)
        if not path.exists():
            raise FileNotFoundError(
                f"{path}: no such model (site/public/models/ holds the published one)"
            )
        info = path.with_suffix(".json")
        self.info: dict[str, Any] = (
            json.loads(info.read_text())
            if info.exists()
            else {"size": 128, "rlevel": 2}
        )
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                'the classifier needs onnxruntime: pip install "brainterrain[classify]"'
            ) from e
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    @property
    def size(self) -> int:
        return int(self.info["size"])

    @property
    def rlevel(self) -> int:
        return int(self.info["rlevel"])

    def scores(self, image: ArrayLike, batch: int = 64) -> np.ndarray:
        """Scores of every tile, shape (ny, nx, 2), for an image already at the model's rlevel."""
        img = np.asarray(image)
        ny, nx = tiles.grid_shape(img.shape, self.size)
        x = tiles.extract_tiles(img, self.size)
        out = np.empty((len(x), 2), np.float32)
        for i in range(0, len(x), batch):
            out[i : i + batch] = self._session.run(
                None, {self._input: x[i : i + batch]}
            )[0]
        return out.reshape(ny, nx, 2)

    def mask(self, image: ArrayLike) -> np.ndarray:
        """Brain coral tiles, isolated tiles removed."""
        return tiles.coral_mask(self.scores(image))
