"""Per-image overlays on the classifier's tile grid, in the format the map's image panel reads.

One folder per dataset under site/public/data/: ``index.json`` plus an 8-bit PNG per image and parameter, where
``value = lo + byte / 254 * (hi - lo)`` and 255 is no data. ``sub`` says into how many parts a side of each mask
tile is split (1: one overlay pixel per tile).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def value_range(grids: list[np.ndarray]) -> tuple[float, float]:
    """1st and 99th percentiles over all images: one range per parameter, so images can be compared."""
    v = np.concatenate([g[np.isfinite(g)].ravel() for g in grids]) if grids else np.array([])
    if v.size < 2:
        raise ValueError("no finite values to set a range from")
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        hi = lo + 1e-6
    return float(f"{lo:.4g}"), float(f"{hi:.4g}")


def to_bytes(grid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    b = np.clip(np.rint((np.asarray(grid, float) - lo) / (hi - lo) * 254), 0, 254)
    return np.where(np.isfinite(grid), b, 255).astype(np.uint8)


def write(folder: Path, meta: dict[str, Any], labels: dict[str, str], images: dict[str, dict[str, Any]], sub: int = 1) -> dict:
    """Write the PNGs and index. ``images[obs]`` holds ``grids`` (parameter: 2-D array) and any other facts."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("[EP]SP_*.png"):
        old.unlink()
    ranges = {p: value_range([im["grids"][p] for im in images.values() if p in im["grids"]]) for p in labels}
    index: dict[str, Any] = {
        **meta, "sub": sub,
        "encoding": "8-bit grey PNG: value = lo + byte / 254 * (hi - lo) for bytes 0-254 (clipped); 255 = no data",
        "params": {p: {"label": labels[p], "lo": ranges[p][0], "hi": ranges[p][1]} for p in labels},
        "images": {},
    }
    for obs, im in sorted(images.items()):
        files = {}
        for p, g in im["grids"].items():
            files[p] = f"{obs}_{p}.png"
            Image.fromarray(to_bytes(g, *ranges[p]), mode="L").save(folder / files[p])
        first = next(iter(im["grids"].values()))
        index["images"][obs] = {**{k: v for k, v in im.items() if k != "grids"}, "shape": list(first.shape), "files": files}
    (folder / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return index
