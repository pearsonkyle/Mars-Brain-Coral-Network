"""Tiling and mask clean-up of the brain coral classifier: a numpy port of eval_classifier.py.

The classifier scores non-overlapping square tiles of a HiRISE image reduced by two wavelet levels (``rlevel``
2, about 1 m per pixel). A tile is brain coral where column 0 of its scores is the larger (``argmax == 0``, as
eval_classifier.py; the browser's tiles.ts counts ties as background, which never happens with float scores).
Groups of one tile (8-connected) are dropped.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def extract_tiles(image: ArrayLike, size: int) -> np.ndarray:
    """Non-overlapping ``size`` x ``size`` tiles, row-major, as float32 of shape (n, size, size)."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError("image must be 2-D")
    if size < 1:
        raise ValueError("size must be positive")
    ny, nx = img.shape[0] // size, img.shape[1] // size
    t = img[: ny * size, : nx * size].reshape(ny, size, nx, size).swapaxes(1, 2)
    return np.ascontiguousarray(t.reshape(ny * nx, size, size))


def grid_shape(image_shape: tuple[int, int], size: int) -> tuple[int, int]:
    """Tiles down and across."""
    return image_shape[0] // size, image_shape[1] // size


def remove_isolated(mask: ArrayLike) -> np.ndarray:
    """Drop tiles with no 8-connected neighbour."""
    m = np.asarray(mask, dtype=bool)
    p = np.pad(m, 1)
    neighbours = sum(
        p[1 + dy : p.shape[0] - 1 + dy, 1 + dx : p.shape[1] - 1 + dx].astype(np.int8)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if dy or dx
    )
    return m & (neighbours > 0)


def coral_mask(scores: ArrayLike) -> np.ndarray:
    """Brain coral tiles from scores of shape (ny, nx, 2), isolated tiles removed."""
    s = np.asarray(scores)
    if s.ndim != 3 or s.shape[2] != 2:
        raise ValueError("scores must have shape (ny, nx, 2)")
    return remove_isolated(s.argmax(axis=2) == 0)


def coverage(mask: ArrayLike) -> float:
    """Share of tiles marked brain coral (the 'segmented share' of the results table is the U-Net's, in %)."""
    m = np.asarray(mask, dtype=bool)
    return float(m.mean()) if m.size else 0.0


def valid_tiles(
    image: ArrayLike, size: int, min_fraction: float = 0.95, threshold: float = 8
) -> np.ndarray:
    """Tiles that are mostly image data (values above ``threshold``), shape (ny, nx).

    HiRISE RDRs are a tilted strip inside a rectangle of no-data; tiles off the strip must not count as
    "the rest of the image" in an inside/outside comparison (the thermal thread's valid_tiles uses the same rule).
    """
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be in (0, 1]")
    t = extract_tiles(image, size)
    ny, nx = grid_shape(np.asarray(image).shape, size)
    return ((t > threshold).mean(axis=(1, 2)) >= min_fraction).reshape(ny, nx)


def tile_mean(
    rows: ArrayLike,
    cols: ArrayLike,
    values: ArrayLike,
    shape: tuple[int, int],
    tile_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of point values per tile, and the number of points, on a grid of ``shape`` tiles.

    ``rows`` and ``cols`` are full-resolution pixel positions (for example THEMIS pixels placed on a HiRISE
    image); points outside the grid and NaN values are left out. Tiles with no point are NaN.
    """
    if tile_px <= 0:
        raise ValueError("tile_px must be positive")
    r, c, v = (np.asarray(a, dtype=float).ravel() for a in (rows, cols, values))
    if not (r.shape == c.shape == v.shape):
        raise ValueError("rows, cols and values must have the same length")
    ti, tj = np.floor(r / tile_px).astype(int), np.floor(c / tile_px).astype(int)
    ok = (ti >= 0) & (ti < shape[0]) & (tj >= 0) & (tj < shape[1]) & np.isfinite(v)
    flat = ti[ok] * shape[1] + tj[ok]
    n = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
    s = np.bincount(flat, weights=v[ok], minlength=shape[0] * shape[1]).reshape(shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return mean, n
