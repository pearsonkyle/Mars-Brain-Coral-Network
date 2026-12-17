"""Where to measure: blocks of classifier tiles that are brain coral throughout.

The classifier mask (``eval_classifier.py``, the site's ``masks/<id>.png``) has one pixel per
128 x 128 tile of the image reduced by two wavelet levels, so one mask pixel is 512 x 512
full-resolution pixels. A window is a ``block`` x ``block`` square of mask pixels that are all
brain coral; windows are spread over the detection by farthest-point sampling.

numpy only.
"""

from __future__ import annotations

import numpy as np

TILE_FULL_PX = 512  # one mask pixel: 128 px at reduce 2


def candidate_blocks(mask: np.ndarray, block: int = 2) -> np.ndarray:
    """(row, col) of the top-left mask pixel of every block x block square that is all brain coral."""
    m = np.asarray(mask) > 0
    if m.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape {m.shape}")
    if block < 1:
        raise ValueError("block must be at least 1")
    h, w = m.shape
    if h < block or w < block:
        return np.empty((0, 2), dtype=int)
    ok = np.ones((h - block + 1, w - block + 1), dtype=bool)
    for dr in range(block):
        for dc in range(block):
            ok &= m[dr : h - block + 1 + dr, dc : w - block + 1 + dc]
    return np.argwhere(ok)


def outside_blocks(mask: np.ndarray, block: int = 2, max_dist: int = 8) -> np.ndarray:
    """Blocks with no brain coral tile, within ``max_dist`` tiles of one: the ground beside it."""
    m = np.asarray(mask) > 0
    clear = candidate_blocks(~m, block)
    if not len(clear) or not m.any():
        return np.empty((0, 2), dtype=int)
    # Chebyshev distance from every tile to the nearest brain coral tile (grow the mask one ring at a time).
    near = m.copy()
    dist = np.where(m, 0, max_dist + 1)
    for d in range(1, max_dist + 1):
        grown = near.copy()
        grown[1:, :] |= near[:-1, :]
        grown[:-1, :] |= near[1:, :]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        grown[1:, 1:] |= near[:-1, :-1]
        grown[1:, :-1] |= near[:-1, 1:]
        grown[:-1, 1:] |= near[1:, :-1]
        grown[:-1, :-1] |= near[1:, 1:]
        dist[grown & ~near] = d
        near = grown
    keep = [dist[r : r + block, c : c + block].min() <= max_dist for r, c in clear]
    return clear[np.array(keep, dtype=bool)]


def spread(
    points: np.ndarray, count: int, block: int, seed: int = 0
) -> list[tuple[int, int]]:
    """Up to ``count`` blocks that do not overlap, chosen farthest-first from a random start."""
    pts = np.asarray(points, dtype=int).reshape(-1, 2)
    if not len(pts) or count < 1:
        return []
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(pts)))]
    dist = np.full(len(pts), np.inf)
    while len(chosen) < count:
        last = pts[chosen[-1]]
        dist = np.minimum(dist, np.hypot(*(pts - last).T))
        # Blocks closer than one block in both directions overlap.
        overlap = np.all(
            np.abs(pts[:, None, :] - pts[chosen][None, :, :]) < block, axis=2
        ).any(axis=1)
        cand = np.where(overlap, -1.0, dist)
        best = int(np.argmax(cand))
        if cand[best] < 0:
            break
        chosen.append(best)
    return [(int(pts[i][0]), int(pts[i][1])) for i in chosen]


def full_res_region(tile_rc: tuple[int, int], block: int) -> tuple[int, int, int, int]:
    """(row0, col0, row1, col1) in full-resolution pixels of a block whose top-left mask pixel is tile_rc."""
    r, c = tile_rc
    return (
        r * TILE_FULL_PX,
        c * TILE_FULL_PX,
        (r + block) * TILE_FULL_PX,
        (c + block) * TILE_FULL_PX,
    )
