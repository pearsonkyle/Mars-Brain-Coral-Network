"""Do two instruments agree, image by image?

Each instrument gives one number per image: brain coral minus the rest of that image (brightness, a band depth, a
night temperature). The instruments differ in units, pixel size and season, so the test is of ranks: do the images
where one sees more also show more in the other, and do the two agree on the sign? numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

MIN_PAIRS = 6


@dataclass(frozen=True)
class Agreement:
    n: int  # images both instruments measured
    rho: float  # Spearman's rank correlation
    p: float  # two-sided, by shuffling one side
    same_sign: int  # images where both differences have the same sign


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank."""
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inverse, ranks) / counts)[inverse]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def agreement(a: ArrayLike, b: ArrayLike, shuffles: int = 5000, seed: int = 0) -> Agreement:
    """Rank agreement of two per-image series over the images both have (NaN: not measured)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("the two series must be one-dimensional and the same length")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = int(ok.sum())
    same = int((np.sign(a) == np.sign(b)).sum())
    if n < MIN_PAIRS or np.ptp(a) == 0 or np.ptp(b) == 0:
        return Agreement(n, float("nan"), float("nan"), same)
    ra, rb = _ranks(a), _ranks(b)
    rho = _corr(ra, rb)
    rng = np.random.default_rng(seed)
    ca = ra - ra.mean()
    shuffled = np.array([ca @ rng.permutation(rb) for _ in range(shuffles)])
    limit = abs(ca @ (rb - rb.mean())) - 1e-9
    centred = shuffled - ca.sum() * rb.mean()
    p = float((1 + (np.abs(centred) >= limit).sum()) / (shuffles + 1))
    return Agreement(n, rho, p, same)


def pairs(columns: dict[str, ArrayLike], which: list[tuple[str, str]]) -> list[dict[str, float | str]]:
    """``agreement`` for each named pair of columns (all in the same image order)."""
    out: list[dict[str, float | str]] = []
    for a, b in which:
        got = agreement(columns[a], columns[b])
        out.append({"a": a, "b": b, "n": got.n, "rho": got.rho, "p": got.p, "same_sign": got.same_sign})
    return out
