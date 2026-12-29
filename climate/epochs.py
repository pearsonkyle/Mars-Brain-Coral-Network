"""Approximate time-weighting of model results over obliquity epochs.

Laskar et al. (2004) show Mars' obliquity oscillating with a ~120 kyr period
around a mean of ~25 deg (amplitude ~10 deg) for the last ~4 Myr, and around
~35 deg before ~5 Myr ago.  Without the solution file we approximate each
epoch as a pure sinusoid, whose time-at-value distribution is the arcsine law.
This is an approximation; swap in the La2004 series when it is available.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

EPOCHS: dict[str, tuple[float, float]] = {
    "last 4 Myr (mean 25 deg, +/-10)": (25.0, 10.0),
    "5-20 Myr ago (mean 35 deg, +/-10)": (35.0, 10.0),
}


def arcsine_weights(obliquity: NDArray[np.float64], mean: float, amplitude: float) -> NDArray[np.float64]:
    """Fraction of time a sinusoid spends nearest each sampled obliquity."""
    obl = np.asarray(obliquity, dtype=float)
    if amplitude <= 0:
        raise ValueError("amplitude must be positive")
    order = np.argsort(obl)
    s = obl[order]
    edges = np.concatenate([[-np.inf], 0.5 * (s[1:] + s[:-1]), [np.inf]])
    lo, hi = mean - amplitude, mean + amplitude
    e = np.clip(edges, lo, hi)
    cdf = 0.5 + np.arcsin((e - mean) / amplitude) / np.pi
    w_sorted = np.diff(cdf)
    w = np.empty_like(w_sorted)
    w[order] = w_sorted
    return w / w.sum()


def epoch_average(values: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weighted average over the leading (obliquity) axis."""
    return np.tensordot(weights, values, axes=(0, 0))
