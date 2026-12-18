"""Thin dark lines in an image: is there a crack net finer than the pattern a DTM resolves?

Thermal contraction cracks show in HiRISE images as dark lines a few decimetres to a metre wide (the
troughs over the cracks at the Phoenix landing site). This module finds such lines at full resolution and
says whether they join into a net. A line is a Hessian valley: across it the brightness curves up strongly,
along it hardly at all (``strength = sigma^2 * (l1 - |l2|)``, the larger eigenvalue less the smaller's size, so
round dark spots such as boulder shadows score little). The strongest of a few small scales is kept,
thresholded with hysteresis against the image's own robust scatter, thinned to one-pixel lines and pruned.

What the lines say:

* ``spacing_m``: twice the area over the line length. A net of cells of spacing L (square or hexagonal)
  has 2/L metres of line per square metre, so a crack net returns its own spacing.
* ``ends_per_junction`` and ``junctions_per_cell``: a closed net has almost no free ends and about two
  three-way junctions per hexagonal cell (2.3 per spacing squared); scattered segments have ends.
* ``sun_alignment``: the mean of cos 2(across-line direction - sun direction). Shading makes lines where the
  slope turns away from the light, so they run across the illumination (index near 1); cracks do not care
  where the sun is (index near 0). An index above about 0.3 says the lines are mostly shading.

numpy only: no plotting, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .cells import _check, _detrend
from .junctions import JunctionStats, junction_stats, prune, thin

SCALES_M = (
    0.25,
    0.375,
    0.5,
    0.75,
)  # Gaussian sigmas of the Hessian: lines about 0.5 to 2 m wide
HIGH_SIGMA = (
    4.0  # seed threshold, robust standard deviations of the strength above its median
)
LOW_SIGMA = (
    2.0  # hysteresis: a seed's line continues while the strength stays above this
)
MIN_LINE_M = 2.0  # spurs and isolated pieces shorter than this go
ARM_M = 2.0  # a junction's arms are followed this far


@dataclass(frozen=True)
class LineResult(JunctionStats):
    pixel_m: float = float("nan")
    line_px: int = 0  # skeleton pixels inside the margin
    sun_alignment: float = float("nan")
    line_fraction: float = float(
        "nan"
    )  # share of the searched area on a line before thinning

    @property
    def line_m_per_m2(self) -> float:
        return (
            self.line_px * self.pixel_m / (self.area_px * self.pixel_m**2)
            if self.area_px
            else float("nan")
        )

    @property
    def spacing_m(self) -> float:
        """Net spacing a line density implies (2 / density); inf with no lines."""
        d = self.line_m_per_m2
        return 2 / d if d > 0 else float("inf")

    @property
    def junctions_per_cell(self) -> float:
        """Junctions per spacing squared: 2.31 for a hexagonal net, 1 for a square one."""
        if not math.isfinite(self.spacing_m) or not self.area_px:
            return float("nan")
        cells = self.area_px * self.pixel_m**2 / self.spacing_m**2
        return self.junctions / cells


def _gauss_hessian(
    a: np.ndarray, sigma_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Second derivatives of ``a`` smoothed by a Gaussian (FFT; the patch is taken as periodic)."""
    n0, n1 = a.shape
    k0 = 2 * np.pi * np.fft.fftfreq(n0)[:, None]
    k1 = 2 * np.pi * np.fft.fftfreq(n1)[None, :]
    g = np.exp(-0.5 * sigma_px**2 * (k0**2 + k1**2))
    f = np.fft.fft2(a) * g
    return (
        np.fft.ifft2(-(k0**2) * f).real,
        np.fft.ifft2(-(k1**2) * f).real,
        np.fft.ifft2(-k0 * k1 * f).real,
    )


def valley_strength(
    img: np.ndarray, pixel_m: float, scales_m: tuple[float, ...] = SCALES_M
) -> tuple[np.ndarray, np.ndarray]:
    """Dark-line strength (largest over scales) and the across-line direction (radians, row-column frame).

    The direction is the angle of the across-line unit vector (d_row, d_col) as ``atan2(d_row, d_col)``.
    """
    a = _detrend(_check(img, pixel_m))
    best = np.zeros_like(a)
    theta = np.zeros_like(a)
    for s_m in scales_m:
        s = s_m / pixel_m
        if s < 0.7:
            continue
        hrr, hcc, hrc = _gauss_hessian(a, s)
        half_tr, root = (hrr + hcc) / 2, np.sqrt(((hrr - hcc) / 2) ** 2 + hrc**2)
        l1, l2 = half_tr + root, half_tr - root
        st = s**2 * np.clip(l1 - np.abs(l2), 0, None)
        # eigenvector of l1: (hrc, l1 - hrr) in (row, col), or (l1 - hcc, hrc)
        th = np.arctan2(l1 - hcc, hrc)
        upd = st > best
        best[upd], theta[upd] = st[upd], th[upd]
    return best, theta


def _dilate8(m: np.ndarray) -> np.ndarray:
    p = np.pad(m, 1)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= p[1 + dy : 1 + dy + m.shape[0], 1 + dx : 1 + dx + m.shape[1]]
    return out


def hysteresis(
    strong: np.ndarray, weak: np.ndarray, max_iter: int = 4000
) -> np.ndarray:
    """Pixels of ``weak`` 8-connected to a pixel of ``strong`` (geodesic dilation)."""
    cur = strong & weak
    for _ in range(max_iter):
        nxt = _dilate8(cur) & weak
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur


def robust_sigma(x: np.ndarray) -> tuple[float, float]:
    med = float(np.median(x))
    return med, 1.4826 * float(np.median(np.abs(x - med)))


def lines(
    img: np.ndarray,
    pixel_m: float,
    sun_azimuth_deg: float | None = None,
    high_sigma: float = HIGH_SIGMA,
    low_sigma: float = LOW_SIGMA,
    min_line_m: float = MIN_LINE_M,
    arm_m: float = ARM_M,
    scales_m: tuple[float, ...] = SCALES_M,
) -> tuple[LineResult, np.ndarray]:
    """Thin dark lines of a square image and their net statistics; also the pruned one-pixel skeleton.

    ``sun_azimuth_deg``: direction toward the sun in the image, clockwise from the column axis (+x, to the
    right) as HiRISE's SUB_SOLAR_AZIMUTH gives it; None leaves ``sun_alignment`` as nan.
    """
    if not (0 < low_sigma <= high_sigma):
        raise ValueError("thresholds must satisfy 0 < low_sigma <= high_sigma")
    if not (min_line_m > 0 and arm_m > 0):
        raise ValueError("min_line_m and arm_m must be positive")
    a = _check(img, pixel_m)
    if not np.ptp(a) > 0:
        raise ValueError("image is flat: no lines to find")
    s, th = valley_strength(a, pixel_m, scales_m)
    margin = max(4, round(arm_m / pixel_m))
    inner = np.zeros(a.shape, bool)
    inner[margin:-margin, margin:-margin] = True
    med, sig = robust_sigma(s[inner])
    if sig <= 0:
        raise ValueError(
            "image has no texture: robust scatter of the line strength is zero"
        )
    mask = hysteresis(s > med + high_sigma * sig, s > med + low_sigma * sig)
    sk = prune(thin(mask), max(1, round(min_line_m / 2 / pixel_m)))
    st = junction_stats(sk, max(4, round(arm_m / pixel_m)), margin=margin)
    on = sk & inner
    align = float("nan")
    if sun_azimuth_deg is not None and on.any():
        az = math.radians(sun_azimuth_deg)
        sun = math.atan2(
            math.sin(az), math.cos(az)
        )  # (row, col) frame: clockwise from +col
        align = float(np.mean(np.cos(2 * (th[on] - sun))))
    res = LineResult(
        **st.__dict__,
        pixel_m=float(pixel_m),
        line_px=int(on.sum()),
        sun_alignment=align,
        line_fraction=float(mask[inner].mean()),
    )
    return res, sk
