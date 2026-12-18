"""The dominant wavelength of a brain coral patch, from its 2D Fourier spectrum.

Brain coral is a labyrinth of ridges and troughs. Its power spectrum has a ring at the wavenumber
of the ridge spacing on top of the red-noise spectrum of the rest of the surface. This module
radially averages the power spectrum, fits the background as a power law plus a white floor with
the ring left out (every octave weighted the same, as Perron et al. 2008 do with log-spaced bins),
and takes the wavelength where the power stands highest above that background (the peak of the
normalised spectrum). The peak of the power minus the background is kept as a second number,
``excess_wavelength_m``: when a window holds two scales it follows the coarser one, and on 22
hand-measured HiRISE windows it read about 24% long against 7% short for the normalised peak
(docs/CELLSIZE.md).

What the number means:

* ``wavelength_m`` is the dominant ridge-to-ridge spacing (one ridge plus one trough). For
  stripes and labyrinths it is the cell width a person would measure across a cell.
* For hexagonally packed cells the dominant Fourier wavelength is the row spacing, sqrt(3)/2 of
  the centre-to-centre spacing; ``cell_spacing_hex_m`` gives that conversion.
* An image of relief under oblique light is close to the slope of the relief, which multiplies
  the spectrum by k^2. That moves the peak of a ring of relative width w by about 2 w^2 toward
  short wavelengths (3% for w = 0.12); tests/test_cellsize.py measures it on shaded labyrinths.

numpy only: no plotting, no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# First maximum of J0 after the origin: the radially averaged autocorrelation of a ring at k0
# (or of a plane wave averaged over directions) peaks again at r = J0_FIRST_MAX / (2 pi k0).
J0_FIRST_MAX = 7.015586669815619

MIN_SIZE = 64


@dataclass(frozen=True)
class WavelengthResult:
    """One patch's dominant wavelength and how clear the ring is."""

    wavelength_m: (
        float  # 1 / peak wavenumber of the power over the background (nan when no ring)
    )
    excess_wavelength_m: float  # 1 / peak wavenumber of the power minus the background (nan when no ring)
    peak_k: float  # cycles per metre
    peak_ratio: float  # power at the peak over the fitted background (1 = no excess)
    significance: float  # peak of the smoothed log residual over its robust scatter
    width_rel: (
        float  # half width at half maximum of the excess, over the peak wavenumber
    )
    anisotropy: (
        float  # 0 for a labyrinth with no preferred direction, 1 for parallel stripes
    )
    orientation_deg: (
        float  # azimuth of the dominant wave vector, clockwise from north, mod 180
    )
    significant: bool

    @property
    def cell_spacing_hex_m(self) -> float:
        """Centre-to-centre spacing if the cells are hexagonally packed."""
        return self.wavelength_m * 2.0 / math.sqrt(3.0)


def _check(img: np.ndarray, pixel_m: float) -> np.ndarray:
    if not (
        isinstance(pixel_m, (int, float)) and math.isfinite(pixel_m) and pixel_m > 0
    ):
        raise ValueError(
            f"pixel size must be a positive number of metres, got {pixel_m!r}"
        )
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"patch must be a square 2D array, got shape {a.shape}")
    if a.shape[0] < MIN_SIZE:
        raise ValueError(
            f"patch is too small: {a.shape[0]} px, need at least {MIN_SIZE}"
        )
    if not np.all(np.isfinite(a)):
        raise ValueError(
            "patch must be finite everywhere (mask no-data before measuring)"
        )
    return a


def bin_patch(a: np.ndarray, factor: int) -> np.ndarray:
    """Mean of each factor x factor block: the same ground at a coarser pixel scale."""
    if factor == 1:
        return a
    if factor < 1 or a.shape[0] % factor or a.shape[1] % factor:
        raise ValueError(
            f"factor {factor} must be 1 or more and divide the patch {a.shape}"
        )
    h, w = a.shape
    return a.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def _detrend(a: np.ndarray) -> np.ndarray:
    """Remove the best-fitting plane (illumination and albedo gradients across the patch)."""
    n = a.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    design = np.stack([np.ones(n * n), x.ravel(), y.ravel()], axis=1)
    coef, *_ = np.linalg.lstsq(design, a.ravel(), rcond=None)
    return a - (design @ coef).reshape(n, n)


def _power2d(
    img: np.ndarray, pixel_m: float, window: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = _detrend(_check(img, pixel_m))
    n = a.shape[0]
    if window:
        h = np.hanning(n)
        w2 = np.outer(h, h)
        a = a * w2 / math.sqrt(np.mean(w2**2))
    power = np.abs(np.fft.fft2(a)) ** 2
    k = np.fft.fftfreq(n, pixel_m)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    return power, kx, ky


def radial_spectrum(
    img: np.ndarray, pixel_m: float, window: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radially averaged power spectrum: wavenumbers (cycles/m), mean power, pixels per bin.

    Bins are one fundamental (1 / patch size) wide and run from the first non-zero bin to Nyquist.
    """
    power, kx, ky = _power2d(img, pixel_m, window)
    n = power.shape[0]
    dk = 1.0 / (n * pixel_m)
    idx = np.rint(np.hypot(kx, ky) / dk).astype(int).ravel()
    nbins = n // 2
    sel = (idx >= 1) & (idx <= nbins)
    counts = np.bincount(idx[sel], minlength=nbins + 1)[1:]
    sums = np.bincount(idx[sel], weights=power.ravel()[sel], minlength=nbins + 1)[1:]
    k = np.arange(1, nbins + 1) * dk
    return k, sums / np.maximum(counts, 1), counts


def _smooth3(v: np.ndarray) -> np.ndarray:
    out = v.copy()
    out[1:-1] = (v[:-2] + v[1:-1] + v[2:]) / 3.0
    return out


def _fit_floor_law(k: np.ndarray, p: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Best A k^-beta + C (A, C >= 0) in relative error over the bins in ``use``.

    Bins are weighted by 1/k, so every octave counts the same (as a fit in log-spaced bins
    would, Perron et al. 2008); otherwise the many bins near Nyquist decide the fit.
    """
    best, best_cost = None, np.inf
    wt = np.sqrt(1.0 / k[use])[:, None]
    for beta in np.arange(0.0, 6.01, 0.05):
        design = (
            wt * np.stack([k[use] ** -beta, np.ones(use.sum())], axis=1) / p[use, None]
        )
        target = wt[:, 0]
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        if coef[1] < 0:
            coef = np.array(
                [
                    max(
                        np.dot(design[:, 0], target)
                        / np.dot(design[:, 0], design[:, 0]),
                        0.0,
                    ),
                    0.0,
                ]
            )
        if coef[0] < 0:
            coef = np.array(
                [
                    0.0,
                    max(
                        np.dot(design[:, 1], target)
                        / np.dot(design[:, 1], design[:, 1]),
                        0.0,
                    ),
                ]
            )
        cost = float(np.sum((design @ coef - target) ** 2))
        if cost < best_cost:
            best, best_cost = coef[0] * k**-beta + coef[1], cost
    assert best is not None
    return np.maximum(best, np.finfo(float).tiny)


def _background(
    k: np.ndarray, p: np.ndarray, sigma: np.ndarray, iterations: int = 15
) -> np.ndarray:
    """Power law plus a white floor, fitted with the bins above it (the ring) left out.

    The floor stands for pixel noise; without it the knee where red noise meets the floor
    reads as a ring. ``sigma`` is each bin's expected scatter in log power.
    """
    use = np.ones_like(k, dtype=bool)
    bg = _fit_floor_law(k, p, use)
    for _ in range(iterations):
        resid = np.log(p) - np.log(bg)
        # Real surfaces scatter more than a Gaussian field: take the larger of the two scatters.
        mad = 1.4826 * float(np.median(np.abs(resid[use] - np.median(resid[use]))))
        new = resid < 3.0 * np.maximum(sigma, mad)
        if new.sum() < 8 or np.array_equal(new, use):
            break
        use = new
        bg = _fit_floor_law(k, p, use)
    return bg


# Scatter of log power in one radial bin of a Hann-windowed Gaussian field is about
# LOG_SCATTER / sqrt(pixels in the bin) (measured on white noise; 1.0 would be independent pixels).
LOG_SCATTER = 1.87


def measure_wavelength(
    img: np.ndarray,
    pixel_m: float,
    lam_min: float = 2.0,
    lam_max: float = 40.0,
    min_significance: float = 6.0,
    min_ratio: float = 2.0,
) -> WavelengthResult:
    """Dominant wavelength of a square patch with pixels of ``pixel_m`` metres.

    The search runs over wavelengths ``lam_min`` to ``lam_max`` (metres). A ring counts as
    significant when the 3-bin smoothed log residual over the background is at least
    ``min_significance`` times its robust scatter and the power there is at least ``min_ratio``
    times the background.
    """
    if not (0 < lam_min < lam_max):
        raise ValueError(
            f"wavelength range must satisfy 0 < lam_min < lam_max, got {lam_min}, {lam_max}"
        )
    k, p, counts = radial_spectrum(img, pixel_m)
    n = len(k) * 2
    # Fit from 2 fundamentals to 80% of Nyquist: the lowest bins hold the window's leakage and
    # the highest the compression's smoothing.
    fit = (k >= 2.0 / (n * pixel_m)) & (k <= 0.8 / (2 * pixel_m)) & (p > 0)
    sig_bin = LOG_SCATTER / np.sqrt(np.maximum(counts[fit], 1))
    bg_lin = _background(k[fit], p[fit], sig_bin)
    bg = np.log(bg_lin)
    logp = np.log(p[fit])
    resid = _smooth3(logp - bg)
    kf = k[fit]
    search = (kf >= 1.0 / lam_max) & (kf <= 1.0 / lam_min)
    nan = float("nan")
    if search.sum() < 3:
        raise ValueError(
            "wavelength range holds fewer than 3 frequency bins for this patch"
        )
    i_search = np.flatnonzero(search)
    i_peak = int(i_search[np.argmax(resid[search])])
    significance = float(resid[i_peak] / (sig_bin[i_peak] / math.sqrt(3.0)))
    k_white = _parabola_peak(kf, resid, i_peak)
    ratio = float(math.exp(resid[i_peak]))

    # Excess power over the background, and its peak refined with a parabola in log k.
    excess = _smooth3(p[fit] - np.exp(bg))
    j = int(i_search[np.argmax(excess[search])])
    peak_k = _parabola_peak(kf, np.log(np.maximum(excess, np.finfo(float).tiny)), j)
    half = excess[j] / 2.0
    lo, hi = j, j
    while lo > 0 and excess[lo - 1] > half:
        lo -= 1
    while hi < len(kf) - 1 and excess[hi + 1] > half:
        hi += 1
    width_rel = float((kf[hi] - kf[lo]) / 2.0 / peak_k)

    anisotropy, orientation = _orientation(img, pixel_m, k_white, max(width_rel, 0.1))
    significant = significance >= min_significance and ratio >= min_ratio
    return WavelengthResult(
        wavelength_m=1.0 / k_white if significant else nan,
        excess_wavelength_m=1.0 / peak_k if significant else nan,
        peak_k=k_white,
        peak_ratio=ratio,
        significance=significance,
        width_rel=width_rel,
        anisotropy=anisotropy,
        orientation_deg=orientation,
        significant=significant,
    )


def _parabola_peak(k: np.ndarray, y: np.ndarray, j: int) -> float:
    """Wavenumber of the vertex of a parabola in log k through bins j-1, j, j+1 (bin j if none)."""
    if not 0 < j < len(k) - 1:
        return float(k[j])
    x0, x1, x2 = np.log(k[j - 1 : j + 2])
    y0, y1, y2 = y[j - 1 : j + 2]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
    if a >= 0:
        return float(k[j])
    return float(np.clip(math.exp(-b / (2 * a)), k[j - 1], k[j + 1]))


def _orientation(
    img: np.ndarray, pixel_m: float, k0: float, width_rel: float
) -> tuple[float, float]:
    """Second angular moment of the power in the ring: strength (0-1) and azimuth of the wave vector."""
    power, kx, ky = _power2d(img, pixel_m, True)
    kr = np.hypot(kx, ky)
    ring = np.abs(kr - k0) <= width_rel * k0
    if not ring.any():
        return float("nan"), float("nan")
    # Columns run east (+x), rows run south (+y): azimuth from north is atan2(kx, -ky).
    az = np.arctan2(kx[ring], -ky[ring])
    w = power[ring]
    z = np.sum(w * np.exp(2j * az)) / np.sum(w)
    return float(abs(z)), float(math.degrees(np.angle(z) / 2.0) % 180.0)


def autocorrelation_wavelength(
    img: np.ndarray, pixel_m: float, lam_min: float = 2.0, lam_max: float = 40.0
) -> float:
    """Wavelength from the first maximum of the radially averaged autocorrelation.

    A second, partly independent estimate: the spectrum band-limited to the search range is
    turned into an autocorrelation, whose first maximum after the origin sits at
    J0_FIRST_MAX / (2 pi k0) for a ring at k0.
    """
    if not (0 < lam_min < lam_max):
        raise ValueError(
            f"wavelength range must satisfy 0 < lam_min < lam_max, got {lam_min}, {lam_max}"
        )
    power, kx, ky = _power2d(img, pixel_m, True)
    kr = np.hypot(kx, ky)
    k_lo, k_hi = 1.0 / lam_max, 1.0 / lam_min
    taper = np.clip((kr - k_lo) / (0.25 * k_lo), 0, 1) * np.clip(
        (k_hi - kr) / (0.25 * k_hi), 0, 1
    )
    acf = np.fft.fftshift(np.fft.ifft2(power * taper).real)
    n = acf.shape[0]
    y, x = np.mgrid[0:n, 0:n] - n // 2
    r_idx = np.rint(np.hypot(x, y)).astype(int).ravel()
    sel = r_idx < n // 2
    prof = np.bincount(r_idx[sel], weights=acf.ravel()[sel]) / np.maximum(
        np.bincount(r_idx[sel]), 1
    )
    below = np.flatnonzero(prof < 0)
    if not len(below):
        return float("nan")
    start = int(below[0])
    stop = min(len(prof) - 1, math.ceil(1.5 * lam_max / pixel_m))
    if stop <= start + 2:
        return float("nan")
    i = start + int(np.argmax(prof[start:stop]))
    if 0 < i < len(prof) - 1:
        y0, y1, y2 = prof[i - 1 : i + 2]
        d = y0 - 2 * y1 + y2
        r = i + (0.5 * (y0 - y2) / d if d < 0 else 0.0)
    else:
        r = float(i)
    return float(r * pixel_m * 2 * math.pi / J0_FIRST_MAX)


@dataclass(frozen=True)
class ReliefResult:
    """Height of the pattern at one wavelength, from a terrain model."""

    rms_m: float  # RMS height of the band within a factor of two of the wavelength
    relief_m: float  # 2 sqrt(2) rms: crest to trough of a sinusoid with that RMS
    p95_p5_m: float  # spread of the band-passed heights (5th to 95th percentile)


def ring_relief(z: np.ndarray, pixel_m: float, wavelength_m: float) -> ReliefResult:
    """Relief of the pattern at ``wavelength_m`` in a square height patch ``z`` (metres).

    The heights, plane removed, are band-passed with a smooth window in log wavenumber that is 1
    at the wavelength and 0 beyond a factor of two either side; the RMS is taken over the central
    half of the patch, away from the wrap-around of the FFT. For a sinusoid ``relief_m`` is its
    crest-to-trough height.
    """
    a = _detrend(_check(z, pixel_m))
    n = a.shape[0]
    if not (
        math.isfinite(wavelength_m) and 4 * pixel_m <= wavelength_m <= n * pixel_m / 3
    ):
        raise ValueError(
            f"wavelength {wavelength_m!r} m must lie between 4 pixels and a third of the patch"
        )
    k = np.fft.fftfreq(n, pixel_m)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    kr = np.hypot(kx, ky)
    u = np.full(kr.shape, 2.0)
    pos = kr > 0
    u[pos] = np.abs(np.log2(kr[pos] * wavelength_m))
    # Flat within a factor sqrt(2) of the wavelength, cosine taper to zero at a factor 2.
    gain = np.where(u < 0.5, 1.0, np.where(u < 1, np.cos(np.pi * (u - 0.5)) ** 2, 0.0))
    band = np.fft.ifft2(np.fft.fft2(a) * gain).real
    q = n // 4
    c = band[q : n - q, q : n - q]
    rms = float(np.sqrt(np.mean(c**2)))
    lo, hi = np.percentile(c, [5, 95])
    return ReliefResult(
        rms_m=rms, relief_m=2 * math.sqrt(2) * rms, p95_p5_m=float(hi - lo)
    )


@dataclass(frozen=True)
class FineRing:
    """A second ring finer than the cells (small polygons inside larger ones), or its absence."""

    found: bool  # significant and a peak inside the band, not the main ring's flank at its top edge
    wavelength_m: float  # nan unless found
    peak_ratio: float
    significance: float
    ring: WavelengthResult  # the band's own measurement, for its anisotropy and orientation


FINE_BAND_M = (
    1.5,
    7.0,
)  # Mellon et al. (2008): 3-6 m polygons over ice a few centimetres down
EDGE_BINS = (
    2  # a peak this close to the band's edge is the flank of something outside it
)


def fine_ring(
    img: np.ndarray,
    pixel_m: float,
    lam_min: float = FINE_BAND_M[0],
    lam_max: float = FINE_BAND_M[1],
) -> FineRing:
    """Look for a ring between ``lam_min`` and ``lam_max`` metres that is a peak of its own.

    The band's maximum is taken (``measure_wavelength`` restricted to the band); it counts only when it lies at
    least ``EDGE_BINS`` frequency bins inside both ends, since a larger pattern's ring leaks into the band's top
    end and the falling background into its bottom end.
    """
    if not (0 < lam_min < lam_max):
        raise ValueError(
            f"band must satisfy 0 < lam_min < lam_max, got {lam_min}, {lam_max}"
        )
    a = _check(img, pixel_m)
    r = measure_wavelength(a, pixel_m, lam_min, lam_max)
    dk = 1.0 / (a.shape[0] * pixel_m)
    inside = (
        (1.0 / lam_max + EDGE_BINS * dk) <= r.peak_k <= (1.0 / lam_min - EDGE_BINS * dk)
    )
    found = bool(r.significant and inside)
    return FineRing(
        found=found,
        wavelength_m=1.0 / r.peak_k if found else float("nan"),
        peak_ratio=r.peak_ratio,
        significance=r.significance,
        ring=r,
    )
