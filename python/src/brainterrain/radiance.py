"""Thermal radiance and brightness temperature, ported from Exoplanet-Science-Lab (src/core/phasecurve.js).

ESL computes the band-integrated Planck function and inverts it for brightness temperature of exoplanet
daysides; the same arithmetic turns THEMIS radiance into temperature. Wavelengths in micron, radiance in
W m^-2 sr^-1 um^-1 (spectral) or W m^-2 sr^-1 (band-integrated).

THEMIS band 9 is taken as a top-hat 12.57 um wide by its 0.81 um FWHM (Christensen et al. 2004, Space Sci.
Rev. 110, 85). The real response has wings: use the instrument's response table, as ``(wavelengths, response)``,
for absolute work. THEMIS IRPBT products are already brightness temperatures; this is for radiance products
(IRRDR) and for converting between temperature and emissivity.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

C2 = 14387.768775  # hc/k in micron K
TWO_HC2 = 1.1910429723971884e8  # 2 h c^2 in W m^-2 sr^-1 um^4
THEMIS_BAND9 = (12.57 - 0.405, 12.57 + 0.405)

Band = float | tuple[float, float] | tuple[Sequence[float], Sequence[float]]


def planck(lam_um: ArrayLike, t: ArrayLike) -> np.ndarray:
    """Spectral radiance B_lambda(T) in W m^-2 sr^-1 um^-1."""
    lam = np.asarray(lam_um, dtype=float)
    return TWO_HC2 / (lam**5 * np.expm1(C2 / (lam * np.asarray(t, dtype=float))))


def _is_table(band: Band) -> bool:
    return isinstance(band, tuple) and len(band) == 2 and np.ndim(band[0]) == 1


def band_radiance(t: float, band: Band, n: int = 64) -> float:
    """Planck radiance over a band: a wavelength (spectral), [lo, hi] (Simpson's rule, as ESL's bandPlanck),
    or a (wavelengths, response) table (trapezoid, response-weighted and normalised by the response's area)."""
    if isinstance(band, int | float):
        return float(planck(band, t))
    if _is_table(band):
        wl, resp = (np.asarray(b, dtype=float) for b in band)
        return float(np.trapezoid(resp * planck(wl, t), wl) / np.trapezoid(resp, wl))
    lo, hi = band
    if not (0 < lo < hi):
        raise ValueError("band must be 0 < lo < hi (micron)")
    n += n % 2
    x = np.linspace(lo, hi, n + 1)
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return float((planck(x, t) * w).sum() * (hi - lo) / n / 3)


def brightness_temperature(
    radiance: float, band: Band, lo: float = 1.0, hi: float = 1e4
) -> float:
    """Temperature of the blackbody giving ``radiance`` in ``band`` (bisection, as ESL's brightnessTemperature)."""
    if not radiance > 0:
        raise ValueError("radiance must be positive")
    if band_radiance(hi, band) < radiance:
        raise ValueError("radiance above a 1e4 K blackbody")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if band_radiance(mid, band) < radiance:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10 * hi:
            break
    return 0.5 * (lo + hi)


def kinetic_temperature(bt: float, emissivity: float, band: Band) -> float:
    """Surface temperature from a brightness temperature and the band emissivity (no reflected sky term)."""
    if not 0 < emissivity <= 1:
        raise ValueError("emissivity must be in (0, 1]")
    return brightness_temperature(band_radiance(bt, band) / emissivity, band)
