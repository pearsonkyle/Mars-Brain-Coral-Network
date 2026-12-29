"""Tianwen-1 Mars Mineralogical Spectrometer (MMS), Level 2B: strips against the classifier's tile mask.

The released product (MMS-D-208-V, China's Lunar and Planetary Data Release System) is the visible detector's
multispectral mode: radiance in 23 bands between 0.378 and 1.076 µm, 207 samples across the track, about 0.7 km
a sample and 0.2 km a line from 760 km. It has no band beyond 1.1 µm, so it says nothing about the 1.4, 1.9 and
2.3 µm bands of water, ice and clays; it compares brightness and visible colour (ferric iron, dust).

A pixel covers some thirty 128 m tiles, so the comparison is a regression of each pixel's spectrum on the share of
its tiles that are brain coral, not inside against outside. The band centres are in a spreadsheet the labels
name but the archive does not serve: bands are counted by index here, never given a wavelength.

No network and no plotting here; story/make_mms.py reads the files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

BANDS, SAMPLES = 23, 207
GEO_COLUMNS = ("line", "sample", "lon", "lat", "incidence", "solar_azimuth", "emission", "emission_azimuth", "phase")


def parse_geo(text: str) -> dict[str, np.ndarray]:
    """The GEO table (a row per grid point: every line, every 16th sample) as arrays by column name."""
    rows = [r.split() for r in text.splitlines() if r.strip()]
    if any(len(r) != 10 for r in rows):
        raise ValueError("a GEO row has 10 columns: time, line, sample, longitude, latitude and five angles")
    a = np.array([r[1:] for r in rows], float)
    out: dict[str, np.ndarray] = {k: a[:, i] for i, k in enumerate(GEO_COLUMNS)}
    out["line"], out["sample"] = out["line"].astype(int), out["sample"].astype(int)
    return out


def cube_lines(size_bytes: int, bands: int = BANDS, samples: int = SAMPLES) -> int:
    """Lines of an SCI cube (time x band x sample, 4-byte reals) from its size."""
    lines, rest = divmod(int(size_bytes), bands * samples * 4)
    if rest or lines <= 0:
        raise ValueError(f"{size_bytes} bytes is not a whole number of {bands} x {samples} lines")
    return lines


@dataclass(frozen=True)
class Affine:
    """Strip (line, sample) as a plane in the coordinates of another image, with the fit's scatter."""

    line: np.ndarray
    sample: np.ndarray
    rms_line: float
    rms_sample: float

    def apply(self, y: ArrayLike, x: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        a = np.c_[np.asarray(y, float), np.asarray(x, float), np.ones(np.size(y))]
        return a @ self.line, a @ self.sample


def fit_affine(y: ArrayLike, x: ArrayLike, line: ArrayLike, sample: ArrayLike) -> Affine:
    """Least-squares plane from (y, x) of the grid points to their strip line and sample: good over one image."""
    a = np.c_[np.asarray(y, float), np.asarray(x, float), np.ones(np.size(y))]
    if len(a) < 6:
        raise ValueError("need at least 6 grid points near the image")
    cl, *_ = np.linalg.lstsq(a, np.asarray(line, float), rcond=None)
    cs, *_ = np.linalg.lstsq(a, np.asarray(sample, float), rcond=None)
    return Affine(cl, cs, float(np.std(a @ cl - line)), float(np.std(a @ cs - sample)))


def pixel_shares(
    line: ArrayLike, sample: ArrayLike, brain: ArrayLike, valid: ArrayLike, first_line: int, n_lines: int,
    samples: int = SAMPLES,
) -> dict[str, np.ndarray]:
    """Per strip pixel: how many valid tiles fall in it and the share of them that is brain coral.

    ``line`` and ``sample`` are each tile's strip pixel (rounded), numbered as the GEO file numbers them;
    ``first_line`` is the GEO line of the cube's first row.
    """
    ln, sm = np.asarray(line).astype(int).ravel(), np.asarray(sample).astype(int).ravel()
    b, v = np.asarray(brain, bool).ravel(), np.asarray(valid, bool).ravel()
    ok = v & (sm >= 1) & (sm <= samples) & (ln >= first_line) & (ln < first_line + n_lines)
    key, inv = np.unique(ln[ok].astype(np.int64) * 10_000 + sm[ok], return_inverse=True)
    tiles = np.bincount(inv, minlength=len(key))
    share = np.bincount(inv, b[ok].astype(float), minlength=len(key)) / np.maximum(tiles, 1)
    return {"line": key // 10_000, "sample": key % 10_000, "tiles": tiles, "share": share}


def share_slope(share: ArrayLike, spectra: ArrayLike) -> dict[str, np.ndarray | float]:
    """What a pixel of pure brain coral reads against one with none, from a line through all pixels.

    ``brightness``: the fractional difference of the mean over bands. ``colour``: per band, the fractional
    difference after each spectrum is divided by its own mean, so shading (which scales every band alike) drops out.
    """
    s, y = np.asarray(share, float), np.asarray(spectra, float)
    x = s - s.mean()
    if y.ndim != 2 or len(y) != len(x) or len(x) < 3 or not np.any(x):
        raise ValueError("need at least 3 pixels with differing shares, and a spectrum per pixel")
    mean = y.mean(axis=1)
    shape = y / mean[:, None]
    shape = shape / shape.mean(axis=0)
    return {"brightness": float(x @ (mean / mean.mean() - 1) / (x @ x)), "colour": x @ (shape - 1) / (x @ x)}


def best_shift(
    line: ArrayLike, sample: ArrayLike, reference: ArrayLike, band: ArrayLike, first_line: int,
    reach: tuple[int, int] = (30, 8), min_share: float = 0.5,
) -> dict[str, float]:
    """Whole-pixel shift of the strip that best matches a reference brightness given per pixel.

    ``band`` is one band of the strip (rows from GEO line ``first_line``); ``reference`` is what another image
    reads at each (line, sample). Returns the shift to add to line and sample, the correlation there, with no
    shift, and the best one well away from the peak (what chance gives).
    """
    ln, sm = np.asarray(line).astype(int), np.asarray(sample).astype(int)
    ref, img = np.asarray(reference, float), np.asarray(band, float)
    found: list[tuple[float, int, int]] = []
    for dl in range(-reach[0], reach[0] + 1):
        for ds in range(-reach[1], reach[1] + 1):
            r, c = ln + dl - first_line, sm + ds - 1
            ok = (r >= 0) & (r < img.shape[0]) & (c >= 0) & (c < img.shape[1]) & np.isfinite(ref)
            if ok.sum() < max(min_share * len(ln), 3):
                continue
            v = img[r[ok], c[ok]]
            good = np.isfinite(v)
            if good.sum() >= 3 and np.std(v[good]) > 0:
                found.append((float(np.corrcoef(ref[ok][good], v[good])[0, 1]), dl, ds))
    if not found:
        raise ValueError("the strip does not cover the reference at any shift")
    a = np.array(found)
    best = a[a[:, 0].argmax()]
    zero = a[(a[:, 1] == 0) & (a[:, 2] == 0)]
    far = a[(np.abs(a[:, 1] - best[1]) > max(reach[0] // 4, 2)) | (np.abs(a[:, 2] - best[2]) > max(reach[1] // 4, 1))]
    return {"dline": int(best[1]), "dsample": int(best[2]), "r": float(best[0]),
            "r_zero": float(zero[0, 0]) if len(zero) else float("nan"),
            "r_elsewhere": float(far[:, 0].max()) if len(far) else float("nan")}


def aux_lines(text: str) -> tuple[np.ndarray, set[str]]:
    """From the AUX table: the GEO line number of every cube row (lines can be missing) and the work modes."""
    rows = [r.split() for r in text.splitlines() if r.strip()]
    if any(len(r) < 5 for r in rows):
        raise ValueError("an AUX row starts with the work mode, three parameters and the line number")
    return np.array([int(r[4]) for r in rows]), {r[0] for r in rows}


def by_line(rows: ArrayLike, lines: ArrayLike) -> tuple[np.ndarray, int]:
    """Cube rows placed at their line numbers, missing lines as NaN; returns the array and its first line."""
    a, ln = np.asarray(rows, float), np.asarray(lines).astype(int)
    if len(a) != len(ln):
        raise ValueError("need one line number per row")
    first = int(ln.min())
    out = np.full((int(ln.max()) - first + 1, *a.shape[1:]), np.nan)
    out[ln - first] = a
    return out, first
