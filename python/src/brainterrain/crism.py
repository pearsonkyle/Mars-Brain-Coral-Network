"""CRISM MTRDR products over a HiRISE image: labels, band reads, band depths, classifier-tile statistics, overlays.

MTRDR = Map-projected Targeted Reduced Data Record (Seelos et al.; PDS Geosciences MROCR_4001): a targeted
CRISM observation (FRT/HRS 18 m, HRL 36 m a pixel) after the TER corrections (photometric, atmospheric by
volcano scan, smile, geometry normalisation) and map projection (equirectangular, like HiRISE RDRs). Each
observation has an I/F cube (IF, 489 good channels, 0.44-3.9 um), a table of its wavelengths (WV), summary
parameters (SU) and noise-remediated "refined" summary parameters (SR): 60 bands of Viviano-Beck et al. (2014),
band-sequential little-endian 32-bit floats, 65535 where there is no data.

No network here: readers take a ``fetch(start, stop)`` callable (python/examples/07_crism_composition.py has
one over HTTP ranges). Pixel coordinates count from the top-left corner (pixel centres at 0.5), as in ``pds``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import pds

NULL = 65535.0
TILE_PX = 512  # full-resolution HiRISE pixels per classifier tile
MARS_RADIUS_M = 3396190.0  # IAU equatorial radius; MAP_SCALE in the label is the authority where present

#: Summary parameters read for the brain coral comparison: what each responds to (Viviano-Beck et al. 2014).
PARAMETERS: dict[str, str] = {
    "R770": "Reflectance at 0.77 µm (brightness)",
    "BD1900R2": "1.9 µm bound H2O (hydrated minerals)",
    "BD1900_2": "1.9 µm H2O band depth (in the archive's cubes: the 1930 nm term alone, see bd1930)",
    "BD1500_2": "1.5 µm H2O ice",
    "BD1435": "1.435 µm CO2 ice",
    "D2300": "2.3 µm drop-off, Fe/Mg-OH (phyllosilicates)",
    "BD2290": "2.29 µm Fe/Mg-OH",
    "BD2210_2": "2.21 µm Al-OH",
    "SINDEX2": "Sulfate index (convexity at 2.29 µm)",
    "BD2100_2": "2.1 µm monohydrated sulfate",
    "OLINDEX3": "Olivine index",
    "LCPINDEX2": "Low-Ca pyroxene index",
    "HCPINDEX2": "High-Ca pyroxene index",
    "RBR": "Red/blue ratio, R770 / R440 (dust, ferric oxides)",
    "BD530_2": "0.53 µm band depth (fine-grained ferric oxide: dust)",
    "ISLOPE1": "Infrared slope, 1.8 to 2.5 µm (coatings, grain size)",
    "R1330": "Reflectance at 1.33 µm (infrared brightness)",
}

#: Kernel centres (nm) of the 1.9 µm water band: continuum, the two band centres, continuum.
KERNELS_1900: tuple[float, ...] = (1850.0, 1930.0, 1985.0, 2067.0)


# ---------------------------------------------------------------- labels and geometry


def parse_mtrdr_label(text: str) -> dict[str, Any]:
    """An MTRDR PDS3 label: every key of ``pds.parse_label`` plus ``bands``, the IMAGE object's BAND_NAME list."""
    lab = pds.parse_label(text)
    if lab.get("MAP_PROJECTION_TYPE") != "EQUIRECTANGULAR":
        raise ValueError("only equirectangular MTRDRs are read")
    objs = list(re.finditer(r"^\s*OBJECT\s*=\s*IMAGE\s*$", text, re.MULTILINE))
    img = text[objs[-1].start() :] if objs else text
    for key in ("LINES", "LINE_SAMPLES", "BANDS"):
        m = re.search(rf"^\s*{key}\s*=\s*(\d+)", img, re.MULTILINE)
        if not m:
            raise ValueError(f"label has no {key}")
        lab[key] = int(m.group(1))
    if "PC_REAL" not in img or not re.search(r"BAND_STORAGE_TYPE\s*=\s*BAND_SEQUENTIAL", img):
        raise ValueError("expected band-sequential little-endian 32-bit floats")
    m = re.search(r"BAND_NAME\s*=\s*\((.*?)\)", img, re.DOTALL)
    lab["bands"] = re.findall(r'"([^"]+)"', m.group(1)) if m else []
    return lab


def geometry(label: dict[str, Any]) -> pds.HiriseGeometry:
    """Pixel to latitude and longitude of an MTRDR (the same equirectangular formulas as a HiRISE RDR)."""
    return pds.HiriseGeometry(label)


def pixel_size_m(label: dict[str, Any]) -> float:
    """Ground size of an MTRDR pixel in metres (MAP_SCALE is in km in these labels)."""
    if "MAP_SCALE" in label:
        return float(label["MAP_SCALE"]) * 1000.0
    return float(np.radians(1.0 / label["MAP_RESOLUTION"]) * MARS_RADIUS_M)


def expected_pixels(hirise: pds.HiriseGeometry, label: dict[str, Any], tile_px: int = TILE_PX) -> float:
    """CRISM pixels in one classifier tile: (tile side / CRISM pixel side) squared."""
    return float((tile_px * hirise.label["MAP_SCALE"] / pixel_size_m(label)) ** 2)


# ---------------------------------------------------------------- reading cubes


def read_band(fetch: Callable[[int, int], bytes], band: int, lines: int, samples: int) -> np.ndarray:
    """Plane ``band`` (0-based) of a band-sequential float32 cube; ``fetch(start, stop)`` returns bytes [start, stop)."""
    n = lines * samples * 4
    raw = fetch(band * n, (band + 1) * n)
    if len(raw) != n:
        raise ValueError(f"short read: {len(raw)} of {n} bytes")
    return np.frombuffer(raw, dtype="<f4").reshape(lines, samples)


def read_rows(
    fetch: Callable[[int, int], bytes], band: int, lines: int, samples: int, row0: int, row1: int
) -> np.ndarray:
    """Rows [row0, row1) of plane ``band`` of a band-sequential float32 cube, by one byte range.

    A multispectral survey tile is 500 MB; an image needs a hundred rows of a few of its 60 planes.
    """
    if not 0 <= row0 < row1 <= lines:
        raise ValueError(f"rows {row0} to {row1} are not inside 0 to {lines}")
    start = (band * lines + row0) * samples * 4
    raw = fetch(start, start + (row1 - row0) * samples * 4)
    if len(raw) != (row1 - row0) * samples * 4:
        raise ValueError(f"short read: {len(raw)} bytes")
    return np.frombuffer(raw, dtype="<f4").reshape(row1 - row0, samples)


def tile_covers(label: dict[str, Any], lat: float, lon: float) -> bool:
    """Whether a map-projected product's bin (its label's latitude and longitude limits) holds a point."""
    west, east = float(label["WESTERNMOST_LONGITUDE"]) % 360.0, float(label["EASTERNMOST_LONGITUDE"]) % 360.0
    x = float(lon) % 360.0
    in_lon = west <= x <= east if west <= east else (x >= west or x <= east)
    return bool(float(label["MINIMUM_LATITUDE"]) <= lat <= float(label["MAXIMUM_LATITUDE"]) and in_lon)


def clean(a: ArrayLike) -> np.ndarray:
    """CRISM's null (65535) and non-finite values as NaN, as float64."""
    out = np.array(a, dtype=float)
    out[~np.isfinite(out) | (out >= NULL - 1)] = np.nan
    return out


def parse_wavelengths(table: str) -> np.ndarray:
    """Wavelengths in nm from an MTRDR WV table (third comma-separated column)."""
    return np.array([float(line.split(",")[2]) for line in table.splitlines() if line.strip()])


# ---------------------------------------------------------------- band depths


def kernel(wl: ArrayLike, spec: ArrayLike, centre: float, width: int) -> tuple[float, np.ndarray]:
    """Median of the ``width`` channels nearest ``centre`` (nm) and their mean wavelength; wavelength on axis 0."""
    w = np.asarray(wl, float)
    idx = np.sort(np.argsort(np.abs(w - centre))[:width])
    return float(w[idx].mean()), np.nanmedian(np.asarray(spec, float)[idx], axis=0)


def kernel_channels(wl: ArrayLike, centres: Sequence[float], width: int) -> list[int]:
    """The channels those kernels use, sorted: what to read from the I/F cube."""
    w = np.asarray(wl, float)
    return sorted({int(i) for c in centres for i in np.argsort(np.abs(w - c))[:width]})


def band_depth(wl: ArrayLike, spec: ArrayLike, centre: float, left: float, right: float, width: int = 5) -> np.ndarray:
    """1 - R(centre) / RC(centre), RC the straight line through R(left) and R(right) (Viviano-Beck et al. 2014)."""
    wa, a = kernel(wl, spec, left, width)
    wb, b = kernel(wl, spec, right, width)
    wc, r = kernel(wl, spec, centre, width)
    return np.asarray(1 - r / (a + (b - a) * (wc - wa) / (wb - wa)))


def kernel_stack(wl: ArrayLike, spec: ArrayLike, centres: Sequence[float], width: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """The kernel medians at ``centres`` and their wavelengths: all a band depth needs, to keep instead of channels."""
    pairs = [kernel(wl, spec, c, width) for c in centres]
    return np.array([w for w, _ in pairs]), np.stack([v for _, v in pairs])


def bd1930(wl: ArrayLike, spec: ArrayLike, width: int = 5) -> np.ndarray:
    """The band depth at 1930 nm over the 1850-2067 nm continuum.

    This is what the band named BD1900_2 holds in the MTRDR summary cubes (SU): equal to it to 1e-6 on every scene
    of story/data/crism/inside_outside.csv (column ``archive_check``). The published formula has a second term.
    """
    return band_depth(wl, spec, 1930, 1850, 2067, width)


def bd1900_2(wl: ArrayLike, spec: ArrayLike, width: int = 5) -> np.ndarray:
    """BD1900_2 as published (Viviano-Beck et al. 2014): the mean of the depths at 1930 and 1985 nm, kernels of 5."""
    return 0.5 * bd1930(wl, spec, width) + 0.5 * band_depth(wl, spec, 1985, 1850, 2067, width)


# ---------------------------------------------------------------- classifier tiles


def tile_means(
    hirise: pds.HiriseGeometry,
    shape: tuple[int, int],
    lat: ArrayLike,
    lon: ArrayLike,
    values: ArrayLike,
    tile_px: int = TILE_PX,
    shift_px: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the finite values whose positions fall in each classifier tile, and how many there were.

    ``shift_px`` (lines, samples, in HiRISE pixels) is added to where the labels put each value: the correction
    ``register`` measures for a scene that lies displaced from the HiRISE image.
    """
    v = np.asarray(values, float).ravel()
    line, sample = hirise.latlon_to_pixel(np.asarray(lat).ravel(), np.asarray(lon).ravel())
    line, sample = line + shift_px[0], sample + shift_px[1]
    ti, tj = np.floor(line / tile_px).astype(int), np.floor(sample / tile_px).astype(int)
    ok = (ti >= 0) & (ti < shape[0]) & (tj >= 0) & (tj < shape[1]) & np.isfinite(v)
    flat = ti[ok] * shape[1] + tj[ok]
    size = shape[0] * shape[1]
    n = np.bincount(flat, minlength=size)
    s = np.bincount(flat, weights=v[ok], minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return mean.reshape(shape), n.reshape(shape)


def inside_outside(values: ArrayLike, brain: ArrayLike, valid: ArrayLike, min_tiles: int = 3) -> dict[str, float] | None:
    """Median over brain coral tiles and over the image's other valid tiles; None when either has too few."""
    v, b = np.asarray(values, float), np.asarray(brain, bool)
    use = np.asarray(valid, bool) & np.isfinite(v)
    a, o = v[use & b], v[use & ~b]
    if a.size < min_tiles or o.size < min_tiles:
        return None
    return {"n_in": int(a.size), "n_out": int(o.size), "inside": float(np.median(a)), "outside": float(np.median(o))}


def moved_mask(
    values: ArrayLike, brain: ArrayLike, valid: ArrayLike, n: int = 200, seed: int = 0, min_tiles: int = 3
) -> tuple[float, float, float]:
    """2.5, 50 and 97.5 percentiles of the median under the mask moved (circularly) onto the image's other tiles.

    The outline keeps its size and clumping, so this is what a patch of the same shape reads anywhere else in
    the image: the null for "brain coral differs from its surroundings".
    """
    v, b = np.asarray(values, float), np.asarray(brain, bool)
    use = np.asarray(valid, bool) & np.isfinite(v) & ~b
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(n):
        m = np.roll(b, (int(rng.integers(b.shape[0])), int(rng.integers(b.shape[1]))), axis=(0, 1))
        x = v[m & use]
        if x.size >= min_tiles:
            meds.append(np.median(x))
    if not meds:
        return float("nan"), float("nan"), float("nan")
    lo, mid, hi = np.percentile(meds, [2.5, 50, 97.5])
    return float(lo), float(mid), float(hi)


def albedo_residual(values: ArrayLike, r770: ArrayLike, valid: ArrayLike) -> np.ndarray:
    """``values`` minus its least-squares line in R770 over the valid tiles (NaN elsewhere).

    Dust is bright and carries adsorbed water, so the 1.9 um band follows brightness; this leaves what
    brightness does not explain.
    """
    v, r = np.asarray(values, float), np.asarray(r770, float)
    use = np.asarray(valid, bool) & np.isfinite(v) & np.isfinite(r)
    out = np.full(v.shape, np.nan)
    if use.sum() >= 5:
        k, c = np.polyfit(r[use], v[use], 1)
        out[use] = v[use] - (k * r[use] + c)
    return out


# ---------------------------------------------------------------- footprints


def parse_wkt_polygon(wkt: str) -> list[tuple[float, float]]:
    """The outer ring of a WKT POLYGON as (lon, lat) pairs (ODE's Footprint_C0_geometry)."""
    m = re.search(r"\(\(([^()]*)\)", wkt)
    if not m:
        raise ValueError("not a WKT polygon")
    return [(float(x), float(y)) for x, y in (p.split()[:2] for p in m.group(1).split(","))]


def _inside(poly: Sequence[tuple[float, float]], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for k in range(n):
        (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
        if y0 == y1:
            continue
        cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        inside ^= cross
    return inside


def polygon_share(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]], n: int = 200) -> float:
    """Share of polygon ``a`` that lies inside polygon ``b``, on an ``n`` x ``n`` grid over a's bounding box."""
    xs = np.array([p[0] for p in a])
    ys = np.array([p[1] for p in a])
    gx, gy = np.meshgrid(
        np.linspace(xs.min(), xs.max(), n + 1)[:-1] + (np.ptp(xs)) / (2 * n),
        np.linspace(ys.min(), ys.max(), n + 1)[:-1] + (np.ptp(ys)) / (2 * n),
    )
    in_a = _inside(a, gx, gy)
    return float((in_a & _inside(b, gx, gy)).sum() / max(in_a.sum(), 1))


# ---------------------------------------------------------------- overlays for the site


def resample_to_grid(
    image: ArrayLike,
    crism_geo: pds.HiriseGeometry,
    hirise: pds.HiriseGeometry,
    shape: tuple[int, int],
    sub: int = 4,
    tile_px: int = TILE_PX,
    shift_px: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """The CRISM pixel under the centre of each cell of the classifier's tile grid split ``sub`` x ``sub``.

    The result has shape (shape[0] * sub, shape[1] * sub) and lines up with the tile mask scaled by ``sub``
    (32 m cells for sub = 4 at 25 cm a pixel); NaN where the scene has no data. ``shift_px`` (lines, samples, in
    HiRISE pixels) moves the scene's content by that much, as in ``tile_means``.
    """
    if sub < 1:
        raise ValueError("sub must be at least 1")
    img = np.asarray(image, float)
    step = tile_px / sub
    i, j = np.mgrid[0 : shape[0] * sub, 0 : shape[1] * sub]
    lat, lon = hirise.pixel_to_latlon((i + 0.5) * step - shift_px[0], (j + 0.5) * step - shift_px[1])
    line, sample = crism_geo.latlon_to_pixel(lat, lon)
    r, c = np.floor(line).astype(int), np.floor(sample).astype(int)
    ok = (r >= 0) & (r < img.shape[0]) & (c >= 0) & (c < img.shape[1])
    out = np.full(r.shape, np.nan)
    out[ok] = img[r[ok], c[ok]]
    return out


# ---------------------------------------------------------------- spectra against reference spectra


def parse_type_spectrum(text: str) -> dict[str, np.ndarray]:
    """A CRISM type spectrum (MICA library, MRO-M-CRISM-4-TYPESPEC-V1.0): wavelength in nm and three spectra.

    ``ratio`` is the type location's I/F over a spectrally bland denominator from the same scene, ``numerator``
    and ``denominator`` the two I/F spectra (the corrected columns); 65535 becomes NaN.
    """
    rows = [[float(x) for x in ln.split(",")] for ln in text.splitlines() if ln.strip()]
    if not rows or any(len(r) < 6 for r in rows):
        raise ValueError("a type spectrum has seven comma-separated columns")
    a = np.array(rows)
    a[a >= NULL] = np.nan
    return {"wl": a[:, 0] * 1000.0, "ratio": a[:, 1], "numerator": a[:, 3], "denominator": a[:, 5]}


def _detrended_log(wl: np.ndarray, spec: np.ndarray, degree: int) -> np.ndarray:
    x = (wl - wl.mean()) / (wl.max() - wl.min())
    y = np.log(spec)
    return y - np.polyval(np.polyfit(x, y, degree), x)


def continuum_removed(wl: ArrayLike, spec: ArrayLike, degree: int = 2) -> np.ndarray:
    """A spectrum over its own smooth continuum (a polynomial in log space): 1 where there is no band."""
    w, v = np.asarray(wl, float), np.asarray(spec, float)
    ok = np.isfinite(v) & (v > 0)
    out = np.full(v.shape, np.nan)
    out[ok] = np.exp(_detrended_log(w[ok], v[ok], degree))
    return out


def template_strength(wl: ArrayLike, ratio: ArrayLike, template: ArrayLike, degree: int = 2) -> float:
    """How much of a reference's band pattern a ratio spectrum holds: c in ratio = continuum x template ** c.

    Both are taken to logarithms and a polynomial continuum of ``degree`` is removed from each over the channels
    where both are finite; c is the least-squares slope between them. c = 1 is the reference itself, 0 none of it.
    """
    w, r, t = np.asarray(wl, float), np.asarray(ratio, float), np.asarray(template, float)
    if not (w.shape == r.shape == t.shape):
        raise ValueError("wavelengths, ratio and template must have the same length")
    ok = np.isfinite(r) & np.isfinite(t) & (r > 0) & (t > 0)
    if ok.sum() < degree + 5:
        raise ValueError("too few channels in common")
    y, x = _detrended_log(w[ok], r[ok], degree), _detrended_log(w[ok], t[ok], degree)
    return float((x * y).sum() / (x * x).sum())


def ratio_spectrum(tiles: ArrayLike, brain: ArrayLike, valid: ArrayLike, min_tiles: int = 3) -> np.ndarray:
    """Per channel: median over brain coral tiles divided by median over the other valid tiles (channels on axis 0)."""
    t, b = np.asarray(tiles, float), np.asarray(brain, bool)
    use = np.asarray(valid, bool) & np.isfinite(t).all(axis=0)
    if (use & b).sum() < min_tiles or (use & ~b).sum() < min_tiles:
        raise ValueError("too few tiles on one side of the outline")
    return np.median(t[:, use & b], axis=1) / np.median(t[:, use & ~b], axis=1)


def moved_ratio_spectra(
    tiles: ArrayLike, brain: ArrayLike, valid: ArrayLike, n: int = 200, seed: int = 0, min_tiles: int = 3
) -> np.ndarray:
    """Ratio spectra of the outline moved (circularly) onto the image's other tiles: one row per placement."""
    t, b = np.asarray(tiles, float), np.asarray(brain, bool)
    use = np.asarray(valid, bool) & np.isfinite(t).all(axis=0) & ~b
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        m = np.roll(b, (int(rng.integers(b.shape[0])), int(rng.integers(b.shape[1]))), axis=(0, 1))
        if (m & use).sum() >= min_tiles and (~m & use).sum() >= min_tiles:
            out.append(np.median(t[:, m & use], axis=1) / np.median(t[:, ~m & use], axis=1))
    return np.array(out).reshape(len(out), t.shape[0])


# ---------------------------------------------------------------- registration to the HiRISE image


def _box(a: np.ndarray, half: int) -> np.ndarray:
    """Sum over a (2 half + 1) square window, edges cut short (summed-area table)."""
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    i0 = np.clip(np.arange(a.shape[0]) - half, 0, a.shape[0])
    i1 = np.clip(np.arange(a.shape[0]) + half + 1, 0, a.shape[0])
    j0 = np.clip(np.arange(a.shape[1]) - half, 0, a.shape[1])
    j1 = np.clip(np.arange(a.shape[1]) + half + 1, 0, a.shape[1])
    return c[i1][:, j1] - c[i0][:, j1] - c[i1][:, j0] + c[i0][:, j0]


def highpass(image: ArrayLike, ok: ArrayLike, half: int = 8) -> np.ndarray:
    """The image minus its local mean over valid cells (a square of 2 half + 1), zero where not valid."""
    m = np.asarray(ok, bool)
    a = np.where(m, np.nan_to_num(np.asarray(image, float)), 0.0)
    return np.where(m, a - _box(a, half) / np.maximum(_box(m.astype(float), half), 1.0), 0.0)


def _overlap(a: np.ndarray, dy: int, dx: int) -> tuple[slice, slice, slice, slice]:
    """Slices of a reference and of an image moved by (dy, dx) that cover the same cells."""
    h, w = a.shape
    return (slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0)),
            slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0)))


def register(
    reference: ArrayLike,
    reference_ok: ArrayLike,
    image: ArrayLike,
    image_ok: ArrayLike,
    max_shift: int = 16,
    half: int = 8,
    min_cells: int = 400,
) -> dict[str, float]:
    """How far (rows, columns) ``image`` must move to lie on ``reference``, by masked normalised correlation.

    Both are on the same grid (the HiRISE image and a CRISM brightness resampled to it). Each is high-passed, so
    gain, offset and broad trends drop out, then correlated at every whole shift up to ``max_shift``; the peak is
    refined with a parabola through its neighbours. Returns ``dy``, ``dx`` (cells), ``r`` at the peak, ``r_zero``
    with no shift and ``r_elsewhere``, the best value more than 3 cells from the peak: a peak that does not stand
    above it is not a registration.
    """
    ref, img = np.asarray(reference, float), np.asarray(image, float)
    if ref.shape != img.shape:
        raise ValueError("reference and image must be on the same grid")
    if max_shift < 1:
        raise ValueError("max_shift must be at least 1")
    rok, iok = np.asarray(reference_ok, bool), np.asarray(image_ok, bool)
    a, b = highpass(ref, rok, half), highpass(img, iok, half)
    n = 2 * max_shift + 1
    cc = np.full((n, n), np.nan)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            ra, ca, rb, cb = _overlap(a, dy, dx)
            m = rok[ra, ca] & iok[rb, cb]
            if m.sum() < min_cells:
                continue
            x, y = a[ra, ca][m], b[rb, cb][m]
            x, y = x - x.mean(), y - y.mean()
            den = np.sqrt((x * x).sum() * (y * y).sum())
            cc[dy + max_shift, dx + max_shift] = (x * y).sum() / den if den > 0 else np.nan
    if not np.isfinite(cc).any():
        raise ValueError("too little overlap to register")
    k = int(np.nanargmax(cc))
    i, j = divmod(k, n)

    def vertex(lo: float, mid: float, hi: float) -> float:
        d = lo - 2 * mid + hi
        return 0.0 if not np.isfinite(d) or d >= 0 else float(np.clip(0.5 * (lo - hi) / d, -0.5, 0.5))

    fy = vertex(cc[i - 1, j], cc[i, j], cc[i + 1, j]) if 0 < i < n - 1 else 0.0
    fx = vertex(cc[i, j - 1], cc[i, j], cc[i, j + 1]) if 0 < j < n - 1 else 0.0
    ii, jj = np.mgrid[0:n, 0:n]
    far = np.where(np.hypot(ii - i, jj - j) > 3, cc, np.nan)
    return {
        "dy": i - max_shift + fy, "dx": j - max_shift + fx, "r": float(cc[i, j]),
        "r_zero": float(cc[max_shift, max_shift]),
        "r_elsewhere": float(np.nanmax(far)) if np.isfinite(far).any() else float("nan"),
        "at_edge": float(i in (0, n - 1) or j in (0, n - 1)),
    }


def to_bytes(values: ArrayLike, lo: float, hi: float) -> np.ndarray:
    """Values as 8-bit: 0-254 linear from ``lo`` to ``hi`` (clipped), 255 for no data."""
    if not hi > lo:
        raise ValueError("hi must be above lo")
    v = np.asarray(values, float)
    with np.errstate(invalid="ignore"):
        b = np.clip(np.round((v - lo) / (hi - lo) * 254.0), 0, 254)
    return np.where(np.isfinite(v), b, 255).astype(np.uint8)


def from_bytes(b: ArrayLike, lo: float, hi: float) -> np.ndarray:
    """Inverse of ``to_bytes`` (to within half a step)."""
    a = np.asarray(b)
    return np.where(a == 255, np.nan, lo + a.astype(float) / 254.0 * (hi - lo))
