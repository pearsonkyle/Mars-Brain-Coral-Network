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
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the finite values whose positions fall in each classifier tile, and how many there were."""
    v = np.asarray(values, float).ravel()
    line, sample = hirise.latlon_to_pixel(np.asarray(lat).ravel(), np.asarray(lon).ravel())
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
) -> np.ndarray:
    """The CRISM pixel under the centre of each cell of the classifier's tile grid split ``sub`` x ``sub``.

    The result has shape (shape[0] * sub, shape[1] * sub) and lines up with the tile mask scaled by ``sub``
    (32 m cells for sub = 4 at 25 cm a pixel); NaN where the scene has no data.
    """
    if sub < 1:
        raise ValueError("sub must be at least 1")
    img = np.asarray(image, float)
    step = tile_px / sub
    i, j = np.mgrid[0 : shape[0] * sub, 0 : shape[1] * sub]
    lat, lon = hirise.pixel_to_latlon((i + 0.5) * step, (j + 0.5) * step)
    line, sample = crism_geo.latlon_to_pixel(lat, lon)
    r, c = np.floor(line).astype(int), np.floor(sample).astype(int)
    ok = (r >= 0) & (r < img.shape[0]) & (c >= 0) & (c < img.shape[1])
    out = np.full(r.shape, np.nan)
    out[ok] = img[r[ok], c[ok]]
    return out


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
