"""CaSSIS (ExoMars Trace Gas Orbiter) calibrated stitched images against the classifier's tile mask.

The archive's calibrated product (ESA PSA, ``data_calibrated``, files ending ``-sti``) is one image per filter
(BLU 0.50, PAN 0.68, RED 0.84, NIR 0.94 µm) at about 4.6 m a pixel: the framelets of one pass stitched in the
detector's frame. Two things about it decide what can be measured:

- It is not map projected. The label gives the latitude and longitude of the four corners of the first framelet
  only, and does not say at which end of the array that framelet sits or which way its axes run. Eight
  arrangements are possible; ``ORIENTATIONS`` lists them and the caller keeps the one that matches a reference
  image (``masked_shift``), which also takes out the kilometre or so the corners are off.
- Each image is stretched to 1-255 on its own (0.1% clipped at each end), so gain and offset are unknown and
  differ between filters. Ratios of filters and percent differences mean nothing here. ``standardised_difference``
  and ``colour_residual`` are the comparisons a linear stretch cannot change.

No network and no plotting here; story/make_cassis.py reads the files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

KM_PER_DEGREE = 59.16  # on Mars (mean radius 3389.5 km)
CORNERS = {"Upper Left Corner": "UL", "Upper Right Corner": "UR", "Lower Right Corner": "LR", "Lower Left Corner": "LL"}
WAVELENGTH_UM = {"BLU": 0.50, "PAN": 0.68, "RED": 0.84, "NIR": 0.94}


@dataclass(frozen=True)
class Label:
    lines: int
    samples: int
    filter: str
    uid: str
    time: str
    scale_m: float
    incidence: float
    corners: dict[str, tuple[float, float]]  # of the first framelet: (latitude, east longitude)


@dataclass(frozen=True)
class Orientation:
    """Where the first framelet is (``lo``: lowest samples) and which way the array's axes run along its sides."""

    first: str
    line: int  # +1: lines increase from the upper left corner toward the upper right
    sample: int  # +1: samples increase from the upper left corner toward the lower left


ORIENTATIONS = tuple(Orientation(f, a, b) for f in ("lo", "hi") for a in (1, -1) for b in (1, -1))


@dataclass(frozen=True)
class Match:
    """An arrangement's best place on a reference image (``search``)."""

    orient: Orientation
    at: tuple[int, int]  # (line, sample) taken for the first framelet's upper left corner
    dy: int  # the reference lies on the placed strip moved by this many pixels south
    dx: int  # and east
    r: float
    elsewhere: float
    at_edge: bool  # the best place is at the end of the search: the true one may lie beyond
    origin: tuple[float, float]
    u_hat: tuple[float, float]
    v_hat: tuple[float, float]
    pixel_km: float


def _tag(xml: str, name: str) -> str:
    m = re.search(rf"<(?:\w+:)?{name}(?:\s[^>]*)?>([^<]*)</", xml)
    if not m:
        raise ValueError(f"the label has no {name}")
    return m.group(1).strip()


def parse_label(xml: str) -> Label:
    """What is needed from a PDS4 label of a stitched calibrated image."""
    axes = dict(re.findall(r"<axis_name>(\w+)</axis_name>.*?<elements>(\d+)</elements>", xml, re.DOTALL))
    if not {"Line", "Sample"} <= set(axes):
        raise ValueError("the label describes no Line x Sample array")
    if "UnsignedLSB2" not in xml:
        raise ValueError("expected 16-bit unsigned little-endian values")
    found = re.findall(
        r"reference_pixel_location>([^<]+)</.*?pixel_latitude[^>]*>([-\d.eE+]+)<.*?pixel_longitude[^>]*>([-\d.eE+]+)<", xml, re.DOTALL
    )
    corners = {CORNERS[k.strip()]: (float(lat), float(lon)) for k, lat, lon in found if k.strip() in CORNERS}
    if set(corners) != set(CORNERS.values()):
        raise ValueError("the label does not give the four corner positions of the first framelet")
    return Label(
        lines=int(axes["Line"]), samples=int(axes["Sample"]), filter=_tag(xml, "filter").upper(), uid=_tag(xml, "unique_identifier"),
        time=_tag(xml, "start_date_time"), scale_m=float(_tag(xml, "pixel_scale_surface")),
        incidence=float(_tag(xml, "incidence_angle_filter")), corners=corners,
    )  # fmt: skip


def ground_km(lat: ArrayLike, lon: ArrayLike, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    """Kilometres east and south of (lat0, lon0), on the local tangent plane (fine over tens of km)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    east = ((lon - lon0 + 180.0) % 360.0 - 180.0) * np.cos(np.radians(lat0)) * KM_PER_DEGREE
    return east, (lat0 - lat) * KM_PER_DEGREE


@dataclass(frozen=True)
class Frame:
    """A map-projected image as a flat frame: km east and south of its first pixel's corner."""

    lat0: float
    lon0: float
    height_km: float
    width_km: float

    @classmethod
    def of(cls, image: Any) -> Frame:
        """From anything with ``lines``, ``samples`` and ``pixel_to_latlon(line, sample)`` (``pds.HiriseGeometry``)."""
        lat, lon = image.pixel_to_latlon(np.array([0.0, image.lines]), np.array([0.0, image.samples]))
        east, south = ground_km(lat, lon, float(lat[0]), float(lon[0]))
        if south[1] <= 0 or east[1] <= 0:
            raise ValueError("the image must run south with its lines and east with its samples")
        return cls(float(lat[0]), float(lon[0]), float(south[1]), float(east[1]))

    def km(self, lat: ArrayLike, lon: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        return ground_km(lat, lon, self.lat0, self.lon0)

    def reference(self, browse: np.ndarray, pixel_km: float, dark: float = 8.0) -> np.ndarray:
        """The image's browse picture (any size, covering all of it) on a grid of ``pixel_km``; its black border NaN."""
        rows, cols = np.mgrid[:int(self.height_km / pixel_km + 1e-6), :int(self.width_km / pixel_km + 1e-6)]
        ty = np.clip(((rows + 0.5) * pixel_km / self.height_km * browse.shape[0]).astype(int), 0, browse.shape[0] - 1)
        tx = np.clip(((cols + 0.5) * pixel_km / self.width_km * browse.shape[1]).astype(int), 0, browse.shape[1] - 1)
        ref = browse[ty, tx].astype(float)
        ref[ref < dark] = np.nan
        return ref

    def tile_km(self, shape: tuple[int, int]) -> tuple[float, float]:
        """(south, east) sides of a tile when the image is cut into ``shape`` tiles."""
        return self.height_km / shape[0], self.width_km / shape[1]


def framelet_axes(corners: dict[str, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """The first framelet's sides from its upper left corner, as (east, south) km: toward upper right, toward lower left."""
    lat0, lon0 = corners["UL"]
    u = np.array([float(c) for c in ground_km(*corners["UR"], lat0, lon0)])
    v = np.array([float(c) for c in ground_km(*corners["LL"], lat0, lon0)])
    if min(np.hypot(*u), np.hypot(*v)) <= 0:
        raise ValueError("the framelet's corners coincide")
    return u, v


def strip_ends(valid: np.ndarray) -> dict[str, tuple[int, int, int]]:
    """First and last line with data in the lowest and in the highest sample that has any: where a strip starts or ends."""
    valid = np.asarray(valid, bool)
    cols = np.flatnonzero(valid.any(0))
    if cols.size == 0:
        raise ValueError("the image is empty")
    out = {}
    for key, c in (("lo", int(cols[0])), ("hi", int(cols[-1]))):
        rows = np.flatnonzero(valid[:, c])
        out[key] = (int(rows[0]), int(rows[-1]), c)
    return out


def anchor(ends: dict[str, tuple[int, int, int]], orient: Orientation) -> tuple[int, int]:
    """(line, sample) taken for the first framelet's upper left corner. Good to a framelet's width; the search does the rest."""
    first, last, col = ends[orient.first]
    return (first if orient.line == 1 else last), col


def place(
    img: np.ndarray, east: np.ndarray, south: np.ndarray, origin: ArrayLike, u_hat: ArrayLike, v_hat: ArrayLike,
    at: tuple[int, int], orient: Orientation, pixel_km: float,
) -> np.ndarray:  # fmt: skip
    """The strip sampled (nearest pixel) at ground points ``east``, ``south`` (km, same frame as ``origin``).

    ``origin`` is the first framelet's upper left corner, ``u_hat`` and ``v_hat`` unit vectors along its sides
    (``framelet_axes``), ``at`` that corner's (line, sample) in ``img`` and ``pixel_km`` the size of a pixel of ``img``.
    """
    if pixel_km <= 0:
        raise ValueError("pixel size must be positive")
    m = np.column_stack([orient.line * pixel_km * np.asarray(u_hat, float), orient.sample * pixel_km * np.asarray(v_hat, float)])
    inv = np.linalg.inv(m)
    de, ds = np.asarray(east, float) - float(origin[0]), np.asarray(south, float) - float(origin[1])
    line = np.rint(at[0] + inv[0, 0] * de + inv[0, 1] * ds).astype(int)
    sample = np.rint(at[1] + inv[1, 0] * de + inv[1, 1] * ds).astype(int)
    ok = (line >= 0) & (line < img.shape[0]) & (sample >= 0) & (sample < img.shape[1])
    out = np.full(de.shape, np.nan)
    out[ok] = img[line[ok], sample[ok]]
    return out


def _corr(big: np.ndarray, small: np.ndarray, n: int) -> np.ndarray:
    """sum over the small array of big[i + y, j + x] * small[y, x], for i, j in 0..n-1."""
    f = np.fft.irfft2(np.fft.rfft2(big) * np.conj(np.fft.rfft2(small, s=big.shape)), s=big.shape)
    return f[:n, :n]


def masked_shift(
    moving: np.ndarray, ref: np.ndarray, reach: int, min_overlap: int = 400, guard: int = 3
) -> tuple[int, int, float, float] | None:
    """Shift of ``ref`` inside ``moving`` (larger by ``reach`` on every side) that correlates best where both have data.

    Returns (dy, dx, r, r_elsewhere): ``ref`` lies on ``moving[reach + dy:, reach + dx:]``; ``r_elsewhere`` is the best
    correlation more than ``guard`` pixels from the peak, the level chance reaches in this pair. None when no shift
    has ``min_overlap`` pixels in common. Missing data are NaN in either image.
    """
    if moving.shape != (ref.shape[0] + 2 * reach, ref.shape[1] + 2 * reach) or reach < 1:
        raise ValueError("moving must be larger than ref by reach on every side")
    ma, mb = np.isfinite(moving), np.isfinite(ref)
    a, b = np.where(ma, moving, 0.0), np.where(mb, ref, 0.0)
    a, b = a - a[ma].mean() if ma.any() else a, b - b[mb].mean() if mb.any() else b
    a, b = np.where(ma, a, 0.0), np.where(mb, b, 0.0)
    k = 2 * reach + 1
    fa, fb = ma.astype(float), mb.astype(float)
    n = np.rint(_corr(fa, fb, k))
    enough = n >= max(min_overlap, 3)
    if not enough.any():
        return None
    nn = np.maximum(n, 1.0)
    sa, sb = _corr(a, fb, k), _corr(fa, b, k)
    cov = _corr(a, b, k) - sa * sb / nn
    va, vb = _corr(a * a, fb, k) - sa * sa / nn, _corr(fa, b * b, k) - sb * sb / nn
    r = np.where(enough & (va > 1e-12) & (vb > 1e-12), cov / np.sqrt(np.maximum(va * vb, 1e-24)), -1.0)
    i, j = np.unravel_index(int(r.argmax()), r.shape)
    far = r.copy()
    far[max(i - guard, 0):i + guard + 1, max(j - guard, 0):j + guard + 1] = -1.0
    return int(i - reach), int(j - reach), float(r[i, j]), float(far.max())


def _scatter(v: np.ndarray) -> float:
    s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    if s <= 0:
        raise ValueError("the values do not vary")
    return s


def standardised_difference(values: ArrayLike, inside: ArrayLike, outside: ArrayLike, min_pixels: int = 1) -> float:
    """Median inside minus median outside, in units of the robust scatter of both together.

    Unchanged by any gain and offset applied to ``values``: the comparison the archive's display stretch allows.
    """
    v = np.asarray(values, float)
    a, b = np.asarray(inside, bool) & np.isfinite(v), np.asarray(outside, bool) & np.isfinite(v)
    if min(a.sum(), b.sum()) < max(min_pixels, 1):
        raise ValueError("too few pixels on one side")
    return float((np.median(v[a]) - np.median(v[b])) / _scatter(v[a | b]))


def colour_residual(short: ArrayLike, long: ArrayLike, clip: float = 4.0) -> np.ndarray:
    """What a short-wavelength filter shows beyond a straight line in a long-wavelength one, in units of its scatter.

    Positive: bluer than this image's pixels of the same brightness. A linear stretch of either filter leaves it
    unchanged (the line absorbs gain and offset), which a ratio of the two would not survive.
    """
    s, lo = np.asarray(short, float), np.asarray(long, float)
    ok = np.isfinite(s) & np.isfinite(lo)
    if ok.sum() < 10:
        raise ValueError("too few pixels with both filters")
    keep = ok.copy()
    for _ in range(2):
        slope, cut = np.polyfit(lo[keep], s[keep], 1)
        res = s - (slope * lo + cut)
        sd = _scatter(res[keep])
        keep = ok & (np.abs(res) < clip * sd)
    return np.where(ok, res / sd, np.nan)


def binned(a: np.ndarray, factor: int) -> np.ndarray:
    """Mean of factor x factor pixels, NaN where fewer than half have data (0 is no data in the archive's files)."""
    if factor < 1:
        raise ValueError("the binning factor must be 1 or more")
    h, w = a.shape[0] // factor * factor, a.shape[1] // factor * factor
    out = np.empty((h // factor, w // factor), np.float32)
    step = 512 * factor
    for i in range(0, h, step):  # in slabs: the files are memory maps of 60 million pixels
        x = np.asarray(a[i:min(i + step, h), :w], np.float32)
        x = x.reshape(x.shape[0] // factor, factor, w // factor, factor)
        n = (x > 0).sum((1, 3))
        out[i // factor:i // factor + x.shape[0]] = np.where(n > factor * factor / 2, x.sum((1, 3)) / np.maximum(n, 1), np.nan)
    return out


def _box(z: np.ndarray, width: int) -> np.ndarray:
    """Sum over a width x width window centred on each pixel (zero beyond the edge)."""
    k = width // 2
    c = np.cumsum(np.pad(z, ((k + 1, k), (0, 0))), axis=0)
    z = c[width:] - c[:-width]
    c = np.cumsum(np.pad(z, ((0, 0), (k + 1, k))), axis=1)
    return c[:, width:] - c[:, :-width]


def highpass(z: np.ndarray, sigma: float) -> np.ndarray:
    """``z`` less its smooth part (three box blurs, close to a Gaussian of ``sigma`` pixels), gaps left out of the blur."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    width = max(round(float(np.sqrt(4 * sigma * sigma + 1))) | 1, 3)
    m = np.isfinite(z)
    f, w = np.where(m, z, 0.0).astype(float), m.astype(float)
    for _ in range(3):
        f, w = _box(f, width), _box(w, width)
    full = float(width) ** 6
    return np.where(m & (w > 0.5 * full), z - f / np.maximum(w, 1e-9), np.nan)


def search(
    img: np.ndarray, pixel_km: float, origin: ArrayLike, u_hat: ArrayLike, v_hat: ArrayLike, ref: np.ndarray, reach: int,
    smooth: float, guard: int = 3, min_overlap: int = 400, orientations: tuple[Orientation, ...] = ORIENTATIONS,
) -> list[Match]:  # fmt: skip
    """Each arrangement's best place for the strip on a reference image, best first.

    ``ref`` is north up with pixels of ``pixel_km`` (those of ``img``), its first pixel's corner the frame's zero;
    ``origin`` is where the label puts the first framelet's upper left corner in that frame (km east, south).
    Both are compared after ``highpass(smooth)``; the label may be wrong by up to ``reach`` pixels.
    """
    rows, cols = np.mgrid[-reach:ref.shape[0] + reach, -reach:ref.shape[1] + reach]
    east, south = (cols + 0.5) * pixel_km, (rows + 0.5) * pixel_km
    ref_hp = highpass(ref, smooth)
    ends = strip_ends(np.isfinite(img))
    o_xy, u_xy, v_xy = (tuple(float(c) for c in np.asarray(x, float)) for x in (origin, u_hat, v_hat))
    out = []
    for o in orientations:
        at = anchor(ends, o)
        moved = highpass(place(img, east, south, o_xy, u_xy, v_xy, at, o, pixel_km), smooth)
        got = masked_shift(moved, ref_hp, reach, min_overlap=min_overlap, guard=guard)
        if got is not None:
            out.append(Match(o, at, got[0], got[1], got[2], got[3], max(abs(got[0]), abs(got[1])) >= reach, o_xy, u_xy, v_xy, pixel_km))
    return sorted(out, key=lambda m: -m.r)


def tile_means(img: np.ndarray, match: Match, shape: tuple[int, int], tile_km: float | tuple[float, float], sub: int = 3) -> np.ndarray:
    """The placed strip averaged over each tile of a grid that starts at the frame's zero (sub x sub points a tile).

    ``tile_km`` is a tile's side, or its (south, east) sides when the frame's two axes are scaled apart.
    """
    ts, te = (tile_km, tile_km) if np.isscalar(tile_km) else tile_km
    acc, n = np.zeros(shape), np.zeros(shape)
    ty, tx = np.mgrid[:shape[0], :shape[1]]
    for a in range(sub):
        for b in range(sub):
            south = (ty + (a + 0.5) / sub) * ts + match.dy * match.pixel_km
            east = (tx + (b + 0.5) / sub) * te + match.dx * match.pixel_km
            v = place(img, east, south, match.origin, match.u_hat, match.v_hat, match.at, match.orient, match.pixel_km)
            ok = np.isfinite(v)
            acc[ok] += v[ok]
            n[ok] += 1
    return np.where(n >= sub * sub / 2, acc / np.maximum(n, 1), np.nan)
