"""Seasonal frost from repeat CTX images: geometry, shading, registration and tile brightness.

CTX EDRs carry no map; the PDS index gives each image's four corners. A point is placed in the raw image by
the bilinear map through those corners, then the image is registered to shaded relief of the HiRISE terrain
model lit by the same sun (computed from the index's sub-solar point), which removes the pointing error.
Brightness is then compared inside and outside brain coral by rank (the stratified AUC of
brainterrain.contrast), so the camera's square-root companding, gain and offset do not matter.

Conventions: longitudes east, planetocentric latitudes (the CTX index's areographic ones are converted); image rows run south, columns east; azimuths
clockwise from north; incidence from the vertical.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class CornerGeometry:
    """Bilinear map from raw image (line, sample) to (lon, lat) through the four corners."""

    lon: np.ndarray  # UL, UR, LR, LL
    lat: np.ndarray
    lines: int
    samples: int

    @classmethod
    def from_corners(
        cls, corners: Sequence[tuple[float, float]], lines: int, samples: int
    ) -> CornerGeometry:
        """``corners``: (lon east, lat) of upper left, upper right, lower right, lower left."""
        c = np.asarray(corners, dtype=float)
        if c.shape != (4, 2):
            raise ValueError("four (lon, lat) corners are needed")
        if lines < 2 or samples < 2:
            raise ValueError("an image needs at least two lines and two samples")
        lon = c[:, 0].copy()
        lon = lon[0] + (lon - lon[0] + 180.0) % 360.0 - 180.0  # no jump across 0/360
        return cls(lon, c[:, 1].copy(), int(lines), int(samples))

    def _bilinear(self, u: np.ndarray, v: np.ndarray, q: np.ndarray) -> np.ndarray:
        ul, ur, lr, ll = q
        return ul * (1 - u) * (1 - v) + ur * (1 - u) * v + lr * u * v + ll * u * (1 - v)

    def forward(
        self, line: ArrayLike, sample: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        u = np.asarray(line, float) / (self.lines - 1)
        v = np.asarray(sample, float) / (self.samples - 1)
        return self._bilinear(u, v, self.lon), self._bilinear(u, v, self.lat)

    def inverse(
        self, lon: ArrayLike, lat: ArrayLike, iterations: int = 8
    ) -> tuple[np.ndarray, np.ndarray]:
        """(line, sample) of each point, by Newton steps on the bilinear map."""
        x = self.lon[0] + (np.asarray(lon, float) - self.lon[0] + 180.0) % 360.0 - 180.0
        y = np.asarray(lat, float)
        u = np.full(np.broadcast(x, y).shape, 0.5)
        v = np.full_like(u, 0.5)
        ul, ur, lr, ll = self.lon
        al, ar, br, bl = self.lat
        for _ in range(iterations):
            fx = self._bilinear(u, v, self.lon) - x
            fy = self._bilinear(u, v, self.lat) - y
            dxu = -ul * (1 - v) - ur * v + lr * v + ll * (1 - v)
            dxv = -ul * (1 - u) + ur * (1 - u) + lr * u - ll * u
            dyu = -al * (1 - v) - ar * v + br * v + bl * (1 - v)
            dyv = -al * (1 - u) + ar * (1 - u) + br * u - bl * u
            det = dxu * dyv - dxv * dyu
            u = u - (fx * dyv - fy * dxv) / det
            v = v - (fy * dxu - fx * dyu) / det
        return u * (self.lines - 1), v * (self.samples - 1)


MARS_A_M, MARS_B_M = (
    3_396_190.0,
    3_376_200.0,
)  # IAU 2000 ellipsoid, the PDS index's areographic latitudes


def graphic_to_centric(lat: ArrayLike) -> np.ndarray:
    """Areographic (planetographic, as in the CTX index) to planetocentric latitude (as HiRISE), degrees."""
    return np.degrees(
        np.arctan(
            (MARS_B_M / MARS_A_M) ** 2 * np.tan(np.radians(np.asarray(lat, float)))
        )
    )


def map_to_lonlat(
    east_m: ArrayLike,
    north_m: ArrayLike,
    radius_m: float,
    center_lat: float,
    center_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular map metres (HiRISE products: y = R lat, x = R cos(lat0) (lon - lon0)) to lon, lat."""
    if radius_m <= 0:
        raise ValueError("radius must be positive")
    lat = np.degrees(np.asarray(north_m, float) / radius_m)
    lon = center_lon + np.degrees(
        np.asarray(east_m, float) / (radius_m * math.cos(math.radians(center_lat)))
    )
    return lon, lat


def sun_direction(
    lat: float, lon: float, sub_lat: float, sub_lon: float
) -> tuple[float, float]:
    """Sun azimuth (clockwise from north) and incidence (degrees) at a point, from the sub-solar point."""
    p1, p2 = math.radians(lat), math.radians(sub_lat)
    dl = math.radians(sub_lon - lon)
    cos_i = math.sin(p1) * math.sin(p2) + math.cos(p1) * math.cos(p2) * math.cos(dl)
    inc = math.degrees(math.acos(max(-1.0, min(1.0, cos_i))))
    az = math.degrees(
        math.atan2(
            math.sin(dl) * math.cos(p2),
            math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl),
        )
    )
    return az % 360.0, inc


def hillshade(
    z: ArrayLike, scale: float, sun_az: float, incidence: float
) -> np.ndarray:
    """Cosine of the local incidence (Lambert shading; negative where self-shadowed). Rows south, columns east."""
    a = np.asarray(z, float)
    if scale <= 0:
        raise ValueError("scale must be positive")
    gs, ge = np.gradient(a, scale)  # d/d(south), d/d(east)
    az, inc = math.radians(sun_az), math.radians(incidence)
    sun = np.array(
        [math.sin(az) * math.sin(inc), math.cos(az) * math.sin(inc), math.cos(inc)]
    )  # east, north, up
    nx, ny = (
        -ge,
        gs,
    )  # normal (east, north, up) of z(east, north): (-dz/de, -dz/dn, 1), dz/dn = -dz/ds
    return (nx * sun[0] + ny * sun[1] + sun[2]) / np.sqrt(nx * nx + ny * ny + 1.0)


def _box_sum(a: np.ndarray, h: int, w: int) -> np.ndarray:
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def register(ref: ArrayLike, img: ArrayLike, max_shift: int) -> tuple[int, int, float]:
    """Offset (dr, dc) where ``img[max_shift + dr :, max_shift + dc :]`` best matches ``ref``, and its
    normalized cross-correlation. ``img`` is ``ref``'s shape plus ``max_shift`` on every side; NaN counts as 0."""
    r = np.nan_to_num(np.asarray(ref, float))
    m = np.nan_to_num(np.asarray(img, float))
    h, w = r.shape
    if m.shape != (h + 2 * max_shift, w + 2 * max_shift):
        raise ValueError("img must be ref padded by max_shift on every side")
    r = r - r.mean()
    rn = math.sqrt(float((r * r).sum()))
    if rn == 0:
        raise ValueError("reference has no contrast")
    shape = (m.shape[0] + h, m.shape[1] + w)
    cc = np.real(
        np.fft.irfft2(np.fft.rfft2(m, shape) * np.conj(np.fft.rfft2(r, shape)), shape)
    )
    cc = cc[: 2 * max_shift + 1, : 2 * max_shift + 1]  # windows that lie inside img
    s1 = _box_sum(m, h, w)
    s2 = _box_sum(m * m, h, w)
    var = s2 - s1 * s1 / (h * w)
    ncc = cc / (rn * np.sqrt(np.maximum(var, 1e-12)))
    i, j = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    return int(i) - max_shift, int(j) - max_shift, float(ncc[i, j])


def box_mean(a: ArrayLike, n: int) -> np.ndarray:
    """Mean over an n x n box (n odd), edges reflected; NaN counts as the array mean."""
    if n < 1 or n % 2 == 0:
        raise ValueError("box size must be odd and positive")
    x = np.asarray(a, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    p = n // 2
    return _box_sum(np.pad(x, p, mode="reflect"), n, n) / (n * n)


def band_pass(a: ArrayLike, small: int = 3, large: int = 63) -> np.ndarray:
    """Box-smoothed over ``small`` pixels less the box mean over ``large``: features between the two scales."""
    s = box_mean(a, small)
    return s - box_mean(s, large)


def edge_strength(a: ArrayLike, small: int = 3, large: int = 63) -> np.ndarray:
    """Gradient magnitude, less its mean over ``large``: edges whichever side the sun lights them from."""
    gy, gx = np.gradient(box_mean(a, small))
    g = np.hypot(gx, gy)
    return g - box_mean(g, large)


def block_median(a: ArrayLike, n: int) -> np.ndarray:
    """Median of each n x n block (NaN ignored); trailing rows and columns that do not fill a block are dropped."""
    x = np.asarray(a, float)
    if n < 1:
        raise ValueError("block size must be at least 1")
    h, w = x.shape[0] // n, x.shape[1] // n
    blocks = x[: h * n, : w * n].reshape(h, n, w, n).swapaxes(1, 2).reshape(h, w, n * n)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(blocks, axis=2)


@dataclass(frozen=True)
class SeasonalExcess:
    """Brightness contrast in the cold season beyond what the sun angle gives in the frost-free season."""

    slope_per_deg: float  # trend of the contrast with incidence in frost-free images
    intercept: float
    rms: float  # scatter of frost-free images about the trend
    excess: np.ndarray  # every image's contrast less the trend
    cold_median: float  # median excess of the cold-season images
    p: float  # two-sided permutation p that cold and frost-free excesses come from one distribution
    n_free: int
    n_cold: int


def seasonal_excess(
    ls: ArrayLike,
    incidence: ArrayLike,
    contrast: ArrayLike,
    free: tuple[float, float] = (0.0, 180.0),
    n_perm: int = 5000,
    seed: int = 0,
) -> SeasonalExcess:
    """Fit contrast against incidence over frost-free images (Ls in ``free``), then compare the rest with them.

    The trend is the shading of the terrain under a lower sun; what the cold season adds beyond it is the frost
    signal. The p-value permutes the season labels of the excesses (difference of medians).
    """
    lsv, inc, c = (np.asarray(x, float) for x in (ls, incidence, contrast))
    if not (lsv.shape == inc.shape == c.shape):
        raise ValueError("ls, incidence and contrast must have the same length")
    ok = np.isfinite(lsv) & np.isfinite(inc) & np.isfinite(c)
    lsv, inc, c = lsv[ok], inc[ok], c[ok]
    is_free = (lsv >= free[0]) & (lsv < free[1])
    if is_free.sum() < 3:
        raise ValueError("at least three frost-free images are needed")
    slope, intercept = np.polyfit(inc[is_free], c[is_free], 1)
    ex = c - (slope * inc + intercept)
    rms = float(np.std(ex[is_free], ddof=2)) if is_free.sum() > 2 else float("nan")
    cold = ex[~is_free]
    if not len(cold):
        return SeasonalExcess(
            float(slope),
            float(intercept),
            rms,
            ex,
            float("nan"),
            float("nan"),
            int(is_free.sum()),
            0,
        )
    obs = abs(np.median(cold) - np.median(ex[is_free]))
    rng = np.random.default_rng(seed)
    k = 0
    for _ in range(n_perm):
        lab = rng.permutation(is_free)
        k += abs(np.median(ex[~lab]) - np.median(ex[lab])) >= obs - 1e-12
    return SeasonalExcess(
        float(slope),
        float(intercept),
        rms,
        ex,
        float(np.median(cold)),
        (k + 1) / (n_perm + 1),
        int(is_free.sum()),
        len(cold),
    )


def cast_shadow(z: ArrayLike, scale: float, sun_az: float, incidence: float, max_m: float = 60.0) -> np.ndarray:
    """True where the ground is in another's shadow: some point toward the sun within ``max_m`` rises above the
    sun line. Rows south, columns east; NaN heights cast and receive no shadow."""
    a = np.asarray(z, float)
    if scale <= 0 or max_m <= 0:
        raise ValueError("scale and max_m must be positive")
    if not 0 <= incidence < 90:
        return np.ones(a.shape, bool) if incidence >= 90 else np.zeros(a.shape, bool)
    az = math.radians(sun_az)
    de, dn = math.sin(az), math.cos(az)  # toward the sun: east, north
    cot = scale / math.tan(math.radians(incidence))  # sun line rise per post of ground distance
    h, w = a.shape
    filled = np.where(np.isfinite(a), a, -np.inf)
    shadow = np.zeros(a.shape, bool)
    for k in range(1, int(max_m / scale) + 1):
        dr, dc = round(-k * dn), round(k * de)  # one step toward the sun in rows (south) and columns (east)
        if abs(dr) >= h or abs(dc) >= w:
            break
        src = filled[max(dr, 0) : h + min(dr, 0), max(dc, 0) : w + min(dc, 0)]
        dst = (slice(max(-dr, 0), h + min(-dr, 0)), slice(max(-dc, 0), w + min(-dc, 0)))
        shadow[dst] |= src > a[dst] + math.hypot(dr, dc) * cot  # metres along the ground times the sun line's slope
    return shadow & np.isfinite(a)


def lambert_image(z: ArrayLike, scale: float, sun_az: float, incidence: float) -> np.ndarray:
    """Brightness of uniform Lambertian ground: cosine of local incidence, zero in cast or self shadow."""
    s = np.clip(hillshade(z, scale, sun_az, incidence), 0.0, None)
    s[cast_shadow(z, scale, sun_az, incidence)] = 0.0
    s[~np.isfinite(np.asarray(z, float))] = np.nan
    return s
