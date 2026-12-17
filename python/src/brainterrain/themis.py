"""THEMIS map-projected temperature images (PBT): labels, pixels, frost points and matched temperature differences.

The PBT products (Christensen et al., ODTGEO volumes at ASU) are band-9 brightness temperatures on a sinusoidal map.
This module reads their PDS3 labels and pixels and compares temperatures inside and outside a mask within strata
(slope and facing), so that illumination differs as little as possible between the two groups. numpy only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_VALUE = re.compile(r'^\s*([A-Z0-9_^:]+)\s*=\s*("[^"]*"|[^<\r\n]*)', re.MULTILINE)


def _convert(raw: str) -> Any:
    raw = raw.strip()
    if raw.startswith('"'):
        return raw.strip('"').strip()
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def label_value(text: str, key: str, obj: str | None = None) -> Any:
    """The first value of ``key`` in a PDS3 label, inside ``OBJECT = obj`` when given (units in <> dropped)."""
    if obj is not None:
        m = re.search(
            rf"^\s*OBJECT\s*=\s*{re.escape(obj)}\s*$(.*?)^\s*END_OBJECT\s*=\s*{re.escape(obj)}\s*$",
            text,
            re.MULTILINE | re.DOTALL,
        )
        if m is None:
            raise KeyError(f"label has no object {obj}")
        text = m.group(1)
    for m in _VALUE.finditer(text):
        if m.group(1) == key:
            return _convert(m.group(2))
    raise KeyError(f"label has no {key}")


@dataclass(frozen=True)
class SinusoidalGrid:
    """A sinusoidal map grid (spherical, east longitude): line = s L0 - lat r, sample = s S0 + (lon - lon0) cos(lat) r.

    PDS3 products write the projection offsets with either sign; ``sign`` is chosen so that the top row is the
    product's maximum latitude. Pixels are 0-based, centred on integers.
    """

    lines: int
    samples: int
    center_lon: float
    resolution: float  # pixels per degree
    line_offset: float
    sample_offset: float
    sign: int

    @classmethod
    def from_label(cls, text: str) -> SinusoidalGrid:
        def proj(
            key: str,
        ) -> Any:  # version 1 labels write the projection at the top level
            try:
                return label_value(text, key, obj="IMAGE_MAP_PROJECTION")
            except KeyError:
                return label_value(text, key)

        kind = str(proj("MAP_PROJECTION_TYPE"))
        if kind != "SINUSOIDAL":
            raise ValueError(f"projection is {kind}, not SINUSOIDAL")
        try:
            direction = str(proj("POSITIVE_LONGITUDE_DIRECTION"))
        except KeyError:  # version 1 THEMIS labels omit it; their longitudes are east
            direction = "EAST"
        if direction != "EAST":
            raise ValueError("only east-positive longitudes are handled")
        res = float(proj("MAP_RESOLUTION"))
        lo = float(proj("LINE_PROJECTION_OFFSET"))
        so = float(proj("SAMPLE_PROJECTION_OFFSET"))
        top = float(proj("MAXIMUM_LATITUDE"))
        sign = 1 if abs(lo - top * res) <= abs(-lo - top * res) else -1
        return cls(
            lines=int(label_value(text, "LINES", obj="IMAGE")),
            samples=int(label_value(text, "LINE_SAMPLES", obj="IMAGE")),
            center_lon=float(proj("CENTER_LONGITUDE")),
            resolution=res,
            line_offset=lo,
            sample_offset=so,
            sign=sign,
        )

    def pixel(self, lon: ArrayLike, lat: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        dlon = (lon - self.center_lon + 180.0) % 360.0 - 180.0
        line = self.sign * self.line_offset - lat * self.resolution - 0.5
        sample = (
            self.sign * self.sample_offset
            + dlon * np.cos(np.radians(lat)) * self.resolution
            - 0.5
        )
        return line, sample

    def lonlat(
        self, line: ArrayLike, sample: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        line, sample = np.asarray(line, float), np.asarray(sample, float)
        lat = (self.sign * self.line_offset - line - 0.5) / self.resolution
        dlon = (sample + 0.5 - self.sign * self.sample_offset) / (
            self.resolution * np.cos(np.radians(lat))
        )
        return (self.center_lon + dlon) % 360.0, lat


_DTYPES = {
    ("PC_REAL", 32): "<f4",
    ("IEEE_REAL", 32): ">f4",
    ("UNSIGNED_INTEGER", 8): "u1",
    ("MSB_UNSIGNED_INTEGER", 8): "u1",
    ("LSB_UNSIGNED_INTEGER", 16): "<u2",
    ("MSB_UNSIGNED_INTEGER", 16): ">u2",
    ("LSB_INTEGER", 16): "<i2",
    ("MSB_INTEGER", 16): ">i2",
}


def decode_image(raw: bytes, label: str, lines: int, samples: int) -> np.ndarray:
    """Rows of a PDS3 image as float temperatures: scaled and offset, the null constant as NaN."""
    kind = str(label_value(label, "SAMPLE_TYPE", obj="IMAGE"))
    bits = int(label_value(label, "SAMPLE_BITS", obj="IMAGE"))
    dtype = _DTYPES.get((kind, bits))
    if dtype is None:
        raise ValueError(f"unhandled sample type {kind} of {bits} bits")
    need = lines * samples * bits // 8
    if len(raw) < need:
        raise ValueError(
            f"{len(raw)} bytes for {lines} x {samples} pixels of {bits} bits"
        )
    dn = np.frombuffer(raw[:need], dtype=dtype).reshape(lines, samples)
    null = float(label_value(label, "NULL_CONSTANT", obj="IMAGE"))
    try:
        scale = float(label_value(label, "SCALING_FACTOR", obj="IMAGE"))
        offset = float(label_value(label, "OFFSET", obj="IMAGE"))
    except KeyError:
        scale, offset = 1.0, 0.0
    out = dn.astype(np.float64) * scale + offset
    out[dn == null] = np.nan
    return out


def ice_vapour_pressure(t_k: float) -> float:
    """Saturation vapour pressure over water ice (Pa), Murphy & Koop (2005) eq. 7; valid above 110 K."""
    if t_k <= 0:
        raise ValueError("temperature must be positive")
    return math.exp(
        9.550426 - 5723.265 / t_k + 3.53068 * math.log(t_k) - 0.00728332 * t_k
    )


def water_frost_point(p_pa: float) -> float:
    """Temperature (K) at which water vapour of partial pressure ``p_pa`` saturates over ice."""
    if p_pa <= 0:
        raise ValueError("vapour pressure must be positive")
    lo, hi = 110.0, 273.16
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if ice_vapour_pressure(mid) < p_pa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def co2_frost_point(p_pa: float) -> float:
    """CO2 frost point (K) at pressure ``p_pa``: T = 3148 / (23.102 - ln(p / 100 Pa)) (James et al. 1992)."""
    if p_pa <= 0:
        raise ValueError("pressure must be positive")
    return 3148.0 / (23.102 - math.log(p_pa / 100.0))


@dataclass(frozen=True)
class Difference:
    difference: float  # inside minus outside, strata weighted by the inside count
    n_target: int
    n_control: int
    n_strata: int


def matched_difference(
    values: ArrayLike, target: ArrayLike, stratum: ArrayLike, min_n: int = 5
) -> Difference:
    """Median of the target minus median of the control within each stratum, averaged with the target counts as
    weights. Strata with fewer than ``min_n`` finite values on either side are left out."""
    v = np.asarray(values, float)
    t = np.asarray(target, bool)
    s = np.asarray(stratum)
    if not (v.shape == t.shape == s.shape):
        raise ValueError("values, target and stratum must have the same length")
    ok = np.isfinite(v)
    diffs, weights, n_t, n_c = [], [], 0, 0
    for k in np.unique(s[ok]):
        a = v[ok & (s == k) & t]
        b = v[ok & (s == k) & ~t]
        if len(a) < min_n or len(b) < min_n:
            continue
        diffs.append(float(np.median(a) - np.median(b)))
        weights.append(len(a))
        n_t += len(a)
        n_c += len(b)
    if not diffs:
        return Difference(math.nan, 0, 0, 0)
    return Difference(float(np.average(diffs, weights=weights)), n_t, n_c, len(diffs))


def sign_test(k: int, n: int) -> float:
    """Two-sided sign test: the chance of k or fewer (or as few on the other side) of n under a fair coin."""
    if n < 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def period_of(incidence: float, local_time: float) -> str:
    """morning or afternoon with the sun up (incidence under 88 degrees), else predawn or evening."""
    if not 0.0 <= local_time < 24.0:
        raise ValueError("local time must be in [0, 24) hours")
    if incidence < 88.0:
        return "morning" if local_time < 12.0 else "afternoon"
    return "predawn" if local_time < 12.0 else "evening"
