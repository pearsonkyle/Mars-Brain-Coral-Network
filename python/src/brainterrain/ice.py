"""Ground-ice evidence around HiRISE images: distances on Mars, map sampling in a disc and a ring, and ice exposures.

Pure numpy and pandas: the rasters and tables are read by ``story/sample_ice.py`` and handed in as arrays.

* ``great_circle_km`` / ``nearest_km`` / ``count_within``: arcs on a sphere of the Mars mean radius.
* ``ring_offsets`` / ``disc_ring_sample``: a value at the image (a disc) against its surroundings (a ring),
  on an equirectangular grid whose east-west pixel shrinks with cos(latitude).
* ``grid_lookup``: a regular latitude-longitude table (the Odyssey GRS maps) read at points.
* ``classify_exposure_title`` / ``cluster_sites``: HiRISE observations aimed at ice exposed by new impacts or
  in scarps, from their titles, merged into sites.
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

MARS_RADIUS_KM = 3396.19


def great_circle_km(
    lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike
) -> np.ndarray:
    """Arc length in km between points given in degrees (haversine)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = p2 - p1
    dlon = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    h = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * MARS_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def _pairwise_km(
    lat: np.ndarray, lon: np.ndarray, tlat: np.ndarray, tlon: np.ndarray
) -> np.ndarray:
    return great_circle_km(lat[:, None], lon[:, None], tlat[None, :], tlon[None, :])


def nearest_km(
    lat: ArrayLike, lon: ArrayLike, tlat: ArrayLike, tlon: ArrayLike, chunk: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Distance to the nearest target and its index for every point (nan and -1 when there are no targets)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    tlat, tlon = np.asarray(tlat, float), np.asarray(tlon, float)
    d = np.full(len(lat), np.nan)
    idx = np.full(len(lat), -1, dtype=np.int64)
    if len(tlat) == 0:
        return d, idx
    for s in range(0, len(lat), chunk):
        dd = _pairwise_km(lat[s : s + chunk], lon[s : s + chunk], tlat, tlon)
        idx[s : s + chunk] = dd.argmin(axis=1)
        d[s : s + chunk] = dd.min(axis=1)
    return d, idx


def count_within(
    lat: ArrayLike,
    lon: ArrayLike,
    tlat: ArrayLike,
    tlon: ArrayLike,
    radius_km: float,
    chunk: int = 2048,
) -> np.ndarray:
    """Number of targets within ``radius_km`` of each point."""
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    tlat, tlon = np.asarray(tlat, float), np.asarray(tlon, float)
    out = np.zeros(len(lat), dtype=np.int64)
    if len(tlat) == 0:
        return out
    for s in range(0, len(lat), chunk):
        out[s : s + chunk] = (
            _pairwise_km(lat[s : s + chunk], lon[s : s + chunk], tlat, tlon)
            <= radius_km
        ).sum(1)
    return out


def ring_offsets(
    pixel_km: float, lat: float, r_in_km: float, r_out_km: float
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column offsets of the pixels between ``r_in_km`` and ``r_out_km`` of a centre at ``lat``.

    ``pixel_km`` is the pixel size north-south (and east-west at the equator). ``r_in_km = 0`` gives a disc.
    """
    if pixel_km <= 0 or r_out_km <= 0 or r_in_km < 0 or r_in_km >= r_out_km:
        raise ValueError("need pixel_km > 0 and 0 <= r_in_km < r_out_km")
    if abs(lat) >= 89.0:
        raise ValueError("latitude too close to a pole for an equirectangular ring")
    px_x = pixel_km * np.cos(np.radians(lat))
    nr = int(np.ceil(r_out_km / pixel_km))
    nc = int(np.ceil(r_out_km / px_x))
    dr, dc = np.mgrid[-nr : nr + 1, -nc : nc + 1]
    dist = np.hypot(dr * pixel_km, dc * px_x)
    m = (dist <= r_out_km) & (dist >= r_in_km)
    return dr[m], dc[m]


def disc_ring_sample(
    arr: np.ndarray,
    rows: ArrayLike,
    cols: ArrayLike,
    lats: ArrayLike,
    pixel_km: float,
    disc_km: float,
    ring_km: tuple[float, float],
    nodata: Callable[[np.ndarray], np.ndarray],
    lat_step: float = 0.5,
    ring_stat: Callable[[np.ndarray], float] = np.median,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean within ``disc_km`` of each centre, ``ring_stat`` of the ring (median), and its count of valid pixels.

    Pixels off the grid or flagged by ``nodata`` are left out; nan where none are left. Offsets are built
    once per ``lat_step`` of latitude.
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    lats = np.asarray(lats, float)
    h, w = arr.shape
    centre = np.full(len(rows), np.nan)
    ring = np.full(len(rows), np.nan)
    n_ring = np.zeros(len(rows), dtype=np.int64)
    cache: dict[
        float, tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    ] = {}

    def values(r: int, c: int, off: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        rr, cc = r + off[0], c + off[1]
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        v = arr[rr[ok], cc[ok]].astype(float)
        return v[~nodata(v) & np.isfinite(v)]

    for i, (r, c, la) in enumerate(zip(rows, cols, lats, strict=True)):
        key = round(la / lat_step) * lat_step
        if key not in cache:
            cache[key] = (
                ring_offsets(pixel_km, key, 0.0, disc_km),
                ring_offsets(pixel_km, key, ring_km[0], ring_km[1]),
            )
        d_off, r_off = cache[key]
        v = values(r, c, d_off)
        if v.size:
            centre[i] = v.mean()
        v = values(r, c, r_off)
        n_ring[i] = v.size
        if v.size:
            ring[i] = ring_stat(v)
    return centre, ring, n_ring


def grid_lookup(
    table: pd.DataFrame, step: float, lat: ArrayLike, lon: ArrayLike
) -> np.ndarray:
    """Value of the ``step``-degree bin holding each point, from a table of bin centres ``lat, lon, value``.

    Longitudes of the table and the points may be -180..180 or 0..360.
    """
    if step <= 0:
        raise ValueError("step must be positive")
    if not {"lat", "lon", "value"} <= set(table.columns):
        raise ValueError("table needs lat, lon and value columns")
    n_lon = round(360.0 / step)
    n_lat = round(180.0 / step)
    grid = np.full((n_lat, n_lon), np.nan)
    ti = np.floor((table["lat"].to_numpy(float) + 90.0) / step).astype(int)
    tj = (
        np.floor(np.mod(table["lon"].to_numpy(float), 360.0) / step).astype(int) % n_lon
    )
    ok = (ti >= 0) & (ti < n_lat)
    grid[ti[ok], tj[ok]] = table["value"].to_numpy(float)[ok]
    i = np.clip(
        np.floor((np.asarray(lat, float) + 90.0) / step).astype(int), 0, n_lat - 1
    )
    j = np.floor(np.mod(np.asarray(lon, float), 360.0) / step).astype(int) % n_lon
    return grid[i, j]


_POSSIBLE = re.compile(r"\b(possible|candidate|probable|potential)\b", re.IGNORECASE)
_NEAR = re.compile(r"\bnear\b", re.IGNORECASE)
_IMPACT = re.compile(
    r"impact[- ]exposed ice|impact ice|ice exposed by impact|ice[- ]exposing (?:crater|impact)|"
    r"ice[- ]exposed impact|icy impact|fading ice|ice exposure in fresh impact|"
    r"new crater with ice|new impact site with possible ice",
    re.IGNORECASE,
)
_SCARP = re.compile(
    r"icy scarp|ice[- ]exposing scarp|scarp with ice|ice-rich scarp", re.IGNORECASE
)


def classify_exposure_title(title: str | None) -> str | None:
    """'impact', 'scarp', or their '_possible' forms when a HiRISE title names an ice exposure; else None.

    Only titles that say the ice is exposed (by a new impact or in a scarp) count; images "near" one do not.
    """
    if not isinstance(title, str) or _NEAR.search(title):
        return None
    for kind, pat in (("impact", _IMPACT), ("scarp", _SCARP)):
        if pat.search(title):
            return f"{kind}_possible" if _POSSIBLE.search(title) else kind
    return None


def cluster_sites(lat: ArrayLike, lon: ArrayLike, radius_km: float = 5.0) -> np.ndarray:
    """Label points so that any two within ``radius_km`` (and chains of them) share a label."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    n = len(lat)
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if n:
        d = _pairwise_km(lat, lon, lat, lon)
        for a, b in zip(*np.nonzero(np.triu(d <= radius_km, 1)), strict=True):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels


_ICY = {
    "Yes": "yes",
    "Yes (CTX)": "yes",
    "Probable": "possible",
    "Possible": "possible",
    "No": "no",
}
_SCARP_STATUS = {"C": "yes", "CM": "yes", "P": "possible", "L": "possible"}


def exposure_catalogue(
    s1: pd.DataFrame, s4: pd.DataFrame, extra: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Ice exposures of the Dundas et al. (2021) data release as one table: site, lat, lon, kind, icy, source.

    ``s1``: scarp sites (Status C, CM confirmed; P, L candidates). ``s4``: new craters poleward of 35° with their
    icy status (Yes and Yes (CTX) icy; Probable and Possible "possible"; No). ``extra`` adds later finds with
    columns lat, lon, kind, icy, source. Longitudes come back in 0..360.
    """
    bad = set(s4["Ice exposure?"]) - set(_ICY)
    if bad:
        raise ValueError(f"unexpected 'Ice exposure?' values {sorted(bad)}")
    bad = set(s1["Status"]) - set(_SCARP_STATUS)
    if bad:
        raise ValueError(f"unexpected scarp Status values {sorted(bad)}")
    scarps = pd.DataFrame(
        {
            "site": s1["Site ID"].str.strip(),
            "lat": s1["Latitude"].astype(float),
            "lon": s1["Longitude"].astype(float),
            "kind": "scarp",
            "icy": s1["Status"].map(_SCARP_STATUS),
            "source": "Dundas et al. 2021 Table S1",
        }
    )
    craters = pd.DataFrame(
        {
            "site": s4["Site ID"].str.strip(),
            "lat": s4["Latitude"].astype(float),
            "lon": s4["Longitude"].astype(float),
            "kind": "impact",
            "icy": s4["Ice exposure?"].map(_ICY),
            "source": "Dundas et al. 2021 Table S4",
        }
    )
    parts = [scarps, craters]
    if extra is not None and len(extra):
        parts.append(
            extra.assign(site=extra.get("site", extra["source"]))[
                ["site", "lat", "lon", "kind", "icy", "source"]
            ]
        )
    out = pd.concat(parts, ignore_index=True)
    out["lon"] = np.mod(out["lon"].astype(float), 360.0).round(4)
    return out


def icy_share_within(
    lat: ArrayLike,
    lon: ArrayLike,
    clat: ArrayLike,
    clon: ArrayLike,
    icy: ArrayLike,
    radius_km: float,
) -> np.ndarray:
    """Share of the craters within ``radius_km`` of each point that expose ice (nan where there are none)."""
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    icy = np.asarray(icy, bool)
    near = (
        _pairwise_km(lat, lon, np.asarray(clat, float), np.asarray(clon, float))
        <= radius_km
    )
    n = near.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(
            n > 0, (near & icy[None, :]).sum(axis=1) / np.maximum(n, 1), np.nan
        )


def parse_diameters(value: object) -> list[float]:
    """Crater diameters of a Dundas et al. (2021) Table S4 cell: "12;8.5" -> [12.0, 8.5]; "x" or empty -> []."""
    if not isinstance(value, str):
        return []
    v = value.strip()
    if v in ("", "x", "."):
        return []
    try:
        return [float(p) for p in v.split(";") if p.strip()]
    except ValueError as err:
        raise ValueError(f"cannot read crater diameters {value!r}") from err


def ice_depth_bounds(d_icy: list[float], d_nonicy: list[float], depth_ratio: float = 0.1) -> tuple[float, float]:
    """Depth to ice bracketed by the craters of one site: (lower, upper) in metres, nan where unbounded.

    A crater reaches about ``depth_ratio`` of its diameter (excavation depth of a small simple crater, ~0.1).
    The smallest icy crater caps the depth; the largest ice-free crater smaller than it sets a floor (a larger
    ice-free crater beside icy ones means patchy ice and gives no floor). With no icy crater, ice, if present,
    lies below the largest ice-free crater's reach.
    """
    if not 0 < depth_ratio < 1:
        raise ValueError("depth_ratio must be between 0 and 1")
    upper = depth_ratio * min(d_icy) if d_icy else float("nan")
    floor = [d for d in d_nonicy if not d_icy or d <= min(d_icy)]
    lower = depth_ratio * max(floor) if floor else float("nan")
    return lower, upper


def equatorward_edge(lat: ArrayLike, z_ice: ArrayLike, max_depth_m: float, north: bool = True) -> float:
    """Latitude where ice within ``max_depth_m`` stops, walking from the pole toward the equator.

    Only the run continuous from the pole counts, so an isolated cell farther equatorward does not move the edge.
    nan when the cell nearest the pole already fails.
    """
    lat = np.asarray(lat, float)
    z = np.asarray(z_ice, float)
    m = lat > 0 if north else lat < 0
    order = np.argsort(-np.abs(lat[m]))
    la, zz = lat[m][order], z[m][order]
    ok = np.isfinite(zz) & (zz <= max_depth_m)
    if not ok.size or not ok[0]:
        return float("nan")
    stop = int(np.argmin(ok)) if not ok.all() else len(ok)
    return float(la[stop - 1])
