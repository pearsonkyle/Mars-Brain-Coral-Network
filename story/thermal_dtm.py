"""THEMIS temperatures inside and outside brain coral at the HiRISE terrain-model sites, matched on slope and facing.

Every THEMIS map-projected brightness-temperature image (PBT, band 9, 100 m; ODTGEO volumes at ASU) whose footprint
covers a terrain model is read over HTTP (only the rows needed) and sampled at the centre of each 128 m tile of
``texture_dtm.py``. Inside and outside are compared within slope x facing strata (``brainterrain.design``, as the texture and CTX comparisons), so that
day-side illumination is matched; tiles next to the mask edge are left out (a buffer of one tile, 128 m), because a
THEMIS pixel is about the size of a tile and its geolocation is good to a pixel or two.

Checks on geolocation and on the mask:
- moved: the same difference with the mask moved 300 m in eight directions (how much a small misplacement matters);
- far: the same difference with the mask moved 2 to 3 km (24 offsets): what an unrelated patch of ground gives;
- day images are also registered to the DTM's insolation (cos of the local incidence) within 800 m, and kept only
  where that registration is clear.
Dust: images in the global dust storms of Mars years 28 and 34 are flagged; the day-side slope response (kelvin per
unit of cos incidence on the outside tiles) is written per image: dust in the air flattens it.

Usage: python story/thermal_dtm.py --dtm-dir /tmp/dtm --cache /tmp/thm2
Writes site/public/data/thermal.json, docs/THERMAL_DTM.md, story/data/thermal_dtm_images.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

from brainterrain.contrast import matched_contrast
from brainterrain.design import (
    GLOBAL_DUST_STORMS,
    MIN_TILES,
    across_sites,
    core_tiles,
    in_global_dust_storm,
    mars_year,
    matched_difference,
    sign_test,
    strata,
)
from brainterrain.frost import map_to_lonlat
from brainterrain.themis import (
    SinusoidalGrid,
    co2_frost_point,
    decode_image,
    label_value,
    period_of,
    water_frost_point,
)
from dtm_roughness import read_dtm
from frost_ctx import bilinear, fetch
from texture_dtm import TERRAIN, TILE_M

THEMIS = "https://static.mars.asu.edu/pds/ODTGEO_v2"
OUT_JSON = ROOT / "site" / "public" / "data" / "thermal.json"
OUT_MD = ROOT / "docs" / "THERMAL_DTM.md"
OUT_CSV = ROOT / "story" / "data" / "thermal_dtm_images.csv"
FIG = ROOT / "story" / "figures" / "fig7_thermal.png"
SERIES = {
    "brain_coral": ("#257de0", "Brain coral"),
    "rejected": ("#f47230", "Rejected look-alikes"),
}
MARGIN_M = 3500.0
MOVED_M = 300.0
FAR_M = (2000.0, 2500.0, 3000.0)
REG_M, REG_STEP_M, REG_MIN_R = 800.0, 100.0, 0.3
PERIODS = ("predawn", "morning", "afternoon", "evening")
SEASONS = (
    ("spring", 0, 90),
    ("summer", 90, 180),
    ("autumn", 180, 270),
    ("winter", 270, 360),
)
OUT_CENSUS = ROOT / "story" / "data" / "thermal_dtm_census.json"
MIN_COVER = (
    0.9  # share of the site's tiles an image must cover to enter the comparisons
)
PARTIAL_COVER = (
    0.5  # images down to this share are measured and listed, marked by their coverage
)
INDEX_COLUMNS = (
    "OBSERVATION_ID",
    "START_TIME",
    "CENTER_LATITUDE",
    "UPPER_LEFT_LATITUDE",
    "UPPER_LEFT_LONGITUDE",
    "UPPER_RIGHT_LATITUDE",
    "UPPER_RIGHT_LONGITUDE",
    "LOWER_LEFT_LATITUDE",
    "LOWER_LEFT_LONGITUDE",
    "LOWER_RIGHT_LATITUDE",
    "LOWER_RIGHT_LONGITUDE",
    "INCIDENCE_ANGLE",
    "EMISSION_ANGLE",
    "NORTH_AZIMUTH",
    "SUB_SOLAR_AZIMUTH",
    "LOCAL_TIME",
    "SOLAR_LONGITUDE",
)


def season_of(ls: float) -> str:
    return next(name for name, lo, hi in SEASONS if lo <= ls % 360.0 < hi)


def read_index(index_dir: Path, every: bool = False) -> pd.DataFrame:
    """The THEMIS IR observation index joined to the PBT file index (sinusoidal products only).

    With ``every`` the observations without a projected product stay, their ``file`` empty (for the census)."""
    lbl = fetch(f"{THEMIS}/index/THMIDX_IR.LBL", index_dir / "THMIDX_IR.LBL").decode(
        "latin-1"
    )
    fetch(f"{THEMIS}/index/THMIDX_IR.TAB", index_dir / "THMIDX_IR.TAB")
    fetch(f"{THEMIS}/index/CMIDX_ODTIP.TAB", index_dir / "CMIDX_ODTIP.TAB")
    names = re.findall(r"^\s+NAME\s+=\s+(\w+)", lbl, re.MULTILINE)[1:]
    obs = pd.read_csv(
        index_dir / "THMIDX_IR.TAB",
        header=None,
        names=names,
        usecols=list(INDEX_COLUMNS),
        skipinitialspace=True,
        low_memory=False,
    )
    files = pd.read_csv(
        index_dir / "CMIDX_ODTIP.TAB",
        header=None,
        usecols=[0, 2, 4, 9],
        names=["OBSERVATION_ID", "volume", "file", "projection"],
        skipinitialspace=True,
    )
    files = files[files.projection.str.strip() == "SINUSOIDAL"]
    # an observation can be listed in more than one volume: keep the latest
    files = files.sort_values("volume").drop_duplicates("OBSERVATION_ID", keep="last")
    return obs.drop_duplicates("OBSERVATION_ID").merge(
        files, on="OBSERVATION_ID", how="left" if every else "inner"
    )


def census(every: pd.DataFrame, lon: float, lat: float) -> dict[str, int]:
    """Observations in the dark (evening or before dawn) whose footprint holds the site: all the archive
    lists, and those with a projected product. The rest would have to be projected from the raw records."""
    near = every[(every.CENTER_LATITUDE - lat).abs() < 1.5]
    hits = near[[contains(r, lon, lat) for r in near.itertuples()]]
    dark = hits[
        [
            period_of(float(r.INCIDENCE_ANGLE), float(r.LOCAL_TIME) % 24.0)
            in ("evening", "predawn")
            for r in hits.itertuples()
        ]
    ]
    return {"dark": len(dark), "dark_projected": int(dark.file.notna().sum())}


def pbt_url(row: pd.Series) -> str:
    """ODTGEO_<v><nnnn> is the folder odtip<v>_<nnnn>; observations are grouped by their first four characters."""
    vol = row.volume.strip()
    folder = f"odtip{vol[7]}_{vol[8:]}"
    obs = row.OBSERVATION_ID.strip()
    return f"{THEMIS}/data/{folder}/{obs[:4].lower()}xxpbt/{row.file.strip()}"


def contains(row: pd.Series, lon: float, lat: float) -> bool:
    """Is (lon, lat) inside the footprint quadrilateral (UL, UR, LR, LL; east longitudes)?"""
    pts = [
        (row.UPPER_LEFT_LONGITUDE, row.UPPER_LEFT_LATITUDE),
        (row.UPPER_RIGHT_LONGITUDE, row.UPPER_RIGHT_LATITUDE),
        (row.LOWER_RIGHT_LONGITUDE, row.LOWER_RIGHT_LATITUDE),
        (row.LOWER_LEFT_LONGITUDE, row.LOWER_LEFT_LATITUDE),
    ]
    # a footprint half way round the planet wraps to both sides of the point and would pass the test below
    if any(abs((x - lon + 180.0) % 360.0 - 180.0) > 90.0 for x, _ in pts):
        return False
    signs = []
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1], strict=True):
        dx1 = (x1 - lon + 180.0) % 360.0 - 180.0
        dx2 = (x2 - lon + 180.0) % 360.0 - 180.0
        signs.append(np.sign((dx2 - dx1) * (lat - y1) - (y2 - y1) * (0.0 - dx1)))
    return abs(sum(signs)) == 4


def site_tiles(t: Any, tiles_all: pd.DataFrame, dtm_dir: Path) -> pd.DataFrame | None:
    """The site's tiles with their centres in east and north metres and in longitude and latitude, and whether
    all eight neighbours share the tile's region (``core``)."""
    tiles = tiles_all[
        (tiles_all.dtm == t.dtm) & tiles_all.region.isin(["inside", "outside"])
    ].copy()
    if (tiles.region == "inside").sum() < MIN_TILES:
        return None
    _, meta = read_dtm(dtm_dir / t.dtm)
    n = round(TILE_M / meta.scale)
    tiles["east"] = (tiles.col * n + n / 2 - meta.sample_offset) * meta.scale
    tiles["north"] = (meta.line_offset - (tiles.row * n + n / 2)) * meta.scale
    tiles["core"] = core_tiles(tiles.row, tiles.col, tiles.region)
    if (
        t.kind == "rejected"
    ):  # look-alike patches are too small to have core tiles: no buffer, and said so
        tiles["core"] = True
    tiles.attrs["meta"] = meta
    return tiles


def lonlat(
    tiles: pd.DataFrame, de: float = 0.0, dn: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    m = tiles.attrs["meta"]
    lon, lat = map_to_lonlat(
        tiles.east.to_numpy() + de,
        tiles.north.to_numpy() + dn,
        m.radius_m,
        m.center_lat,
        m.center_lon,
    )
    return lon % 360.0, lat


def read_window(
    row: pd.Series, tiles: pd.DataFrame, cache: Path
) -> tuple[np.ndarray, SinusoidalGrid, int] | None:
    """The rows of one PBT around the site (MARGIN_M each way), its grid and the first row read."""
    url = pbt_url(row)
    head = (
        fetch(url, cache / "labels" / f"{row.OBSERVATION_ID}.lbl", (0, 32767))
        .decode("latin-1")
        .replace("\r", "")
    )
    end = re.search(r"^END\s*$", head, re.MULTILINE)
    label = head[: end.end()] if end else head
    grid = SinusoidalGrid.from_label(label)
    m = tiles.attrs["meta"]
    pad = MARGIN_M / (m.radius_m * math.pi / 180.0) * grid.resolution
    lon, lat = lonlat(tiles)
    line, sample = grid.pixel(lon, lat)
    first = int(max(0, math.floor(line.min() - pad)))
    last = int(min(grid.lines - 1, math.ceil(line.max() + pad)))
    if last - first < 10 or sample.max() < 0 or sample.min() > grid.samples - 1:
        return None
    rec = int(label_value(label, "RECORD_BYTES"))
    start = (int(label_value(label, "^IMAGE")) - 1) * rec
    bits = int(label_value(label, "SAMPLE_BITS", obj="IMAGE"))
    row_bytes = grid.samples * bits // 8
    if rec != row_bytes:
        raise ValueError(
            f"{row.OBSERVATION_ID}: records of {rec} bytes, rows of {row_bytes}"
        )
    raw = fetch(
        url,
        cache / "rows" / f"{row.OBSERVATION_ID}_{first}_{last}.bin",
        (start + first * row_bytes, start + (last + 1) * row_bytes - 1),
    )
    img = decode_image(raw, label, last - first + 1, grid.samples)
    img[(img < 100.0) | (img > 350.0)] = np.nan
    return img, grid, first


def sample_at(
    img: np.ndarray,
    grid: SinusoidalGrid,
    first: int,
    tiles: pd.DataFrame,
    de: float,
    dn: float,
) -> np.ndarray:
    lon, lat = lonlat(tiles, de, dn)
    line, sample = grid.pixel(lon, lat)
    return bilinear(img, line - first, sample).astype(float)


def insolation(tiles: pd.DataFrame, sun_az: float, incidence: float) -> np.ndarray:
    """cos of the local incidence on each tile's plane (its slope, facing its downhill direction)."""
    s = np.radians(tiles.slope_deg.to_numpy())
    a = np.radians(
        tiles.downhill_deg.to_numpy() + 90.0
    )  # downhill is from east toward south: +90 for azimuth
    i, z = math.radians(incidence), math.radians(sun_az)
    return np.clip(
        np.cos(s) * math.cos(i) + np.sin(s) * math.sin(i) * np.cos(a - z), 0.0, None
    )


def register_day(img, grid, first, tiles, pred) -> tuple[float, float, float, float]:
    """The offset (east, north, metres) within REG_M where temperature correlates best with insolation, that best
    correlation and the one at no offset."""
    steps = np.arange(-REG_M, REG_M + 1, REG_STEP_M)
    best = (0.0, 0.0, -2.0)
    r0 = math.nan
    for de in steps:
        for dn in steps:
            v = sample_at(img, grid, first, tiles, de, dn)
            ok = np.isfinite(v)
            if ok.sum() < 50 or np.std(pred[ok]) == 0:
                continue
            r = float(np.corrcoef(v[ok], pred[ok])[0, 1])
            if de == 0 and dn == 0:
                r0 = r
            if r > best[2]:
                best = (float(de), float(dn), r)
    return best[0], best[1], best[2], r0


def difference(
    values: np.ndarray, tiles: pd.DataFrame, core: np.ndarray, stratum: np.ndarray
) -> tuple[float, float, int, int]:
    """Matched inside minus outside (K) and the matched AUC on the core tiles."""
    inside = (tiles.region == "inside").to_numpy()
    ok = core & np.isfinite(values)
    d = matched_difference(values[ok], inside[ok], stratum[ok])
    if d.n_target < MIN_TILES or d.n_control < MIN_TILES:
        return math.nan, math.nan, d.n_target, d.n_control
    c = matched_contrast(values[ok], inside[ok], stratum[ok], n_perm=1)
    return d.difference, c.auc, d.n_target, d.n_control


def measure(
    row: pd.Series, t: Any, tiles: pd.DataFrame, cache: Path
) -> dict[str, Any] | None:
    w = read_window(row, tiles, cache)
    if w is None:
        return None
    img, grid, first = w
    core = tiles.core.to_numpy()
    stratum = strata(tiles.slope_deg, tiles.downhill_deg)
    v0 = sample_at(img, grid, first, tiles, 0.0, 0.0)
    coverage = float(np.mean(np.isfinite(v0)))
    if coverage < PARTIAL_COVER:
        return None
    d0, auc0, n_in, n_out = difference(v0, tiles, core, stratum)
    if not math.isfinite(d0):
        return None
    ls, lt = float(row.SOLAR_LONGITUDE), float(row.LOCAL_TIME)
    my = mars_year(str(row.START_TIME), ls)
    period = period_of(float(row.INCIDENCE_ANGLE), lt)
    day = period in ("morning", "afternoon")
    out: dict[str, Any] = {
        "obs": row.OBSERVATION_ID.strip(),
        "dtm": t.dtm,
        "kind": t.kind,
        "site": t.site,
        "vetted": t.vetted,
        "coverage": round(coverage, 3),
        "ls": round(ls, 2),
        "mars_year": my,
        "local_time": round(lt, 2),
        "day": day,
        "period": period,
        "season": season_of(ls),
        "dust_storm": in_global_dust_storm(my, ls),
        "incidence": round(float(row.INCIDENCE_ANGLE), 2),
        "emission": round(float(row.EMISSION_ANGLE), 2),
        "t_outside": round(
            float(np.nanmedian(v0[core & (tiles.region == "outside").to_numpy()])), 2
        ),
        "t_min": round(float(np.nanmin(v0)), 2),
        "t_max": round(float(np.nanmax(v0)), 2),
        "n_inside": n_in,
        "n_outside": n_out,
        "diff_k": round(d0, 3),
        "auc": round(auc0, 4),
    }
    moved = [
        difference(
            sample_at(
                img, grid, first, tiles, MOVED_M * math.sin(a), MOVED_M * math.cos(a)
            ),
            tiles,
            core,
            stratum,
        )[0]
        for a in np.radians(np.arange(0, 360, 45))
    ]
    far = [
        difference(
            sample_at(img, grid, first, tiles, r * math.sin(a), r * math.cos(a)),
            tiles,
            core,
            stratum,
        )[0]
        for r in FAR_M
        for a in np.radians(np.arange(0, 360, 45) + (22.5 if r == FAR_M[1] else 0.0))
    ]
    moved, far = np.array(moved), np.array(far)
    out["diff_moved_min"] = (
        round(float(np.nanmin(moved)), 3) if np.isfinite(moved).any() else None
    )
    out["diff_moved_max"] = (
        round(float(np.nanmax(moved)), 3) if np.isfinite(moved).any() else None
    )
    far = far[np.isfinite(far)]
    out["n_far"] = len(far)
    out["diff_far_median"] = round(float(np.median(far)), 3) if len(far) else None
    out["diff_far_sd"] = round(float(np.std(far)), 3) if len(far) > 2 else None
    out["far_rank"] = round(float(np.mean(far <= d0)), 3) if len(far) else None
    sun_az = (float(row.SUB_SOLAR_AZIMUTH) - float(row.NORTH_AZIMUTH)) % 360.0
    out["sun_az"] = round(sun_az, 1)
    if day:
        pred = insolation(tiles, sun_az, float(row.INCIDENCE_ANGLE))
        de, dn, r, r0 = register_day(img, grid, first, tiles, pred)
        out.update(
            reg_east_m=de, reg_north_m=dn, reg_r=round(r, 3), r_nominal=round(r0, 3)
        )
        if r >= REG_MIN_R:
            v = sample_at(img, grid, first, tiles, de, dn)
            dr, aucr, _, _ = difference(v, tiles, core, stratum)
            out.update(diff_reg_k=round(dr, 3), auc_reg=round(aucr, 4))
            ok = np.isfinite(v) & core & (tiles.region == "outside").to_numpy()
            if ok.sum() > 50 and np.std(pred[ok]) > 0:
                out["slope_k"] = round(float(np.polyfit(pred[ok], v[ok], 1)[0]), 2)
    return out


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    """Per kind, time of day and season: images, median difference, how many colder, against moved masks."""
    use = df[~df.dust_storm].copy()
    use["side"] = np.where(use.day, "day", "night")
    listed = use  # every site is listed; the pooled rows take vetted sites only, as docs/TEXTURE.md
    use = use[use.vetted]
    rows = []
    for col in ("period", "side"):
        for (kind, period, season), g in use.groupby(["kind", col, "season"]):
            rows.append(_group(g, kind=kind, period=period, season=season))
        for (kind, period), g in use.groupby(["kind", col]):
            rows.append(_group(g, kind=kind, period=period, season="all"))
    sites = [
        _group(g, kind=g.kind.iloc[0], period=side, season="all", site=site)
        for (site, side), g in listed.groupby(["site", "side"])
    ]
    vetted_sites = set(use.site)

    def site_test(kind: str, side: str) -> dict[str, Any]:
        """Each site's median difference, tested across sites (brainterrain.design.across_sites)."""
        v = [
            r["median_diff_k"]
            for r in sites
            if r["kind"] == kind
            and r["period"] == side
            and (kind != "brain_coral" or r["site"] in vetted_sites)
        ]
        return {
            k: (round(x, 4) if isinstance(x, float) else x)
            for k, x in across_sites(v).items()
        }

    site_tests = {
        f"{kind}_{side}": site_test(kind, side)
        for kind in ("brain_coral", "rejected")
        for side in ("night", "day")
    }
    frost = {
        "water_frost_point_k": {
            f"{p} Pa": round(water_frost_point(p), 1) for p in (0.05, 0.1, 0.2)
        },
        "co2_frost_point_k_600pa": round(co2_frost_point(600.0), 1),
    }
    nights = df[(~df.day) & (df.kind == "brain_coral")]
    frost["night_min_k"] = round(float(nights.t_min.min()), 1) if len(nights) else None
    frost["nights_below_water_0p1pa"] = int(
        (nights.t_outside < water_frost_point(0.1)).sum()
    )
    frost["nights"] = len(nights)
    dust = df[df.dust_storm]
    return {
        "source": "THEMIS PBT band 9 (ODTGEO v2, ASU); tiles of texture_dtm.py; story/thermal_dtm.py",
        "images": len(df),
        "dust_storm_images": len(dust),
        "groups": rows,
        "sites": sites,
        "across_sites": site_tests,
        "frost": frost,
        "settings": {
            "moved_m": MOVED_M,
            "far_m": list(FAR_M),
            "registration_m": REG_M,
            "registration_min_r": REG_MIN_R,
            "dust_storms": [list(x) for x in GLOBAL_DUST_STORMS],
            "buffer_tiles": 1,
            "buffer_note": "rejected look-alike patches are too small to have core tiles: they are compared without the buffer",
            "pooled": "vetted sites only; every site is in the per-site table",
        },
    }


def _group(g: pd.DataFrame, **keys: Any) -> dict[str, Any]:
    d = g.diff_k.to_numpy()
    far = g.diff_far_median.to_numpy()
    k, n = int((d < 0).sum()), len(d)
    ok = np.isfinite(far)
    kf, nf = int((d[ok] < far[ok]).sum()), int(ok.sum())
    out = {
        **keys,
        "images": n,
        "median_diff_k": round(float(np.median(d)), 3) if n else None,
        "colder": k,
        "p_sign": round(sign_test(k, n), 4),
        "below_far": kf,
        "p_below_far": round(sign_test(kf, nf), 4),
        "median_far_diff_k": round(float(g.diff_far_median.median()), 3) if n else None,
        "median_far_rank": round(float(g.far_rank.median()), 3) if n else None,
        "median_local_time": round(float(g.local_time.median()), 2) if n else None,
        "median_t_outside_k": round(float(g.t_outside.median()), 1) if n else None,
    }
    if "diff_reg_k" in g and g.diff_reg_k.notna().any():
        out["median_diff_registered_k"] = round(float(g.diff_reg_k.median()), 3)
        r = g.diff_reg_k.dropna().to_numpy()
        out["registered"] = len(r)
        out["registered_colder"] = int((r < 0).sum())
        out["p_registered"] = round(sign_test(int((r < 0).sum()), len(r)), 4)
    return out


def _row(
    data: dict[str, Any], kind: str, period: str, season: str = "all"
) -> dict[str, Any] | None:
    return next(
        (
            r
            for r in data["groups"]
            if r["kind"] == kind and r["period"] == period and r["season"] == season
        ),
        None,
    )


def _strength(p: float | None) -> str:
    if p is None:
        return "untested"
    return "clear" if p < 0.01 else "suggestive" if p < 0.1 else "not significant"


def reading(data: dict[str, Any]) -> list[str]:
    """The conclusions, from the numbers (so the wording follows them)."""
    out = []
    night, day = _row(data, "brain_coral", "night"), _row(data, "brain_coral", "day")
    rej = _row(data, "rejected", "night")
    sn, sd, sr = (
        data["across_sites"][k]
        for k in ("brain_coral_night", "brain_coral_day", "rejected_night")
    )
    if night and sn["sites"]:
        out.append(
            f"* With the sun down, brain coral is colder than matched ground around it at {sn['below']} of {sn['sites']} "
            f"vetted sites: mean of the sites' medians {sn['mean']:+.2f} K, median {sn['median']:+.2f} K (sign-flip p "
            f"{sn['p_sign_flip']}, sign p {sn['p_sign']}: {_strength(sn['p_sign_flip'])}). By image: median "
            f"{night['median_diff_k']:+.2f} K, colder in {night['colder']} of {night['images']} (sign p {night['p_sign']}); "
            f"below the same comparison on ground 2-3 km away in {night['below_far']} (p {night['p_below_far']}). Images of "
            "one site are not independent, so the site test is the one to quote."
        )
    if rej:
        out.append(
            f"* The rejected look-alike patches (no buffer: they are too small) are {rej['median_diff_k']:+.2f} K at night, "
            f"colder in {rej['colder']} of {rej['images']} images at {sr['sites']} sites, and below ground 2-3 km away in "
            f"{rej['below_far']} of {rej['images']} (p {rej['p_below_far']}). Two sites cannot separate look-alikes from "
            "brain coral."
        )
    if day and sd["sites"]:
        reg = (
            f"; after registering each image to the DTM's insolation, {day.get('median_diff_registered_k', 0):+.2f} K, "
            f"colder in {day.get('registered_colder')} of {day.get('registered')} (p {day.get('p_registered')})"
            if day.get("registered")
            else ""
        )
        out.append(
            f"* With the sun up there is no consistent difference: colder at {sd['below']} of {sd['sites']} sites, mean "
            f"{sd['mean']:+.2f} K (sign-flip p {sd['p_sign_flip']}); by image median {day['median_diff_k']:+.2f} K, colder in "
            f"{day['colder']} of {day['images']} (p {day['p_sign']}){reg}."
        )
    out.append(
        "* Colder nights with similar days is what lower thermal inertia gives (finer, looser or more porous ground at "
        "the surface), with a higher albedo keeping the days from being warmer. Ice-cemented ground within the diurnal "
        "skin depth (a few centimetres) would do the opposite and hold more heat into the night. With the brighter CTX "
        "contrast in spring and summer (docs/FROST_CTX.md) this fits a dust or fine-grained mantle on brain coral; it "
        "does not test ice below the diurnal skin depth, which the seasonal wave (tens of centimetres) would."
    )
    w = _row(data, "brain_coral", "night", "winter")
    if w:
        out.append(
            f"* Through the year: winter nights give {w['median_diff_k']:+.2f} K ({w['colder']} of {w['images']} images "
            f"colder, p {w['p_sign']}). The seasonal tables are thin (a few images per season and site), so a seasonal "
            "change of the difference is not measured."
        )
    return out


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return f"{v:+.2f}" if isinstance(v, float) else str(v)


def write_md(data: dict[str, Any]) -> str:
    lines = [
        "# THEMIS temperatures inside and outside brain coral at the terrain-model sites",
        "",
        "Written by `story/thermal_dtm.py`; do not edit. Temperatures are THEMIS band-9 brightness temperatures",
        "(PBT, 100 m) sampled at the 128 m tiles of `docs/TEXTURE.md`, compared inside minus outside within slope x",
        "facing strata, tiles at the mask edge left out. Images in the global dust storms of Mars years 28 and 34",
        f"are left out of the tables ({data['dust_storm_images']} of {data['images']}).",
        "",
        "`below moved 2-3 km` counts images whose difference is below the median of the same difference with the",
        "mask moved 2 to 3 km (24 offsets, unrelated ground with the same pattern); `p` is the sign test on that count.",
        "`night` is predawn and evening together (sun down: incidence 88 degrees or more); `day` is morning and afternoon.",
        "",
        (
            "| kind | period | season | images | median inside - outside (K) | colder | sign p "
            "| below moved 2-3 km | p | median moved 2-3 km (K) | local time | T outside (K) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {p: i for i, p in enumerate(("night", "day", *PERIODS))}
    for r in sorted(
        data["groups"],
        key=lambda r: (
            r["kind"],
            order[r["period"]],
            r["season"] != "all",
            r["season"],
        ),
    ):
        lines.append(
            f"| {r['kind']} | {r['period']} | {r['season']} | {r['images']} | {_fmt(r['median_diff_k'])} | "
            f"{r['colder']} | {r['p_sign']} | {r['below_far']} | {r['p_below_far']} | "
            f"{_fmt(r['median_far_diff_k'])} | {r['median_local_time']} | {r['median_t_outside_k']} |"
        )
    lines += [
        "",
        "## Per site",
        "",
        "| site | kind | period | images | median inside - outside (K) | colder | below moved 2-3 km |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sorted(data["sites"], key=lambda r: (r["kind"], r["site"], r["period"])):
        lines.append(
            f"| {r['site']} | {r['kind']} | {r['period']} | {r['images']} | {_fmt(r['median_diff_k'])} | "
            f"{r['colder']} | {r['below_far']} |"
        )
    f = data["frost"]
    lines += [
        "",
        "## Reading it",
        "",
        *reading(data),
        "",
        "## Frost points",
        "",
        (
            f"Water frost point at 0.05, 0.1 and 0.2 Pa of vapour: "
            f"{', '.join(str(v) for v in f['water_frost_point_k'].values())} K "
            f"(Murphy & Koop 2005); CO2 at 600 Pa: {f['co2_frost_point_k_600pa']} K (James et al. 1992)."
        ),
        f"Coldest brain coral tile in any night image: {f['night_min_k']} K. Night images whose outside median is below",
        f"the water frost point at 0.1 Pa: {f['nights_below_water_0p1pa']} of {f['nights']}.",
        "Nights cold enough for water frost are the rule and CO2 frost is never reached; whether frost forms depends",
        "on the vapour, which THEMIS does not measure. A brightness difference in daytime images (CTX) at these",
        "latitudes is therefore more likely a night frost that is gone by the afternoon, or none, than a cover.",
        "",
        "## Not validated",
        "",
        "- THEMIS geolocation is taken from the product. Day images registered to the DTM's insolation moved by a few",
        "  hundred metres with no common direction, so the products' placement scatters by a few pixels. Night images",
        "  cannot be registered that way; such scatter blurs the mask edge and pulls the night difference toward zero,",
        "  so it is more likely too small than too large. The 300 m moved range is in the CSV per image.",
        "- Brightness temperature is not kinetic temperature: emissivity is taken as 1 and the atmosphere is not removed.",
        "- Dust is handled by flagging the global storms only; regional storms and the seasonal haze are not removed.",
        f"- Every number here is from images that cover {MIN_COVER:.0%} or more of a site's tiles. The CSV also lists",
        f"  images that cover {PARTIAL_COVER:.0%} to {MIN_COVER:.0%} (column `coverage`); only the seasonal check in",
        "  `docs/ICE_CHECKS_DTM.md` uses them, marked as such. `story/data/thermal_dtm_census.json` counts the dark",
        "  observations over each site that the archive lists and those with a projected product.",
        "- THEMIS pixels (100 m) are about the size of a tile (128 m): the buffer of one tile limits, but does not",
        "  remove, mixing across the mask edge, which pulls differences toward zero.",
        "",
    ]
    return "\n".join(lines)


def figure(df: pd.DataFrame) -> None:
    """Inside minus outside against season, night and day side by side; its numbers as CSV beside it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    use = df[~df.dust_storm]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, sharey=True)
    for ax, (day, title) in zip(
        axes,
        (
            (False, "Sun down (predawn and evening)"),
            (True, "Sun up (morning and afternoon)"),
        ),
        strict=True,
    ):
        for kind, (colour, label) in SERIES.items():
            d = use[(use.kind == kind) & (use.day == day)]
            ax.plot(
                d.ls,
                d.diff_k,
                "o",
                ms=5,
                color=colour,
                mec="white",
                mew=1.0,
                label=f"{label} ({len(d)})",
            )
        ax.axhline(0.0, color="0.4", lw=0.8)
        ax.axvspan(180, 360, color="0.94", zorder=0)
        ax.set_xlim(0, 360)
        ax.set_xticks(range(0, 361, 90))
        ax.set_xlabel("Solar longitude Ls (deg)")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", color="0.9", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Inside minus outside, slope and facing matched (K)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=2)
    fig.suptitle(
        "THEMIS brightness temperature at the HiRISE terrain-model sites (northern autumn and winter shaded)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, facecolor="white")
    plt.close(fig)
    use[["obs", "site", "kind", "ls", "local_time", "period", "diff_k"]].to_csv(
        FIG.with_suffix(".csv"), index=False
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dtm-dir", type=Path, required=True)
    ap.add_argument(
        "--cache", type=Path, required=True, help="index files, labels and rows read"
    )
    ap.add_argument(
        "--sites", default="", help="comma-separated parts of DTM names (default: all)"
    )
    ap.add_argument(
        "--reuse", action="store_true", help="summarise the CSV already written"
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="at most this many images per site (0: all)",
    )
    args = ap.parse_args()
    if args.limit < 0:
        ap.error("--limit must be 0 or more")
    if not args.reuse and not args.dtm_dir.is_dir():
        ap.error(f"{args.dtm_dir} is not a folder")
    if args.reuse:
        df = pd.read_csv(OUT_CSV)
    else:
        tiles_all = pd.read_csv(ROOT / "story" / "data" / "texture_tiles.csv.gz")
        every = read_index(args.cache, every=True)
        index = every[every.file.notna()]
        counts = {}
        wanted = [s for s in args.sites.split(",") if s]
        records = []
        for t in TERRAIN:
            if t.kind == "control" or (wanted and not any(w in t.dtm for w in wanted)):
                continue
            tiles = site_tiles(t, tiles_all, args.dtm_dir)
            if tiles is None:
                continue
            lon, lat = lonlat(tiles)
            c_lon, c_lat = float(np.median(lon)), float(np.median(lat))
            if t.kind == "brain_coral" and t.vetted:
                counts[t.site] = census(every, c_lon, c_lat)
            near = index[(index.CENTER_LATITUDE - c_lat).abs() < 1.5]
            hits = near[[contains(r, c_lon, c_lat) for r in near.itertuples()]]
            if args.limit:
                hits = hits.head(args.limit)
            print(f"{t.dtm} {t.site}: {len(hits)} PBT images", flush=True)
            for _, row in hits.iterrows():
                try:
                    r = measure(row, t, tiles, args.cache)
                except (OSError, ValueError, KeyError) as e:
                    print(f"  {row.OBSERVATION_ID}: {e}", flush=True)
                    continue
                if r:
                    records.append(r)
                    print(
                        f"  {r['obs']} Ls {r['ls']:6.1f} LT {r['local_time']:5.2f} dT {r['diff_k']:+.2f} "
                        f"far {r['diff_far_median']} rank {r['far_rank']}",
                        flush=True,
                    )
        if not records:
            sys.exit("no THEMIS image could be measured")
        df = pd.DataFrame(records)
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_CSV, index=False)
        OUT_CENSUS.write_text(json.dumps(counts, indent=1) + "\n")
    # images that cover under MIN_COVER of the tiles stay in the table for the seasonal check
    # (story/ice_checks_dtm.py); every number and figure here is from the fully covered ones
    if "coverage" in df:
        df = df[df.coverage >= MIN_COVER]
    data = summarise(df)
    figure(df)
    OUT_JSON.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    OUT_MD.write_text(write_md(data))
    print(f"wrote {OUT_CSV.name}, {OUT_JSON.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
