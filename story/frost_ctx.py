"""Seasonal frost on brain coral from repeat CTX images: is brain coral brighter than the ground around it in
winter than in summer?

For each terrain model with a brain coral mask (story/texture_dtm.py), every CTX image in the PDS index whose
footprint holds the model's centre is read (only the lines over the model, by HTTP range), placed through its
corner coordinates, registered to shaded relief of the terrain model under the same sun, and reduced to the
median raw value of each 128 m tile. Per image, brightness inside brain coral is compared with outside tiles of
the same slope and facing (stratified AUC, brainterrain.contrast; 0.5 = no difference), which ignores the
camera's companding, gain and offset. The seasonal frost signal is the AUC in northern autumn and winter
(Ls 180-360) against the frost-free spring and summer images at the same site.

    python story/frost_ctx.py --dtm-dir /tmp/dtm --cache /tmp/ctx [--sites 016287,062519]

Needs the CTX cumulative index (fetched into --cache) and story/data/texture_tiles.csv.gz.
Writes site/public/data/frost.json, docs/FROST_CTX.md and story/data/frost_ctx_images.csv
(``--figure``: story/figures/fig6_frost.png and its CSV).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "site" / "scripts"))
sys.path.insert(0, str(ROOT / "story"))

from brainterrain.contrast import matched_contrast
from brainterrain.design import (
    MIN_TILES,
    across_sites,
    core_tiles,
    in_global_dust_storm,
    mars_year,
    strata,
)
from brainterrain.frost import (
    CornerGeometry,
    band_pass,
    cast_shadow,
    edge_strength,
    graphic_to_centric,
    hillshade,
    map_to_lonlat,
    register,
    seasonal_excess,
    sun_direction,
)
from dtm_slopes import read_dtm
from texture_dtm import TERRAIN, TILE_M

CTX = "https://planetarydata.jpl.nasa.gov/img/data/mro/ctx"
INDEX_VOLUME = "mrox_5626"  # newest volume when this was run; its cumindex lists every earlier image
TILES = ROOT / "story" / "data" / "texture_tiles.csv.gz"
OUT_JSON = ROOT / "site" / "public" / "data" / "frost.json"
OUT_CSV = ROOT / "story" / "data" / "frost_ctx_images.csv"
OUT_MD = ROOT / "docs" / "FROST_CTX.md"
FIG = ROOT / "story" / "figures" / "fig6_frost.png"
GRID_M = 8.0  # resampling grid, about the CTX pixel
MARGIN_M = 2000.0  # registration search, each way
MIN_NCC = 0.05  # with AGREE_PX, a weak but consistent peak is accepted
AGREE_PX = 2
FROST_FREE = (0.0, 180.0)  # northern spring and summer
POLE_MIN_TILES = 15


def fetch(url: str, path: Path, byte_range: tuple[int, int] | None = None) -> bytes:
    if path.exists():
        return path.read_bytes()
    req = urllib.request.Request(url)
    if byte_range:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * 2**attempt)
    raise AssertionError


def read_index(cache: Path) -> list[dict[str, Any]]:
    lbl = fetch(
        f"{CTX}/{INDEX_VOLUME}/index/cumindex.lbl", cache / "cumindex.lbl"
    ).decode("latin-1")
    fetch(f"{CTX}/{INDEX_VOLUME}/index/cumindex.tab", cache / "cumindex.tab")
    names = [
        m.group(1) for m in re.finditer(r"^\s*NAME\s*=\s*(\w+)", lbl, re.MULTILINE)
    ]
    rows = []
    with (cache / "cumindex.tab").open(newline="") as handle:
        for r in csv.reader(handle):
            rows.append({n: v.strip() for n, v in zip(names, r, strict=False)})
    return rows


def _num(row: dict[str, Any], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return float("nan")


def corners(row: dict[str, Any]) -> list[tuple[float, float]]:
    """(lon east, planetocentric lat) of UL, UR, LR, LL; the index gives west longitudes, areographic latitudes."""
    return [
        (
            (360.0 - _num(row, f"{k}_LONGITUDE")) % 360.0,
            float(graphic_to_centric(_num(row, f"{k}_LATITUDE"))),
        )
        for k in ("UPPER_LEFT", "UPPER_RIGHT", "LOWER_RIGHT", "LOWER_LEFT")
    ]


def covering(
    rows: list[dict[str, Any]], lon: float, lat: float
) -> list[dict[str, Any]]:
    """Images whose footprint holds the point (longitude east)."""
    out = []
    for r in rows:
        if r.get("TARGET_NAME") != "MARS" or r.get("DATA_QUALITY_DESC", "OK") != "OK":
            continue
        if not abs(_num(r, "CENTER_LATITUDE") - lat) < 5:
            continue
        g = CornerGeometry.from_corners(
            corners(r), int(r["LINES"]), int(r["LINE_SAMPLES"])
        )
        if np.ptp(g.lon) > 10:
            continue
        line, sample = g.inverse(np.array([lon]), np.array([lat]))
        if 0 <= line[0] <= g.lines - 1 and 0 <= sample[0] <= g.samples - 1:
            out.append(r)
    return out


def dtm_fine(dtm_path: Path) -> tuple[np.ndarray, Any, int, int]:
    """The terrain model at about 2 m (block mean), its label, the decimation d and posts of 2 m per grid cell."""
    dem, meta = read_dtm(dtm_path)
    f = max(1, round(GRID_M / meta.scale))
    d = 2 if meta.scale < 1.5 else 1
    h, w = meta.lines // f * f // d, meta.samples // f * f // d
    z = np.empty((h, w), dtype=np.float32)
    for i in range(h):
        block = np.asarray(dem[i * d : (i + 1) * d, : w * d], dtype=np.float64)
        block[block < -1e30] = np.nan
        with np.errstate(all="ignore"):
            z[i] = block.reshape(d, w, d).mean(axis=(0, 2))
    return z, meta, d, f // d


def block_mean(a: np.ndarray, n: int) -> np.ndarray:
    h, w = a.shape[0] // n, a.shape[1] // n
    with np.errstate(all="ignore"):
        return a[: h * n, : w * n].reshape(h, n, w, n).mean(axis=(1, 3))


_MODEL: dict[
    str, Any
] = {}  # the terrain model of the site being modelled, shared with the worker processes


def _model_tiles(job: tuple[str, float, float, str]) -> tuple[str, float, float]:
    """Tile medians of the lit DTM under one image's sun, written to the cache; the shadow share in and out."""
    product, sun_az, incidence, path = job
    z, scale, per, f, meta, tiles, inside_px, outside_px = (
        _MODEL[k]
        for k in ("z", "scale", "per", "f", "meta", "tiles", "inside_px", "outside_px")
    )
    sh = cast_shadow(z, scale, sun_az, incidence)
    img = np.clip(hillshade(z, scale, sun_az, incidence), 0.0, None)
    img[sh] = 0.0
    img[~np.isfinite(z)] = np.nan
    tt = tile_medians(block_mean(img, per), meta, f, tiles)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tt[["row", "col", "median"]].to_csv(path, index=False)
    return product, float(sh[inside_px].mean()), float(sh[outside_px].mean())


def model_tiles(
    df: pd.DataFrame, dtm_dir: Path, tiles_all: pd.DataFrame, cache: Path, workers: int
) -> pd.DataFrame:
    """For every measured image, uniform Lambertian ground under that image's sun: the DTM at 2 m lit with shading
    and cast shadows, averaged to the CTX grid and reduced to tiles as the image was. Tile medians go to the cache
    (``tile_model``); the shadow shares are added to the table. Images already modelled are skipped."""
    import multiprocessing as mp

    out = df.copy()
    for col in ("shadow_share_in", "shadow_share_out"):
        if col not in out:
            out[col] = np.nan
    by_dtm = {t.dtm: t for t in TERRAIN}
    for dtm, d in df[df.auc.notna()].groupby("dtm"):
        jobs = [
            (
                r.product_id,
                float(r.sun_az),
                float(r.incidence),
                str(tile_file(cache, "tile_model", dtm, r.product_id)),
            )
            for r in d.itertuples()
            if not tile_file(cache, "tile_model", dtm, r.product_id).exists()
            or not np.isfinite(out.shadow_share_in[r.Index])
        ]
        print(f"{dtm}: modelling {len(jobs)} of {len(d)} images", flush=True)
        if not jobs:
            continue
        z, meta, dec, per = dtm_fine(dtm_dir / dtm)
        tiles = site_tiles(by_dtm[dtm], tiles_all)
        n = round(TILE_M / meta.scale)
        key = ((np.arange(z.shape[0]) * dec + dec // 2) // n)[:, None] * 100_000 + (
            (np.arange(z.shape[1]) * dec + dec // 2) // n
        )[None, :]
        tk = tiles.row * 100_000 + tiles.col
        _MODEL.update(
            z=z,
            scale=meta.scale * dec,
            per=per,
            f=per * dec,
            meta=meta,
            tiles=tiles,
            inside_px=np.isin(
                key, tk[(tiles.region == "inside") & tiles.core].to_numpy()
            ),
            outside_px=np.isin(
                key, tk[(tiles.region == "outside") & tiles.core].to_numpy()
            ),
        )
        with mp.get_context("fork").Pool(workers) as pool:
            for product, s_in, s_out in pool.imap_unordered(_model_tiles, jobs):
                k = out.index[(out.dtm == dtm) & (out.product_id == product)]
                out.loc[k, "shadow_share_in"] = round(s_in, 4)
                out.loc[k, "shadow_share_out"] = round(s_out, 4)
        _MODEL.clear()
    return out


def recontrast(
    df: pd.DataFrame, tiles_all: pd.DataFrame, cache: Path, n_perm: int
) -> pd.DataFrame:
    """Every contrast again from the cached tile medians (image and model): a change of the design needs no image."""
    out = df.copy()
    for col in (
        "auc",
        "p",
        "median_in",
        "median_out",
        "auc_pole",
        "auc_model",
        "auc_pole_model",
    ):
        out[col] = np.nan
    by_dtm = {t.dtm: t for t in TERRAIN}
    for dtm, d in df.groupby("dtm"):
        tiles = site_tiles(by_dtm[dtm], tiles_all)
        for r in d.itertuples():
            path = tile_file(cache, "tile_values", dtm, r.product_id)
            if not path.exists():
                raise SystemExit(f"{path} is missing: run without --recontrast first")
            c = contrasts(tiles.merge(pd.read_csv(path), on=["row", "col"]), n_perm)
            out.loc[r.Index, ["tiles_in", "tiles_out"]] = (
                c.pop("tiles_in"),
                c.pop("tiles_out"),
            )
            if not (r.ncc >= MIN_NCC and r.agree):
                continue
            for k, v in c.items():
                out.loc[r.Index, k] = v
            mpath = tile_file(cache, "tile_model", dtm, r.product_id)
            if mpath.exists() and "auc" in c:
                m = contrasts(tiles.merge(pd.read_csv(mpath), on=["row", "col"]), 1)
                out.loc[r.Index, "auc_model"] = m.get("auc", np.nan)
                out.loc[r.Index, "auc_pole_model"] = m.get("auc_pole", np.nan)
    return out


def dtm_grid(dtm_path: Path) -> tuple[np.ndarray, Any, int]:
    """The terrain model averaged to about GRID_M, with its label and the block size in posts."""
    dem, meta = read_dtm(dtm_path)
    f = max(1, round(GRID_M / meta.scale))
    h, w = meta.lines // f, meta.samples // f
    z = np.empty((h, w))
    for i in range(h):
        block = np.asarray(dem[i * f : (i + 1) * f, : w * f], dtype=np.float64)
        block[block < -1e30] = np.nan
        z[i] = (
            np.nanmean(block.reshape(f, w, f), axis=(0, 2))
            if np.isfinite(block).any()
            else np.nan
        )
    return z, meta, f


def read_ctx_lines(
    row: dict[str, Any], first: int, last: int, cache: Path
) -> np.ndarray:
    url = f"{CTX}/{row['VOLUME_ID'].lower()}/data/{row['FILE_SPECIFICATION_NAME'].split('/')[-1]}"
    head = fetch(url, cache / "labels" / f"{row['PRODUCT_ID']}.lbl", (0, 8191)).decode(
        "latin-1"
    )
    rb = int(re.search(r"RECORD_BYTES\s*=\s*(\d+)", head).group(1))
    ptr = int(re.search(r"\^IMAGE\s*=\s*(\d+)", head).group(1))
    samples = int(re.search(r"LINE_SAMPLES\s*=\s*(\d+)", head).group(1))
    prefix = int(re.search(r"LINE_PREFIX_BYTES\s*=\s*(\d+)", head).group(1))
    start = (ptr - 1) * rb + first * rb
    data = fetch(
        url,
        cache / "lines" / f"{row['PRODUCT_ID']}_{first}_{last}.bin",
        (start, start + (last - first + 1) * rb - 1),
    )
    a = np.frombuffer(data, dtype=np.uint8).reshape(-1, rb)
    return a[:, prefix : prefix + samples].astype(np.float32)


def bilinear(img: np.ndarray, line: np.ndarray, sample: np.ndarray) -> np.ndarray:
    l0 = np.floor(line).astype(int)
    s0 = np.floor(sample).astype(int)
    ok = (l0 >= 0) & (s0 >= 0) & (l0 < img.shape[0] - 1) & (s0 < img.shape[1] - 1)
    out = np.full(line.shape, np.nan, dtype=np.float32)
    l0, s0, fl, fs = (
        l0[ok],
        s0[ok],
        (line - np.floor(line))[ok],
        (sample - np.floor(sample))[ok],
    )
    out[ok] = (
        img[l0, s0] * (1 - fl) * (1 - fs)
        + img[l0, s0 + 1] * (1 - fl) * fs
        + img[l0 + 1, s0] * fl * (1 - fs)
        + img[l0 + 1, s0 + 1] * fl * fs
    )
    return out


def sample_ctx(
    row: dict[str, Any], z: np.ndarray, meta: Any, f: int, cache: Path
) -> dict[str, Any] | None:
    """One CTX image resampled onto the terrain model's grid plus MARGIN_M each way, by its corners alone."""
    m = round(MARGIN_M / (meta.scale * f))
    h, w = z.shape
    rr, cc = np.mgrid[-m : h + m, -m : w + m]
    east = (cc * f + (f - 1) / 2 - meta.sample_offset) * meta.scale
    north = (meta.line_offset - (rr * f + (f - 1) / 2)) * meta.scale
    lon, lat = map_to_lonlat(
        east, north, meta.radius_m, meta.center_lat, meta.center_lon
    )
    g = CornerGeometry.from_corners(
        corners(row), int(row["LINES"]), int(row["LINE_SAMPLES"])
    )
    line, sample = g.inverse(lon, lat)
    first, last = (
        int(max(0, np.floor(np.nanmin(line)) - 2)),
        int(min(g.lines - 1, np.ceil(np.nanmax(line)) + 2)),
    )
    if last - first < 10:
        return None
    ctx = bilinear(read_ctx_lines(row, first, last, cache), line - first, sample)
    inner = ctx[m : m + h, m : m + w]
    if (
        np.mean(np.isfinite(inner[np.isfinite(z)])) < 0.95
    ):  # the image must cover the whole model
        return None
    az, inc = sun_direction(
        float(np.mean(lat)),
        float(np.mean(lon)),
        float(graphic_to_centric(_num(row, "SUB_SOLAR_LATITUDE"))),
        (360.0 - _num(row, "SUB_SOLAR_LONGITUDE")) % 360.0,
    )
    return {"ctx": ctx, "m": m, "sun_az": az, "incidence": inc}


def tile_medians(
    on_grid: np.ndarray, meta: Any, f: int, tiles: pd.DataFrame
) -> pd.DataFrame:
    """Median value of each 128 m tile (the tiles of texture_dtm.py, n posts each), joined to the tile table."""
    h, w = on_grid.shape
    n = round(TILE_M / meta.scale)
    tr = (np.arange(h) * f + f // 2) // n
    tc = (np.arange(w) * f + f // 2) // n
    key = tr[:, None] * 100_000 + tc[None, :]
    frame = pd.DataFrame({"key": key.ravel(), "v": on_grid.ravel()}).dropna()
    med = frame.groupby("key")["v"].agg(["median", "size"])
    med = med[med["size"] >= 0.8 * (n / f) ** 2]
    return tiles.assign(key=tiles["row"] * 100_000 + tiles["col"]).merge(
        med, left_on="key", right_index=True
    )


def two_ways(ref: np.ndarray, img: np.ndarray, m: int) -> tuple[int, int, float, bool]:
    """Register on band-passed brightness and on edge strength; the shift counts only if both agree."""
    a = register(band_pass(ref), band_pass(img), m)
    b = register(edge_strength(ref), edge_strength(img), m)
    agree = abs(a[0] - b[0]) <= AGREE_PX and abs(a[1] - b[1]) <= AGREE_PX
    return a[0], a[1], a[2], agree


def register_site(
    samples: list[dict[str, Any]], z: np.ndarray, meta: Any, f: int
) -> None:
    """Register every image: the one that best matches shaded relief is placed on the terrain model, the rest
    on it (CTX to CTX matches far better than CTX to shading, whose albedo it lacks). Adds shift, NCC and
    ``agree`` (band-pass and edge registration within AGREE_PX of each other)."""
    h, w = z.shape
    for s in samples:
        shade = hillshade(
            np.where(np.isfinite(z), z, np.nanmean(z)),
            meta.scale * f,
            s["sun_az"],
            s["incidence"],
        )
        shade[~np.isfinite(z)] = np.nan
        s["shift"] = two_ways(shade, s["ctx"], s["m"])
    agreeing = [s for s in samples if s["shift"][3]] or samples
    ref = max(agreeing, key=lambda s: s["shift"][2])
    dr, dc, _, _ = ref["shift"]
    m = ref["m"]
    ref_grid = ref["ctx"][m + dr : m + dr + h, m + dc : m + dc + w]
    for s in samples:
        s["ncc_shade"] = s["shift"][2]
        s["ref_agree"] = ref["shift"][3]
        s["ref"] = s is ref
        if s is not ref:
            s["shift"] = two_ways(ref_grid, s["ctx"], s["m"])
        dr, dc, ncc, agree = s["shift"]
        s["agree"] = agree
        s["ncc"] = ncc if s is not ref else 1.0
        s["on_grid"] = np.where(
            np.isfinite(z), s["ctx"][m + dr : m + dr + h, m + dc : m + dc + w], np.nan
        )
        s["shift_m"] = (dr * meta.scale * f, dc * meta.scale * f)


def strata_of(t: pd.DataFrame) -> np.ndarray:
    """Slope x facing strata of the shared design (brainterrain.design)."""
    return strata(t["slope_deg"].to_numpy(), t["downhill_deg"].to_numpy())


def site_tiles(t: Any, tiles_all: pd.DataFrame) -> pd.DataFrame:
    """The site's tiles with the shared design's core flag: all eight neighbours in the same region. Rejected
    scenes' look-alike patches are too small to have core tiles and are compared without the buffer."""
    tiles = tiles_all[tiles_all.dtm == t.dtm].copy()
    tiles["core"] = core_tiles(tiles.row, tiles.col, tiles.region.fillna("none"))
    if t.kind == "rejected":
        tiles["core"] = True
    return tiles


def tile_file(cache: Path, kind: str, dtm: str, product: str) -> Path:
    return cache / kind / dtm.removesuffix(".IMG") / f"{product}.csv.gz"


def contrasts(tt: pd.DataFrame, n_perm: int) -> dict[str, Any]:
    """Inside against outside on core tiles: the stratified AUC over all ground and over pole-facing slopes.

    ``tt`` is the tile table joined to one image's tile medians (``tile_medians``). Empty when either side has
    fewer than MIN_TILES core tiles.
    """
    k = (tt.region.isin(["inside", "outside"]) & tt.core).to_numpy()
    out: dict[str, Any] = {
        "tiles_in": int((tt.region[k] == "inside").sum()),
        "tiles_out": int((tt.region[k] == "outside").sum()),
    }
    if out["tiles_in"] < MIN_TILES or out["tiles_out"] < MIN_TILES:
        return out
    c = matched_contrast(
        tt["median"][k], tt.region[k] == "inside", strata_of(tt[k]), n_perm=n_perm
    )
    out.update(
        auc=round(c.auc, 4),
        p=round(c.p, 4),
        median_in=c.median_target,
        median_out=c.median_control,
    )
    az = (tt.downhill_deg + 90) % 360
    pf = k & (tt.slope_deg >= 2).to_numpy() & ((az > 315) | (az < 45)).to_numpy()
    if (tt.region[pf] == "inside").sum() >= POLE_MIN_TILES and (
        tt.region[pf] == "outside"
    ).sum() >= POLE_MIN_TILES:
        cp = matched_contrast(
            tt["median"][pf],
            tt.region[pf] == "inside",
            strata_of(tt[pf]),
            n_perm=n_perm,
        )
        out["auc_pole"] = round(cp.auc, 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dtm-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--sites",
        default="",
        help="comma-separated orbit numbers in the DTM names; default every model with a mask",
    )
    parser.add_argument("--min-images", type=int, default=8)
    parser.add_argument("--n-perm", type=int, default=500)
    parser.add_argument(
        "--figure", action="store_true", help="also write story/figures/fig6_frost.png"
    )
    parser.add_argument(
        "--illumination",
        action="store_true",
        help="add the DTM's modelled contrast under each image's sun to story/data/frost_ctx_images.csv",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="recompute the summary from story/data/frost_ctx_images.csv",
    )
    parser.add_argument(
        "--recontrast",
        action="store_true",
        help="with --reuse: every contrast again from the cached tile medians (after a change of the design)",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="processes for --illumination"
    )
    args = parser.parse_args()
    if args.min_images < 1 or args.n_perm < 1 or args.workers < 1:
        parser.error("--min-images, --n-perm and --workers must be at least 1")

    if not args.reuse and not args.recontrast:
        tiles_all = pd.read_csv(TILES)
        index = read_index(args.cache)
        wanted = [s for s in args.sites.split(",") if s]
        records = []
        for t in TERRAIN:
            if t.kind == "control" or (wanted and not any(w in t.dtm for w in wanted)):
                continue
            tiles = site_tiles(t, tiles_all)
            if ((tiles.region == "inside") & tiles.core).sum() < MIN_TILES:
                continue
            z, meta, f = dtm_grid(args.dtm_dir / t.dtm)
            c_lon, c_lat = map_to_lonlat(
                np.array([(meta.samples / 2 - meta.sample_offset) * meta.scale]),
                np.array([(meta.line_offset - meta.lines / 2) * meta.scale]),
                meta.radius_m,
                meta.center_lat,
                meta.center_lon,
            )
            imgs = covering(index, float(c_lon[0]), float(c_lat[0]))
            print(f"{t.dtm}: {len(imgs)} CTX images", flush=True)
            if len(imgs) < args.min_images:
                continue
            samples = []
            for row in sorted(imgs, key=lambda r: _num(r, "SOLAR_LONGITUDE")):
                try:
                    smp = sample_ctx(row, z, meta, f, args.cache)
                except (OSError, ValueError) as err:
                    print("  ", row["PRODUCT_ID"], "failed:", err)
                    continue
                if smp is not None:
                    samples.append({**smp, "row": row})
            if len(samples) < args.min_images:
                continue
            register_site(samples, z, meta, f)
            print(
                f"  reference {next(s['row']['PRODUCT_ID'] for s in samples if s['ref'])}",
                flush=True,
            )
            for smp in samples:
                row = smp["row"]
                tt = tile_medians(smp.pop("on_grid"), meta, f, tiles)
                smp.pop("ctx")
                rec = {
                    "dtm": t.dtm,
                    "kind": t.kind,
                    "site": t.site,
                    "product_id": row["PRODUCT_ID"],
                    "time": row["IMAGE_TIME"],
                    "ls": _num(row, "SOLAR_LONGITUDE"),
                    "incidence_index": _num(row, "INCIDENCE_ANGLE"),
                    "incidence": round(smp["incidence"], 2),
                    "sun_az": round(smp["sun_az"], 1),
                    "local_time": _num(row, "LOCAL_TIME"),
                    "pixel_m": _num(row, "SCALED_PIXEL_WIDTH"),
                    "ncc": round(smp["ncc"], 3),
                    "ncc_shade": round(smp["ncc_shade"], 3),
                    "reference": smp["ref"],
                    "agree": bool(smp["agree"]),
                    "reference_agree": bool(smp["ref_agree"]),
                    "shift_e_m": round(smp["shift_m"][1], 1),
                    "shift_s_m": round(smp["shift_m"][0], 1),
                    "mars_year": mars_year(
                        row["IMAGE_TIME"], _num(row, "SOLAR_LONGITUDE")
                    ),
                }
                rec["dust_storm"] = in_global_dust_storm(rec["mars_year"], rec["ls"])
                out = tile_file(args.cache, "tile_values", t.dtm, rec["product_id"])
                out.parent.mkdir(parents=True, exist_ok=True)
                tt[["row", "col", "median"]].to_csv(out, index=False)
                c = contrasts(tt, args.n_perm)
                rec.update(tiles_in=c.pop("tiles_in"), tiles_out=c.pop("tiles_out"))
                if rec["ncc"] >= MIN_NCC and rec["agree"]:
                    rec.update(c)
                print(
                    "  ",
                    rec["product_id"],
                    f"Ls {rec['ls']:.1f} i {rec['incidence']:.1f} ncc {rec['ncc']:.2f}/{rec['ncc_shade']:.2f} shift {rec['shift_e_m']:.0f},{rec['shift_s_m']:.0f} m AUC {rec.get('auc')}",
                    flush=True,
                )
                records.append(rec)
        OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(OUT_CSV, index=False)
    if args.illumination:
        model_tiles(
            pd.read_csv(OUT_CSV),
            args.dtm_dir,
            pd.read_csv(TILES),
            args.cache,
            args.workers,
        ).to_csv(OUT_CSV, index=False)
    if args.illumination or args.recontrast:
        recontrast(
            pd.read_csv(OUT_CSV), pd.read_csv(TILES), args.cache, args.n_perm
        ).to_csv(OUT_CSV, index=False)
    data = summarise(pd.read_csv(OUT_CSV))
    if args.figure:
        figure(data)


def _clean(v: Any) -> Any:
    return None if isinstance(v, float) and not math.isfinite(v) else v


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    """Per site: the seasonal excess of the inside/outside contrast (brainterrain.frost.seasonal_excess)."""
    sites = []
    storm = (
        df.dust_storm.astype(bool)
        if "dust_storm" in df
        else pd.Series(False, index=df.index)
    )
    for dtm, d in df[df.auc.notna() & ~storm].groupby("dtm", sort=False):
        row: dict[str, Any] = {
            "dtm": dtm,
            "site": d.site.iloc[0],
            "kind": d.kind.iloc[0],
            "images_read": int((df.dtm == dtm).sum()),
            "images_measured": len(d),
            "images_in_global_dust_storm": int(
                (storm & (df.dtm == dtm) & df.auc.notna()).sum()
            ),
        }
        for col, key in (("auc", "all_ground"), ("auc_pole", "pole_facing")):
            dd = d[d[col].notna()] if col in d else d.iloc[:0]
            try:
                e = seasonal_excess(dd.ls, dd.incidence, dd[col], FROST_FREE)
            except ValueError:
                continue
            row[key] = {
                "frost_free_images": e.n_free,
                "cold_images": e.n_cold,
                "trend_per_deg": round(e.slope_per_deg, 5),
                "intercept": round(e.intercept, 4),
                "frost_free_rms": round(e.rms, 4),
                "cold_excess_median": _clean(round(e.cold_median, 4)),
                "p": _clean(round(e.p, 4)),
                "frost_free_incidence": [
                    round(float(dd.incidence[(dd.ls < FROST_FREE[1])].min()), 1),
                    round(float(dd.incidence[(dd.ls < FROST_FREE[1])].max()), 1),
                ],
                "cold_incidence": [
                    round(float(dd.incidence[dd.ls >= FROST_FREE[1]].min()), 1),
                    round(float(dd.incidence[dd.ls >= FROST_FREE[1]].max()), 1),
                ]
                if e.n_cold
                else None,
            }
            in_range = (dd.ls >= FROST_FREE[1]).to_numpy() & (
                dd.incidence <= dd.incidence[dd.ls < FROST_FREE[1]].max()
            ).to_numpy()
            row[key]["cold_within_frost_free_incidence"] = {
                "images": int(in_range.sum()),
                "excess_median": _clean(round(float(np.median(e.excess[in_range])), 4))
                if in_range.any()
                else None,
            }
            if key == "all_ground":
                d = d.assign(excess=np.nan)
                d.loc[dd.index, "excess"] = e.excess
        if "auc_model" in d and d.auc_model.notna().sum() >= 5:
            dm = d[d.auc_model.notna()]
            try:
                e = seasonal_excess(dm.ls, dm.auc_model, dm.auc, FROST_FREE)
                row["shading_model"] = {
                    "frost_free_images": e.n_free,
                    "cold_images": e.n_cold,
                    "trend_per_model_auc": round(e.slope_per_deg, 4),
                    "cold_excess_median": _clean(round(e.cold_median, 4)),
                    "p": _clean(round(e.p, 4)),
                    "model_auc_frost_free": [
                        round(float(dm.auc_model[dm.ls < FROST_FREE[1]].min()), 3),
                        round(float(dm.auc_model[dm.ls < FROST_FREE[1]].max()), 3),
                    ],
                    "model_auc_cold": [
                        round(float(dm.auc_model[dm.ls >= FROST_FREE[1]].min()), 3),
                        round(float(dm.auc_model[dm.ls >= FROST_FREE[1]].max()), 3),
                    ]
                    if e.n_cold
                    else None,
                    "shadow_share_cold_max": round(
                        float(dm[["shadow_share_in", "shadow_share_out"]].max().max()),
                        4,
                    ),
                }
            except ValueError:
                pass
        row["median_contrast_frost_free"] = round(
            float(d.auc[d.ls < FROST_FREE[1]].median()), 4
        )
        row["series"] = [
            {k: _clean(v) for k, v in r.items()}
            for r in d.reindex(
                columns=[
                    "product_id",
                    "ls",
                    "incidence",
                    "auc",
                    "auc_pole",
                    "excess",
                    "ncc",
                ]
            )
            .round(4)
            .to_dict("records")
        ]
        sites.append(row)
    data = {
        "source": "MRO CTX EDRs (NASA/JPL/MSSS) from the PDS Imaging Node; HiRISE DTMs; classifier masks of this project",
        "method": {
            "placement": "index corner coordinates (areographic latitudes converted); the image best matching DTM shaded relief under its own sun is registered to the DTM, every other image to it on band-passed brightness and on edge strength (search +-2 km); an image counts only when both agree within 2 grid cells (16 m)",
            "brightness": "median raw value per 128 m tile; inside vs outside by stratified AUC within slope (0, 2, 5, 10, 20, 90 deg) x facing strata on tiles whose eight neighbours share their region (brainterrain.design, as docs/TEXTURE.md and docs/THERMAL_DTM.md), so companding, gain and offset cancel; 0.5 = no difference",
            "dust": "images in the global dust storms of Mars years 28 and 34 are left out of the seasonal test",
            "frost_free": f"Ls {FROST_FREE[0]:g}-{FROST_FREE[1]:g}; the contrast's trend with incidence there is the terrain's shading alone",
            "excess": "contrast less that trend; cold_excess_median > 0 means brain coral is brighter in autumn and winter than the sun angle explains, as frost would make it",
            "shading_model": "the DTM at about 2 m lit as uniform Lambertian ground under each image's sun, with cast shadows (brainterrain.frost.cast_shadow, lambert_image), averaged to the CTX grid and reduced to tiles as the image was; its AUC replaces incidence as the predictor of the frost-free trend",
        },
        "sites": sites,
        "across_sites": site_tests(sites),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=1))
    OUT_MD.write_text(write_md(data, df))
    print(
        json.dumps(
            [{k: v for k, v in x.items() if k != "series"} for x in sites], indent=1
        )
    )
    return data


def site_tests(sites: list[dict[str, Any]]) -> dict[str, Any]:
    """One number per vetted brain coral site, tested across sites (brainterrain.design.across_sites)."""
    vetted = {t.dtm for t in TERRAIN if t.kind == "brain_coral" and t.vetted}
    bc = [x for x in sites if x["dtm"] in vetted]

    def test(values: list[float | None]) -> dict[str, Any]:
        r = across_sites([np.nan if v is None else v for v in values])
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}

    return {
        "frost_free_contrast_less_half": test(
            [x["median_contrast_frost_free"] - 0.5 for x in bc]
        ),
        "cold_excess": test(
            [x.get("all_ground", {}).get("cold_excess_median") for x in bc]
        ),
        "cold_excess_beyond_shading_model": test(
            [x.get("shading_model", {}).get("cold_excess_median") for x in bc]
        ),
    }


def dash(v: Any) -> Any:
    return "-" if v is None else v


def write_md(data: dict[str, Any], df: pd.DataFrame) -> str:
    lines = [
        "# Seasonal frost on brain coral in repeat CTX images",
        "",
        (
            "Generated by `story/frost_ctx.py` from `story/data/frost_ctx_images.csv`. Builds on docs/FROST.md (the coverage list). "
            "Each CTX EDR over a terrain-model site is placed by its corner coordinates, registered to the HiRISE DTM (shaded relief "
            "under the image's own sun for one reference image, then image to image), and reduced to the median raw value of each "
            "128 m tile. The contrast is the AUC of brain coral tiles against outside tiles of the same slope and facing "
            "(0.5 = no difference; ranks, so the camera's companding, gain and offset cancel). Frost would make brain coral brighter "
            "in autumn and winter (Ls 180-360) than in spring and summer at the same sun angle: the excess is the contrast less its "
            "frost-free trend with incidence."
        ),
        "",
        "## Per site",
        "",
        "| Site | Images read / measured | Frost-free contrast (median) | Trend per deg incidence | Frost-free scatter | Cold images | Cold excess (median) | p | Cold images at frost-free sun angles: n, excess | Pole-facing cold excess | p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in data["sites"]:
        a, pf = s.get("all_ground", {}), s.get("pole_facing", {})
        lines.append(
            f"| {s['site']} | {s['images_read']} / {s['images_measured']} | {s['median_contrast_frost_free']} | {dash(a.get('trend_per_deg', '-'))} | "
            f"{dash(a.get('frost_free_rms', '-'))} | {dash(a.get('cold_images', 0))} | {dash(a.get('cold_excess_median', '-'))} | {dash(a.get('p', '-'))} | "
            f"{a.get('cold_within_frost_free_incidence', {}).get('images', 0)}, {dash(a.get('cold_within_frost_free_incidence', {}).get('excess_median'))} | "
            f"{dash(pf.get('cold_excess_median', '-'))} | {dash(pf.get('p', '-'))} |"
        )
    lines += [
        "",
        "## Against a model of the terrain's own shading",
        "",
        (
            "The DTM at about 2 m is lit as uniform Lambertian ground under each image's sun, with cast shadows, averaged "
            "to the CTX grid and reduced to tiles exactly as the image was. Its AUC is what illumination alone gives. Here "
            "it replaces incidence as the predictor of the frost-free trend."
        ),
        "",
        "| Site | Model AUC frost-free | Model AUC cold | Largest shadow share | Cold excess beyond the model | p |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for s in data["sites"]:
        m = s.get("shading_model")
        if not m:
            continue
        cold_rng = m["model_auc_cold"]
        lines.append(
            f"| {s['site']} | {m['model_auc_frost_free'][0]}-{m['model_auc_frost_free'][1]} | "
            f"{f'{cold_rng[0]}-{cold_rng[1]}' if cold_rng else '-'} | {m['shadow_share_cold_max']} | "
            f"{m['cold_excess_median'] if m['cold_excess_median'] is not None else '-'} | "
            f"{m['p'] if m['p'] is not None else '-'} |"
        )
    cold = df[(df.ls >= 180) & df.auc.notna()]
    cls = np.sort(cold.ls.to_numpy())
    k = int(np.argmax(np.diff(cls))) if len(cls) > 1 else 0
    gap = (cls[k], cls[k + 1]) if len(cls) > 1 else (180.0, 360.0)
    lines += [
        "",
        f"Autumn and winter images measured: {len(cold)}, Ls {cold.ls.min():.0f}-{cold.ls.max():.0f}. Ls of every cold image: "
        + ", ".join(f"{x:.0f}" for x in sorted(cold.ls))
        + ".",
        "",
        "## Reading it",
        "",
        *reading(data),
        "",
        "## Not validated",
        "",
        (
            f"* Mid-winter is thinly sampled: between Ls {gap[0]:.0f} and {gap[1]:.0f} no image was measured at any site "
            "(CTX rarely images at very low sun). Frost at 37-42N is thin or absent in early autumn and late winter, so a frost "
            "difference in mid-winter is not ruled out."
        ),
        "* Most cold images are at lower sun than any frost-free one, so their excess extrapolates the frost-free trend.",
        (
            "* EDRs are not calibrated (no flat field): brightness that varies across the swath is not removed; inside and outside "
            "tiles share the swath, which limits but does not remove it."
        ),
        (
            "* Placement uses the index's corners and a translation; a residual rotation or scale error of the corner geometry is "
            "not corrected. Images whose two registrations disagree are left out (images read vs measured)."
        ),
        (
            "* MARCI was not used: the archive holds raw framelets only (ISIS and SPICE are needed to place them), at about 1 km "
            "per pixel, coarser than the brain coral patches of one HiRISE scene. THEMIS temperatures at the same sites are in "
            "docs/THERMAL_DTM.md."
        ),
        (
            "* The shading model is uniform ground: it has no albedo. Real brightness is albedo times shading, and as the sun "
            "drops shading's spread grows and can swamp a fixed albedo contrast, pulling the contrast toward the shading-only "
            "value. That interaction is not modelled, and it acts in the direction of the darkening seen."
        ),
        (
            "* Northern autumn and winter are also the dusty perihelion season. The rank contrast ignores uniform haze (an "
            "offset and a gain), but not blur or scattered light that varies across the scene; no opacity record was used."
        ),
        "* HiRISE cold-season images (docs/FROST.md) were not measured.",
        "",
    ]
    return "\n".join(lines)


def reading(data: dict[str, Any]) -> list[str]:
    """The conclusions, from the numbers (so they change when the numbers do)."""
    tested = [
        x for x in data["sites"] if x.get("all_ground", {}).get("cold_images", 0) >= 3
    ]
    sig = [
        x
        for x in tested
        if x["all_ground"]["p"] is not None and x["all_ground"]["p"] < 0.01
    ]
    darker = [x for x in sig if x["all_ground"]["cold_excess_median"] < 0]
    brighter = [x for x in sig if x["all_ground"]["cold_excess_median"] > 0]
    quiet = [x for x in tested if x not in sig]
    bc = [x for x in data["sites"] if x["kind"] == "brain_coral"]
    above = sum(x["median_contrast_frost_free"] > 0.5 for x in bc)

    def names(xs: list[dict[str, Any]]) -> str:
        return (
            ", ".join(
                f"{x['site']} ({x['kind'].replace('_', ' ')}, excess {x['all_ground']['cold_excess_median']}, p {x['all_ground']['p']})"
                for x in xs
            )
            or "none"
        )

    modelled = [x for x in darker if x.get("shading_model", {}).get("p") is not None]
    kept = [x for x in modelled if x["shading_model"]["p"] < 0.01]
    gone = [x for x in modelled if x not in kept]
    ac = data["across_sites"]

    def line(label: str, r: dict[str, Any]) -> str:
        if not r["sites"]:
            return f"{label}: no site"
        return (
            f"{label}: {r['above']} above and {r['below']} below of {r['sites']} sites, mean {r['mean']:+.3f} "
            f"(sign-flip p {r['p_sign_flip']})"
        )

    across = (
        "* Across vetted brain coral sites (the independent units, as in docs/TEXTURE.md and docs/THERMAL_DTM.md). "
        + line("Frost-free contrast less 0.5", ac["frost_free_contrast_less_half"])
        + ". "
        + line("Cold-season excess", ac["cold_excess"])
        + ". "
        + line(
            "Cold-season excess beyond the shading model",
            ac["cold_excess_beyond_shading_model"],
        )
        + "."
    )
    out = [
        across,
        (
            f"* In spring and summer brain coral tiles are brighter than matched ground around them at {above} of {len(bc)} "
            "brain coral sites (median contrast above 0.5). Brighter ground fits finer, dustier material, as the lower rock density and colder "
            "nights do; CTX alone cannot tell dust from other bright material."
        ),
        (
            f"* {len(tested)} sites have three or more autumn and winter images. Brain coral is brighter than the sun angle explains "
            f"at: {names(brighter)}. It is darker at: {names(darker)}. No difference (p of 0.01 or more): {names(quiet)}."
        ),
    ]
    if darker and not brighter:
        out.append(
            "* Where there is a seasonal signal, brain coral is darker, not brighter: in the cold season the ground around it "
            "brightens more. Frost that stays longer on the surroundings in these mid-afternoon images, or sublimates sooner "
            "from brain coral, would do this, and so would low-inertia ground warming faster by day. It is a candidate, not a "
            "detection: most cold images are at lower sun than any frost-free one, where shadows on rougher brain coral "
            "darken it too; the few cold images at frost-free sun angles are listed in the table."
        )
    if modelled:
        out.append(
            "* Against the DTM's own shading and shadows (table above), the darkening stays at "
            + (
                ", ".join(
                    f"{x['site']} (excess {x['shading_model']['cold_excess_median']}, p {x['shading_model']['p']})"
                    for x in kept
                )
                or "no site"
            )
            + " and goes away at "
            + (
                ", ".join(f"{x['site']} (p {x['shading_model']['p']})" for x in gone)
                or "no site"
            )
            + ". Where it stays, the untested albedo-times-shading effect and haze (Not validated) are still open, so it "
            "is not evidence of frost on its own."
        )
    return out


def figure(data: dict[str, Any]) -> None:
    """story/figures/fig6_frost.png (+ .csv): contrast against Ls and its excess, per site."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites = [s for s in data["sites"] if "all_ground" in s]
    rows = [{"site": s["site"], **r} for s in sites for r in s["series"]]
    pd.DataFrame(rows).to_csv(FIG.with_suffix(".csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for k, s in enumerate(sites):
        d = pd.DataFrame(s["series"])
        colour = plt.cm.tab10(k % 10)
        label = s["site"] + (
            " (rejected look-alike)" if s["kind"] == "rejected" else ""
        )
        axes[0].plot(d.ls, d.auc, "o", ms=4, color=colour, label=label)
        axes[1].plot(d.ls, d.excess, "o", ms=4, color=colour)
    for ax in axes:
        ax.axvspan(180, 360, color="0.92", zorder=0)
        ax.set_xlim(0, 360)
        ax.set_xlabel("Solar longitude Ls (deg)")
    axes[0].axhline(0.5, color="0.4", lw=0.8)
    axes[0].set_ylabel("Brightness contrast, brain coral vs matched ground (AUC)")
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_ylabel("Contrast less its frost-free trend with incidence")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Brain coral brightness through the Mars year in CTX (grey: northern autumn and winter)"
    )
    fig.tight_layout()
    fig.savefig(FIG, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
