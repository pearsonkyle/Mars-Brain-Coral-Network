"""MARCI brightness through a Mars year at a brain coral site: the regional setting of the CTX and THEMIS results.

MARCI (MRO Mars Color Imager) images the whole planet every day at about 0.5 to 1 km per pixel. That is too coarse
to separate brain coral from the ground around it inside one HiRISE scene, but it dates the seasonal changes at each
site: when the region brightens (frost, ice haze) and when dust dims the contrast. For each site this script

1. chooses, per step of solar longitude, the visible-band swath whose ground track passes nearest the site
   (``brainterrain.marci.track_longitude``, from the archive's index alone);
2. runs ISIS on it (marci2isis, spiceinit, marcical, phocube): calibrated I/F with latitude, longitude, incidence
   and emission per pixel, for the blue and red bands;
3. bins the pixels forward onto a 1 km grid around the site and registers the red image to MOLA shaded relief
   under the image's own sun (``brainterrain.frost``): the placement check, an independent reference;
4. writes the median I/F over cos(incidence) at the site (within ``SITE_KM``) and in the ring around it
   (``RING_KM``), in blue and red.

Needs ISIS (conda: usgs-astrogeology) with ISISROOT and ISISDATA set; kernels are fetched into ISISDATA as needed
(USGS ISIS data area on AWS, NAIF for trajectories), images from the PDS Imaging Node, MOLA from PDS Geosciences.

Usage: python story/marci_series.py --cache /data/marci --site "Protonilus 42.1N 18.5E" --mars-year 33 --step 30
Writes story/data/marci_series.csv and docs/MARCI.md.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import multiprocessing
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

from brainterrain.design import (
    across_sites,
    in_global_dust_storm,
    mars_year,
    sign_test,
)
from brainterrain.frost import hillshade, register, sun_direction
from brainterrain.marci import forward_bin, track_longitude
from frost_ctx import fetch as fetch_bytes
from texture_dtm import TERRAIN

PDS = "https://planetarydata.jpl.nasa.gov/img/data/mro/marci"
INDEX_VOLUME = "mrom_1753"
ISIS_S3 = "https://asc-isisdata.s3.us-west-2.amazonaws.com/usgs_data"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/MRO/kernels"
MOLA = "https://pds-geosciences.wustl.edu/mgs/mgs-m-mola-5-megdr-l3-v1/mgsl_300x/meg128"
OUT_CSV = ROOT / "story" / "data" / "marci_series.csv"
OUT_MD = ROOT / "docs" / "MARCI.md"
BANDS = {"blue": 1, "red": 4}
TRACK_TOL_DEG = 1.5  # the swath's track must pass this near the site in longitude
SITE_KM, RING_KM = 5.0, (20.0, 60.0)
BOX_KM, CELL_KM = 120.0, 1.0  # the grid for the placement check
HALF_LINES = 400  # image lines kept either side of the site
MARS_RADIUS_KM = 3396.19
KM_PER_DEG = MARS_RADIUS_KM * math.pi / 180.0
MAX_SHIFT_KM = 12
SEASONS = (
    ("northern spring and summer", 0.0, 180.0),
    ("northern autumn and winter", 180.0, 360.0),
)


def fetch(url: str, path: Path) -> None:
    """Download once. The file appears under its name only when whole, so several workers can share a cache."""
    if path.exists():
        return
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        fetch_bytes(url, part)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def run(app: str, cwd: Path | None = None, **args: Any) -> str:
    """One ISIS application; raises with its message when it fails."""
    cmd = [app] + [f"{k.rstrip('_')}={v}" for k, v in args.items()]
    if cwd is None and "from_" in args:
        cwd = Path(str(args["from_"]).split("+")[0]).parent
    out = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C.UTF-8"},
        cwd=cwd,  # ISIS writes its log (print.prt) where it runs
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(
            f"{app}: {(out.stderr or out.stdout).strip().splitlines()[-1]}"
        )
    return out.stdout


def site_of(name: str) -> tuple[float, float]:
    m = re.search(r"([\d.]+)N ([\d.]+)E", name)
    if m is None:
        raise SystemExit(f"site '{name}' carries no coordinates")
    return float(m.group(1)), float(m.group(2))


def read_index(cache: Path) -> pd.DataFrame:
    """Visible-band swaths of the cumulative index, with east longitudes."""
    fetch(f"{PDS}/{INDEX_VOLUME}/index/cumindex.lbl", cache / "cumindex.lbl")
    lbl = (cache / "cumindex.lbl").read_text("latin-1")
    fetch(f"{PDS}/{INDEX_VOLUME}/index/cumindex.tab", cache / "cumindex.tab")
    names = [
        n.strip().strip('"')
        for n in re.findall(r"^\s*NAME\s*=\s*(\S+)", lbl, re.MULTILINE)
    ]
    names = names[names.index("VOLUME_ID") :]
    with (cache / "cumindex.tab").open(newline="") as handle:
        rows = [[v.strip() for v in r] for r in csv.reader(handle)]
    df = pd.DataFrame(rows, columns=names[: len(rows[0])])
    df = df[
        df.FILTER_NAME.str.startswith("VIS") & (df.DATA_QUALITY_DESC == "OK")
    ].copy()
    for col in (
        "CENTER_LONGITUDE",
        "CENTER_LATITUDE",
        "SOLAR_LONGITUDE",
        "SPATIAL_SUMMING",
        "LINES",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["center_lon_e"] = (360.0 - df.CENTER_LONGITUDE) % 360.0
    return df.dropna(subset=["center_lon_e", "CENTER_LATITUDE", "SOLAR_LONGITUDE"])


def choose(
    index: pd.DataFrame, lat: float, lon: float, year: int, step: float
) -> pd.DataFrame:
    """Per step of Ls in one Mars year, the full swath whose track passes nearest the site."""
    d = index[index.LINES > 10000].copy()
    d["my"] = [
        mars_year(t, ls) for t, ls in zip(d.IMAGE_TIME, d.SOLAR_LONGITUDE, strict=True)
    ]
    d = d[d.my == year].copy()
    track = np.array(
        [
            track_longitude(lat, c_lat, c_lon)
            for c_lat, c_lon in zip(d.CENTER_LATITUDE, d.center_lon_e, strict=True)
        ]
    )
    d["track_off_deg"] = (track - lon + 180.0) % 360.0 - 180.0
    d = d[d.track_off_deg.abs() <= TRACK_TOL_DEG]
    d["ls_bin"] = (d.SOLAR_LONGITUDE // step).astype(int)
    return d.loc[
        d.groupby("ls_bin").track_off_deg.apply(lambda s: s.abs().idxmin())
    ].sort_values("SOLAR_LONGITUDE")


def _tdb(text: str) -> dt.datetime:
    return dt.datetime.strptime(text[:20], "%Y %b %d %H:%M:%S").replace(tzinfo=dt.UTC)


def kernels_for(time: dt.datetime, kind: str, isisdata: Path) -> list[str]:
    """Reconstructed kernel files of the newest kernel database whose coverage holds ``time`` (ck or spk)."""
    dbs = sorted((isisdata / "mro" / "kernels" / kind).glob("kernels.????.db"))
    if not dbs:
        raise SystemExit(
            f"no kernel database in {isisdata}/mro/kernels/{kind}: fetch the small files first"
        )
    files: list[str] = []
    for block in dbs[-1].read_text().split("Group = Selection")[1:]:
        if "Predicted" in block or "Nadir" in block:
            continue
        spans = re.findall(
            r'"(\d{4} [A-Z]{3} \d\d [\d:]{8})[^"]*TDB"\s*,\s*"(\d{4} [A-Z]{3} \d\d [\d:]{8})',
            block,
        )
        if any(_tdb(a) <= time <= _tdb(b) for a, b in spans):
            files += [
                f
                for f in re.findall(rf"\$mro/kernels/{kind}/(\S+)", block)
                if not f.endswith(".tf")
            ]
    return sorted(set(files))


def listing(prefix: str) -> list[tuple[str, int]]:
    """Keys and sizes under a prefix of the ISIS data area."""
    out: list[tuple[str, int]] = []
    token = ""
    while True:
        q = {"list-type": "2", "prefix": f"usgs_data/{prefix}", "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        url = f"{ISIS_S3.rsplit('/', 1)[0]}/?{urllib.parse.urlencode(q)}"
        with urllib.request.urlopen(url, timeout=120) as r:
            text = r.read().decode()
        out += [
            (k, int(n))
            for k, n in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", text)
        ]
        m = re.search(r"<NextContinuationToken>([^<]*)", text)
        if not m:
            return out
        token = m.group(1)


def fetch_small(isisdata: Path) -> None:
    """The small files ISIS needs: MRO and base kernels under 20 MB with two planetary ephemerides, the MARCI
    calibration, the DEM databases, and the planetary constants NAIF holds. Large kernels come per image."""
    if (isisdata / "mro" / "kernels" / "pck" / "pck00008.tpc").exists():
        return
    for prefix in (
        "mro/kernels/",
        "mro/calibration/marci",
        "base/kernels/",
        "base/dems/",
    ):
        for key, size in listing(prefix):
            small = size <= 20e6 and (prefix != "base/dems/" or key.endswith(".db"))
            if not key.endswith("/") and (
                small or key.endswith(("de430.bsp", "mar097.bsp"))
            ):
                rel = key.removeprefix("usgs_data/")
                fetch(f"{ISIS_S3}/{urllib.parse.quote(rel)}", isisdata / rel)
    fetch(
        f"{NAIF}/pck/pck00008.tpc",
        isisdata / "mro" / "kernels" / "pck" / "pck00008.tpc",
    )


def raw_band(cube: Path, band: int) -> np.ndarray:
    out = cube.with_suffix(f".{band}.raw")
    run(
        "isis2raw",
        from_=f"{cube}+{band}",
        to=out,
        bittype="32bit",
        stretch="none",
        endian="lsb",
    )
    a = np.fromfile(out, dtype="<f4").astype(np.float64)
    out.unlink()
    a[a < -1e30] = np.nan
    return a


def pixels(
    row: pd.Series, lat: float, lon: float, cache: Path, isisdata: Path
) -> pd.DataFrame | None:
    """Calibrated pixels around the site: band, I/F, latitude, longitude, incidence, emission, pixel size."""
    time = dt.datetime.fromisoformat(row.IMAGE_TIME[:19]).replace(tzinfo=dt.UTC)
    for name in kernels_for(time, "ck", isisdata):
        fetch(
            f"{ISIS_S3}/mro/kernels/ck/{name}",
            isisdata / "mro" / "kernels" / "ck" / name,
        )
    for name in kernels_for(time, "spk", isisdata):
        fetch(f"{NAIF}/spk/{name}", isisdata / "mro" / "kernels" / "spk" / name)
    work = cache / "work" / str(os.getpid())  # one folder per worker
    work.mkdir(parents=True, exist_ok=True)
    edr = work / Path(row.FILE_SPECIFICATION_NAME).name
    fetch(
        f"{PDS}/{row.VOLUME_ID.lower()}/data/{Path(row.FILE_SPECIFICATION_NAME).name}",
        edr,
    )
    stem = work / "swath"
    for old in work.glob("swath*"):
        old.unlink()
    run("marci2isis", from_=edr, to=f"{stem}.cub")
    frames = []
    for parity in ("even", "odd"):
        cube = Path(f"{stem}.{parity}.cub")
        run("spiceinit", from_=cube, shape="ellipsoid")
        cal = Path(f"{stem}.{parity}.cal.cub")
        run("marcical", from_=cube, to=cal)
        for band, number in BANDS.items():
            try:
                at = run(
                    "campt",
                    from_=f"{cal}+{number}",
                    type="ground",
                    latitude=lat,
                    longitude=lon,
                )
            except RuntimeError:
                continue  # this band's framelets of this parity do not see the site
            line = float(re.search(r"\bLine\s*=\s*([\d.]+)", at).group(1))
            first = max(1, int(line) - HALF_LINES)
            crop, geo = Path(f"{stem}.crop.cub"), Path(f"{stem}.geo.cub")
            count = min(2 * HALF_LINES, int(row.LINES) - first)
            if count < 100:
                continue
            run("crop", from_=f"{cal}+{number}", to=crop, line=first, nlines=count)
            run(
                "phocube",
                from_=crop,
                to=geo,
                dn="true",
                latitude="true",
                longitude="true",
                emission="true",
                incidence="true",
                phase="false",
                pixelresolution="true",
            )  # bands: I/F, emission, incidence, latitude, longitude, pixel resolution
            cols = [raw_band(geo, k) for k in range(1, 7)]
            frame = pd.DataFrame(
                dict(
                    zip(
                        ("iof", "emission", "incidence", "lat", "lon", "pixel_m"),
                        cols,
                        strict=True,
                    )
                )
            )
            frames.append(frame.dropna().assign(band=band))
            crop.unlink()
            geo.unlink()
    for old in work.glob("swath*"):
        old.unlink()
    edr.unlink()  # raw images stay at the archive
    return pd.concat(frames, ignore_index=True) if frames else None


def cached_pixels(
    row: pd.Series, site: str, lat: float, lon: float, cache: Path, isisdata: Path
) -> pd.DataFrame | None:
    """``pixels`` kept per image and site, so a change to the measurement needs no second download."""
    name = re.sub(r"[^A-Za-z0-9.]+", "_", f"{row.PRODUCT_ID}_{site}")
    path = cache / "pixels" / f"{name}.csv.gz"
    if path.exists():
        return pd.read_csv(path) if path.stat().st_size > 40 else None
    px = pixels(row, lat, lon, cache, isisdata)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name.replace(".csv.gz", ".part.csv.gz"))
    (px if px is not None else pd.DataFrame()).to_csv(part, index=False)
    part.replace(path)  # a run stopped half way leaves no cut file behind
    return px


def mola_relief(lat: float, lon: float, cache: Path) -> np.ndarray:
    """MOLA heights (m) on the placement grid around the site, from the 128 pixel per degree gridded record."""
    lat0, lon0 = (44 if lat <= 44 else 88), int(lon // 90) * 90
    name = f"megt{lat0:02d}n{lon0:03d}hb.img"
    path = cache / name
    fetch(f"{MOLA}/{name}", path)
    tile = np.memmap(path, dtype=">i2", mode="r").reshape(-1, 90 * 128)
    n = int(BOX_KM / CELL_KM)
    north = (n / 2 - (np.arange(n) + 0.5)) * CELL_KM
    east = ((np.arange(n) + 0.5) - n / 2) * CELL_KM
    la = lat + north[:, None] / KM_PER_DEG
    lo = lon + east[None, :] / (KM_PER_DEG * math.cos(math.radians(lat)))
    r = np.clip(((lat0 - la) * 128).astype(int), 0, tile.shape[0] - 1)
    c = np.clip(((lo - lon0) * 128).astype(int), 0, tile.shape[1] - 1)
    return np.asarray(
        tile[np.broadcast_to(r, (n, n)), np.broadcast_to(c, (n, n))], dtype=float
    )


def local_xy(px: pd.DataFrame, lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Kilometres east and north of the site."""
    east = (
        ((px.lon.to_numpy() - lon + 180.0) % 360.0 - 180.0)
        * KM_PER_DEG
        * math.cos(math.radians(lat))
    )
    return east, (px.lat.to_numpy() - lat) * KM_PER_DEG


def measure(
    px: pd.DataFrame, lat: float, lon: float, relief: np.ndarray, sun_az: float
) -> dict[str, Any]:
    east, north = local_xy(px, lat, lon)
    dist = np.hypot(east, north)
    out: dict[str, Any] = {}
    for band in BANDS:
        k = (px.band == band).to_numpy()
        norm = px.iof.to_numpy() / np.cos(np.radians(px.incidence.to_numpy()))
        site, ring = (
            k & (dist <= SITE_KM),
            k & (dist >= RING_KM[0]) & (dist <= RING_KM[1]),
        )
        out[f"n_site_{band}"], out[f"n_ring_{band}"] = int(site.sum()), int(ring.sum())
        out[f"site_{band}"] = (
            round(float(np.median(norm[site])), 4) if site.sum() >= 10 else None
        )
        out[f"ring_{band}"] = (
            round(float(np.median(norm[ring])), 4) if ring.sum() >= 100 else None
        )
    near = dist <= SITE_KM
    for col in ("incidence", "emission", "pixel_m"):
        out[col] = round(float(px[col][near].median()), 2) if near.any() else None
    # placement: the red image on the grid against MOLA shaded relief under this image's sun
    red = (px.band == "red").to_numpy()
    n = relief.shape[0]
    img, _ = forward_bin(
        px.iof[red], east[red] + BOX_KM / 2, BOX_KM / 2 - north[red], CELL_KM, (n, n)
    )
    if out["incidence"] is not None and np.isfinite(img).mean() > 0.6:
        pad = int(MAX_SHIFT_KM / CELL_KM)
        shade = hillshade(relief, CELL_KM * 1000.0, sun_az, out["incidence"])
        fill = np.where(np.isfinite(img), img, np.nanmedian(img))
        dr, dc, ncc = register(shade[pad:-pad, pad:-pad], fill, pad)
        out.update(
            shift_south_km=dr * CELL_KM,
            shift_east_km=dc * CELL_KM,
            ncc=round(float(ncc), 3),
        )
    return out


def write_md(df: pd.DataFrame) -> str:
    lines = [
        "# MARCI brightness through the year at brain coral sites",
        "",
        "Written by `story/marci_series.py`; do not edit. One visible-band swath per step of solar longitude, the one",
        (
            "whose ground track passes nearest the site. Values are the median I/F over cos(incidence) within "
            f"{SITE_KM:g} km of the site and in the ring {RING_KM[0]:g} to {RING_KM[1]:g} km around it."
        ),
        "`shift` is where the red image registers against MOLA shaded relief under the image's sun (the placement",
        "check; `ncc` is the correlation there).",
        "",
        "| Site | Ls | Mars year | Image | Incidence | Emission | Pixel (m) | Site red | Ring red | Site / ring red | Site blue / red | Shift east, south (km) | ncc |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in df.itertuples():
        ratio = (
            f"{r.site_red / r.ring_red:.3f}"
            if pd.notna(r.site_red) and pd.notna(r.ring_red)
            else "-"
        )
        colour = (
            f"{r.site_blue / r.site_red:.3f}"
            if pd.notna(r.site_blue) and pd.notna(r.site_red)
            else "-"
        )
        shift = (
            f"{r.shift_east_km:+.0f}, {r.shift_south_km:+.0f}"
            if pd.notna(getattr(r, "ncc", np.nan))
            else "-"
        )
        lines.append(
            f"| {r.site} | {r.ls:.1f}{' (dust storm)' if r.dust_storm else ''} | {r.mars_year} | {r.product_id} | "
            f"{r.incidence} | {r.emission} | {r.pixel_m} | {r.site_red} | {r.ring_red} | {ratio} | {colour} | {shift} | "
            f"{r.ncc if pd.notna(getattr(r, 'ncc', np.nan)) else '-'} |"
        )
    lines += ["", "## Summary", ""]
    lines += summary(df)
    lines += ["", "## Colour against the surroundings", ""]
    lines += colour_rows(df)
    lines += [
        "",
        "## Data and how to run it",
        "",
        "- Images: MARCI raw records (EDR) at the PDS Imaging Node, `planetarydata.jpl.nasa.gov/img/data/mro/marci/`;",
        f"  the cumulative index is in volume `{INDEX_VOLUME}`. Each image is deleted after it is measured.",
        "- Processing: USGS ISIS (`conda create -n isis -c conda-forge -c usgs-astrogeology isis`), with `ISISROOT`",
        "  and `ISISDATA` set. The script fetches what ISIS needs into `ISISDATA`: calibration, kernel databases and",
        "  pointing from the ISIS data area (`asc-isisdata` on AWS), trajectories and constants from NAIF",
        "  (`naif.jpl.nasa.gov/pub/naif/MRO/kernels`), per image.",
        "- Heights for the placement check: MOLA gridded record at 128 pixels per degree (PDS Geosciences).",
        "- `python story/marci_series.py --cache DIR --site NAME --mars-year N --step DEGREES` (resumable).",
        "",
        "## Not validated",
        "",
        "- The ring is the ground 20 to 60 km around the site, not ground matched in slope or unit as in the other",
        "  comparisons: a colour difference says the site differs from its region, not that brain coral causes it.",
        "- One Mars year. Within a site the images are repeat looks; only the lines that say across sites are tests.",
        "- Images without a placement value had under 0.6 of the grid filled (2 x 2 summed images, about 1.4 km",
        "  pixels); their brightness is listed but their placement is unchecked.",
        "- I/F over cos(incidence) is a Lambert normalisation: no atmosphere is removed, and at high incidence the",
        "  air's own scattering brightens every pixel, blue most. A rise toward winter is not frost by itself.",
        f"- At {SITE_KM:g} km and about 1 km per pixel the site value mixes brain coral with the ground around it.",
        "- Placement is checked per image against MOLA shaded relief, not corrected; a weak correlation (flat ground,",
        "  high sun) means the check says little, not that the placement is wrong.",
        "- ISIS's map projection (cam2map) left gaps between framelets in a trial; pixels are binned forward instead.",
        "",
    ]
    return "\n".join(lines)


def summary(df: pd.DataFrame) -> list[str]:
    """Per site: the site over ring ratio in the warm and the cold half of the year, and the placement."""
    lines = [
        "| Site | Season (Ls) | Images | Site / ring red, median (range) | Site / ring blue, median | Placement, median distance (km) | ncc, median |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    df = df[~df.dust_storm.astype(bool)].dropna(subset=["site_red", "ring_red"])
    change = []
    for site, g in df.groupby("site"):
        halves = [
            (g.site_red / g.ring_red)[(g.ls >= lo) & (g.ls < hi)].median()
            for _, lo, hi in SEASONS
        ]
        if all(np.isfinite(halves)):
            change.append(math.log(halves[1] / halves[0]))
        for label, lo, hi in SEASONS:
            k = g[(g.ls >= lo) & (g.ls < hi)]
            if k.empty:
                continue
            red = k.site_red / k.ring_red
            blue = (k.site_blue / k.ring_blue).median()
            off = np.hypot(k.shift_east_km, k.shift_south_km).median()
            lines.append(
                f"| {site} | {label} ({lo:g} to {hi:g}) | {len(k)} | {red.median():.3f} ({red.min():.3f} to "
                f"{red.max():.3f}) | {blue:.3f} | {off:.1f} | {k.ncc.median():.2f} |"
            )
    if len(change) > 1:
        t = across_sites(change)
        lines += [
            "",
            (
                f"Across sites, site / ring red in autumn and winter over spring and summer: mean ratio "
                f"{math.exp(t['mean']):.3f}, {t['above']} of {t['sites']} sites higher in the cold half, sign test p "
                f"{t['p_sign']:.3g}, sign-flip p {t['p_sign_flip']:.3g}. Frost or a brighter winter surface at the "
                "site alone would make this ratio larger than 1."
            ),
        ]
    return lines


def colour_rows(df: pd.DataFrame) -> list[str]:
    """Per site: is the site redder than its ring, counted over the images (repeat looks at one place)."""
    lines = [
        "The spectra elsewhere in this project find brain coral slightly brighter and redder than its surroundings.",
        "The same question here: red over blue at the site, divided by red over blue in the ring. The images are",
        "repeat looks at one place, so the count says how steady the difference is, not how general.",
        "",
        "| Site | Images | Site / ring red, median | Brighter in red | Red over blue, site / ring, median (range) | Redder | Sign test p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    cols = ["site_red", "ring_red", "site_blue", "ring_blue"]
    df = df[~df.dust_storm.astype(bool)].dropna(subset=cols)
    bright, redder = [], []
    for site, g in df.groupby("site"):
        red = g.site_red / g.ring_red
        ratio = red / (g.site_blue / g.ring_blue)
        k, n = int((ratio > 1).sum()), len(g)
        bright.append(math.log(red.median()))
        redder.append(math.log(ratio.median()))
        lines.append(
            f"| {site} | {n} | {red.median():.3f} | {int((red > 1).sum())} of {n} | {ratio.median():.3f} "
            f"({ratio.min():.3f} to {ratio.max():.3f}) | {k} of {n} | {sign_test(k, n):.3f} |"
        )
    if len(redder) > 1:
        for label, values in (("brighter in red", bright), ("redder", redder)):
            t = across_sites(values)
            lines += [
                "",
                (
                    f"Across sites, one median per site: {t['above']} of {t['sites']} {label} than their "
                    f"surroundings, mean ratio {math.exp(t['mean']):.3f}, sign test p {t['p_sign']:.3g}, sign-flip p "
                    f"{t['p_sign_flip']:.3g}."
                ),
            ]
    return lines


def _fill(task: tuple[pd.Series, str, float, float, Path, Path]) -> str:
    row, site, lat, lon, cache, isisdata = task
    try:
        cached_pixels(row, site, lat, lon, cache, isisdata)
    except (RuntimeError, OSError) as err:
        return f"  {site} {row.PRODUCT_ID}: {err}"
    return f"  {site} {row.PRODUCT_ID} read"


def fill_cache(
    sites: list[str], index: pd.DataFrame, args: argparse.Namespace, isisdata: Path
) -> None:
    """Read every chosen swath into the pixel cache with several workers; the measuring pass then finds them."""
    tasks = []
    for site in sites:
        lat, lon = site_of(site)
        for _, row in choose(index, lat, lon, args.mars_year, args.step).iterrows():
            tasks.append((row, site, lat, lon, args.cache, isisdata))
    print(
        f"{len(tasks)} swaths at {len(sites)} sites, {args.workers} workers", flush=True
    )
    with multiprocessing.Pool(args.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(_fill, tasks), 1):
            print(f"{k}/{len(tasks)}{line}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument(
        "--site",
        action="append",
        help="site name as in texture_dtm.TERRAIN (repeat; default all vetted)",
    )
    ap.add_argument("--mars-year", type=int, default=33)
    ap.add_argument("--step", type=float, default=30.0, help="degrees of Ls per image")
    ap.add_argument(
        "--workers", type=int, default=1, help="swaths read at once (1 to 8)"
    )
    ap.add_argument(
        "--reuse",
        action="store_true",
        help="write the document from the CSV already there",
    )
    args = ap.parse_args()
    if not 24 <= args.mars_year <= 38:
        ap.error("--mars-year must be between 24 and 38")
    if not 1 <= args.workers <= 8:
        ap.error("--workers must be between 1 and 8")
    if not 5.0 <= args.step <= 180.0:
        ap.error("--step must be between 5 and 180 degrees")
    if args.reuse:
        OUT_MD.write_text(write_md(pd.read_csv(OUT_CSV)))
        return
    isisdata = Path(os.environ.get("ISISDATA", ""))
    if not os.environ.get("ISISROOT") or not isisdata.is_dir():
        ap.error(
            "ISISROOT and ISISDATA must be set (conda install -c usgs-astrogeology isis)"
        )
    known = {t.site for t in TERRAIN if t.kind == "brain_coral" and t.vetted}
    sites = args.site or sorted(known)
    if unknown := set(sites) - known:
        ap.error(f"unknown site(s): {', '.join(sorted(unknown))}")
    fetch_small(isisdata)
    index = read_index(args.cache)
    if args.workers > 1:
        fill_cache(sites, index, args, isisdata)
    done = (
        pd.read_csv(OUT_CSV)
        if OUT_CSV.exists()
        else pd.DataFrame(columns=["site", "product_id"])
    )
    records = done.to_dict("records")
    for site in sites:
        lat, lon = site_of(site)
        relief = mola_relief(lat, lon, args.cache)
        chosen = choose(index, lat, lon, args.mars_year, args.step)
        print(f"{site}: {len(chosen)} swaths", flush=True)
        for _, row in chosen.iterrows():
            if ((done.site == site) & (done.product_id == row.PRODUCT_ID)).any():
                continue
            try:
                px = cached_pixels(row, site, lat, lon, args.cache, isisdata)
            except (RuntimeError, OSError) as err:
                print(f"  {row.PRODUCT_ID}: {err}", flush=True)
                continue
            if px is None:
                continue
            # the index's sub-solar point is for the swath's centre, minutes away: good to a few degrees of azimuth
            sun_az, _ = sun_direction(
                lat,
                lon,
                float(row.SUB_SOLAR_LATITUDE),
                (360.0 - float(row.SUB_SOLAR_LONGITUDE)) % 360.0,
            )
            rec = {
                "site": site,
                "product_id": row.PRODUCT_ID,
                "time": row.IMAGE_TIME,
                "ls": float(row.SOLAR_LONGITUDE),
                "mars_year": int(row.my),
                "dust_storm": in_global_dust_storm(
                    int(row.my), float(row.SOLAR_LONGITUDE)
                ),
                "track_off_deg": round(float(row.track_off_deg), 2),
                **measure(px, lat, lon, relief, sun_az),
            }
            records.append(rec)
            print(
                f"  {rec['product_id']} Ls {rec['ls']:.1f} site/ring red {rec['site_red']} {rec['ring_red']} ncc {rec.get('ncc')}",
                flush=True,
            )
            pd.DataFrame(records).to_csv(OUT_CSV, index=False)
    if not records:
        raise SystemExit("no swath could be measured: nothing written")
    df = pd.DataFrame(records).sort_values(["site", "ls"])
    df.to_csv(OUT_CSV, index=False)
    OUT_MD.write_text(write_md(df))
    print(f"wrote {OUT_CSV.name}, {OUT_MD.name}")


if __name__ == "__main__":
    main()
