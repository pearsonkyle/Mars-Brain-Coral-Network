"""HiRISE terrain-model roughness inside brain coral, outside it, and on control scenes without it.

``tiles``: every unique DTM of ``story/data/dtm/catalog.json`` (13 brain coral scenes = 11 terrain models, 4 control
scenes) is cut into 128 m tiles; each tile gets its plane slope and the RMS height difference at lags of 2–64 m
(``brainterrain.roughness``). A tile is ``inside`` when at least 80% of a 5 x 5 grid of points in it falls in the
ORTHO classifier mask of the scene (``story/data/rock_survey/masks``), ``outside`` at 20% or less, otherwise left
out; tiles of control scenes are ``control``. Writes ``story/data/dtm_roughness_tiles.csv.gz``.

``summary``: per site and lag, inside / outside roughness within slope bins (``slope_matched_ratio``), the same
against the pooled control scenes, and a null: each site's inside-tile layout laid on each control scene.
Writes ``site/public/data/roughness.json`` and ``docs/ROUGHNESS.md``.

    python story/dtm_roughness.py tiles --dtm-dir DIR   # DTMs (.IMG) and ORTHO labels (.LBL) from uahirise.org
    python story/dtm_roughness.py summary
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain.roughness import slope_matched_ratio, tile_rows

DATA = ROOT / "story" / "data"
CATALOG = DATA / "dtm" / "catalog.json"
SCENES = DATA / "rock_survey" / "scenes.json"
MASKS = DATA / "rock_survey" / "masks"
TILES = DATA / "dtm_roughness_tiles.csv.gz"
OUT_JSON = ROOT / "site" / "public" / "data" / "roughness.json"
OUT_MD = ROOT / "docs" / "ROUGHNESS.md"
TILE_M = 128.0
LAGS_M = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
SLOPE_BINS = (0.0, 2.0, 5.0, 10.0, 20.0, 90.0)
INSIDE_SHARE = 0.8
OUTSIDE_SHARE = 0.2
# one terrain model, one site (as make_contrast.SAME_SITE)
SAME_SITE = {"ESP_035928_2195": "ESP_035862_2195", "ESP_055146_2220": "ESP_046707_2220"}


@dataclass(frozen=True)
class Proj:
    lines: int
    samples: int
    scale: float
    center_lat: float
    center_lon: float
    radius_m: float
    line_offset: float
    sample_offset: float


def _num(text: str, key: str) -> float:
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([-+0-9.eE]+)", text, re.MULTILINE)
    if m is None:
        raise ValueError(f"label has no {key}")
    return float(m.group(1))


def parse_proj(text: str) -> Proj:
    return Proj(
        lines=int(_num(text, "LINES")),
        samples=int(_num(text, "LINE_SAMPLES")),
        scale=_num(text, "MAP_SCALE"),
        center_lat=_num(text, "CENTER_LATITUDE"),
        center_lon=_num(text, "CENTER_LONGITUDE"),
        radius_m=_num(text, "A_AXIS_RADIUS") * 1000.0,
        line_offset=_num(text, "LINE_PROJECTION_OFFSET"),
        sample_offset=_num(text, "SAMPLE_PROJECTION_OFFSET"),
    )


def to_grid(
    line: np.ndarray, sample: np.ndarray, src: Proj, dst: Proj
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels of one equirectangular HiRISE product in the grid of another (same centre latitude and radius)."""
    if (
        abs(src.center_lat - dst.center_lat) > 1e-6
        or abs(src.radius_m - dst.radius_m) > 1.0
    ):
        raise ValueError("the two products use different projections")
    m_per_deg = src.radius_m * math.cos(math.radians(src.center_lat)) * math.pi / 180.0
    north = (src.line_offset - line) * src.scale
    east = (sample - src.sample_offset) * src.scale + (
        src.center_lon - dst.center_lon
    ) * m_per_deg
    return dst.line_offset - north / dst.scale, dst.sample_offset + east / dst.scale


def read_dtm(path: Path) -> tuple[np.ndarray, Proj]:
    with path.open("rb") as f:
        head = f.read(65536).decode("latin-1")
    if "PC_REAL" not in head:
        raise ValueError(f"{path.name}: not a 32-bit little-endian PDS image")
    rec = int(_num(head, "RECORD_BYTES"))
    first = int(_num(head, "^IMAGE"))
    p = parse_proj(head)
    dem = np.memmap(
        path,
        dtype="<f4",
        mode="r",
        offset=(first - 1) * rec,
        shape=(p.lines, p.samples),
    )
    return dem, p


def mask_region(mask: np.ndarray, ortho: Proj, dtm: Proj):
    """A ``region(row0, col0, size)`` for ``tile_rows``: the share of 25 points of the tile inside the mask."""
    fy = mask.shape[0] / ortho.lines
    fx = mask.shape[1] / ortho.samples
    pts = (np.arange(5) + 0.5) / 5

    def region(r0: int, c0: int, size: int) -> str | None:
        ll, ss = np.meshgrid(r0 + pts * size, c0 + pts * size, indexing="ij")
        ol, os_ = to_grid(ll.ravel(), ss.ravel(), dtm, ortho)
        mi, mj = (ol * fy).astype(int), (os_ * fx).astype(int)
        ok = (mi >= 0) & (mi < mask.shape[0]) & (mj >= 0) & (mj < mask.shape[1])
        if ok.mean() < 1.0:
            return None  # off the ORTHO: unknown
        share = float((mask[mi, mj] > 0).mean())
        if share >= INSIDE_SHARE:
            return "inside"
        if share <= OUTSIDE_SHARE:
            return "outside"
        return None

    return region


def cmd_tiles(dtm_dir: Path) -> None:
    from PIL import Image

    cat = json.loads(CATALOG.read_text())
    scenes = json.loads(SCENES.read_text())
    done: set[str] = set()
    frames = []
    for entry in cat:
        scene = entry["scene"]
        dem_name = entry["dem"].rsplit("/", 1)[1]
        if dem_name in done:
            continue  # stereo pair: one terrain model, one site
        done.add(dem_name)
        dem_path = dtm_dir / dem_name
        lbl_path = dtm_dir / entry["ortho_lbl"].rsplit("/", 1)[1]
        if not dem_path.exists():
            raise SystemExit(f"missing {dem_path}")
        dem, dp = read_dtm(dem_path)
        dem = np.where(dem < -1e30, np.nan, dem)
        info = scenes[scene]
        if info["kind"] == "control":

            def region(r0: int, c0: int, size: int) -> str:
                return "control"
        else:
            if not lbl_path.exists():
                raise SystemExit(f"missing {lbl_path}")
            op = parse_proj(lbl_path.read_text(errors="replace"))
            mask = np.array(Image.open(MASKS / info["mask_file"]))
            region = mask_region(mask, op, dp)
        rows = tile_rows(dem, dp.scale, TILE_M, LAGS_M, region)
        f = pd.DataFrame(rows)
        f.insert(0, "scene", scene)
        f.insert(1, "kind", info["kind"])
        frames.append(f)
        print(scene, dem_name, f["region"].value_counts().to_dict(), flush=True)
        del dem
    out = pd.concat(frames, ignore_index=True)
    num = out.select_dtypes("number").columns.difference(["row", "col"])
    out[num] = out[num].round(4)
    out.to_csv(TILES, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"wrote {TILES}: {len(out)} tiles")


def _lagcols() -> list[str]:
    return [f"nu_{lag:g}m" for lag in LAGS_M]


def null_ratios(t: pd.DataFrame) -> pd.DataFrame:
    """Each site's inside-tile layout (row, col) laid on each control scene: inside / outside there."""
    ctrl = t[t["kind"] == "control"]
    rows = []
    for site, g in t[t["region"] == "inside"].groupby("scene"):
        cells = set(zip(g["row"], g["col"], strict=True))
        for cs, c in ctrl.groupby("scene"):
            inside = c[
                [(r, k) in cells for r, k in zip(c["row"], c["col"], strict=True)]
            ]
            outside = c.drop(inside.index)
            for col in _lagcols():
                r = slope_matched_ratio(inside, outside, col, SLOPE_BINS)
                rows.append(
                    {"site": site, "control_scene": cs, "lag": col, "ratio": r["ratio"]}
                )
    return pd.DataFrame(rows)


def cmd_summary() -> None:
    t = pd.read_csv(TILES)
    ctrl = t[t["region"] == "control"]
    per_site = []
    for scene, g in t[t["kind"] == "brain_coral"].groupby("scene"):
        ins, out = g[g["region"] == "inside"], g[g["region"] == "outside"]
        row: dict[str, Any] = {
            "site": SAME_SITE.get(scene, scene),
            "tiles_inside": len(ins),
            "tiles_outside": len(out),
            "slope_inside_deg": round(float(ins["slope_deg"].median()), 2)
            if len(ins)
            else None,
            "slope_outside_deg": round(float(out["slope_deg"].median()), 2)
            if len(out)
            else None,
        }
        for col in _lagcols():
            a = slope_matched_ratio(ins, out, col, SLOPE_BINS)
            b = slope_matched_ratio(ins, ctrl, col, SLOPE_BINS)
            row[f"{col}_inside"] = (
                round(float(ins[col].median()), 3) if len(ins) else None
            )
            row[f"{col}_vs_outside"] = (
                None if a["ratio"] is None else round(a["ratio"], 3)
            )
            row[f"{col}_vs_control"] = (
                None if b["ratio"] is None else round(b["ratio"], 3)
            )
        per_site.append(row)
    sites = pd.DataFrame(per_site)
    null = null_ratios(t)

    from math import comb

    def sign_p(k: int, n: int) -> float:
        lo = min(k, n - k)
        return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2**n) if n else 1.0

    by_lag = []
    for col in _lagcols():
        for ref in ("vs_outside", "vs_control"):
            v = sites[f"{col}_{ref}"].dropna()
            k = int((v > 1).sum())
            nl = null.loc[(null["lag"] == col), "ratio"].dropna()
            gm = float(np.exp(np.log(v).mean())) if len(v) else None
            entry = {
                "lag_m": float(col[3:-1]),
                "against": ref.replace("vs_", ""),
                "sites": len(v),
                "rougher": k,
                "geo_mean_ratio": None if gm is None else round(gm, 3),
                "p_sign": round(sign_p(k, len(v)), 4),
            }
            if ref == "vs_outside" and len(nl):
                entry["null_p05"] = round(float(nl.quantile(0.05)), 3)
                entry["null_p95"] = round(float(nl.quantile(0.95)), 3)
                entry["sites_above_null_p95"] = int((v > entry["null_p95"]).sum())
            by_lag.append(entry)
    res = {
        "tile_m": TILE_M,
        "lags_m": list(LAGS_M),
        "slope_bins_deg": list(SLOPE_BINS),
        "sites": sites.to_dict(orient="records"),
        "by_lag": by_lag,
        "control_tiles": len(ctrl),
        "null_pairs": int(len(null) // len(LAGS_M)),
    }
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    OUT_MD.write_text(write_md(res))
    print(f"wrote {OUT_JSON} and {OUT_MD}")


def write_md(res: dict[str, Any]) -> str:
    lines = [
        "# Terrain roughness inside and outside brain coral (HiRISE DTMs)",
        "",
        (
            "Generated by `story/dtm_roughness.py` from `story/data/dtm_roughness_tiles.csv.gz`. Roughness is the RMS "
            f"height difference at a lag (plane removed) in {res['tile_m']:.0f} m tiles; ratios are taken within slope "
            f"bins {res['slope_bins_deg']}° and averaged in log, so steeper ground outside does not count as rougher. "
            "Stereo pairs share a terrain model and count once. The null lays each site's inside-tile layout on each of "
            f"the four control scenes ({res['null_pairs']} site × scene pairs)."
        ),
        "",
        "## Across sites",
        "",
        "| Lag (m) | Against | Sites rougher / sites | Geometric mean ratio | Sign test p | Null 5–95% | Sites above null 95% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in res["by_lag"]:
        null = f"{r['null_p05']}–{r['null_p95']}" if "null_p05" in r else "–"
        above = r.get("sites_above_null_p95", "–")
        lines.append(
            f"| {r['lag_m']:g} | {r['against']} | {r['rougher']} / {r['sites']} | {r['geo_mean_ratio']} | "
            f"{r['p_sign']} | {null} | {above} |"
        )
    lines += ["", "## Per site (ratio inside / outside, slope-matched)", ""]
    lags = res["lags_m"]
    lines.append(
        "| Site | Tiles in / out | Slope in / out (°) | "
        + " | ".join(f"{g:g} m" for g in lags)
        + " |"
    )
    lines.append("| --- | --- | --- | " + " | ".join("---" for _ in lags) + " |")
    for s in res["sites"]:
        vals = " | ".join(str(s.get(f"nu_{g:g}m_vs_outside")) for g in lags)
        lines.append(
            f"| {s['site']} | {s['tiles_inside']} / {s['tiles_outside']} | {s['slope_inside_deg']} / "
            f"{s['slope_outside_deg']} | {vals} |"
        )
    lines += [
        "",
        "## Not validated",
        "",
        (
            "* The masks are the classifier's low-resolution grid (about 500 ORTHO pixels per mask pixel) moved onto the "
            "ORTHO; tiles at a mask edge are left out (20–80% inside), but a mask error larger than a tile is not caught."
        ),
        (
            "* HiRISE DTM vertical precision is decimetres and stereo matching smooths features under ~3 pixels, so the "
            "2 m lag sits near the noise floor and is shown for completeness, not interpreted."
        ),
        "* The control scenes are four (Utopia, Arcadia, a lobate flow edge); a wider control set was not built.",
        "",
        "## References",
        "",
        (
            "* Shepard, M. K., et al. (2001), The roughness of natural terrain: a planetary and remote sensing "
            "perspective, JGR 106, 32777–32795."
        ),
        (
            "* Kirk, R. L., et al. (2008), Ultrahigh resolution topographic mapping of Mars with MRO HiRISE stereo "
            "images, JGR 113, E00A24."
        ),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiles", help="measure tiles from the DTMs")
    t.add_argument("--dtm-dir", type=Path, required=True)
    sub.add_parser("summary", help="ratios, null and docs from the tile table")
    args = ap.parse_args()
    if args.cmd == "tiles":
        if not args.dtm_dir.is_dir():
            raise SystemExit(f"{args.dtm_dir} is not a folder")
        cmd_tiles(args.dtm_dir)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
