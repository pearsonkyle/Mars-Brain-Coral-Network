"""Slopes and ridge directions in HiRISE terrain models, inside and outside brain coral.

For each scene the terrain model (a PDS ``DTEEC``/``DTEED`` ``.IMG``) is cut into
tiles of 128 m. Each tile gets its regional slope (a least-squares plane), the
direction of its ridges (structure tensor of the relief left after a 6 m
high-pass), and the angle between the two. Tiles are split by the classifier
mask of the same observation where the site has one. The sorting model says
stone domains turn downslope as the ground steepens, so the share of tiles
whose ridges run within 30 degrees of downslope (one third by chance) is
reported in slope bins.

    python site/scripts/dtm_slopes.py --catalog <Mars-Rock-Detector>/benchmarks/catalog.json \
        --dtm-dir /data/dtm --rdr-labels /data/rdr_lbl

Writes ``site/public/data/heave/dtm_slopes.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "site" / "public" / "data" / "heave" / "dtm_slopes.json"
MASKS = ROOT / "site" / "public" / "data" / "masks"
TILE_M = 128.0
HIGH_PASS_M = 6.0  # half the 12 m between brain terrain ridges
SLOPE_BINS = [0.0, 2.0, 5.0, 10.0, 90.0]
ALIGNED_DEG = 30.0
MASK_TILE_PX = 128  # classifier tiles, in pixels of the image at about 1 m


@dataclass(frozen=True)
class Meta:
    lines: int
    samples: int
    record_bytes: int
    image_record: int
    scale: float
    center_lat: float
    center_lon: float
    radius_m: float
    line_offset: float
    sample_offset: float


def _value(text: str, key: str) -> float:
    match = re.search(rf"^\s*\^?{re.escape(key)}\s*=\s*([-+0-9.eE]+)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"label has no {key}")
    return float(match.group(1))


def parse_label(text: str) -> Meta:
    """The few PDS3 label values needed to read the raster and place it on the planet."""
    try:
        record_bytes = int(_value(text, "RECORD_BYTES"))
        image_record = int(_value(text, "IMAGE"))
    except ValueError:
        record_bytes, image_record = 0, 1  # detached label: no raster follows it
    return Meta(
        lines=int(_value(text, "LINES")),
        samples=int(_value(text, "LINE_SAMPLES")),
        record_bytes=record_bytes,
        image_record=image_record,
        scale=_value(text, "MAP_SCALE"),
        center_lat=_value(text, "CENTER_LATITUDE"),
        center_lon=_value(text, "CENTER_LONGITUDE"),
        radius_m=_value(text, "A_AXIS_RADIUS") * 1000.0,
        line_offset=_value(text, "LINE_PROJECTION_OFFSET"),
        sample_offset=_value(text, "SAMPLE_PROJECTION_OFFSET"),
    )


def map_pixel(sample: float, line: float, src: Meta, dst: Meta) -> tuple[float, float]:
    """A pixel of one equirectangular HiRISE product in the grid of another (same centre latitude)."""
    if abs(src.center_lat - dst.center_lat) > 1e-6 or abs(src.radius_m - dst.radius_m) > 1.0:
        raise ValueError("the two products use different projections")
    metres_per_degree = src.radius_m * math.cos(math.radians(src.center_lat)) * math.pi / 180.0
    north_m = (src.line_offset - line) * src.scale
    east_m = (sample - src.sample_offset) * src.scale + (src.center_lon - dst.center_lon) * metres_per_degree
    return dst.sample_offset + east_m / dst.scale, dst.line_offset - north_m / dst.scale


def read_dtm(path: Path) -> tuple[np.ndarray, Meta]:
    with path.open("rb") as handle:
        head = handle.read(65536).decode("latin-1")
    meta = parse_label(head)
    if "PC_REAL" not in head or meta.record_bytes <= 0:
        raise ValueError(f"{path.name} is not a 32-bit little-endian PDS image")
    offset = (meta.image_record - 1) * meta.record_bytes
    dem = np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(meta.lines, meta.samples))
    return dem, meta


def angle_between(a: float, b: float, period: float) -> float:
    """Smallest angle between two directions (period 360) or two axes (period 180), degrees."""
    d = abs(a - b) % period
    return min(d, period - d)


def _gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(a, sigma, mode="nearest")


def tile_stats(dem: np.ndarray, scale: float) -> dict[str, float] | None:
    """Regional slope, ridge axis and their angle for one tile. Angles are from +x (east), y down (south)."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    z = np.asarray(dem, dtype=np.float64)
    if z.ndim != 2 or min(z.shape) < 16:
        raise ValueError("a tile must be a 2-D array at least 16 pixels wide")
    if not np.isfinite(z).all():
        return None
    ny, nx = z.shape
    y, x = np.mgrid[0:ny, 0:nx] * scale
    design = np.column_stack([x.ravel(), y.ravel(), np.ones(z.size)])
    (gx, gy, _), *_ = np.linalg.lstsq(design, z.ravel(), rcond=None)
    slope = math.degrees(math.atan(math.hypot(gx, gy)))
    downhill = math.degrees(math.atan2(-gy, -gx)) % 360.0
    residual = z - (design @ np.array([gx, gy, 0.0])).reshape(z.shape)
    relief = residual - _gaussian(residual, HIGH_PASS_M / scale)
    edge = round(2 * HIGH_PASS_M / scale)  # the filter is one-sided at the tile's rim
    smooth = _gaussian(relief, max(1.0, 1.5 / scale))
    ry, rx = np.gradient(smooth, scale)
    inner = (slice(edge, ny - edge), slice(edge, nx - edge))
    rx, ry = rx[inner], ry[inner]
    a, b, c = float((rx * rx).sum()), float((rx * ry).sum()), float((ry * ry).sum())
    trace = a + c
    coherence = math.hypot(a - c, 2 * b) / trace if trace > 0 else 0.0
    ridge_axis = (math.degrees(0.5 * math.atan2(2 * b, a - c)) + 90.0) % 180.0
    return {
        "mean_m": float(z.mean()),
        "slope_deg": slope,
        "downhill_deg": downhill,
        "ridge_axis_deg": ridge_axis,
        "coherence": coherence,
        "relief_m": float(relief[inner].std()),
        "ridge_to_downhill_deg": angle_between(ridge_axis, downhill, period=180.0),
    }


def summarise(tiles: list[dict[str, float]], min_coherence: float = 0.2) -> dict[str, Any]:
    """Slope statistics of a set of tiles and, by slope bin, how often ridges run downslope."""
    if not tiles:
        return {"tiles": 0}
    slopes = np.array([t["slope_deg"] for t in tiles])
    out: dict[str, Any] = {
        "tiles": len(tiles),
        "slope_median_deg": round(float(np.median(slopes)), 2),
        "slope_p90_deg": round(float(np.percentile(slopes, 90)), 2),
        "share_above_5deg": round(float((slopes > 5).mean()), 3),
        "share_above_10deg": round(float((slopes > 10).mean()), 3),
        "relief_median_m": round(float(np.median([t["relief_m"] for t in tiles])), 3),
        "coherence_median": round(float(np.median([t["coherence"] for t in tiles])), 3),
        "alignment": [],
    }
    for lo, hi in itertools.pairwise(SLOPE_BINS):
        angles = [t["ridge_to_downhill_deg"] for t in tiles if lo <= t["slope_deg"] < hi and t["coherence"] >= min_coherence]
        out["alignment"].append(
            {
                "slope_lo": lo,
                "slope_hi": hi,
                "tiles": len(angles),
                "aligned_share": round(float(np.mean([a < ALIGNED_DEG for a in angles])), 3) if angles else None,
                "median_angle_deg": round(float(np.median(angles)), 1) if angles else None,
            }
        )
    return out


def edge_steps(tiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Height of brain coral tiles relative to the outside tiles they touch (negative: brain coral is lower)."""
    by_cell = {(t["row"], t["col"]): t for t in tiles}
    steps: list[float] = []
    for (row, col), tile in by_cell.items():
        if tile["region"] != "brain_coral":
            continue
        for other in (by_cell.get((row, col + 1)), by_cell.get((row, col - 1)), by_cell.get((row + 1, col)), by_cell.get((row - 1, col))):
            if other is not None and other["region"] == "outside":
                steps.append(tile["mean_m"] - other["mean_m"])
    if not steps:
        return {"pairs": 0}
    a = np.array(steps)
    return {
        "pairs": len(steps),
        "median_m": round(float(np.median(a)), 2),
        "q25_m": round(float(np.percentile(a, 25)), 2),
        "q75_m": round(float(np.percentile(a, 75)), 2),
        "share_lower": round(float((a < 0).mean()), 3),
    }


def scene_tiles(dem: np.ndarray, meta: Meta, rdr: Meta | None, mask: np.ndarray | None) -> list[dict[str, Any]]:
    """Statistics of every complete 128 m tile, each tagged brain coral, outside or unknown."""
    n = round(TILE_M / meta.scale)
    tiles: list[dict[str, Any]] = []
    for j in range(0, meta.lines - n + 1, n):
        for i in range(0, meta.samples - n + 1, n):
            block = np.asarray(dem[j : j + n, i : i + n])
            if block.min() < -1e30:  # the PDS missing value
                continue
            stats: dict[str, Any] | None = tile_stats(block, meta.scale)
            if stats is None:
                continue
            region = "unknown"
            if rdr is not None and mask is not None:
                s, line = map_pixel(i + n / 2, j + n / 2, meta, rdr)
                per_tile = MASK_TILE_PX / rdr.scale  # image pixels per mask pixel (image decoded at 1 m)
                col, row = int(s // per_tile), int(line // per_tile)
                if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]:
                    region = "brain_coral" if mask[row, col] else "outside"
            stats["region"] = region
            stats["row"], stats["col"] = j // n, i // n
            tiles.append(stats)
    return tiles


def main() -> None:
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog", type=Path, required=True, help="Mars-Rock-Detector benchmarks/catalog.json")
    parser.add_argument("--dtm-dir", type=Path, required=True, help="folder holding <scene>_<DTM name>.IMG")
    parser.add_argument("--rdr-labels", type=Path, required=True, help="folder holding <scene>_RED.LBL")
    parser.add_argument("--min-coherence", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not 0.0 <= args.min_coherence < 1.0:
        parser.error("--min-coherence must be from 0 to 1")
    for path in (args.catalog, args.dtm_dir, args.rdr_labels):
        if not path.exists():
            parser.error(f"{path} does not exist")
    catalog = json.loads(args.catalog.read_text())
    scenes: list[dict[str, Any]] = []
    pooled: dict[str, list[dict[str, Any]]] = {"brain_coral": [], "outside": []}
    all_tiles: list[dict[str, Any]] = []
    for scene, files in sorted(catalog.items()):
        dtm_path = args.dtm_dir / f"{scene}_{files['dem'].rsplit('/', 1)[1]}"
        if not dtm_path.exists():
            matches = sorted(args.dtm_dir.glob(f"*_{files['dem'].rsplit('/', 1)[1]}"))  # a stereo pair shares one DTM
            if not matches:
                print(f"{scene}: no terrain model, skipped")
                continue
            dtm_path = matches[0]
        dem, meta = read_dtm(dtm_path)
        label_path = args.rdr_labels / f"{scene}_RED.LBL"
        mask_path = MASKS / f"{scene}.png"
        rdr = parse_label(label_path.read_text(errors="replace")) if label_path.exists() else None
        mask = None
        if mask_path.exists():
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L")) > 0
        tiles = scene_tiles(dem, meta, rdr, mask)
        row: dict[str, Any] = {"scene": scene, "dtm": dtm_path.name.split("_", 3)[3], "post_m": round(meta.scale, 2), "has_mask": mask is not None and rdr is not None}
        for region in ("brain_coral", "outside", "unknown"):
            chosen = [t for t in tiles if t["region"] == region]
            row[region] = summarise(chosen, args.min_coherence)
            if region in pooled:
                pooled[region].extend(chosen)
        row["all"] = summarise(tiles, args.min_coherence)
        row["edge"] = edge_steps(tiles)
        all_tiles.extend({**t, "row": t["row"] + 100000 * len(scenes)} for t in tiles)  # keep scenes apart
        scenes.append(row)
        print(scene, row["post_m"], {k: row[k].get("tiles") for k in ("brain_coral", "outside", "unknown")}, "median slope", row["all"].get("slope_median_deg"), "edge", row["edge"])
    data = {
        "source": "HiRISE DTMs (NASA/JPL/University of Arizona/USGS), tiles of 128 m; classifier masks of this site",
        "tile_m": TILE_M,
        "aligned_within_deg": ALIGNED_DEG,
        "chance_share": round(ALIGNED_DEG / 90.0, 3),
        "min_coherence": args.min_coherence,
        "pooled": {k: summarise(v, args.min_coherence) for k, v in pooled.items()},
        "edge": edge_steps(all_tiles),
        "scenes": scenes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(data, handle, separators=(",", ":"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
