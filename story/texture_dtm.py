"""Surface roughness from HiRISE terrain models: brain coral against the ground around it, ground without
brain coral, and look-alikes the scientists rejected.

Every terrain model is cut into 128 m tiles (one classifier mask cell). Each tile gets its plane slope and
its roughness at lags of 4 to 32 m (RMS height difference after the plane is removed; brainterrain.texture).
Comparisons, each matched on the 128 m plane slope because brain coral lies on flatter ground:

  inside      brain coral tiles against outside tiles of the same terrain model, one ratio per site
              (a stereo pair shares one terrain model and counts once)
  null        the same ratio for fake patches (1 km squares, 30% of the tiles) on terrain models with no
              brain coral: how often 12 fake sites average as far from 1 as the real ones
  controls    brain coral tiles against tiles of the four control scenes (rock survey's controls)
  rejected    brain coral tiles against tiles of images the scientists rejected as brain coral, and,
              where the classifier fired in them, against those look-alike patches

Inputs: the terrain models (``--dtm-dir``, from hirise-pds.lpl.arizona.edu, names as in TERRAIN below),
the rock survey's classifier masks on the ORTHO grid (story/data/rock_survey/), the site's masks on the
RDR grid (site/public/data/masks/) with the RDR labels (``--rdr-labels``, fetched with ``--fetch``).

    python story/texture_dtm.py --dtm-dir /tmp/dtm --rdr-labels /tmp/rdr_lbl [--fetch]

Writes site/public/data/texture.json, docs/TEXTURE.md and story/data/texture_tiles.csv.gz
(``--reuse-tiles`` rebuilds the first two from the last without the terrain models).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "site" / "scripts"))

from brainterrain.contrast import sign_flip_p
from brainterrain.design import MIN_TILES, core_tiles, matched_ratio, strata
from brainterrain.texture import (
    DEFAULT_LAGS_M,
    geo_mean_tail,
    patch_null,
    tile_texture,
)
from dtm_slopes import Meta, map_pixel, parse_label, read_dtm

OUT_JSON = ROOT / "site" / "public" / "data" / "texture.json"
OUT_TILES = ROOT / "story" / "data" / "texture_tiles.csv.gz"
OUT_MD = ROOT / "docs" / "TEXTURE.md"
SURVEY = ROOT / "story" / "data" / "rock_survey"
SITE_MASKS = ROOT / "site" / "public" / "data" / "masks"
RDR_URL = "https://hirise-pds.lpl.arizona.edu/PDS/RDR/{phase}/ORB_{lo:06d}_{hi:06d}/{obs}/{obs}_RED.LBL"
TILE_M = 128.0
NULL_SHARE, NULL_BLOCK, NULL_REPS = 0.3, 8, 300


@dataclass(frozen=True)
class Terrain:
    """One terrain model and how its tiles are labelled."""

    dtm: str
    kind: str  # brain_coral | control | rejected
    site: str
    title: str
    ortho_masks: tuple[
        str, ...
    ] = ()  # rock survey scenes whose ORTHO-grid masks apply (union)
    rdr_masks: tuple[str, ...] = ()  # site masks on the RDR grid (union)
    vetted: bool = True
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


TERRAIN: tuple[Terrain, ...] = (
    Terrain(
        "DTEED_077488_2205_016287_2205_A01.IMG",
        "brain_coral",
        "Deuteronilus 40.0N 15.5E",
        "Lineated valley floor material",
        ("ESP_016287_2205",),
    ),
    Terrain(
        "DTEEC_062519_2210_062730_2210_A01.IMG",
        "brain_coral",
        "Deuteronilus 40.4N 15.5E",
        "Lineated valley floor material",
        ("ESP_062730_2210",),
    ),
    Terrain(
        "DTEEC_028531_2205_016782_2205_A01.IMG",
        "brain_coral",
        "Erebus Montes 40.1N 182.4E",
        "Northern plains west of Erebus Montes",
        ("ESP_028531_2205",),
    ),
    Terrain(
        "DTEEC_033165_2195_032875_2195_A01.IMG",
        "brain_coral",
        "Deuteronilus 39.3N 24.7E",
        "Viscous flow",
        ("ESP_033165_2195",),
    ),
    Terrain(
        "DTEEC_033653_2225_033363_2225_A01.IMG",
        "brain_coral",
        "Protonilus 42.1N 18.5E",
        "Ice-rich lobate debris apron",
        ("ESP_033653_2225",),
    ),
    Terrain(
        "DTEEC_035862_2195_035928_2195_A01.IMG",
        "brain_coral",
        "Arcadia 39.1N 192.9E",
        "Terraced crater in Arcadia",
        ("ESP_035862_2195", "ESP_035928_2195"),
    ),
    Terrain(
        "DTEEC_046707_2220_055146_2220_A01.IMG",
        "brain_coral",
        "Protonilus 41.5N 48.7E",
        "Candidate recent impact site",
        ("ESP_046707_2220", "ESP_055146_2220"),
    ),
    Terrain(
        "DTEEC_002175_2210_001410_2210_A01.IMG",
        "brain_coral",
        "Utopia 40.8N 99.5E",
        "Layered deposits in impact crater",
        ("PSP_001410_2210",),
    ),
    Terrain(
        "DTEEC_061075_2195_061141_2195_A01.IMG",
        "brain_coral",
        "Arcadia 39.2N 195.6E",
        "Candidate Starship landing site",
        ("ESP_061075_2195",),
    ),
    Terrain(
        "DTEEC_035618_2175_036884_2175_G01.IMG",
        "brain_coral",
        "Mamers Valles 37.1N 15.1E",
        "Ice and rock in crater",
        ("ESP_036884_2175",),
    ),
    Terrain(
        "DTEEC_035651_2210_036917_2210_A01.IMG",
        "brain_coral",
        "Amazonis 40.5N 193.4E",
        "Doubly-terraced crater",
        ("ESP_035651_2210",),
        vetted=False,
        note="flagged by the classifier, not vetted",
    ),
    Terrain(
        "DTEED_042725_2210_042435_2210_A01.IMG",
        "brain_coral",
        "Deuteronilus 41.0N 34.6E",
        "Lineated valley floor material",
        rdr_masks=("ESP_042725_2210", "ESP_042435_2210"),
    ),
    Terrain(
        "DTEEC_042618_2210_042539_2210_U01.IMG",
        "control",
        "Utopia 40.8N",
        "Crevasse-like features Utopia",
    ),
    Terrain(
        "DTEEC_033963_2230_033818_2230_A01.IMG",
        "control",
        "Arcadia 42.5N",
        "Possible terraced crater in Arcadia",
    ),
    Terrain(
        "DTEEC_080745_2240_016142_2240_A01.IMG",
        "control",
        "Deuteronilus 43.7N",
        "Sinuous ridge at lineated valley fill",
    ),
    Terrain(
        "DTEEC_072039_2190_072250_2190_A01.IMG",
        "control",
        "Utopia 38.6N",
        "Terraced crater in Utopia",
    ),
    Terrain(
        "DTEEC_018856_2185_018144_2185_A01.IMG",
        "rejected",
        "Nilosyrtis 38.0N 75.6E",
        "Hollows and ridges in Nilosyrtis",
        rdr_masks=("ESP_018856_2185",),
    ),
    Terrain(
        "DTEEC_019018_2210_018728_2210_A01.IMG",
        "rejected",
        "Acidalia 40.6N 332.3E",
        "Mounds with flows in Acidalia",
    ),
    Terrain(
        "DTEEC_019503_2210_019213_2210_A01.IMG",
        "rejected",
        "Protonilus 40.9N 51.4E",
        "Debris flow",
        rdr_masks=("ESP_019503_2210",),
    ),
    Terrain(
        "DTEEC_028360_2085_028993_2085_A01.IMG",
        "rejected",
        "Elysium 28.4N 172.4E",
        "Flow boundary in Elysium Planitia",
    ),
    Terrain(
        "DTEEC_041222_2210_040787_2210_A01.IMG",
        "rejected",
        "Deuteronilus 40.7N 30.2E",
        "Features from alcove in Deuteronilus",
        rdr_masks=("ESP_041222_2210",),
    ),
    Terrain(
        "DTEEC_007096_2215_006806_2215_A01.IMG",
        "rejected",
        "Deuteronilus 41.2N 29.5E",
        "Lobate flows from alcoves",
        note="classifier covered 36%; rejected",
    ),
    Terrain(
        "DTEEC_046666_2125_046521_2125_A01.IMG",
        "rejected",
        "Utopia 32.4N 87.3E",
        "Landforms in Utopia",
        note="possibly mantled brain coral (Alex)",
    ),
    Terrain(
        "DTEEC_055537_2100_047164_2100_A01.IMG",
        "rejected",
        "Phlegra 29.7N 173.9E",
        "Terrain in Phlegra",
        rdr_masks=("ESP_047164_2100",),
    ),
    Terrain(
        "DTEEC_059507_2155_058795_2155_A01.IMG",
        "rejected",
        "Phlegra 35.2N 164.0E",
        "Smooth area in Phlegra Montes",
    ),
    Terrain(
        "DTEEC_058874_2160_059296_2160_A01.IMG",
        "rejected",
        "Phlegra 35.8N 164.0E",
        "Landing site in Phlegra Montes",
    ),
    Terrain(
        "DTEEC_060707_2160_060773_2160_A01.IMG",
        "rejected",
        "Phlegra 35.5N 163.6E",
        "Starship site at Phlegra",
    ),
)


def rdr_label_url(obs: str) -> str:
    phase, orbit = obs.split("_")[0], int(obs.split("_")[1])
    lo = orbit // 100 * 100
    return RDR_URL.format(phase=phase, lo=lo, hi=lo + 99, obs=obs)


@dataclass(frozen=True)
class OrthoMask:
    mask: np.ndarray
    transform: tuple[float, ...]  # a, b, c, d, e, f of the ORTHO image (map metres)
    shape: tuple[int, int]

    def at(self, east_m: float, north_m: float) -> bool | None:
        a, _, c, _, e, f = self.transform
        col, row = (east_m - c) / a, (north_m - f) / e
        h, w = self.shape
        if not (0 <= row < h and 0 <= col < w):
            return None
        return bool(
            self.mask[
                int(row * self.mask.shape[0] / h), int(col * self.mask.shape[1] / w)
            ]
        )


@dataclass(frozen=True)
class RdrMask:
    mask: np.ndarray
    rdr: Meta

    def at_pixel(self, sample: float, line: float, dtm: Meta) -> bool | None:
        s, ln = map_pixel(sample, line, dtm, self.rdr)
        if not (0 <= ln < self.rdr.lines and 0 <= s < self.rdr.samples):
            return None
        # the mask is a coarse grid stretched over the whole RDR image, as on the site
        return bool(
            self.mask[
                int(ln * self.mask.shape[0] / self.rdr.lines),
                int(s * self.mask.shape[1] / self.rdr.samples),
            ]
        )


def load_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def terrain_tiles(
    t: Terrain, dtm_dir: Path, rdr_dir: Path, scenes: dict[str, Any]
) -> pd.DataFrame:
    """Texture of every complete tile of one terrain model, labelled inside / outside / unknown."""
    dem, meta = read_dtm(dtm_dir / t.dtm)
    ortho = [
        OrthoMask(
            load_png(SURVEY / "masks" / scenes[s]["mask_file"]),
            tuple(scenes[s]["image_transform"]),
            tuple(scenes[s]["image_shape"]),
        )
        for s in t.ortho_masks
    ]
    rdr = [
        RdrMask(
            load_png(SITE_MASKS / f"{s}.png"),
            parse_label((rdr_dir / f"{s}_RED.LBL").read_text(errors="replace")),
        )
        for s in t.rdr_masks
    ]
    has_mask = bool(ortho or rdr)
    n = round(TILE_M / meta.scale)
    rows: list[dict[str, Any]] = []
    for j in range(0, meta.lines - n + 1, n):
        block_rows = np.asarray(dem[j : j + n, :], dtype=np.float64)
        block_rows[block_rows < -1e30] = np.nan
        for i in range(0, meta.samples - n + 1, n):
            stats = tile_texture(
                block_rows[:, i : i + n], meta.scale, DEFAULT_LAGS_M, max_missing=0.0
            )
            if stats is None:
                continue
            sc, ln = i + n / 2, j + n / 2
            east, north = (
                (sc - meta.sample_offset) * meta.scale,
                (meta.line_offset - ln) * meta.scale,
            )
            votes = [m.at(east, north) for m in ortho] + [
                m.at_pixel(sc, ln, meta) for m in rdr
            ]
            seen = [v for v in votes if v is not None]
            region = (
                ("inside" if any(seen) else "outside")
                if seen
                else (
                    "outside"
                    if t.kind == "control" or (t.kind == "rejected" and not has_mask)
                    else "unknown"
                )
            )
            rows.append(
                {
                    "dtm": t.dtm,
                    "kind": t.kind,
                    "row": j // n,
                    "col": i // n,
                    "region": region,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def fetch_rdr_labels(rdr_dir: Path) -> None:
    rdr_dir.mkdir(parents=True, exist_ok=True)
    for t in TERRAIN:
        for obs in t.rdr_masks:
            path = rdr_dir / f"{obs}_RED.LBL"
            if not path.exists():
                with urllib.request.urlopen(rdr_label_url(obs), timeout=60) as r:
                    path.write_bytes(r.read())


def rnd(x: float, k: int = 3) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), k)


def with_design(tiles: pd.DataFrame) -> pd.DataFrame:
    """The tile table with the shared design's stratum and core flag (brainterrain.design), per terrain model."""
    out = tiles.copy()
    out["stratum"] = strata(out.slope_deg, out.downhill_deg)
    out["core"] = False
    for _, d in out.groupby("dtm"):
        out.loc[d.index, "core"] = core_tiles(d.row, d.col, d.region.fillna("none"))
    return out


def matched(
    a: pd.DataFrame, b: pd.DataFrame, col: str, buffer: bool = True
) -> dict[str, Any]:
    """Ratio of medians within slope x facing strata on core tiles (brainterrain.design), and the raw one.

    ``buffer=False`` keeps the tiles at the mask edge: only for the rejected look-alike patches, which are too
    small to have core tiles; the result then says so (``buffered``).
    """
    if buffer:
        a, b = a[a.core], b[b.core]
    both = pd.concat([a, b])
    target = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
    m = matched_ratio(both[col], target, both.stratum)
    enough = m.n_target >= MIN_TILES and m.n_control >= MIN_TILES
    return {
        "ratio": rnd(m.difference) if enough else None,
        "raw_ratio": rnd(float(a[col].median() / b[col].median()))
        if len(a) and len(b)
        else None,
        "median_a": rnd(float(a[col].median()), 4) if len(a) else None,
        "median_b": rnd(float(b[col].median()), 4) if len(b) else None,
        "tiles_a": len(a),
        "tiles_b": len(b),
        "matched_tiles_a": m.n_target,
        "matched_tiles_b": m.n_control,
        "strata": m.n_strata,
        "buffered": buffer,
    }


def check_names(dtm_dir: Path) -> None:
    """Every site name must carry its terrain model's centre (catches a mislabelled site)."""
    for t in TERRAIN:
        m = re.search(r"([\d.]+)N(?: ([\d.]+)E)?", t.site)
        _, meta = read_dtm(dtm_dir / t.dtm)
        lat = math.degrees(
            (meta.line_offset - meta.lines / 2) * meta.scale / meta.radius_m
        )
        lon = meta.center_lon + math.degrees(
            (meta.samples / 2 - meta.sample_offset)
            * meta.scale
            / (meta.radius_m * math.cos(math.radians(meta.center_lat)))
        )
        if (
            m is None
            or abs(float(m.group(1)) - lat) > 0.15
            or (m.group(2) and abs((float(m.group(2)) - lon + 180) % 360 - 180) > 0.15)
        ):
            raise SystemExit(
                f"{t.dtm}: site '{t.site}' but the model is centred at {lat:.2f}N {lon % 360:.2f}E"
            )


def write_md(data: dict[str, Any]) -> str:
    """docs/TEXTURE.md from texture.json."""
    lags = [f"nu_{lag:g}m" for lag in data["method"]["lags_m"]]
    head = " | ".join(f"{c[3:-1]} m" for c in lags)
    v = data["across_sites"]["vetted"]
    lines = [
        "# Brain coral texture against look-alikes, control ground and a null (HiRISE DTMs)",
        "",
        (
            "Generated by `story/texture_dtm.py` from `story/data/texture_tiles.csv.gz`. It extends docs/ROUGHNESS.md "
            "(same deviogram, `brainterrain.roughness`; matched on slope and facing with a one-tile buffer, `brainterrain.design`) with a twelfth brain coral site "
            "(ESP_042725/042435, 2 m DTM, site masks), eleven terrain models of images the scientists rejected as brain "
            "coral, and a null of fake patches. Tiles are 128 m; roughness is the RMS height difference at a lag after the "
            "tile's plane is removed; the Hurst exponent is the slope of log roughness against log lag (4 to 32 m)."
        ),
        "",
        "## Inside against outside, across sites",
        "",
        (
            f"Each site's ratio is inside / outside, matched on slope and facing within its own terrain model. The null: {data['method']['null']}; "
            "`null p` is how often as many fake sites average as far from 1 as the real ones (floor 1/20001)."
        ),
        "",
        "| Measure | Vetted sites above 1 | Geometric mean (vetted) | Sign-flip p | Fake-site 5-95% | Null p | All 12 sites |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in lags + ["hurst"]:
        a, al = v[c], data["across_sites"]["all"][c]
        lo, hi = a["null_fake_site_p5_p95"]
        lines.append(
            f"| {c} | {a['sites_above_1']} / {a['sites']} | {a['geo_mean_ratio']} | {a['sign_flip_p']} | {lo}-{hi} | {a['null_p']} | {al['geo_mean_ratio']} ({al['sites_above_1']} / {al['sites']}) |"
        )
    lines += [
        "",
        "## Against ground without brain coral and against look-alikes (pooled tiles, matched on slope and facing)",
        "",
        f"| Comparison | Tiles | {head} | Hurst |",
        "| --- | --- | " + " | ".join("---" for _ in lags) + " | --- |",
    ]
    names = {
        "vs_controls": "brain coral / four control scenes",
        "vs_rejected_scenes": "brain coral / rejected scenes (all their ground)",
        "vs_lookalike_patches": "brain coral / look-alike patches (classifier fired, scientists rejected)",
        "lookalike_vs_their_outside": "look-alike patches / the rest of their scenes",
    }
    for k, label in names.items():
        p = data["pooled"].get(k)
        if not p:
            continue
        lines.append(
            f"| {label} | {p['nu_8m']['tiles_a']} / {p['nu_8m']['tiles_b']} | "
            + " | ".join(str(p[c]["ratio"]) for c in lags)
            + f" | {p['hurst']['ratio']} |"
        )
    lines += [
        "",
        "## Per site (inside / outside, matched on slope and facing)",
        "",
        f"| Site | Vetted | Tiles in | Median slope in / out (deg) | {head} | Hurst | 8 m vs controls | 8 m vs rejected |",
        "| --- | --- | --- | --- | "
        + " | ".join("---" for _ in lags)
        + " | --- | --- | --- |",
    ]
    for s in data["sites"]:
        m = s["metrics"]
        if not m:
            continue
        sl = s["slope_median_deg"]
        lines.append(
            f"| {s['site']} | {'yes' if s['vetted'] else 'no'} | {m['nu_8m']['tiles_a']} | {sl['inside']} / {sl['outside']} | "
            + " | ".join(str(m[c]["ratio"]) for c in lags)
            + f" | {m['hurst']['ratio']} | {s['vs_controls_nu_8m']} | {s['vs_rejected_nu_8m']} |"
        )
    lines += [
        "",
        "## Terrain models",
        "",
        "| Kind | Site | Title | Tiles | Median slope (deg) | Median 8 m roughness (m) | Median Hurst |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in data["scenes"]:
        lines.append(
            f"| {s['kind']} | {s['site']} | {s['title']} | {sum(s['tiles'].values())} | {s['slope_median_deg']} | {s['nu_8m_median']} | {s['hurst_median']} |"
        )
    lines += [
        "",
        "## Reading it",
        "",
        (
            "* Brain coral is rougher than the ground around it at every site, most at 4 to 16 m (half to one cell of the "
            "pattern), and its Hurst exponent tends to be lower "
            f"({data['across_sites']['vetted']['hurst']['sites'] - data['across_sites']['vetted']['hurst']['sites_above_1']} of "
            f"{data['across_sites']['vetted']['hurst']['sites']} vetted sites, sign-flip p {data['across_sites']['vetted']['hurst']['sign_flip_p']}): "
            "its relief sits at short lags. This is the pattern's own ridges and "
            "troughs; the mask was drawn where the pattern is seen, so the contrast is expected. What the DTMs add is its size "
            f"(median {data['pooled']['vs_controls']['nu_8m']['median_a']:.2f} m RMS at 8 m on brain coral tiles, "
            f"{data['pooled']['vs_controls']['nu_8m']['median_b']:.2f} m on the control scenes)."
        ),
        (
            "* Look-alike patches the classifier flagged on rejected images are smoother than the rest of their own scenes, "
            "the opposite of brain coral, and brain coral is rougher than them at 4 to 16 m. Their texture is shading or "
            "albedo, not the metre-scale relief of brain coral."
        ),
        (
            "* Ratios across terrain models (controls, rejected scenes) mix DTMs with different noise and posting; within-model "
            "ratios (the first table) do not."
        ),
        "",
        "## Not validated",
        "",
        (
            "* DTM height precision (tens of cm, different per model) was not measured; a noisier model raises its roughness at "
            "short lags. Within-model ratios cancel it; cross-model ratios do not."
        ),
        (
            "* Look-alike patches exist only where the site's classifier mask has cells on a rejected image with a DTM: "
            "ESP_018856 (412 tiles), ESP_019503 (65), ESP_041222 (4), ESP_047164 (6). The other seven rejected models enter "
            "as whole scenes only. The classifier was not rerun on rejected images without a site mask."
        ),
        "* ESP_035651 (Amazonis) was flagged by the classifier but not vetted; it is listed but kept out of the vetted rows.",
        "* ESP_018856's DTM is posted at 1.14 m, so its 4 m lag is 4.6 m (the deviogram rounds to whole posts).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dtm-dir", type=Path, required=True)
    parser.add_argument("--rdr-labels", type=Path, required=True)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download the RDR labels the site masks need",
    )
    parser.add_argument(
        "--reuse-tiles",
        action="store_true",
        help="read story/data/texture_tiles.csv.gz instead of the DTMs",
    )
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    cols = [f"nu_{lag:g}m" for lag in DEFAULT_LAGS_M] + ["hurst"]
    if args.dtm_dir.is_dir() and all((args.dtm_dir / t.dtm).exists() for t in TERRAIN):
        check_names(args.dtm_dir)
    if args.reuse_tiles:
        tiles = pd.read_csv(OUT_TILES)
    else:
        if not args.dtm_dir.is_dir():
            parser.error(f"{args.dtm_dir} is not a folder")
        if args.fetch:
            fetch_rdr_labels(args.rdr_labels)
        missing = [t.dtm for t in TERRAIN if not (args.dtm_dir / t.dtm).exists()]
        if missing:
            parser.error("missing terrain models: " + ", ".join(missing))
        scenes = json.loads((SURVEY / "scenes.json").read_text())
        frames = []
        for t in TERRAIN:
            df = terrain_tiles(t, args.dtm_dir, args.rdr_labels, scenes)
            print(t.dtm, t.kind, df["region"].value_counts().to_dict(), flush=True)
            frames.append(df)
        tiles = pd.concat(frames, ignore_index=True)
        OUT_TILES.parent.mkdir(parents=True, exist_ok=True)
        tiles.round({c: 4 for c in cols + ["slope_deg", "downhill_deg"]}).to_csv(
            OUT_TILES, index=False
        )

    tiles = with_design(tiles)
    by_dtm = {t.dtm: t for t in TERRAIN}
    bc = tiles[(tiles.kind == "brain_coral") & (tiles.region == "inside")]
    ctrl = tiles[tiles.kind == "control"]
    rej = tiles[tiles.kind == "rejected"]
    lookalike = rej[rej.region == "inside"]

    # 1. inside against outside, per site
    sites: list[dict[str, Any]] = []
    for t in TERRAIN:
        if t.kind != "brain_coral":
            continue
        d = tiles[tiles.dtm == t.dtm]
        a, b = d[d.region == "inside"], d[d.region == "outside"]
        row: dict[str, Any] = {
            "site": t.site,
            "dtm": t.dtm,
            "title": t.title,
            "vetted": t.vetted,
            "note": t.note,
            "post_m": 2.0 if t.dtm.startswith("DTEED") else 1.0,
        }
        row["slope_median_deg"] = {
            "inside": rnd(a.slope_deg.median(), 2),
            "outside": rnd(b.slope_deg.median(), 2),
        }
        row["metrics"] = (
            {c: matched(a, b, c) for c in cols}
            if len(a) >= MIN_TILES and len(b) >= MIN_TILES
            else None
        )
        sites.append(row)

    # 2. null: fake patches on terrain models without brain coral
    null_ratios: dict[str, list[float]] = {c: [] for c in cols}
    null_scenes = []
    for k, t in enumerate(x for x in TERRAIN if x.kind in ("control", "rejected")):
        d = tiles[(tiles.dtm == t.dtm) & (tiles.region != "inside")]
        if len(d) < 200:
            continue
        null_scenes.append(t.dtm)
        for c in cols:
            ok = d[np.isfinite(d[c])]
            if len(ok) < 200:  # a lag that is not a whole number of posts on this model
                continue
            null_ratios[c].extend(
                patch_null(
                    ok[c],
                    ok.stratum,
                    ok.row,
                    ok.col,
                    NULL_SHARE,
                    NULL_BLOCK,
                    NULL_REPS,
                    seed=k,
                ).tolist()
            )

    def across(rows: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for c in cols:
            r = np.array(
                [
                    s["metrics"][c]["ratio"]
                    for s in rows
                    if s["metrics"] and s["metrics"][c]["ratio"]
                ],
                float,
            )
            fake = np.array(null_ratios[c])
            gm = float(np.exp(np.mean(np.log(r))))
            out[c] = {
                "sites": len(r),
                "geo_mean_ratio": rnd(gm),
                "sites_above_1": int((r > 1).sum()),
                "sign_flip_p": rnd(sign_flip_p(np.log(r)), 4),
                "null_fake_site_p5_p95": [
                    rnd(np.percentile(fake, 5)),
                    rnd(np.percentile(fake, 95)),
                ],
                "null_p": rnd(
                    geo_mean_tail(r, fake, draws=20000, seed=1, lower=gm < 1), 5
                ),
            }
        return out

    with_metrics = [s for s in sites if s["metrics"]]
    summary_all = across(with_metrics)
    summary_vetted = across([s for s in with_metrics if s["vetted"]])

    # 3. against ground without brain coral and against rejected look-alikes (pooled, slope-matched)
    pooled = {
        "vs_controls": {c: matched(bc, ctrl, c) for c in cols},
        "vs_rejected_scenes": {
            c: matched(bc, rej[rej.region != "inside"], c) for c in cols
        },
        "vs_lookalike_patches": {
            c: matched(bc[bc.core], lookalike, c, buffer=False) for c in cols
        }
        if len(lookalike) >= MIN_TILES
        else None,
        "lookalike_vs_their_outside": {
            c: matched(
                lookalike,
                rej[(rej.region == "outside") & rej.dtm.isin(lookalike.dtm.unique())],
                c,
                buffer=False,
            )
            for c in cols
        }
        if len(lookalike) >= MIN_TILES
        else None,
    }
    # per brain coral site against the pooled controls and rejected scenes
    for s in sites:
        a = bc[bc.dtm == s["dtm"]]
        s["vs_controls_nu_8m"] = (
            matched(a, ctrl, "nu_8m")["ratio"] if len(a) >= MIN_TILES else None
        )
        s["vs_rejected_nu_8m"] = (
            matched(a, rej, "nu_8m")["ratio"] if len(a) >= MIN_TILES else None
        )

    scenes_out = []
    for dtm, d in tiles.groupby("dtm", sort=False):
        t = by_dtm[dtm]
        scenes_out.append(
            {
                "dtm": dtm,
                "kind": t.kind,
                "site": t.site,
                "title": t.title,
                "note": t.note,
                "tiles": {k: int(v) for k, v in d.region.value_counts().items()},
                "slope_median_deg": rnd(d.slope_deg.median(), 2),
                "nu_8m_median": rnd(d.nu_8m.median(), 4),
                "hurst_median": rnd(d.hurst.median()),
            }
        )

    data = {
        "source": "HiRISE DTMs (NASA/JPL/University of Arizona); classifier masks of this project",
        "method": {
            "tile_m": TILE_M,
            "lags_m": list(DEFAULT_LAGS_M),
            "roughness": "RMS height difference at lag L after each tile's least-squares plane is removed, rows and columns pooled",
            "hurst": "slope of log roughness against log lag, 4 to 32 m",
            "matching": "ratio of medians within slope (0, 2, 5, 10, 20, 90 deg) x facing strata, averaged in log weighted by inside tiles, on tiles whose eight neighbours share their region (brainterrain.design: the same strata, buffer and estimator as docs/FROST_CTX.md and docs/THERMAL_DTM.md)",
            "null": f"fake patches of {NULL_SHARE:.0%} of the tiles in {NULL_BLOCK * TILE_M / 1000:g} km squares on {len(null_scenes)} terrain models without brain coral, {NULL_REPS} per model",
            "caveat": "HiRISE DTM height precision is a few tens of cm and differs between models; within-model ratios cancel it, cross-model comparisons do not.",
        },
        "sites": sites,
        "across_sites": {"all": summary_all, "vetted": summary_vetted},
        "pooled": pooled,
        "scenes": scenes_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1))
    OUT_MD.write_text(write_md(data))
    print(
        json.dumps(
            {
                "vetted": summary_vetted,
                "pooled_nu_8m": {k: (v or {}).get("nu_8m") for k, v in pooled.items()},
            },
            indent=1,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
