"""What the rock classifier's own numbers say about the missing rocks of brain coral.

For every scene of the rock survey this compares rocks inside brain coral with rocks outside, leaving out
the mask cell on each side of the edge, and writes site/public/data/heave/rock_classifier.json:

- the inside ÷ outside density when only rocks above a classifier score are counted (a deficit made by
  faint detections would shrink as the cut rises);
- the same ratio by rock size, and each side's median score;
- shadow height ÷ diameter on each side (a rock half sunk in a deposit casts a shorter shadow);
- the share of rocks above the local 100 m plane by size (the sorting model moves a rock by
  min(1, layer ÷ diameter), so rocks larger than the freezing layer are sorted less);
- across scenes, the rank correlation of the deficit with the gain in rocks on high ground.

    python site/scripts/rock_classifier.py --survey /path/to/rock-survey

Needs numpy, scipy, pyarrow and Pillow.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import rock_edges

OUT = Path(__file__).resolve().parents[1] / "public" / "data" / "heave" / "rock_classifier.json"
SIZE_EDGES_M = [0.75, 1.0, 1.25, 1.5, 2.0, 4.0]
SCORE_CUTS = [0.0, 0.5, 0.8, 0.9, 0.95]
SPECTRUM_EDGES_M = [round(0.75 + 0.125 * k, 3) for k in range(27)]  # 0.75 to 4 m
LOW_SCORE = 0.5
COLUMNS = ["row", "col", "diameter_m", "height_m", "prob", "rel_elev_m"]


def _ratio(n_in: int, n_out: int, area_in: float, area_out: float) -> float | None:
    if n_out == 0 or area_in <= 0 or area_out <= 0:
        return None
    return round((n_in / area_in) / (n_out / area_out), 4)


def _share_on_highs(rel_elev: np.ndarray) -> float | None:
    on_dtm = np.isfinite(rel_elev)
    return round(float((rel_elev[on_dtm] > 0).mean()), 4) if on_dtm.sum() >= 100 else None


def scene_table(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    scale_m: float,
    rows: np.ndarray,
    cols: np.ndarray,
    diameter: np.ndarray,
    score: np.ndarray,
    height: np.ndarray,
    rel_elev: np.ndarray,
    size_edges: Sequence[float] = SIZE_EDGES_M,
    score_cuts: Sequence[float] = SCORE_CUTS,
    spectrum_edges: Sequence[float] = SPECTRUM_EDGES_M,
) -> dict[str, Any]:
    """One scene's rocks inside against outside brain coral, more than a mask cell from the edge."""
    if len(size_edges) < 2 or np.any(np.diff(size_edges) <= 0) or size_edges[0] < 0:
        raise ValueError(f"size edges must be rising and not negative, got {list(size_edges)}")
    if any(not 0.0 <= c <= 1.0 for c in score_cuts):
        raise ValueError(f"score cuts must be between 0 and 1, got {list(score_cuts)}")
    g = rock_edges.scene_geometry(mask, image_shape, scale_m, rows, cols)
    diameter, score, height, rel_elev = (np.asarray(a, dtype=float) for a in (diameter, score, height, rel_elev))
    counted = g.rock_valid & (diameter >= size_edges[0]) & (diameter < size_edges[-1])
    side = {"inside": counted & (g.rock_distance > g.cell_m), "outside": counted & (g.rock_distance < -g.cell_m)}
    area = {"inside": g.area_km2(g.distance > g.cell_m), "outside": g.area_km2(g.distance < -g.cell_m)}

    def ratio(chosen: np.ndarray) -> float | None:
        return _ratio(int((side["inside"] & chosen).sum()), int((side["outside"] & chosen).sum()), area["inside"], area["outside"])

    bins = [(diameter >= a) & (diameter < b) for a, b in itertools.pairwise(size_edges)]
    highs = {k: _share_on_highs(rel_elev[s]) for k, s in side.items()}
    return {
        "rocks": {k: int(s.sum()) for k, s in side.items()},
        "area_km2": {k: round(a, 3) for k, a in area.items()},
        "ratio": ratio(np.ones(diameter.shape, dtype=bool)),
        "ratio_by_min_score": [ratio(score >= c) for c in score_cuts],
        "ratio_by_size": [ratio(b) for b in bins],
        "median_score": {k: round(float(np.median(score[s])), 4) for k, s in side.items()},
        "low_score_share": {k: round(float((score[s] < LOW_SCORE).mean()), 4) for k, s in side.items()},
        "height_over_diameter": {k: round(float(np.median(height[s] / diameter[s])), 4) for k, s in side.items()},
        "highs_by_size": {k: [_share_on_highs(rel_elev[s & b]) for b in bins] for k, s in side.items()},
        "spectrum": {
            k: [round(float(n) / area[k], 3) if area[k] > 0 else None for n in np.histogram(diameter[s], bins=list(spectrum_edges))[0]]
            for k, s in side.items()
        },
        "highs_gain": None if None in highs.values() else round(highs["inside"] - highs["outside"], 4),
    }


def recovery_ratio(recovery: dict[str, dict[str, float]]) -> tuple[list[float], list[float]]:
    """Planted rocks recovered inside brain coral over outside, by planted diameter (the survey's injection test)."""
    sizes = sorted(float(k) for k in recovery["brain_coral"])
    ratio = []
    for size in sizes:
        inside, outside = recovery["brain_coral"][f"{size:g}" if f"{size:g}" in recovery["brain_coral"] else str(size)], recovery["outside"][f"{size:g}" if f"{size:g}" in recovery["outside"] else str(size)]
        if not outside > 0:
            raise ValueError(f"no planted rocks of {size} m were recovered outside brain coral")
        ratio.append(inside / outside)
    return sizes, ratio


def correct_for_recovery(ratios: Sequence[float | None], edges: Sequence[float], sizes: Sequence[float], ratio: Sequence[float]) -> list[float | None]:
    """Measured inside ÷ outside ratios divided by the recovery ratio at each bin's centre."""
    centres = [0.5 * (a + b) for a, b in itertools.pairwise(edges)]
    at = np.interp(centres, sizes, ratio)
    return [None if r is None else round(float(r / a), 4) for r, a in zip(ratios, at, strict=True)]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rank correlation, ties given their mean rank."""
    from scipy.stats import rankdata

    if len(x) != len(y) or len(x) < 3:
        raise ValueError("rank correlation needs two lists of the same length, three values or more")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def _median_rows(rows: list[list[float | None]]) -> dict[str, list[float | None]]:
    table = np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)
    cols = [table[np.isfinite(table[:, k]), k] for k in range(table.shape[1])]

    def at(q: float) -> list[float | None]:
        return [round(float(np.percentile(c, q)), 4) if c.size else None for c in cols]

    return {"median": at(50), "low": at(25), "high": at(75)}


def pooled_spectrum(tables: list[dict[str, Any]]) -> dict[str, list[float]]:
    """Rocks per km2 in each size bin on each side, all scenes together (each weighted by its area)."""
    out: dict[str, list[float]] = {}
    for side in ("inside", "outside"):
        area = sum(t["area_km2"][side] for t in tables)
        counts = np.sum([np.array(t["spectrum"][side], dtype=float) * t["area_km2"][side] for t in tables], axis=0)
        out[side] = [round(float(c) / area, 3) for c in counts]
    return out


def summarise(scenes: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Medians over the scenes, counts of scenes by sign, and the scene-to-scene rank correlation."""
    tables = list(scenes.values())
    paired = [(t["ratio"], t["highs_gain"]) for t in tables if t["ratio"] is not None and t["highs_gain"] is not None]
    sized = [t["ratio_by_size"] for t in tables if None not in (t["ratio_by_size"][0], t["ratio_by_size"][-1])]
    corrected = [t["ratio_by_size_corrected"] for t in tables if "ratio_by_size_corrected" in t]
    extra: dict[str, Any] = {}
    if corrected:
        full = [r for r in corrected if None not in (r[0], r[-1])]
        extra = {
            "ratio_by_size_corrected": _median_rows(corrected),
            "scenes_corrected": len(corrected),
            "scenes_larger_rocks_rarer_corrected": sum(r[-1] < r[0] for r in full),
        }
    return {
        **extra,
        "scenes": len(tables),
        "ratio_by_min_score": _median_rows([t["ratio_by_min_score"] for t in tables]),
        "ratio_by_size": _median_rows([t["ratio_by_size"] for t in tables]),
        "highs_by_size_inside": _median_rows([t["highs_by_size"]["inside"] for t in tables]),
        "highs_by_size_outside": _median_rows([t["highs_by_size"]["outside"] for t in tables]),
        "scenes_larger_rocks_rarer": sum(r[-1] < r[0] for r in sized),
        "scenes_taller_inside": sum(t["height_over_diameter"]["inside"] > t["height_over_diameter"]["outside"] for t in tables),
        "height_ratio_median": round(
            float(np.median([t["height_over_diameter"]["inside"] / t["height_over_diameter"]["outside"] for t in tables])), 4
        ),
        "scenes_higher_score_inside": sum(t["median_score"]["inside"] > t["median_score"]["outside"] for t in tables),
        "ratio_against_highs_gain_spearman": round(spearman(*zip(*paired, strict=True)), 3) if len(paired) >= 3 else None,
    }


def read_scene(survey: Path, scene: str, info: dict[str, Any]) -> dict[str, Any]:
    """Read one scene's table and mask and compare its two sides."""
    import pyarrow.parquet as pq
    from PIL import Image

    with Image.open(survey / "masks" / info["mask_file"]) as image:
        mask = np.array(image) > 0
    table = pq.read_table(survey / f"{scene}_rocks.parquet", columns=COLUMNS)
    return scene_table(
        mask,
        tuple(info["image_shape"]),
        float(info["scale_m"]),
        rows=table["row"].to_numpy(),
        cols=table["col"].to_numpy(),
        diameter=table["diameter_m"].to_numpy(),
        score=table["prob"].to_numpy(),
        height=table["height_m"].to_numpy(),
        rel_elev=table["rel_elev_m"].to_numpy(),
    )


def main() -> None:
    """Compare both sides in every scene of a survey folder and write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey", type=Path, required=True, help="folder with <scene>_rocks.parquet, scenes.json, masks/")
    parser.add_argument("--recovery", type=Path, help="injection_recovery.json; default: inside --survey when present")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not args.survey.is_dir():
        parser.error(f"--survey {args.survey} is not a folder")
    with (args.survey / "scenes.json").open() as handle:
        catalog = json.load(handle)
    # Control scenes hold no brain coral and have no mask: there is no edge to measure from.
    catalog = {name: info for name, info in catalog.items() if info.get("mask_file") and info.get("kind") != "control"}
    scenes = {name: read_scene(args.survey, name, info) for name, info in sorted(catalog.items())}
    recovery_path = args.recovery or args.survey / "injection_recovery.json"
    if recovery_path.is_file():
        with recovery_path.open() as handle:
            planted = json.load(handle)["scenes"]
        for name, table in scenes.items():
            if name in planted:
                sizes, ratio = recovery_ratio(planted[name]["recovery"])
                table["recovery_ratio"] = {"sizes_m": sizes, "inside_over_outside": [round(r, 4) for r in ratio]}
                table["ratio_by_size_corrected"] = correct_for_recovery(table["ratio_by_size"], SIZE_EDGES_M, sizes, ratio)
    result = {
        "note": "Inside against outside brain coral, more than one mask cell from the edge. Ratios are inside ÷ outside "
        "rock density. Scores are the classifier's at each shadow. Heights depend on the sun: compare within a scene.",
        "size_edges_m": SIZE_EDGES_M,
        "spectrum_edges_m": SPECTRUM_EDGES_M,
        "spectrum": pooled_spectrum(list(scenes.values())),
        "score_cuts": SCORE_CUTS,
        "summary": summarise(scenes),
        "scenes": scenes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
