"""Per-scene rock measures inside brain coral, outside it, and on patches placed at random.

For the hub's "What sets it apart" analysis. A random patch is the scene's brain coral mask, shifted (and
sometimes flipped) to a random place where at least half of it lands on imaged ground outside brain coral
(half of the free ground when the scene holds less than the mask's area);
the measure is taken on that part. Many draws show how far any patch of that size and shape differs from
its surroundings by chance.

    python site/scripts/rock_patches.py --survey /path/to/rock-survey --out rocks_by_scene.csv

Columns: scene, factor, inside, outside, random (median of the draws), random_lo, random_hi (2.5% and 97.5%),
n_inside, n_outside (rocks), draws, control, mask_from. A control scene (`kind: control` in scenes.json, no brain
coral) gets a stand-in: the mask of the brain coral scene nearest in image area, placed once at random on imaged
ground; `control` is then 1 and `mask_from` names that scene. Controls show what the method gives by chance. Everything is on the mask's grid (cells of about 129 m). Measures that
need a terrain model use only rocks on it. Needs numpy, scipy, pyarrow and Pillow.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import rock_edges

RIDGE_M = 0.9  # the survey's ridge and trough: 0.9 m above and below the local 100 m plane
FLAT_DEG = 5.0
COLUMNS = ["row", "col", "diameter_m", "height_m", "rel_elev_m", "slope_deg"]
FIELDS = ["scene", "factor", "inside", "outside", "random", "random_lo", "random_hi", "n_inside", "n_outside", "draws", "control", "mask_from"]
CELL_M = 129.0  # the masks' cell, used to lay a grid over a scene that has no mask


def cell_sums(g: rock_edges.Geometry, table: dict[str, np.ndarray], min_diameter_m: float = 0.75) -> dict[str, np.ndarray]:
    """Per-cell sums from which every measure is formed."""
    d, rel = table["diameter_m"], table["rel_elev_m"]
    counted = d >= min_diameter_m
    on_dtm = counted & np.isfinite(rel)

    def grid(chosen: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros(g.distance.shape)
        np.add.at(out, (g.i[chosen], g.j[chosen]), 1.0 if weight is None else weight[chosen])
        return out

    return {
        "n": grid(counted),
        "n_small": grid(counted & (d < 1.0)),
        "n_large": grid((d >= 2.0) & (d < 4.0)),
        "n_dtm": grid(on_dtm),
        "highs": grid(on_dtm & (rel > 0)),
        "ridge": grid(on_dtm & (rel > RIDGE_M)),
        "trough": grid(on_dtm & (rel < -RIDGE_M)),
        "flat": grid(on_dtm & (table["slope_deg"] < FLAT_DEG)),
        "aspect": grid(counted, table["height_m"] / d),
    }


def _div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def measures(sums: dict[str, np.ndarray], cells: np.ndarray, cell_km2: float) -> dict[str, float]:
    """Every measure this script can form, over the chosen cells."""
    t = {k: float(v[cells].sum()) for k, v in sums.items()}
    area = float(cells.sum()) * cell_km2
    out = {"rock_density_per_km2": _div(t["n"], area), "shadow_aspect": _div(t["aspect"], t["n"])}
    if "n_small" in t:
        out["rock_density_0.75_1m_per_km2"] = _div(t["n_small"], area)
        out["rock_density_2_4m_per_km2"] = _div(t["n_large"], area)
    out["share_above_local_surface"] = _div(t["highs"], t["n_dtm"])
    if "ridge" in t:
        out["trough_over_ridge_rocks"] = _div(t["trough"], t["ridge"])
        out["share_on_flat_100m"] = _div(t["flat"], t["n_dtm"])
    return out


def random_patch(
    mask: np.ndarray, valid: np.ndarray, rng: np.random.Generator, tries: int = 2000, avoid: np.ndarray | None = None
) -> np.ndarray:
    """The mask's shape moved to a random place; the part of it on imaged ground outside `avoid` (the mask itself by default)."""
    allowed = valid & ~(mask if avoid is None else avoid)
    need = 0.5 * min(mask.sum(), allowed.sum())
    if need == 0:
        raise ValueError("no room for a patch of the mask's shape outside it")
    for _ in range(tries):
        shape = mask[:: rng.choice([1, -1]), :: rng.choice([1, -1])]
        shifted = np.roll(shape, (rng.integers(mask.shape[0]), rng.integers(mask.shape[1])), axis=(0, 1))
        patch = shifted & allowed
        if patch.sum() >= need:
            return patch
    raise ValueError("no room for a patch of the mask's shape outside it")


def fit_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """A mask cut or padded with empty cells to another grid's shape, cell for cell."""
    out = np.zeros(shape, dtype=bool)
    rows, cols = min(shape[0], mask.shape[0]), min(shape[1], mask.shape[1])
    r0, c0 = (mask.shape[0] - rows) // 2, (mask.shape[1] - cols) // 2
    out[:rows, :cols] = mask[r0 : r0 + rows, c0 : c0 + cols]
    return out


def nearest_by_area(info: dict[str, Any], brain_coral: dict[str, dict[str, Any]]) -> str:
    """The brain coral scene whose image covers the area closest to this scene's."""
    if not brain_coral:
        raise ValueError("no brain coral scene to borrow a mask from")

    def area(i: dict[str, Any]) -> float:
        return i["image_shape"][0] * i["image_shape"][1] * float(i["scale_m"]) ** 2

    return min(brain_coral, key=lambda name: abs(area(brain_coral[name]) - area(info)))


def scene_rows(
    scene: str, mask: np.ndarray, valid: np.ndarray, sums: dict[str, np.ndarray], cell_km2: float, draws: int, seed: int
) -> list[dict[str, Any]]:
    """One row per measure: inside, outside, and the spread over random patches."""
    rng = np.random.default_rng(seed)
    inside, outside = measures(sums, mask & valid, cell_km2), measures(sums, ~mask & valid, cell_km2)
    drawn = [measures(sums, random_patch(mask, valid, rng), cell_km2) for _ in range(draws)]
    n_in, n_out = int(sums["n"][mask & valid].sum()), int(sums["n"][~mask & valid].sum())
    rows = []
    for factor in inside:
        values = np.array([d[factor] for d in drawn], dtype=float)
        values = values[np.isfinite(values)]
        lo, mid, hi = np.percentile(values, [2.5, 50, 97.5]) if values.size else (np.nan,) * 3
        rows.append(
            {
                "scene": scene, "factor": factor, "inside": inside[factor], "outside": outside[factor],
                "random": mid, "random_lo": lo, "random_hi": hi, "n_inside": n_in, "n_outside": n_out, "draws": int(values.size),
            }
        )
    return rows


def _load_mask(survey: Path, info: dict[str, Any]) -> np.ndarray:
    from PIL import Image

    with Image.open(survey / "masks" / info["mask_file"]) as image:
        return np.array(image) > 0


def read_scene(survey: Path, scene: str, catalog: dict[str, dict[str, Any]], draws: int, seed: int) -> list[dict[str, Any]]:
    """Read one scene's table and mask (or a stand-in for a control scene) and form its rows."""
    import pyarrow.parquet as pq

    info = catalog[scene]
    shape, scale = tuple(info["image_shape"]), float(info["scale_m"])
    table = {name: column.to_numpy() for name, column in zip(COLUMNS, pq.read_table(survey / f"{scene}_rocks.parquet", columns=COLUMNS).columns, strict=True)}
    control = info.get("kind") == "control" or not info.get("mask_file")
    mask_from = ""
    if control:
        brain_coral = {k: v for k, v in catalog.items() if v.get("mask_file") and v.get("kind") != "control"}
        mask_from = nearest_by_area(info, brain_coral)
        grid = (max(2, round(shape[0] * scale / CELL_M)), max(2, round(shape[1] * scale / CELL_M)))
        borrowed = fit_mask(_load_mask(survey, catalog[mask_from]), grid)
        # The grid's distances are not used for a control; any mask with an edge lays the grid out.
        g = rock_edges.scene_geometry(borrowed, shape, scale, table["row"], table["col"])
        mask = random_patch(borrowed, g.valid, np.random.default_rng(seed + 10_000), avoid=np.zeros(grid, dtype=bool))
    else:
        mask = _load_mask(survey, info)
        g = rock_edges.scene_geometry(mask, shape, scale, table["row"], table["col"])
    rows = scene_rows(scene, mask, g.valid, cell_sums(g, table), g.cell_km2, draws, seed)
    return [{**row, "control": int(control), "mask_from": mask_from} for row in rows]


def main() -> None:
    """Write the CSV for every scene of a survey folder."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survey", type=Path, required=True, help="folder with <scene>_rocks.parquet, scenes.json, masks/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not args.survey.is_dir():
        parser.error(f"--survey {args.survey} is not a folder")
    if not 10 <= args.draws <= 100000:
        parser.error("--draws must be between 10 and 100000")
    with (args.survey / "scenes.json").open() as handle:
        catalog = json.load(handle)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for k, scene in enumerate(sorted(catalog)):
            for row in read_scene(args.survey, scene, catalog, args.draws, args.seed + k):
                writer.writerow({key: (("" if np.isnan(v) else f"{v:.6g}") if isinstance(v, float) else v) for key, v in row.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
