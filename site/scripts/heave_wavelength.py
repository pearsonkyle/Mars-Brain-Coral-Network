"""The sorting model's fields measured like the HiRISE images, and set against what we measured.

Reads the fields written by `npx tsx site/scripts/heave_observables.mts --fields DIR`, measures each with the
wavelength estimator of the cell size survey (`cellsize.measure.measure_wavelength`, the one run on 119 HiRISE
images), and writes site/public/data/heave/observables.json:

- `cases`: per case and stage, the wavelength and the other shape numbers in units of the freezing layer;
- `derived`: how fast the pattern coarsens, the heave change needed to see it, the layer a measured wavelength implies;
- `comparison`: each number the model predicts beside the measurement, the measurement's error, and a verdict.

    python site/scripts/heave_wavelength.py --fields DIR --cellsize <checkout holding cellsize/> [--cellsize-summary summary.json]

Needs numpy. Measurements quoted in COMPARISON carry their source; change them there when a survey is rerun.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "public" / "data" / "heave"
RELIEF_PER_LAYER = 0.3  # src/heave/relief.ts, from Kessler et al. 2001
LAM_RANGE_LAYERS = (0.5, 8.0)
Estimator = Callable[..., Any]


def measure_fields(folder: Path, estimator: Estimator) -> list[dict[str, Any]]:
    """Every field of a manifest with its wavelength in layers, the estimator's anisotropy and ring width."""
    with (folder / "manifest.json").open() as handle:
        manifest = json.load(handle)
    grid, layer = int(manifest["grid"]), float(manifest["layer_cells"])
    out = []
    for row in manifest["rows"]:
        path = folder / row["file"]
        if not path.is_file():
            raise FileNotFoundError(f"field {row['file']} is in the manifest but not in {folder}")
        field = np.fromfile(path, dtype=np.uint8).reshape(grid, grid).astype(float)
        r = estimator(field, 1.0 / layer, lam_min=LAM_RANGE_LAYERS[0], lam_max=LAM_RANGE_LAYERS[1])
        out.append(
            {
                **row,
                "wavelength_over_layer": float(r.wavelength_m),
                "fourier_anisotropy": float(r.anisotropy),
                "ring_width": float(r.width_rel),
                "ring": bool(r.significant),
            }
        )
    return out


def _median(values: list[float]) -> float | None:
    kept = [v for v in values if v is not None and math.isfinite(v)]
    return round(float(np.median(kept)), 4) if kept else None


def by_case(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The median over seeds for each case and stage."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in table:
        groups[(row["case"], row["iterations"])].append(row)
    out = []
    for (case, iterations), rows in sorted(groups.items()):
        lam = _median([r["wavelength_over_layer"] for r in rows])
        first = rows[0]
        out.append(
            {
                "case": case,
                "fill": first["fill"],
                "confined": first["confined"],
                "slope_deg": first["slope_deg"],
                "iterations": iterations,
                "seeds": len(rows),
                "pattern": first.get("pattern"),
                "wavelength_over_layer": lam,
                "relief_over_wavelength": round(RELIEF_PER_LAYER / lam, 4) if lam else None,
                "stone_area": _median([r.get("stone_area") for r in rows]),
                "sorted": _median([r.get("sorted") for r in rows]),
                "connectivity": _median([r.get("connectivity") for r in rows]),
                "fourier_anisotropy": _median([r.get("fourier_anisotropy") for r in rows]),
                "ring_width": _median([r.get("ring_width") for r in rows]),
            }
        )
    return out


def coarsening(cases: list[dict[str, Any]], case: str, from_iterations: int) -> float:
    """d ln(wavelength) / d ln(iterations) for one case from a stage on, by least squares."""
    pts = [(r["iterations"], r["wavelength_over_layer"]) for r in cases if r["case"] == case and r["iterations"] >= from_iterations and r["wavelength_over_layer"]]
    if len(pts) < 3:
        raise ValueError(f"coarsening needs 3 stages or more of {case} from {from_iterations} iterations, got {len(pts)}")
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def factor_to_resolve(exponent: float, relative_error: float) -> float:
    """How many times more sorting (cycles x heave per cycle) changes the wavelength by a relative error."""
    if exponent <= 0:
        return float("inf")
    return float((1.0 + relative_error) ** (1.0 / exponent))


def layer_for(wavelength_m: float, wavelength_over_layer: float) -> float:
    """Thickness of the freezing layer that gives a measured wavelength."""
    if not (wavelength_m > 0 and wavelength_over_layer > 0):
        raise ValueError(f"wavelength and its ratio to the layer must be positive, got {wavelength_m} and {wavelength_over_layer}")
    return wavelength_m / wavelength_over_layer


def verdict(model: tuple[float, float], measured: float | None, error: float | None) -> str:
    """Whether a measurement lies in the model's range, given the measurement's one-sigma error."""
    if measured is None or error is None:
        return "not measured"
    lo, hi = min(model), max(model)
    gap = max(lo - measured, measured - hi, 0.0)
    if gap <= error:
        return "agrees"
    return "within 2 errors" if gap <= 2 * error else "differs"


def _pick(cases: list[dict[str, Any]], key: str, **where: Any) -> list[float]:
    return [r[key] for r in cases if all(r[k] == v for k, v in where.items()) and r[key] is not None]


def _load(name: str) -> dict[str, Any]:
    with (DATA / name).open() as handle:
        return json.load(handle)


def build(cases: list[dict[str, Any]], survey: dict[str, Any]) -> dict[str, Any]:
    """The derived numbers and the comparison table."""
    last = max(r["iterations"] for r in cases)
    mature = {"iterations": last, "slope_deg": 0}
    net = _pick(cases, "wavelength_over_layer", case="net-f20", iterations=last)[0]
    all_lam = _pick(cases, "wavelength_over_layer", **mature)
    exponent = coarsening(cases, "net-f20", from_iterations=30)
    lam = survey["wavelength_m"]
    window_error = survey["window_scatter"] / math.sqrt(survey["windows_per_image"])
    flat_aniso = _pick(cases, "fourier_anisotropy", **mature)
    steep_aniso = _pick(cases, "fourier_anisotropy", case="net-f20-s10", iterations=last) + _pick(cases, "fourier_anisotropy", case="net-f20-s20", iterations=last)
    stone = _pick(cases, "stone_area", **mature)
    runs, edges, rocks, slopes = _load("scene_runs.json"), _load("rock_edges.json"), _load("rock_classifier.json"), _load("dtm_slopes.json")
    highs = runs["edge"]["share_on_highs"]
    measured_highs = float(np.mean([v for v, c in zip(edges["summary"]["share_on_highs"]["median"], edges["edges_m"][1:], strict=False) if v is not None and c > 130]))
    derived = {
        "wavelength_over_layer_net": net,
        "wavelength_over_layer_range": [min(all_lam), max(all_lam)],
        "coarsening_exponent": round(exponent, 3),
        "image_wavelength_error": round(window_error, 3),
        "sorting_factor_to_resolve": round(factor_to_resolve(exponent, window_error), 2),
        "wavelength_gain_per_tenfold_sorting": round(10**exponent, 3),
        "sorting_factor_for_measured_spread": round((lam["p90"] / lam["p10"]) ** (1 / exponent), 0) if exponent > 0 else None,
        "net_closing": [
            {"iterations": r["iterations"], "connectivity": r["connectivity"], "wavelength_over_layer": r["wavelength_over_layer"]}
            for r in cases
            if r["case"] == "net-f20"
        ],
        "layer_m": {k: round(layer_for(v, net), 2) for k, v in lam.items()},
        "sorted_relief_m": round(RELIEF_PER_LAYER * layer_for(lam["median"], net), 2),
        "layer_m_range_over_cases": [round(layer_for(lam["median"], max(all_lam)), 2), round(layer_for(lam["median"], min(all_lam)), 2)],
    }

    def row(quantity: str, model: tuple[float, float], measured: float | None, error: float | None, unit: str, source: str, note: str) -> dict[str, Any]:
        return {
            "quantity": quantity, "unit": unit, "model": [round(min(model), 3), round(max(model), 3)], "measured": measured, "error": error,
            "verdict": verdict(model, measured, error), "source": source, "note": note,
        }

    spread = lam["p90"] / lam["p10"]
    comparison = [
        row("Spread of wavelength between images, 90th ÷ 10th percentile", (1.0, max(all_lam) / min(all_lam)), round(spread, 2), round(spread * window_error, 2), "ratio",
            "cell size survey, 119 images", "model: stone share 10 to 50% and both squeezing rules at one layer thickness; a thicker layer scales the wavelength directly"),
        row("Pattern anisotropy on level ground (0 labyrinth, 1 stripes)", (min(flat_aniso), max(flat_aniso)), survey["anisotropy_heights"], survey["anisotropy_heights_error"], "",
            "cell size survey, terrain model heights, 11 sites, same estimator",
            f"images under oblique light read {survey['anisotropy_median']}; windows hold about 13 wavelengths, the model's about 15"),
        row("Pattern anisotropy on slopes of 10 to 20°", (min(steep_aniso), max(steep_aniso)), None, None, "", "not measured on steep brain coral (0.9% of it is steeper than 5°)", ""),
        row("Relief ÷ wavelength from sorting alone", (RELIEF_PER_LAYER / max(all_lam), RELIEF_PER_LAYER / min(all_lam)), survey["relief_over_wavelength"], survey["relief_over_wavelength_error"], "ratio",
            survey["relief_source"], "terrain models smooth below about 3 m, so the measured value is a lower bound on fine cells"),
        row("Share of ground in stone domains", (min(stone), max(stone)), None, None, "share",
            "arXiv:2601.22606 measures the depression share, 7 to 37%", "which of stone and soil domains stands high is assumed, not modelled"),
        row("Rocks on high ground inside brain coral, early sorting (10 iterations)", (highs["early"]["active"] - 0.02, highs["early"]["active"] + 0.02), round(measured_highs, 3), 0.03, "share",
            "rock survey, 13 scenes", "higher inside at 6 of 13 scenes against random patches: not established"),
        row("Rocks on high ground, finished net (300 iterations)", (highs["late"]["active"] - 0.01, 1.0), round(measured_highs, 3), 0.03, "share", "rock survey, 13 scenes", ""),
        row("Rock density inside ÷ outside from sorting", (runs["edge"]["boulder_density_active_over_inactive"] - 0.05, 1.0), survey["density_ratio"], survey["density_ratio_error"], "ratio",
            "rock survey, slope-matched and divided by each site's detector recovery, 11 sites; lower inside at 6", f"sorting conserves rocks; a deficit is not established; as counted {rocks['summary']['ratio_by_min_score']['median'][0]:.2f} over {rocks['summary']['scenes']} scenes"),
        row("Height step at the edge if 3 m of ice were lost inside", (runs["edge"]["height_step_m"] - 0.3, runs["edge"]["height_step_m"] + 0.3), slopes["edge"]["median_m"], 0.2, "m",
            "HiRISE terrain models, 5,444 tile pairs", ""),
        row("Slope of brain coral ground where cells, not stripes, form", (0.0, 10.0), slopes["pooled"]["brain_coral"]["slope_median_deg"], 0.1, "°", "HiRISE terrain models, 7 scenes", "model turns cells to stripes near 10°"),
    ]
    return {"derived": derived, "comparison": comparison}


def main() -> None:
    """Measure the fields and write observables.json."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fields", type=Path, required=True, help="folder written by heave_observables.mts --fields")
    parser.add_argument("--cellsize", type=Path, required=True, help="checkout that holds the cellsize package (wavelength estimator)")
    parser.add_argument("--cellsize-summary", type=Path, help="cellsize/results/summary.json; default: inside --cellsize")
    # Defaults: the cell size survey's 11 HiRISE terrain models, 167 windows of 256 m (cellsize/results/dtm_summary.json).
    parser.add_argument("--relief-over-wavelength", type=float, default=0.067, help="measured crest-to-trough relief over wavelength")
    parser.add_argument("--relief-error", type=float, default=0.02, help="its scatter between windows (half the 10th to 90th percentile range over 1.28)")
    parser.add_argument("--anisotropy-heights", type=float, default=0.244, help="median anisotropy of the estimator on terrain model heights")
    parser.add_argument("--anisotropy-error", type=float, default=0.05, help="scatter of the site medians")
    # Median over sites of the rock survey's slope-matched ratio (rock-survey/matched_ratios.csv, vs_outside_ge_0.75m).
    parser.add_argument("--density-ratio", type=float, default=0.90, help="rock density inside over outside brain coral, slope-matched and divided by each site's detector recovery")
    parser.add_argument("--density-error", type=float, default=0.07, help="its error over sites (95% range 0.77 to 1.06)")
    parser.add_argument("--relief-m", type=float, default=1.36, help="measured crest-to-trough relief, metres")
    parser.add_argument("--relief-source", default="cell size survey, 11 HiRISE terrain models, 167 windows")
    parser.add_argument("--out", type=Path, default=DATA / "observables.json")
    args = parser.parse_args()
    if not (0 < args.density_ratio < 10 and 0 < args.density_error < 1):
        parser.error("density ratio must be between 0 and 10 and its error between 0 and 1")
    if not (0 <= args.anisotropy_heights <= 1 and 0 < args.anisotropy_error < 1):
        parser.error("anisotropy must be between 0 and 1 and its error between 0 and 1")
    if not (0 < args.relief_over_wavelength < 1 and 0 < args.relief_error < 1 and 0 < args.relief_m < 100):
        parser.error("relief over wavelength and its error must be between 0 and 1, relief between 0 and 100 m")
    if not (args.fields / "manifest.json").is_file():
        parser.error(f"--fields {args.fields} holds no manifest.json")
    if not (args.cellsize / "cellsize" / "measure.py").is_file():
        parser.error(f"--cellsize {args.cellsize} holds no cellsize/measure.py")
    sys.path.insert(0, str(args.cellsize))
    from cellsize.measure import measure_wavelength

    with (args.cellsize_summary or args.cellsize / "cellsize" / "results" / "summary.json").open() as handle:
        summary = json.load(handle)
    images, windows = summary["wavelength_images"], summary["windows"]
    survey = {
        "wavelength_m": {"median": images["median"], "p10": images["p10"], "p90": images["p90"]},
        "images": images["n"],
        "windows_per_image": windows["valid"] / images["n"],
        "window_scatter": 0.174,  # spectral against hand-counted wavelength, 22 windows (docs/CELLSIZE.md)
        "anisotropy_median": summary["anisotropy_median"],
        "anisotropy_heights": args.anisotropy_heights,
        "anisotropy_heights_error": args.anisotropy_error,
        "density_ratio": args.density_ratio,
        "density_ratio_error": args.density_error,
        "relief_over_wavelength": args.relief_over_wavelength,
        "relief_over_wavelength_error": args.relief_error,
        "relief_m": args.relief_m,
        "relief_source": args.relief_source,
    }
    cases = by_case(measure_fields(args.fields, measure_wavelength))
    result = {
        "note": "Lengths are in units of the freezing layer's thickness. Model ranges are over the cases at the last stage on level ground.",
        "survey": survey,
        "cases": cases,
        **build(cases, survey),
    }
    with args.out.open("w") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
