"""Build ``site/public/data/story.json``: every number on the Story page, from files in the repos.

Inputs (all committed somewhere public):

* ``site/public/data/results.json``: the 58,209 searched HiRISE images with their classifier
  coverage and vetting status (written by ``site/scripts/export_results.py``).
* ``story/data/images_env.csv.gz``: SWIM ice consistency and MOLA elevation and slope at the
  45,382 image centres between 60°S and 60°N (written by ``story/sample_env.py``).
* ``story/data/morgan2025_table1.csv``: crater retention ages of brain coral terrain,
  transcribed from Morgan et al. (2025), PSJ 6:200, Table 1.
* The Mars-Liquid-Water-Climatology repository (``--climate``): the thermal and ice model's grid
  (``data/results/freeze_thaw_grid.npz``, ``ice_table_elevation.npz``), the pole-to-pole summary
  (``freeze_thaw_history.csv``) and the 20 Myr history the explorer plays (``web/public/data/history.json``).

Usage::

    python story/make_story.py --climate ../Mars-Liquid-Water-Climatology
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
try:  # pip install -e python, or run from a checkout
    import brainterrain  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "python" / "src"))

# The science lives in the brainterrain package; this script only assembles story.json from it.
from brainterrain.rates import (
    ACTIVE_FRACTION,
    LABEL_VALUE,
    STATUS,
    TIERS,
    VETTED_WEIGHT,
    blind_labels,
    calibration,
    half_max_band,
    image_weights,
    mann_whitney_p,
    missed_by_segmentation,
    rate_by,
    scale_unvetted,
    setting,
    tier_of,
    tier_precision,
    training_transfer,
    weight_sigma,
    wilson,
)
from brainterrain.timeline import (
    activity_timeline,
    decode_codes,
    equatorward_edge,
    interp_ice,
    last_active,
    last_time_at_or_above,
    obliquity_for_ice_depth,
    polygon_scale,
)

__all__ = [
    "ACTIVE_FRACTION",
    "LABEL_VALUE",
    "STATUS",
    "TIERS",
    "VETTED_WEIGHT",
    "activity_timeline",
    "blind_labels",
    "calibration",
    "decode_codes",
    "equatorward_edge",
    "half_max_band",
    "image_weights",
    "interp_ice",
    "last_active",
    "last_time_at_or_above",
    "mann_whitney_p",
    "missed_by_segmentation",
    "obliquity_for_ice_depth",
    "polygon_scale",
    "rate_by",
    "scale_unvetted",
    "setting",
    "tier_of",
    "tier_precision",
    "training_transfer",
    "weight_sigma",
    "wilson",
]

DATA = ROOT / "story" / "data"
OUT = ROOT / "site" / "public" / "data" / "story.json"

NORTH_BAND = (30.0, 50.0)


# ---------------------------------------------------------------- detections


# ---------------------------------------------------------------- model


def thermal_summary(path: Path) -> dict[str, Any]:
    """TES albedo and THEMIS night brightness at vetted sites, 30–50°N, yes against no.

    Nearly every confirmed site is northern, so the north alone keeps like terrain with like.
    """
    t = pd.read_csv(path)
    band = t[t["lat"].between(30, 50)]
    out: dict[str, Any] = {"n_sites": len(t)}
    for col in ("tes_lambert_albedo", "themis_night_dn_contrast"):
        yes = band.loc[band["vetting"] == "yes", col].dropna()
        no = band.loc[band["vetting"] == "no", col].dropna()
        out[col] = {
            "median_yes": round(float(yes.median()), 4),
            "median_no": round(float(no.median()), 4),
            "n_yes": len(yes),
            "n_no": len(no),
            "p": round(mann_whitney_p(yes.to_numpy(), no.to_numpy()), 3),
        }
    return out


def git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- assemble


def env_columns(images: pd.DataFrame, env: pd.DataFrame) -> dict[str, Any]:
    """SWIM and MOLA values in the order of results.json, rounded, None where not sampled."""
    j = images[["id"]].merge(env, on="id", how="left")
    digits = {"ci_0_1": 3, "ci_1_5": 3, "ci_5": 3, "slope_deg_2km": 2, "elev_m": 0}
    cols: dict[str, list[float | int | None]] = {}
    for col, d in digits.items():
        vals = j[col].to_numpy(dtype=float)
        cols[col] = [
            None if np.isnan(v) else (int(np.rint(v)) if d == 0 else round(float(v), d))
            for v in vals
        ]
    return {"count": len(images), "columns": cols}


def load_images() -> pd.DataFrame:
    with (ROOT / "site" / "public" / "data" / "results.json").open() as f:
        res = json.load(f)
    cols = res["columns"]
    df = pd.DataFrame({k: cols[k] for k in ("id", "lat", "lon", "status", "coverage")})
    df["status"] = [
        res["statuses"][s] if isinstance(s, int) else s for s in df["status"]
    ]
    if df["status"].isin(range(5)).any():
        df["status"] = df["status"].map(dict(enumerate(STATUS)))
    return df


def build(climate: Path) -> dict[str, Any]:
    images = load_images()
    statuses = images["status"].value_counts().to_dict()
    prec = tier_precision(images)
    images["w"] = image_weights(images, prec)
    images["wtier"], images["wsigma"] = weight_sigma(images, prec)
    images["tier"] = images["coverage"].map(tier_of)

    env = pd.read_csv(DATA / "images_env.csv.gz")
    joined = images.merge(env, on="id", how="inner")

    # Latitude profile of the detections and of the model.
    edges = list(np.arange(-60, 61, 2.5))
    lat_rows = rate_by(
        images["lat"].to_numpy(),
        images["w"].to_numpy(),
        edges,
        tier=images["wtier"].to_numpy(),
        sigma=images["wsigma"].to_numpy(),
    )
    centres = np.array([(r["lo"] + r["hi"]) / 2 for r in lat_rows])
    rate = np.array([r["rate"] for r in lat_rows])
    north = centres > 0
    obs_band = {
        "N": half_max_band(centres[north], rate[north]),
        "S": tuple(
            -x
            for x in reversed(half_max_band(-centres[~north][::-1], rate[~north][::-1]))
        ),
    }
    swim_by_lat = []
    for r in lat_rows:
        sel = (joined["lat"] >= r["lo"]) & (joined["lat"] < r["hi"])
        swim_by_lat.append(
            round(float(joined.loc[sel, "ci_1_5"].mean()), 3) if sel.any() else None
        )

    grid = np.load(climate / "data" / "results" / "freeze_thaw_grid.npz")
    glat, obl = grid["lat"], list(grid["obliquity"])
    today = obl.index(25.19)
    summary = pd.read_csv(climate / "data" / "results" / "freeze_thaw_history.csv")
    model_lat = []
    for c in centres:
        k = int(np.argmin(np.abs(glat - c)))
        s = summary.iloc[int(np.argmin(np.abs(summary["lat"] - c)))]
        z = float(grid["z_ice"][0, today, k])
        model_lat.append(
            {
                "ice_table_today_m": None if np.isnan(z) else round(z, 3),
                "thaw_share_20myr": round(float(s["frac_both_20myr"]), 4),
                "thaw_share_5myr": round(float(s["frac_both_5myr"]), 4),
            }
        )
    # Model edges on the 1° grid: where ice that thaws covered half the plateau's share of the last
    # 20 Myr (past ice), and where ice is stable today (present ice).
    model_edges: dict[str, dict[str, float | None]] = {}
    for hemi, sign in (("N", 1), ("S", -1)):
        sel = (sign * summary["lat"]) > 0
        alat = (sign * summary.loc[sel, "lat"]).to_numpy()
        order = np.argsort(alat)
        share = summary.loc[sel, "frac_both_20myr"].to_numpy()[order]
        plateau = float(np.max(share))
        gsel = (sign * glat) > 0
        galat = sign * glat[gsel]
        gorder = np.argsort(galat)
        stable_today = np.isfinite(grid["z_ice"][0, today][gsel][gorder]).astype(float)
        model_edges[hemi] = {
            "past_thaw_edge": equatorward_edge(alat[order], share, plateau / 2),
            "present_ice_edge": equatorward_edge(galat[gorder], stable_today, 1.0),
            "plateau_share": plateau,
        }

    # Model ice-table depth at 40°N and -3 km, against obliquity (present perihelion).
    elev_grid = np.load(climate / "data" / "results" / "ice_table_elevation.npz")
    ice40 = []
    for k, o in enumerate(obl):
        z = interp_ice(
            elev_grid["z_ice"][0, k],
            elev_grid["elevation"],
            elev_grid["lat"],
            -3000.0,
            40.0,
        )
        ice40.append(
            {"obliquity": float(o), "ice_table_m": None if np.isnan(z) else round(z, 3)}
        )
    stable = [r["obliquity"] for r in ice40 if r["ice_table_m"] is not None]
    ice40_min_obliquity = min(stable) if stable else None

    # Factors inside the band, per hemisphere.
    factors: dict[str, Any] = {}
    specs = {
        "ci_1_5": ("SWIM ice consistency 1–5 m", [-1.01, 0.1, 0.3, 0.5, 1.01]),
        "ci_0_1": ("SWIM ice consistency 0–1 m", [-1.01, 0.1, 0.3, 0.5, 1.01]),
        "slope_deg_2km": ("Slope over ~2 km (°)", [0, 0.5, 1, 2, 90]),
        "elev_m": (
            "MOLA elevation (m)",
            [-8000, -4000, -3000, -2000, -1000, 0, 2000, 9000],
        ),
    }
    for hemi, sign in (("N", 1), ("S", -1)):
        band = joined[
            (sign * joined["lat"] >= NORTH_BAND[0])
            & (sign * joined["lat"] < NORTH_BAND[1])
        ]
        factors[hemi] = {
            col: {
                "label": label,
                "rows": rate_by(
                    band[col].to_numpy(),
                    band["w"].to_numpy(),
                    e,
                    tier=band["wtier"].to_numpy(),
                    sigma=band["wsigma"].to_numpy(),
                ),
            }
            for col, (label, e) in specs.items()
        }
        factors[hemi]["band_rate"] = float(band["w"].mean())
        factors[hemi]["n"] = len(band)

    # The southern rate with tier precision scaled to what southern vetting found.
    south_cal = calibration(images[images["lat"] < 0], prec)
    south_band = joined[
        (-joined["lat"] >= NORTH_BAND[0]) & (-joined["lat"] < NORTH_BAND[1])
    ]
    south_rate_calibrated = (
        float(
            scale_unvetted(
                south_band["w"].to_numpy(), south_band["status"], south_cal["ratio"]
            ).mean()
        )
        if south_cal["ratio"] is not None
        else None
    )

    # History: when did the bands stop thawing, against the crater ages.
    with (climate / "web" / "public" / "data" / "history.json").open() as f:
        hist = json.load(f)
    bands = {"N": (33.7, 45.4), "S": (-49.1, -29.8)}
    timeline = activity_timeline(hist, bands, bin_kyr=250)
    smooth = {
        h: list(pd.Series(timeline[h]).rolling(4, min_periods=1).mean()) for h in bands
    }
    end = {
        h: last_active(timeline["t_kyr"], smooth[h], ACTIVE_FRACTION, 250)
        for h in bands
    }
    morgan = pd.read_csv(DATA / "morgan2025_table1.csv")
    fresh = morgan[(morgan["crater_types"] == "fresh")].to_dict(orient="records")
    # Frame by frame (5 kyr): the 250 kyr means of the timeline flatten the obliquity peaks.
    frame_t = np.array([f["t"] for f in hist["frames"]], dtype=float)
    frame_obl = np.array([f["obl"] for f in hist["frames"]], dtype=float)
    last_high = (
        last_time_at_or_above(frame_t, frame_obl, ice40_min_obliquity)
        if ice40_min_obliquity
        else None
    )

    return {
        "generated_by": "story/make_story.py",
        "checks": {
            "calibration": {
                "N": calibration(images[images["lat"] > 0], prec),
                "S": calibration(images[images["lat"] < 0], prec),
            },
            "missed_by_segmentation": missed_by_segmentation(images),
            "south_band_rate_calibrated": south_rate_calibrated,
            "setting": setting(joined, (35.0, 46.0), max_slope=3.0),
            "blind_labels": blind_labels(DATA / "labels"),
            "training_transfer": training_transfer(
                images, pd.read_csv(ROOT / "cellsize" / "results" / "images.csv")
            ),
        },
        "climate_commit": git_head(climate),
        "counts": {
            "searched": len(images),
            "statuses": {k: int(v) for k, v in statuses.items()},
            "with_env": len(joined),
            "tiers": {
                t: int(
                    (
                        images.loc[~images["status"].isin(list(VETTED_WEIGHT)), "tier"]
                        == t
                    ).sum()
                )
                for t in TIERS
            },
        },
        "tier_precision": prec,
        "latitude": {
            "rows": [
                {**r, "swim_ci_1_5": s, **m}
                for r, s, m in zip(lat_rows, swim_by_lat, model_lat, strict=True)
            ],
            "observed_band": {
                k: [round(v[0], 1), round(v[1], 1)] for k, v in obs_band.items()
            },
            "model_edges": model_edges,
            "explorer_bands": {k: list(v) for k, v in bands.items()},
        },
        "factors": factors,
        "ice_40N_by_obliquity": ice40,
        "ice_40N_min_obliquity": ice40_min_obliquity,
        "timeline": {
            **timeline,
            "smoothed": {h: [round(x, 4) for x in smooth[h]] for h in bands},
        },
        "model_end_of_thaw_kyr": end,
        "last_obliquity_above_ice40_kyr": last_high,
        "polygon_scale": polygon_scale(ice40, frame_t, frame_obl),
        # Laskar et al. (2004) obliquity at the climate history's 5 kyr frames, for the site's time view.
        "obliquity_frames": {
            "t0_kyr": float(frame_t[0]),
            "dt_kyr": float(frame_t[1] - frame_t[0]),
            "obliquity": [round(float(o), 2) for o in frame_obl],
        },
        # The model's ice table is about 8 times too deep at the Phoenix site (climate VALIDATION.md).
        "polygon_scale_phoenix_bias": polygon_scale(
            ice40, frame_t, frame_obl, model_bias=8.0
        ),
        "morgan2025_fresh": fresh,
        "thermal": thermal_summary(DATA / "vetted_sites_albedo_nightir.csv"),
        "model_albedo": float(grid["surface_albedo"][0]),
        "model_inertia": float(grid["surface_inertia"][0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--climate",
        type=Path,
        required=True,
        help="path to a Mars-Liquid-Water-Climatology checkout",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--env-out",
        type=Path,
        default=OUT.parent / "env.json",
        help="SWIM and MOLA values per image, for the site's estimate tool",
    )
    args = ap.parse_args()
    if not (args.climate / "data" / "results" / "freeze_thaw_grid.npz").exists():
        raise SystemExit(
            f"{args.climate} does not look like a Mars-Liquid-Water-Climatology checkout"
        )
    story = build(args.climate)
    args.out.write_text(json.dumps(story, separators=(",", ":")))
    env = env_columns(load_images(), pd.read_csv(DATA / "images_env.csv.gz"))
    args.env_out.write_text(json.dumps(env, separators=(",", ":")))
    print(f"wrote {args.env_out} ({args.env_out.stat().st_size / 1024:.0f} KB)")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    print(
        "observed band",
        story["latitude"]["observed_band"],
        "model edges",
        story["latitude"]["model_edges"],
    )
    print(
        "model end of thaw (kyr)",
        story["model_end_of_thaw_kyr"],
        "ice at 40N needs obliquity >=",
        story["ice_40N_min_obliquity"],
    )
    print("tier precision", story["tier_precision"])


if __name__ == "__main__":
    main()
