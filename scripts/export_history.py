"""Follow the model through the last 20 Myr of Mars orbital history (Laskar et al. 2004).

Writes:
  climate/results/freeze_thaw_history.csv  time spent with shallow ice and 250 K crossings, by latitude
  web/public/data/history.json             frames for the explorer's timeline (every --frame-kyr)

Usage: python scripts/export_history.py [--laskar PATH] [--frame-kyr 5]
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.detections import latitude_band, load_catalog  # noqa: E402
from climate.history import (  # noqa: E402
    LASKAR_URL,
    MIN_CYCLES_PER_YEAR,
    SHALLOW_ICE_M,
    encode_state,
    follow_history,
    load_laskar,
    mars_years_per_step,
    time_fraction,
)

NO_ICE_DEPTH_M = 10.0
WINDOWS_MYR = (5, 20)


def fetch_laskar(dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LASKAR_URL, timeout=120) as resp, open(dest, "wb") as fh:
            fh.write(resp.read())
    return dest


def pick(res: Path, stem: str) -> Path:
    """Prefer the pole-to-pole run when it exists."""
    polar = res / f"{stem}_polar.npz"
    return polar if polar.exists() else res / f"{stem}.npz"


def detection_bands() -> dict[str, list[float]]:
    cat = load_catalog(Path("output/statevector.json"), Path("Brain Coral Assessment - Revised_Table.csv"))
    conf = cat.vetted_lat[cat.vetted_label == "confirmed"]
    return {h: [round(v, 1) for v in latitude_band(conf, h)] for h in ("north", "south")}


def band_mean(values: np.ndarray, lat: np.ndarray, band: list[float]) -> np.ndarray:
    """Mean over the latitudes inside a band, for every row of ``values``."""
    inside = (lat >= band[0]) & (lat <= band[1])
    return values[..., inside].mean(axis=-1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laskar", type=Path, default=Path("climate/data/INSOLN.LA2004.MARS.ASC"))
    ap.add_argument("--frame-kyr", type=int, default=5)
    ap.add_argument("--web", type=Path, default=Path("web/public/data/history.json"))
    ap.add_argument("--grid", type=Path, default=None, help="equilibrium-ice grid (default: polar grid if present)")
    ap.add_argument("--buried", type=Path, default=None, help="ice-at-2-cm grid (default: polar grid if present)")
    args = ap.parse_args()

    res = Path("climate/results")
    grid_path = args.grid or pick(res, "freeze_thaw_grid")
    buried_path = args.buried or pick(res, "freeze_thaw_buried_0p02m")
    history = load_laskar(fetch_laskar(args.laskar)).since(max(WINDOWS_MYR))
    with np.load(grid_path) as g, np.load(buried_path) as b:
        lat, obl = g["lat"], g["obliquity"]
        if not np.allclose(g["ls_perihelion"], [251.0, 71.0]):
            raise ValueError("grid must hold perihelion cases Ls 251 and Ls 71, in that order")
        z_grid = np.nan_to_num(g["z_ice"], nan=NO_ICE_DEPTH_M)
        cyc_grid = b["cycles"][:, :, list(b["thresholds"]).index(250.0)]
        cyc273_grid = b["cycles"][:, :, list(b["thresholds"]).index(273.0)]
    z, cyc = follow_history(history, obl, z_grid, cyc_grid)
    _, cyc273 = follow_history(history, obl, z_grid, cyc273_grid)
    ice = z <= SHALLOW_ICE_M
    warm = cyc >= MIN_CYCLES_PER_YEAR
    step = float(np.median(np.diff(history.time_kyr)))
    per_step = mars_years_per_step(step)

    rows = {"lat": lat}
    for myr in WINDOWS_MYR:
        k = history.time_kyr >= -1000.0 * myr
        rows[f"frac_ice_{myr}myr"] = time_fraction(ice[k])
        rows[f"frac_250k_{myr}myr"] = time_fraction(warm[k])
        rows[f"frac_both_{myr}myr"] = time_fraction(ice[k] & warm[k])
        rows[f"cycles_250k_{myr}myr"] = (cyc[k] * warm[k]).sum(axis=0) * per_step
        warm273 = cyc273[k] >= MIN_CYCLES_PER_YEAR
        rows[f"cycles_273k_{myr}myr"] = (cyc273[k] * (warm273 & ice[k])).sum(axis=0) * per_step
    bands = detection_bands()
    active = np.where(ice & warm, cyc, 0.0)
    band_rows = {}
    for name, band in bands.items():
        per_year = band_mean(active, lat, band)
        for myr in WINDOWS_MYR:
            k = history.time_kyr >= -1000.0 * myr
            band_rows[f"{name}_{myr}myr"] = {
                "band": band,
                "cycles_total": float(per_year[k].sum() * per_step),
                "frac_time_active": float((band_mean((ice & warm).astype(float), lat, band)[k] > 0).mean()),
            }
    out_csv = res / "freeze_thaw_history.csv"
    with open(out_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(rows)
        for i in range(lat.size):
            wr.writerow([f"{rows[k][i]:.6g}" for k in rows])

    every = max(1, round(args.frame_kyr / step))
    idx = np.arange(0, history.time_kyr.size, every)
    frames = [
        {
            "t": round(float(history.time_kyr[i])), "obl": round(float(history.obliquity[i]), 2),
            "e": round(float(history.eccentricity[i]), 4), "lsp": round(float(history.ls_perihelion[i]), 1),
            "s": base64.b64encode(encode_state(z[i], cyc[i]).tobytes()).decode("ascii"),
            "s273": base64.b64encode(encode_state(z[i], cyc273[i]).tobytes()).decode("ascii"),
        }
        for i in idx
    ]
    summary = {k: [round(float(v), 4) for v in rows[k]] for k in rows}
    args.web.parent.mkdir(parents=True, exist_ok=True)
    args.web.write_text(json.dumps({
        "source": "Laskar et al. 2004 (La2004), IMCCE; model grid interpolated in obliquity and perihelion",
        "frame_kyr": step * every, "mars_years_per_frame": per_step * every, "lat": [float(x) for x in lat],
        "frames": frames, "summary": summary, "bands": band_rows,
    }, separators=(",", ":")))
    (res / "freeze_thaw_bands.json").write_text(json.dumps(band_rows, indent=1))
    print(json.dumps(band_rows, indent=1))
    print(out_csv, args.web, f"{len(frames)} frames", f"{args.web.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
