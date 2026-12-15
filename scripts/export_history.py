"""Follow the model through the last 20 Myr of Mars orbital history (Laskar et al. 2004).

Writes:
  climate/results/freeze_thaw_history.csv  time spent with shallow ice and 250 K crossings, by latitude
  web/public/data/history.json             frames for the explorer's timeline (every --frame-kyr)

Usage: python scripts/export_history.py [--laskar PATH] [--frame-kyr 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.history import (  # noqa: E402
    LASKAR_URL,
    field_at,
    load_laskar,
    mars_years_per_step,
    perihelion_weight,
    time_fraction,
)

ICE_DEPTH_M = 1.0
NO_ICE_DEPTH_M = 10.0
MIN_CYCLES_PER_YEAR = 0.5
WINDOWS_MYR = (5, 20)


def segments(lat: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    out: list[list[float]] = []
    start = None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        if start is not None and (not on or i == mask.size - 1):
            end = i if on else i - 1
            out.append([float(lat[start]), float(lat[end])])
            start = None
    return out


def fetch_laskar(dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(LASKAR_URL, timeout=120) as resp, open(dest, "wb") as fh:
            fh.write(resp.read())
    return dest


def states(history, obl_axis, z_grid, cyc_grid) -> tuple[np.ndarray, np.ndarray]:
    """Per time step and latitude: ice-table depth (m) and 250 K crossings per year at 2 cm."""
    w = perihelion_weight(history.ls_perihelion, history.eccentricity)
    z = np.array([field_at(z_grid, obl_axis, o, wi) for o, wi in zip(history.obliquity, w, strict=True)])
    c = np.array([field_at(cyc_grid, obl_axis, o, wi) for o, wi in zip(history.obliquity, w, strict=True)])
    return z, c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--laskar", type=Path, default=Path("climate/data/INSOLN.LA2004.MARS.ASC"))
    ap.add_argument("--frame-kyr", type=int, default=5)
    ap.add_argument("--web", type=Path, default=Path("web/public/data/history.json"))
    args = ap.parse_args()

    res = Path("climate/results")
    history = load_laskar(fetch_laskar(args.laskar)).since(max(WINDOWS_MYR))
    with np.load(res / "freeze_thaw_grid.npz") as g, np.load(res / "freeze_thaw_buried_0p02m.npz") as b:
        lat, obl = g["lat"], g["obliquity"]
        if not np.allclose(g["ls_perihelion"], [251.0, 71.0]):
            raise ValueError("grid must hold perihelion cases Ls 251 and Ls 71, in that order")
        z_grid = np.nan_to_num(g["z_ice"], nan=NO_ICE_DEPTH_M)
        cyc_grid = b["cycles"][:, :, list(b["thresholds"]).index(250.0)]
    z, cyc = states(history, obl, z_grid, cyc_grid)
    ice = z <= ICE_DEPTH_M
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
            "ice": segments(lat, ice[i]), "brine": segments(lat, warm[i]),
        }
        for i in idx
    ]
    summary = {k: [round(float(v), 4) for v in rows[k]] for k in rows}
    args.web.parent.mkdir(parents=True, exist_ok=True)
    args.web.write_text(json.dumps({
        "source": "Laskar et al. 2004 (La2004), IMCCE; model grid interpolated in obliquity and perihelion",
        "frame_kyr": step * every, "mars_years_per_frame": per_step * every, "lat": [float(x) for x in lat],
        "frames": frames, "summary": summary,
    }, separators=(",", ":")))
    print(out_csv, args.web, f"{len(frames)} frames", f"{args.web.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
