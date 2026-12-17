"""Ice-table grid for the band-edge test, with the model's surface and one fitted to THEMIS nights.

Runs Mars-Liquid-Water-Climatology's ``scripts/run_freeze_thaw.py`` (branch with the THEMIS audit,
``data/results/site_ti_from_nights.csv``) over 20–66°N for two surfaces side by side:

* ``nominal``: thermal inertia 250, albedo 0.25 (the grid the story uses);
* ``nightfit``: the median inertia that makes this model match THEMIS night temperatures at the brain terrain
  sites (about 0.63 of the THEMIS mosaic's; climate repository docs/SITES.md, "Audit of the THEMIS
  comparison"), same albedo.

Writes ``story/data/ice_edge_grid.npz`` (about 3 minutes with 4 workers), which ``story/make_ice.py`` reads.

    python story/run_edge_grid.py --climate ../Mars-Liquid-Water-Climatology [--workers 4]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "story" / "data" / "ice_edge_grid.npz"
OBLIQUITIES = ("25.19", "27.5", "30", "32.5", "35", "37.5")
ALBEDO = 0.25


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--climate", type=Path, default=ROOT.parent / "Mars-Liquid-Water-Climatology"
    )
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    fits = args.climate / "data" / "results" / "site_ti_from_nights.csv"
    script = args.climate / "scripts" / "run_freeze_thaw.py"
    if not fits.exists() or not script.exists():
        raise SystemExit(
            f"{args.climate} lacks {fits.name} or {script.name}: check out the THEMIS-audit branch"
        )
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    ti = float(pd.read_csv(fits)["ti_this_model"].median())
    commit = subprocess.run(
        ["git", "-C", str(args.climate), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    sys.path[:0] = [str(args.climate / "scripts"), str(args.climate / "src")]
    import run_freeze_thaw as rft

    rft.SURFACES["nightfit"] = (ti, ALBEDO)
    sys.argv = [
        "run_freeze_thaw",
        "--out",
        str(OUT),
        "--surfaces",
        "nominal",
        "nightfit",
        "--lat-min",
        "20",
        "--lat-max",
        "66",
        "--obliquities",
        *OBLIQUITIES,
        "--workers",
        str(args.workers),
    ]
    rft.main()
    with np.load(OUT) as g:
        data = dict(g)
    np.savez_compressed(
        OUT,
        **data,
        climate_commit=np.array(commit),
        nightfit_source=np.array(fits.name),
    )
    print(f"wrote {OUT}: nightfit inertia {ti:g}, climate {commit[:7]}")


if __name__ == "__main__":
    main()
