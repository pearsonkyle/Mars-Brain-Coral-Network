"""Junctions of brain coral's troughs and ridges in HiRISE DTMs: crack net (Y, T) or labyrinth (ends)?

For every window of cellsize/results/dtm_windows.csv (inside brain coral, with a ring; and the ground
beside it at the site's wavelength) the heights are read again from the DTM and passed to
``brainterrain.junctions.network`` for the troughs and the ridges. The same is done for three synthetic
references at the window's size and wavelength: a jittered hexagonal crack net, a brick crack net, a
labyrinth and red noise with no pattern. Writes cellsize/results/junctions.csv and junctions_summary.json.

    python cellsize/junctions.py --dtm-dir /tmp/dtm
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))
sys.path.insert(0, str(ROOT / "tests"))

from brainterrain import junctions as jn
from dtm_roughness import CATALOG, read_dtm

OUT = ROOT / "cellsize" / "results"
WIN_M = 256.0
COLS = ("junctions", "three_way", "y_like", "t_like", "ends", "area_px")


def row(r: jn.NetworkResult) -> dict[str, float]:
    d: dict[str, float] = {k: getattr(r, k) for k in COLS}
    d.update(
        y_share=r.y_share,
        t_share=r.t_share,
        ends_per_junction=r.ends_per_junction,
        junctions_per_cell=r.junctions_per_cell,
    )
    return d


def references(lam: float, seeds: range) -> list[dict[str, object]]:
    """The test suite's synthetic nets at 1 m pixels and this wavelength."""
    import test_junctions as tj

    out: list[dict[str, object]] = []
    for seed in seeds:
        nets = {
            "hexagonal crack net": tj.voronoi_troughs(256, lam * 1.07, 0.25, seed),
            "brick crack net": tj.brick_troughs(256, lam),
            "labyrinth": tj.labyrinth(256, lam, seed),
            "red noise, no pattern (k^-3)": tj.red_noise(256, 3.0, seed),
        }
        for name, z in nets.items():
            for which in ("trough", "ridge"):
                out.append(
                    {
                        "set": name,
                        "seed": seed,
                        "which": which,
                        **row(jn.network(z, 1.0, lam, which)),
                    }
                )
    return out


def pooled(t: pd.DataFrame) -> dict[str, float]:
    """Totals over windows (ratios of sums, so empty windows weigh nothing) and the per-window median density."""
    s = t[list(COLS)].sum()
    return {
        "windows": len(t),
        "junctions": int(s.junctions),
        "y_share": round(float(s.y_like / s.three_way), 3) if s.three_way else None,
        "t_share": round(float(s.t_like / s.three_way), 3) if s.three_way else None,
        "ends_per_junction": round(float(s.ends / s.junctions), 2)
        if s.junctions
        else None,
        "junctions_per_cell_median": round(float(t["junctions_per_cell"].median()), 3),
        "junctions_per_cell_p10": round(
            float(t["junctions_per_cell"].quantile(0.1)), 3
        ),
        "junctions_per_cell_p90": round(
            float(t["junctions_per_cell"].quantile(0.9)), 3
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--dtm-dir", type=Path, required=True, help="folder with the DTMs (.IMG)"
    )
    args = ap.parse_args()
    if not args.dtm_dir.is_dir():
        ap.error(f"{args.dtm_dir} is not a folder")
    win = pd.read_csv(OUT / "dtm_windows.csv")
    dem_of = {
        e["scene"]: e["dem"].rsplit("/", 1)[1] for e in json.loads(CATALOG.read_text())
    }
    ins = win[(win["where"] == "inside") & win["dtm_significant"]]
    site_lam = ins.groupby("site")["dtm_wavelength_m"].median()
    rows, skipped = [], []
    for scene, g in win.groupby("scene"):
        dem, dp = read_dtm(args.dtm_dir / dem_of[scene])
        size = round(WIN_M / dp.scale)
        for r in g.itertuples():
            inside = r.where == "inside"
            if inside and not r.dtm_significant:
                continue
            lam = (
                float(r.dtm_wavelength_m)
                if inside
                else float(site_lam.get(r.site, math.nan))
            )
            if not math.isfinite(lam):
                continue
            z = np.asarray(
                dem[r.row0 : r.row0 + size, r.col0 : r.col0 + size], dtype=np.float64
            )
            if (
                lam < 6 * dp.scale
            ):  # under 6 posts a wavelength: no line to follow (the 2 m DTMs' finest cells)
                skipped.append(
                    {
                        "site": r.site,
                        "where": r.where,
                        "row0": r.row0,
                        "col0": r.col0,
                        "reason": f"{lam:.1f} m under 6 posts of {dp.scale:.2f} m",
                    }
                )
                continue
            for which in ("trough", "ridge"):
                res = jn.network(z, dp.scale, lam, which)
                rows.append(
                    {
                        "site": r.site,
                        "where": r.where,
                        "row0": r.row0,
                        "col0": r.col0,
                        "wavelength_m": lam,
                        "which": which,
                        **row(res),
                    }
                )
        del dem
        print(scene, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "junctions.csv", index=False)
    ref = pd.DataFrame(references(float(ins["dtm_wavelength_m"].median()), range(1, 4)))
    ref.to_csv(OUT / "junctions_references.csv", index=False)
    summary: dict[str, object] = {
        "source": "cellsize/junctions.py on cellsize/results/dtm_windows.csv",
        "skipped": skipped,
        "measured": {},
        "references": {},
    }
    for (where, which), g in t.groupby(["where", "which"]):
        summary["measured"][f"{where}_{which}"] = pooled(g)  # type: ignore[index]
    per_site = (
        t[(t["where"] == "inside") & (t["which"] == "trough")]
        .groupby("site")
        .apply(lambda g: pooled(g), include_groups=False)
        .to_dict()
    )
    summary["per_site_inside_trough"] = per_site
    # Do cleaner patterns (a stronger ring in the DTM) look more like a crack net or more like a labyrinth?
    ring = win[["site", "where", "row0", "col0", "dtm_peak_ratio"]]
    tr = t[(t["where"] == "inside") & (t["which"] == "trough")].merge(
        ring, on=["site", "where", "row0", "col0"]
    )
    tr["ring"] = pd.qcut(tr["dtm_peak_ratio"], 3, labels=["weak", "middle", "strong"])
    summary["inside_trough_by_ring_strength"] = {
        str(k): {
            "peak_ratio_median": round(float(g["dtm_peak_ratio"].median()), 2),
            **pooled(g),
        }
        for k, g in tr.groupby("ring", observed=True)
    }
    for (name, which), g in ref.groupby(["set", "which"]):
        summary["references"][f"{name}_{which}"] = pooled(g)  # type: ignore[index]
    (OUT / "junctions_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("measured", "references")}, indent=1))


if __name__ == "__main__":
    main()
