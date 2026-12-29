"""Does the measured wavelength depend on the pixel scale? Bin 0.25 m windows and measure again.

Cell spacing correlates with the image's pixel scale (Spearman rho = 0.40): images binned to 0.5 m
give longer wavelengths. That could be the ground (binned images are taken elsewhere, or at other
seasons) or the measurement. This script settles it on the same ground: it reads every window of
every 0.25 m image in ``cellsize/results/windows.csv`` again, averages it into 2 x 2 and 4 x 4
blocks (0.5 and 1 m pixels, ``measure.bin_patch``) and measures each version. Writes
``cellsize/results/resolution.csv`` and ``cellsize/results/resolution.json``.

Usage::

    python cellsize/resolution.py --workers 4
    python cellsize/resolution.py --summary-only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jp2_stream as js
from cellsize import measure
from cellsize.survey import _retry, rdr_url

OUT = ROOT / "cellsize" / "results"
FACTORS = (1, 2, 4)
COLUMNS = ["id", "window", "region", "native_m"] + [
    f"{k}_{f}" for f in FACTORS for k in ("wavelength_m", "significance")
]


def measure_windows(obs: str, wins: list[dict], region: str) -> list[dict]:
    import glymur

    url = rdr_url(obs, ".JP2")
    layout = _retry(lambda: js.read_header(url))
    regions = [
        (
            int(w["row0"]),
            int(w["col0"]),
            int(w["row0"]) + int(w["size_px"]),
            int(w["col0"]) + int(w["size_px"]),
        )
        for w in wins
    ]
    stream = _retry(
        lambda: js.build_region_codestream(
            layout, regions, js.http_fetcher(url), max_gap=4096
        )
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{obs}.j2k"
        path.write_bytes(stream)
        jp = glymur.Jp2k(str(path))
        for w, (r0, c0, r1, c1) in zip(wins, regions, strict=True):
            data = jp[r0:r1, c0:c1].astype(np.float64)
            row: dict[str, object] = {
                "id": obs,
                "window": int(w["window"]),
                "region": region,
                "native_m": 0.25,
            }
            for f in FACTORS:
                r = measure.measure_wavelength(measure.bin_patch(data, f), 0.25 * f)
                row[f"wavelength_m_{f}"] = (
                    round(r.wavelength_m, 3) if r.significant else ""
                )
                row[f"significance_{f}"] = round(r.significance, 2)
            rows.append(row)
    return rows


def paired(rows: list[dict], f: int) -> dict[str, float | int]:
    """Median ratio of the binned to the native wavelength over windows significant at both."""
    r = np.array(
        [
            float(x[f"wavelength_m_{f}"]) / float(x["wavelength_m_1"])
            for x in rows
            if x["wavelength_m_1"] != "" and x[f"wavelength_m_{f}"] != ""
        ]
    )
    if not len(r):
        return {"n": 0}
    lo, hi = np.percentile(r, [16, 84])
    return {
        "n": len(r),
        "median_ratio": float(np.median(r)),
        "p16": float(lo),
        "p84": float(hi),
    }


def summarise(rows: list[dict]) -> dict[str, object]:
    out: dict[str, object] = {
        "windows": len(rows),
        "images": len({x["id"] for x in rows}),
    }
    for f in FACTORS[1:]:
        out[f"binned_{0.25 * f:g}m"] = paired(rows, f)
        out[f"lost_at_{0.25 * f:g}m"] = sum(
            1
            for x in rows
            if x["wavelength_m_1"] != "" and x[f"wavelength_m_{f}"] == ""
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--workers", type=int, default=4, help="images in parallel (1-16)")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    if not 1 <= a.workers <= 16:
        ap.error("--workers must be 1 to 16")
    out_csv = OUT / "resolution.csv"
    done: list[dict] = []
    if out_csv.exists():
        with out_csv.open(newline="") as fh:
            done = list(csv.DictReader(fh))
    if not a.summary_only:
        import pandas as pd

        win = pd.read_csv(OUT / "windows.csv")
        img = pd.read_csv(OUT / "images.csv").set_index("id")
        win = win[(win["pixel_m"] == 0.25) & (win["valid_frac"] >= 0.99)]
        seen = {x["id"] for x in done}
        todo = [
            (obs, g.to_dict("records"), str(img.loc[obs, "region"]))
            for obs, g in win.groupby("id")
            if obs not in seen
        ]
        print(f"{len(todo)} images to read", flush=True)
        new = not out_csv.exists()
        with out_csv.open("a", newline="") as fh, ThreadPoolExecutor(a.workers) as pool:
            wr = csv.DictWriter(fh, COLUMNS)
            if new:
                wr.writeheader()
            futs = {pool.submit(measure_windows, *t): t[0] for t in todo}
            for k, fut in enumerate(as_completed(futs)):
                try:
                    rows = fut.result()
                except Exception as e:  # noqa: BLE001 - one bad image must not stop the rest
                    print(f"{futs[fut]}: {e}", flush=True)
                    continue
                wr.writerows(rows)
                fh.flush()
                done.extend({c: str(v) for c, v in r.items()} for r in rows)
                print(f"{k + 1}/{len(todo)} {futs[fut]}", flush=True)
    s = summarise(done)
    (OUT / "resolution.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
