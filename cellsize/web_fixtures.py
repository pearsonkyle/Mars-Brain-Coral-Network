"""Reference numbers for the website's port of the estimator (site/src/cells/measure.ts).

Writes site/src/cells/fixtures.json: three patches and what brainterrain.cells measures on them.

* a synthetic labyrinth (128 px at 0.5 m, 9 m ridges),
* a real HiRISE brain coral window (the central 256 px of a survey thumbnail at 0.5 m),
* a real HiRISE DTM patch inside brain coral (128 posts at 1 m, ESP_028531_2205), with its relief.

The patches are stored as integers (image DN; DTM heights in millimetres) and the Python numbers are
measured on exactly those integers, so the two codes see the same input.

    python cellsize/web_fixtures.py --dtm-dir /tmp/dtm
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

from brainterrain import cells

OUT = ROOT / "site" / "src" / "cells" / "fixtures.json"
EXAMPLES = ROOT / "site" / "public" / "data" / "cellsize"
# Survey windows the page offers to measure (256 m at 0.5 m), chosen near their image median and reading the
# same at 0.5 m as at the survey's 0.25 m (ESP_042778_2225 w4 does not: it holds 10 m and 20 m scales):
# fine and middling Mensae cells, fine Arcadia
# cells, and the window over a DTM site.
EXAMPLE_IMAGES = (
    "ESP_042778_2225_w5",
    "ESP_044044_2160_w3",
    "ESP_045937_2190_w1",
    "ESP_016287_2205_w0",
)
# DTM sites with low and high relief: the first inside window of each in cellsize/results/dtm_windows.csv.
EXAMPLE_DTMS = ("ESP_035862_2195", "ESP_046707_2220")
THUMB = ROOT / "cellsize" / "results" / "thumbs" / "ESP_016287_2205_w0.jpg"
DTM_NAME = "DTEEC_028531_2205_016782_2205_A01.IMG"
DTM_WINDOW = (
    14208 + 64,
    6016 + 64,
)  # inside window of cellsize/results/dtm_windows.csv, centre 128 posts


def labyrinth(n: int, pixel_m: float, lam_m: float, seed: int = 3) -> np.ndarray:
    """Band-limited random field thresholded into ridges: a labyrinth with spacing near lam_m."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n, pixel_m)
    kr = np.hypot(*np.meshgrid(k, k, indexing="ij"))
    spec = np.exp(-(((kr - 1 / lam_m) * lam_m / 0.12) ** 2)) * np.fft.fft2(
        rng.normal(size=(n, n))
    )
    f = np.fft.ifft2(spec).real
    return np.round(128 + 60 * np.tanh(f / f.std())).astype(np.uint8)


def result_dict(r: cells.WavelengthResult) -> dict[str, float | bool]:
    return {
        "wavelengthM": r.wavelength_m,
        "excessWavelengthM": r.excess_wavelength_m,
        "peakK": r.peak_k,
        "peakRatio": r.peak_ratio,
        "significance": r.significance,
        "widthRel": r.width_rel,
        "anisotropy": r.anisotropy,
        "orientationDeg": r.orientation_deg,
        "significant": r.significant,
    }


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def write_examples(dtm_dir: Path) -> None:
    """Example windows for the page: survey thumbnails (JPEG) and DTM patches (int16 millimetres)."""
    import pandas as pd
    from dtm_roughness import CATALOG, read_dtm
    from PIL import Image

    EXAMPLES.mkdir(parents=True, exist_ok=True)
    index: dict[str, list[dict[str, object]]] = {"images": [], "dtms": []}
    win = pd.read_csv(ROOT / "cellsize" / "results" / "windows.csv")
    for name in EXAMPLE_IMAGES:
        src = ROOT / "cellsize" / "results" / "thumbs" / f"{name}.jpg"
        with Image.open(src) as im:
            im.convert("L").save(EXAMPLES / f"{name}.jpg", quality=90)
        scene, w = name.rsplit("_w", 1)
        row = win[(win["id"] == scene) & (win["window"] == int(w))].iloc[0]
        index["images"].append(
            {
                "file": f"{name}.jpg",
                "scene": scene,
                "pixel_m": 0.5,
                "survey_wavelength_m": round(float(row.wavelength_m), 2),
                "survey_pixel_m": float(row.pixel_m),
                "lat": float(row.lat),
                "lon": float(row.lon),
            }
        )
    dw = pd.read_csv(ROOT / "cellsize" / "results" / "dtm_windows.csv")
    cat = json.loads(CATALOG.read_text())
    for site in EXAMPLE_DTMS:
        r = dw[
            (dw["site"] == site) & (dw["where"] == "inside") & dw["dtm_significant"]
        ].iloc[0]
        dem_name = next(e["dem"] for e in cat if e["scene"] == r.scene).rsplit("/", 1)[
            1
        ]
        dem, dp = read_dtm(dtm_dir / dem_name)
        z = np.asarray(
            dem[int(r.row0) : int(r.row0) + 256, int(r.col0) : int(r.col0) + 256],
            dtype=np.float64,
        )
        zmm = np.round((z - z.min()) * 1000).astype("<i2")
        (EXAMPLES / f"{site}_dtm.bin").write_bytes(zmm.tobytes())
        index["dtms"].append(
            {
                "file": f"{site}_dtm.bin",
                "scene": site,
                "dtm": dem_name,
                "n": 256,
                "pixel_m": float(dp.scale),
                "survey_wavelength_m": float(r.dtm_wavelength_m),
                "survey_relief_m": float(r.relief_m),
                "lat": float(r.lat),
                "lon": float(r.lon),
            }
        )
    (EXAMPLES / "examples.json").write_text(json.dumps(index, indent=1))
    print(
        f"wrote {len(index['images'])} image and {len(index['dtms'])} DTM examples to {EXAMPLES}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--dtm-dir",
        type=Path,
        required=True,
        help="folder holding the DTEEC .IMG files",
    )
    args = ap.parse_args()
    dtm_path = args.dtm_dir / DTM_NAME
    if not dtm_path.exists():
        sys.exit(f"{dtm_path} not found: fetch it with story/dtm_roughness.py first")
    if not THUMB.exists():
        sys.exit(f"{THUMB} not found: run cellsize/survey.py with --thumbs first")
    from dtm_roughness import read_dtm
    from PIL import Image

    cases = []
    lab = labyrinth(128, 0.5, 9.0)
    cases.append(("labyrinth", "uint8", lab, 0.5, {}))

    with Image.open(THUMB) as im:
        thumb = np.asarray(im.convert("L"), dtype=np.uint8)
    c = thumb.shape[0] // 2
    img = thumb[c - 128 : c + 128, c - 128 : c + 128]
    cases.append(("hirise_image", "uint8", img, 0.5, {}))

    dem, dp = read_dtm(dtm_path)
    r, cc = DTM_WINDOW
    z = np.asarray(dem[r - 64 : r + 64, cc - 64 : cc + 64], dtype=np.float64)
    if (z < -1e30).any():
        sys.exit("DTM patch holds no-data")
    zmm = np.round((z - z.min()) * 1000).astype(np.int16)
    cases.append(("hirise_dtm", "int16mm", zmm, float(dp.scale), {"lamMin": 4.0}))

    write_examples(args.dtm_dir)
    out = []
    for name, dtype, a, px, opts in cases:
        vals = a.astype(np.float64) / (1000.0 if dtype == "int16mm" else 1.0)
        res = cells.measure_wavelength(vals, px, lam_min=opts.get("lamMin", 2.0))
        k, p, counts = cells.radial_spectrum(vals, px)
        entry = {
            "name": name,
            "dtype": dtype,
            "n": int(a.shape[0]),
            "pixelM": px,
            "options": opts,
            "data": b64(a.astype("<i2") if dtype == "int16mm" else a),
            "expected": result_dict(res),
            "spectrum": {"k": k.tolist(), "p": p.tolist(), "counts": counts.tolist()},
        }
        if dtype == "int16mm" and np.isfinite(res.wavelength_m):
            rel = cells.ring_relief(vals, px, res.wavelength_m)
            entry["relief"] = {
                "rmsM": rel.rms_m,
                "reliefM": rel.relief_m,
                "p95p5M": rel.p95_p5_m,
            }
        out.append(entry)
        print(name, json.dumps(entry["expected"]), entry.get("relief", ""))
    OUT.write_text(json.dumps({"source": "cellsize/web_fixtures.py", "cases": out}))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
