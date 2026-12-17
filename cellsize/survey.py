"""Measure the brain coral wavelength in every confirmed image at full HiRISE resolution.

For each image people confirmed as brain coral (status ``vetted_yes`` in the site's
``results.json``) this script

1. reads the RDR label for the map scale and the viewing geometry,
2. picks up to ``--windows`` squares of classifier tiles that are all brain coral and cover
   256 m (``cellsize/windows.py``): 2 x 2 tiles, 1024 x 1024 pixels, at 0.25 m/px; one tile,
   512 x 512 pixels, at 0.5 m/px,
3. downloads only the JPEG 2000 packets those windows need (``jp2_stream.build_region_codestream``,
   about 3 MB a window), decodes them at full resolution with OpenJPEG, and
4. measures each window's dominant wavelength (``cellsize/measure.py``) and, as a second
   estimate, the autocorrelation wavelength.

It writes one row per window to ``cellsize/results/windows.csv`` and a small JPEG of each window
to ``cellsize/results/thumbs/`` (for checking by eye; not committed). Resumable: images already
in the CSV are skipped.

Usage::

    python cellsize/survey.py --workers 4
    python cellsize/survey.py --ids ESP_016287_2205 --windows 4

Needs glymur (OpenJPEG 2.3 or newer) and Pillow, and network access to hirise-pds.lpl.arizona.edu.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jp2_stream as js
from cellsize import measure, windows

PDS = "https://hirise-pds.lpl.arizona.edu/PDS/RDR"
RESULTS = ROOT / "site" / "public" / "data" / "results.json"
MASKS = ROOT / "site" / "public" / "data" / "masks"
OUT = ROOT / "cellsize" / "results"
WINDOW_M = 256.0
OUTSIDE_TILES = 8  # --where outside: windows within 8 tiles (1 km) of a brain coral tile  # every window covers the same ground, whatever the pixel scale
COLUMNS = [
    "id",
    "window",
    "tile_row",
    "tile_col",
    "row0",
    "col0",
    "size_px",
    "pixel_m",
    "lat",
    "lon",
    "incidence_deg",
    "sub_solar_azimuth_deg",
    "north_azimuth_deg",
    "solar_longitude_deg",
    "valid_frac",
    "wavelength_m",
    "excess_wavelength_m",
    "peak_ratio",
    "significance",
    "width_rel",
    "anisotropy",
    "orientation_deg",
    "significant",
    "acf_wavelength_m",
    "dn_std",
]
LABEL_KEYS = {
    "MAP_SCALE": "pixel_m",
    "INCIDENCE_ANGLE": "incidence_deg",
    "SUB_SOLAR_AZIMUTH": "sub_solar_azimuth_deg",
    "NORTH_AZIMUTH": "north_azimuth_deg",
    "SOLAR_LONGITUDE": "solar_longitude_deg",
}
_write_lock = threading.Lock()


def rdr_url(obs_id: str, ext: str) -> str:
    """URL of a HiRISE RED RDR product (``.JP2`` or ``.LBL``)."""
    m = re.fullmatch(r"(PSP|ESP)_(\d{6})_(\d{4})", obs_id)
    if not m:
        raise ValueError(f"not a HiRISE observation id: {obs_id!r}")
    orbit = int(m.group(2))
    lo = orbit // 100 * 100
    return f"{PDS}/{m.group(1)}/ORB_{lo:06d}_{lo + 99:06d}/{obs_id}/{obs_id}_RED{ext}"


def parse_label(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, name in LABEL_KEYS.items():
        m = re.search(rf"^\s*{key}\s*=\s*([-+0-9.Ee]+)", text, re.MULTILINE)
        if m:
            out[name] = float(m.group(1))
    if "pixel_m" not in out:
        raise ValueError("label has no MAP_SCALE")
    return out


def _get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return resp.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _retry(fn, retries: int = 4):  # type: ignore[no-untyped-def]
    for attempt in range(retries):
        try:
            return fn()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def confirmed_images(status: str = "vetted_yes") -> list[dict[str, object]]:
    """Images people gave ``status`` on the results map (vetted_yes: confirmed brain coral)."""
    with RESULTS.open() as f:
        data = json.load(f)
    cols = data["columns"]
    yes = data["statuses"].index(status)
    return [
        {"id": cols["id"][i], "lat": cols["lat"][i], "lon": cols["lon"][i]}
        for i, s in enumerate(cols["status"])
        if s == yes
    ]


def measure_image(
    img: dict[str, object], n_windows: int, thumbs: Path | None, where: str = "inside"
) -> tuple[list[dict], str]:
    """Rows for one image, and a note when it is skipped."""
    import glymur
    from PIL import Image

    obs = str(img["id"])
    mask_path = MASKS / f"{obs}.png"
    if not mask_path.exists():
        return [], "no classifier mask"
    mask = np.array(Image.open(mask_path))
    label = parse_label(_get(rdr_url(obs, ".LBL")).decode("latin-1"))
    url = rdr_url(obs, ".JP2")
    layout = _retry(lambda: js.read_header(url))
    rw, rh = layout.reduced_size(2)
    if mask.shape != (rh // 128, rw // 128):
        return [], f"mask {mask.shape} does not match image {(rh // 128, rw // 128)}"
    block = round(WINDOW_M / (windows.TILE_FULL_PX * label["pixel_m"]))
    if (
        block < 1
        or abs(block * windows.TILE_FULL_PX * label["pixel_m"] - WINDOW_M) > 1e-6
    ):
        return (
            [],
            f"pixel scale {label['pixel_m']} m does not tile {WINDOW_M:.0f} m windows",
        )
    cand = (
        windows.candidate_blocks(mask, block)
        if where == "inside"
        else windows.outside_blocks(mask, block, max_dist=OUTSIDE_TILES)
    )
    blocks = windows.spread(cand, n_windows, block, seed=0)
    if not blocks:
        what = "brain coral" if where == "inside" else "clear ground beside brain coral"
        return [], f"no {block}x{block} block of {what} tiles in the mask"
    regions = [windows.full_res_region(b, block) for b in blocks]
    h, w = layout.height - layout.y0, layout.width - layout.x0
    keep = [(b, r) for b, r in zip(blocks, regions) if r[2] <= h and r[3] <= w]
    if not keep:
        return [], "windows fall outside the image"
    stream = _retry(
        lambda: js.build_region_codestream(
            layout, [r for _, r in keep], js.http_fetcher(url), max_gap=4096
        )
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{obs}.j2k"
        path.write_bytes(stream)
        jp = glymur.Jp2k(str(path))
        for k, ((tr, tc), (r0, c0, r1, c1)) in enumerate(keep):
            patch = jp[r0:r1, c0:c1]
            valid = patch > 0
            vf = float(valid.mean())
            row: dict[str, object] = {
                "id": obs,
                "window": k,
                "tile_row": tr,
                "tile_col": tc,
                "row0": r0,
                "col0": c0,
                "size_px": r1 - r0,
                "lat": img["lat"],
                "lon": img["lon"],
                "valid_frac": round(vf, 4),
                **label,
            }
            if vf < 0.99:
                row.update({"significant": False})
                rows.append(row)
                continue
            data = patch.astype(np.float64)
            res = measure.measure_wavelength(data, label["pixel_m"])
            row.update(
                {
                    "wavelength_m": round(res.wavelength_m, 3),
                    "excess_wavelength_m": round(res.excess_wavelength_m, 3),
                    "peak_ratio": round(res.peak_ratio, 3),
                    "significance": round(res.significance, 2),
                    "width_rel": round(res.width_rel, 3),
                    "anisotropy": round(res.anisotropy, 3),
                    "orientation_deg": round(res.orientation_deg, 1),
                    "significant": res.significant,
                    "acf_wavelength_m": round(
                        measure.autocorrelation_wavelength(data, label["pixel_m"]), 3
                    ),
                    "dn_std": round(float(data.std()), 2),
                }
            )
            rows.append(row)
            if thumbs is not None:
                lo, hi = np.percentile(data, [1, 99])
                small = np.clip((data - lo) / max(hi - lo, 1) * 255, 0, 255).astype(
                    np.uint8
                )
                Image.fromarray(small).resize((512, 512), Image.LANCZOS).save(
                    thumbs / f"{obs}_w{k}.jpg", quality=88
                )
    return rows, ""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--windows", type=int, default=8, help="windows per image (1-32)")
    ap.add_argument("--workers", type=int, default=4, help="images in parallel (1-16)")
    ap.add_argument(
        "--ids", help="comma-separated observation ids (default: every confirmed image)"
    )
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument(
        "--status",
        choices=["vetted_yes", "vetted_no", "vetted_maybe"],
        default="vetted_yes",
        help="which vetted images (vetted_no: look-alikes people rejected, a control)",
    )
    ap.add_argument(
        "--where",
        choices=["inside", "outside"],
        default="inside",
        help="windows in the classifier mask, or on clear ground within 1 km of it (a control)",
    )
    ap.add_argument("--no-thumbs", action="store_true")
    args = ap.parse_args()
    if not 1 <= args.windows <= 32:
        ap.error("--windows must be between 1 and 32")
    if not 1 <= args.workers <= 16:
        ap.error("--workers must be between 1 and 16")

    images = confirmed_images(args.status)
    if args.ids:
        wanted = {s.strip() for s in args.ids.split(",") if s.strip()}
        bad = [s for s in wanted if not re.fullmatch(r"(PSP|ESP)_\d{6}_\d{4}", s)]
        if bad:
            ap.error(f"not HiRISE observation ids: {', '.join(sorted(bad))}")
        images = [i for i in images if i["id"] in wanted]
    args.out.mkdir(parents=True, exist_ok=True)
    thumbs = None if args.no_thumbs else args.out / "thumbs"
    if thumbs is not None:
        thumbs.mkdir(exist_ok=True)
    csv_path = args.out / "windows.csv"
    skip_path = args.out / "skipped.csv"
    done: set[str] = set()
    for p in (csv_path, skip_path):
        if p.exists():
            with p.open() as f:
                done |= {r["id"] for r in csv.DictReader(f)}
    todo = [i for i in images if i["id"] not in done]
    print(
        f"{len(images)} {args.status} images ({args.where}), {len(todo)} to measure",
        flush=True,
    )

    new_csv = not csv_path.exists()
    new_skip = not skip_path.exists()
    with csv_path.open("a", newline="") as fc, skip_path.open("a", newline="") as fs:
        wc = csv.DictWriter(fc, COLUMNS)
        ws = csv.DictWriter(fs, ["id", "reason"])
        if new_csv:
            wc.writeheader()
        if new_skip:
            ws.writeheader()
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {
                pool.submit(measure_image, img, args.windows, thumbs, args.where): img
                for img in todo
            }
            for n, fut in enumerate(as_completed(futures), 1):
                obs = futures[fut]["id"]
                try:
                    rows, note = fut.result()
                except Exception as e:  # noqa: BLE001 - one bad image must not stop the survey
                    rows, note = [], f"error: {type(e).__name__}: {e}"
                with _write_lock:
                    if rows:
                        wc.writerows(rows)
                        fc.flush()
                        lam = [r["wavelength_m"] for r in rows if r.get("significant")]
                        med = f"{np.median(lam):.1f} m" if lam else "no ring"
                        print(
                            f"[{n}/{len(todo)}] {obs}: {len(rows)} windows, {len(lam)} with a ring, {med}",
                            flush=True,
                        )
                    else:
                        ws.writerow({"id": obs, "reason": note})
                        fs.flush()
                        print(f"[{n}/{len(todo)}] {obs}: skipped ({note})", flush=True)


if __name__ == "__main__":
    main()
