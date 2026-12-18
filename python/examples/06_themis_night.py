"""THEMIS at night over a HiRISE image: brightness temperature under brain coral against the rest of the image.

Finds THEMIS projected brightness temperature images (IRPBT, band 9, 100 m) taken with the sun at least 5 deg
below the horizon through the PDS Geosciences ODE search, reads only the rows over the HiRISE footprint, puts
each THEMIS pixel on a classifier tile (brainterrain.pds), and compares tiles marked brain coral with the rest.
The thermal thread's full version, with moved masks and every vetted site, is Mars-Liquid-Water-Climatology
scripts/themis_seasons.py (PR 3). IRPBT values are already brightness temperatures; the band radiance is shown
to connect them with radiance products (brainterrain.radiance, ported from ESL).

    python python/examples/05_hirise_classify.py ESP_016287_2205 --save /tmp/mask.npz
    python python/examples/06_themis_night.py ESP_016287_2205 --mask /tmp/mask.npz --max-images 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import pds, radiance

ODE = (
    "https://oderest.rsl.wustl.edu/live2/?query=product&results=m&output=JSON&target=mars&ihid=ODY"
    "&iid=THEMIS&pt=IRPBT2&limit=1000"
)
HIRISE = "https://hirise-pds.lpl.arizona.edu/PDS/RDR"
TILE_PX = 512  # full-resolution HiRISE pixels per classifier tile (128 px at rlevel 2)
NIGHT_INCIDENCE = 95.0


def get(url: str, headers: dict[str, str] | None = None) -> bytes:
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers or {}), timeout=180
    ) as r:
        return r.read()


def hirise_label(obs: str) -> str:
    if not re.fullmatch(r"(ESP|PSP)_\d{6}_\d{4}", obs):
        raise SystemExit(f"{obs}: expected an observation id such as ESP_016287_2205")
    lo = int(obs[4:10]) // 100 * 100
    return get(
        f"{HIRISE}/{obs[:3]}/ORB_{lo:06d}_{lo + 99:06d}/{obs}/{obs}_RED.LBL"
    ).decode("latin-1")


def night_images(lat: float, lon: float) -> list[dict]:
    url = f"{ODE}&westlon={lon - 0.02:.4f}&eastlon={lon + 0.02:.4f}&minlat={lat - 0.02:.4f}&maxlat={lat + 0.02:.4f}"
    res = json.loads(get(url))["ODEResults"]
    ps = (
        (res.get("Products") or {}).get("Product", [])
        if isinstance(res.get("Products"), dict)
        else []
    )
    ps = ps if isinstance(ps, list) else [ps]
    return [p for p in ps if float(p.get("Incidence_angle") or 0) >= NIGHT_INCIDENCE]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obs")
    ap.add_argument("--mask", type=Path, help="tile mask from example 05 (--save)")
    ap.add_argument("--max-images", type=int, default=5)
    a = ap.parse_args()
    if a.max_images < 1:
        raise SystemExit("--max-images must be at least 1")
    hl = pds.HiriseGeometry.from_label(hirise_label(a.obs))
    if a.mask:
        z = np.load(a.mask)
        mask, valid = z["mask"], z["valid"]
    else:
        mask = valid = None
    lab = hl.label
    lat0 = 0.5 * (lab["MINIMUM_LATITUDE"] + lab["MAXIMUM_LATITUDE"])
    lon0 = 0.5 * (lab["WESTERNMOST_LONGITUDE"] + lab["EASTERNMOST_LONGITUDE"])
    imgs = night_images(lat0, lon0)
    print(
        f"{a.obs}: {len(imgs)} night THEMIS images over its centre; reading {min(len(imgs), a.max_images)}"
    )
    for p in imgs[: a.max_images]:
        text = get(p["LabelURL"], {"Range": "bytes=0-16383"}).decode("latin-1")
        tl = pds.parse_label(text)
        if (
            tl.get("MAP_PROJECTION_TYPE") != "SINUSOIDAL"
            or tl.get("SAMPLE_TYPE") != "PC_REAL"
        ):
            print(
                f"  {p['LabelURL'].rsplit('/', 1)[-1]}: not a sinusoidal float image, skipped"
            )
            continue
        g = pds.SinusoidalGeometry(tl)
        l0, _ = g.latlon_to_pixel(np.array([lab["MAXIMUM_LATITUDE"]]), np.array([lon0]))
        l1, _ = g.latlon_to_pixel(np.array([lab["MINIMUM_LATITUDE"]]), np.array([lon0]))
        l0, l1 = max(int(l0[0]), 0), min(int(np.ceil(l1[0])), int(tl["LINES"]) - 1)
        if l1 <= l0:
            continue
        rec = int(tl["RECORD_BYTES"])
        start = (int(tl["^IMAGE"]) - 1) * rec + l0 * rec
        raw = get(
            p["LabelURL"], {"Range": f"bytes={start}-{start + (l1 - l0 + 1) * rec - 1}"}
        )
        bt = (
            np.frombuffer(raw, "<f4")
            .reshape(l1 - l0 + 1, int(tl["LINE_SAMPLES"]))
            .astype(float)
        )
        bt[bt <= 0] = np.nan
        ll, ss = np.mgrid[l0 : l1 + 1, 0 : bt.shape[1]]
        la, lo = g.pixel_to_latlon(ll + 0.5, ss + 0.5)
        hline, hsamp = hl.latlon_to_pixel(la, lo)
        on = (
            (hline >= 0)
            & (hline < hl.lines)
            & (hsamp >= 0)
            & (hsamp < hl.samples)
            & np.isfinite(bt)
        )
        if on.sum() < 20:
            continue
        line = f"  Ls {float(p['Solar_longitude']):5.1f}, {float(p['Solar_time']):4.1f} h: footprint {np.median(bt[on]):.1f} K"
        if mask is not None:
            ti = (hline[on] // TILE_PX).astype(int)
            tj = (hsamp[on] // TILE_PX).astype(int)
            ok = (ti < mask.shape[0]) & (tj < mask.shape[1])
            ti, tj, v = ti[ok], tj[ok], bt[on][ok]
            good = valid[
                ti, tj
            ]  # tiles with image data only: the strip, not its no-data corners
            brain, rest = good & mask[ti, tj], good & ~mask[ti, tj]
            if brain.sum() >= 20 and rest.sum() >= 20:
                d = v[brain].mean() - v[rest].mean()
                line += f", brain coral minus rest {d:+.2f} K ({brain.sum()}/{rest.sum()} px)"
        t = float(np.median(bt[on]))
        line += f" (band 9 radiance {radiance.band_radiance(t, radiance.THEMIS_BAND9):.3f} W m-2 sr-1 um-1)"
        print(line)


if __name__ == "__main__":
    main()
