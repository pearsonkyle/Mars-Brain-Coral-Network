"""Downloads for the story scripts: HiRISE labels and browse images, THEMIS night images over a footprint.

Network code lives here, not in the kit (python/src/brainterrain is numpy only). Requests are bounded:
each is retried a few times with a growing pause and then fails with the URL in the message.
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

HIRISE = "https://hirise-pds.lpl.arizona.edu/PDS"
ODE = (
    "https://oderest.rsl.wustl.edu/live2/?query=product&results=m&output=JSON&target=mars&ihid=ODY"
    "&iid=THEMIS&pt=IRPBT2&limit=1000"
)
NIGHT_INCIDENCE = 95.0
OBS = re.compile(r"(ESP|PSP)_\d{6}_\d{4}")


def get(url: str, headers: dict[str, str] | None = None, tries: int = 4) -> bytes:
    """GET with retries (1, 2, 4 s); raises RuntimeError naming the URL after the last try."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise RuntimeError(f"{url}: not found") from e
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2**k)
    raise AssertionError("unreachable")


def _orbit_dir(obs: str) -> str:
    if not OBS.fullmatch(obs):
        raise ValueError(f"{obs}: expected an observation id such as ESP_016287_2205")
    lo = int(obs[4:10]) // 100 * 100
    return f"{obs[:3]}/ORB_{lo:06d}_{lo + 99:06d}/{obs}"


def hirise_label(obs: str) -> str:
    return get(f"{HIRISE}/RDR/{_orbit_dir(obs)}/{obs}_RED.LBL").decode("latin-1")


def hirise_browse(obs: str) -> np.ndarray:
    """The map-projected RED browse image (8-bit, zero outside the image)."""
    from PIL import Image

    raw = get(f"{HIRISE}/EXTRAS/RDR/{_orbit_dir(obs)}/{obs}_RED.browse.jpg")
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("L"))


def night_images(lat: float, lon: float) -> list[dict[str, Any]]:
    """THEMIS IRPBT products over (lat, lon) with the sun at least 5 deg below the horizon."""
    url = f"{ODE}&westlon={lon - 0.02:.4f}&eastlon={lon + 0.02:.4f}&minlat={lat - 0.02:.4f}&maxlat={lat + 0.02:.4f}"
    res = json.loads(get(url))["ODEResults"]
    prods = res.get("Products")
    ps = prods.get("Product", []) if isinstance(prods, dict) else []
    ps = ps if isinstance(ps, list) else [ps]
    return [p for p in ps if float(p.get("Incidence_angle") or 0) >= NIGHT_INCIDENCE]


def irpbt_rows(label_url: str, label: dict[str, Any], l0: int, l1: int) -> np.ndarray:
    """Rows l0..l1 (inclusive) of a THEMIS IRPBT float image, by HTTP range; values <= 0 become NaN."""
    rec = int(label["RECORD_BYTES"])
    start = (int(label["^IMAGE"]) - 1) * rec + l0 * rec
    raw = get(label_url, {"Range": f"bytes={start}-{start + (l1 - l0 + 1) * rec - 1}"})
    bt = (
        np.frombuffer(raw, "<f4")
        .reshape(l1 - l0 + 1, int(label["LINE_SAMPLES"]))
        .astype(float)
    )
    bt[bt <= 0] = np.nan
    return bt
