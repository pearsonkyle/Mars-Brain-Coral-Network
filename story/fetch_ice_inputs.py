"""Download the inputs of ``story/sample_ice.py`` and ``story/dtm_roughness.py`` into a folder outside the repository.

* SWIM 2.0 single-dataset ice consistency GeoTIFFs (N, RS, RD, T, G; about 0.6 GB unzipped) from swim.psi.edu
* Odyssey GRS water tables (``h2o_2x2.tab``, ``h2o_sr_5x5.tab``) from the PDS Geosciences Node
* with ``--dtm``: the 15 HiRISE terrain models and ORTHO labels of ``story/data/dtm/catalog.json`` (about 4.6 GB)

    python story/fetch_ice_inputs.py DIR [--dtm]

Then ``python story/sample_ice.py --swim2 DIR/swim2 --grs DIR/grs`` and
``python story/dtm_roughness.py tiles --dtm-dir DIR/dtm``.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWIM2 = "https://swim.psi.edu/SWIM2Products.php?files%5B%5D={layer}:GeoTIFF"
SWIM2_LAYERS = ("C_N", "C_RS", "C_RD", "C_T", "C_G")
GRS = "https://pds-geosciences.wustl.edu/ody/ody-m-grs-5-elements-v1/odgm_xxxx/data/"
GRS_FILES = (
    "unsmoothed/2x2/h2o_2x2.tab",
    "unsmoothed/2x2/h2o_2x2.lbl",
    "smoothed/h2o_sr_5x5.tab",
    "smoothed/h2o_sr_5x5.lbl",
)


def get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def fetch_file(url: str, dest: Path) -> None:
    if dest.exists():
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    print("got", dest.name, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dir", type=Path)
    ap.add_argument(
        "--dtm", action="store_true", help="also the HiRISE terrain models (4.6 GB)"
    )
    args = ap.parse_args()
    swim = args.dir / "swim2"
    grs = args.dir / "grs"
    swim.mkdir(parents=True, exist_ok=True)
    grs.mkdir(parents=True, exist_ok=True)
    for layer in SWIM2_LAYERS:
        if (swim / f"SWIM2_{layer[2:]}.tif").exists():
            continue
        for attempt in range(
            4
        ):  # the server zips on the fly and sometimes cuts the stream
            try:
                with zipfile.ZipFile(io.BytesIO(get(SWIM2.format(layer=layer)))) as z:
                    z.extractall(swim)
                break
            except zipfile.BadZipFile:
                if attempt == 3:
                    raise
                time.sleep(3)
        print("got", layer, flush=True)
    for name in GRS_FILES:
        fetch_file(GRS + name, grs / name.rsplit("/", 1)[1])
    if args.dtm:
        dtm = args.dir / "dtm"
        dtm.mkdir(exist_ok=True)
        for e in json.loads(
            (ROOT / "story" / "data" / "dtm" / "catalog.json").read_text()
        ):
            for key in ("dem", "ortho_lbl"):
                fetch_file(e[key], dtm / e[key].rsplit("/", 1)[1])


if __name__ == "__main__":
    main()
