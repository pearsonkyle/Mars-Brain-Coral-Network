"""HiRISE: stream an RDR at about 1 m/px, run the brain coral classifier, and put its tiles on the ground.

Needs ``pip install "brainterrain[classify]"`` and a checkout of this repository (jp2_stream.py streams only the
wavelet levels the classifier reads, about a tenth of the file).

    python python/examples/05_hirise_classify.py ESP_016287_2205
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import pds, tiles
from brainterrain.classify import TileClassifier

PDS = "https://hirise-pds.lpl.arizona.edu/PDS/RDR"
MODEL = ROOT / "site" / "public" / "models" / "mobilenet_128_spatial_2.onnx"


def rdr_url(obs: str, ext: str) -> str:
    if not re.fullmatch(r"(ESP|PSP)_\d{6}_\d{4}", obs):
        raise SystemExit(f"{obs}: expected an observation id such as ESP_016287_2205")
    phase, orbit = obs[:3], int(obs[4:10])
    lo = orbit // 100 * 100
    return f"{PDS}/{phase}/ORB_{lo:06d}_{lo + 99:06d}/{obs}/{obs}_RED.{ext}"


def classify(obs: str) -> tuple[np.ndarray, np.ndarray, str, tuple[int, int], TileClassifier]:
    """Stream the image at the classifier's resolution and return its tile mask, valid tiles and label."""
    import glymur

    import jp2_stream

    with urllib.request.urlopen(rdr_url(obs, "LBL"), timeout=120) as r:
        label = r.read().decode("latin-1")
    clf = TileClassifier(MODEL)
    url = rdr_url(obs, "JP2")
    fetch = jp2_stream.http_fetcher(url)
    layout = jp2_stream.read_header(url)
    with tempfile.TemporaryDirectory() as d:
        j2k = Path(d) / f"{obs}.j2k"
        j2k.write_bytes(jp2_stream.build_reduced_codestream(layout, clf.rlevel, fetch))
        step = 2**clf.rlevel
        image = glymur.Jp2k(str(j2k))[::step, ::step]  # glymur reads a reduction by slicing
    valid = tiles.valid_tiles(image, clf.size)
    mask = clf.mask(image) & valid  # no-data corners are never brain coral
    return mask, valid, label, image.shape, clf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obs")
    ap.add_argument(
        "--save", type=Path, help="write the tile mask as .npy (for example 06)"
    )
    a = ap.parse_args()
    mask, valid, label, shape, clf = classify(a.obs)
    geo = pds.HiriseGeometry.from_label(label)
    if a.save:
        np.savez(a.save, mask=mask, valid=valid)
    print(
        f"{a.obs}: {shape[1]} x {shape[0]} px at rlevel {clf.rlevel}, {mask.size} tiles"
    )
    print(
        f"brain coral tiles: {mask.sum()} of {valid.sum()} with image data ({100 * mask.sum() / valid.sum():.1f}%)"
    )
    # tile centres on the ground: a tile is size * 2**rlevel full-resolution pixels
    step = clf.size * 2**clf.rlevel
    iy, ix = np.nonzero(mask)
    lat, lon = geo.pixel_to_latlon((iy + 0.5) * step, (ix + 0.5) * step)
    if len(lat):
        print(
            f"brain coral between {lat.min():.3f} and {lat.max():.3f} N, {lon.min():.3f} and {lon.max():.3f} E"
        )
    print(
        f"sun toward {pds.sun_azimuth(label):.1f} deg from north, scale {geo.label['MAP_SCALE']} m/px"
    )


if __name__ == "__main__":
    main()
