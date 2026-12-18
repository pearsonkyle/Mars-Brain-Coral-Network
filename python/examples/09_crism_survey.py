"""CRISM's multispectral survey over a HiRISE image: flagged ground against the rest, at 181 m a pixel.

The targeted scenes of example 07 exist for about one vetted image in ten. The survey's map tiles (MRDR,
version 4) cover most of Mars with the same 60 summary parameters at ten times coarser pixels. This example
finds the tile that holds an image, reads only the rows that cross it, moves the survey to match HiRISE
brightness, and compares pixels that are mostly brain coral with the rest and with the same outline moved
elsewhere in the image. It needs this checkout's classifier mask for the image (output/<image>_RED/).
All vetted images: story/make_crism_survey.py.

    python python/examples/09_crism_survey.py ESP_055027_2250
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def story(name: str):
    """A script of story/ as a module: the example runs the same code as the full survey, on one image."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "story" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obs", help="HiRISE image id, such as ESP_055027_2250")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/crism_survey"), help="folder for labels and the rows read")
    a = ap.parse_args()
    sv = story("make_crism_survey")
    table, log, _ = sv.run(a.cache, [a.obs], workers=1)
    if log.empty:
        raise SystemExit(f"{a.obs} is not in the vetted list ({sv.VETTED.name})")
    if table.empty:
        raise SystemExit(f"{a.obs}: {log['outcome'].iloc[0]}")
    r = table.iloc[0]
    print(f"Tile {r['product']}; moved {int(r['dline'])} lines and {int(r['dsample'])} samples of 181 m to match "
          f"HiRISE brightness (correlation {r['reg_r']:.2f}{'' if r['registered'] else ', too weak: left unmoved'})")
    print(f"{int(r['brain_pixels'])} pixels mostly brain coral, {int(r['other_pixels'])} others\n")
    print(f"{'parameter':10} {'brain coral':>12} {'rest':>10} {'moved outline, 95%':>24}")
    for q in table.itertuples():
        flag = " *" if not q.random_lo <= q.inside <= q.random_hi else ""
        print(f"{q.factor:10} {q.inside:12.5f} {q.around:10.5f} {q.random_lo:12.5f} to {q.random_hi:.5f}{flag}")
    print("\n* outside what the same outline reads elsewhere in the image. With 14 parameters, one such flag in an "
          "image is expected by chance about half the time.")


if __name__ == "__main__":
    main()
