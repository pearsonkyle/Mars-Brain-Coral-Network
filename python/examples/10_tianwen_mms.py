"""Tianwen-1 MMS over HiRISE images: visible brightness and colour of flagged ground against the rest.

The Level 2B files come from China's Lunar and Planetary Data Release System (https://moon.bao.ac.cn/, a free
account; product MMS-D-208-V). Put the SCI, GEO and AUX files of an orbit, with the label, in a folder named
for the orbit, and pass the folder that holds it. The example finds the vetted images that strip crosses,
places every classifier tile on a strip pixel, moves the strip to match HiRISE brightness, and fits each of the
23 bands against the share of each pixel that is brain coral. Only visible bands are released (0.38 to
1.08 µm): nothing here speaks to water, ice or clays. All strips: story/make_mms.py.

    python python/examples/10_tianwen_mms.py /data/tianwen1_mms --orbit 01073
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def story(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "story" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path, help="folder with a subfolder of Level 2B files per orbit")
    ap.add_argument("--orbit", required=True, help="orbit folder to read, such as 01073")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/mms"), help="folder for labels, thumbnails and GEO arrays")
    a = ap.parse_args()
    folder = a.data / a.orbit
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder")
    mm = story("make_mms")
    a.cache.mkdir(parents=True, exist_ok=True)
    ex = mm.mc.example()
    print(f"1. Orbit {a.orbit}: GEO table, line numbers from AUX, cube")
    orbit = mm.load_orbit(folder, a.cache)
    print(f"  {orbit['cube'].shape[0]} lines x 23 bands x 207 samples; work mode {' '.join(sorted(orbit['modes']))}")
    sites = mm.vetted_with_masks()
    crossed = mm.crossings(orbit["geo"], sites)
    print(f"2. Vetted images with a mask under the strip: {', '.join(crossed) or 'none'}")
    rng = np.random.default_rng(0)
    for obs in crossed:
        try:
            r = mm.site(obs, orbit, a.cache, ex, rng)["row"]
        except (ValueError, IndexError) as e:
            print(f"  {obs}: skipped ({e})")
            continue
        why = "" if r["interpreted"] else " (at the strip's edge or no clear match: not interpreted)"
        print(f"3. {obs}: {r['pixels']} strip pixels; strip moved {r['dline']} lines and {r['dsample']} samples, "
              f"correlation with HiRISE {r['reg_r']:.2f}{why}")
        print(f"  brightness of pure flagged ground against none: {100 * r['brightness']:+.1f}% "
              f"(same outline moved elsewhere: {100 * r['brightness_lo']:+.1f} to {100 * r['brightness_hi']:+.1f}%)")
        print(f"  bands whose colour is outside the moved outline's range: {r['bands_outside_null']} of 23")


if __name__ == "__main__":
    main()
