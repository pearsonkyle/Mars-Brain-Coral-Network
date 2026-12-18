"""OMEGA at one place: is it different from the region around it?

Downloads one of the OMEGA team's global maps (Ody et al. 2012; Mars Express, ESA; about 1.5 km a pixel, 207 MB,
kept in --cache) and prints the median within 15 km of a place, the median of the ring 60 to 180 km around it,
and their difference. At this pixel size OMEGA cannot separate the inside of a HiRISE image from its outside:
it compares a place with its region. The run over all vetted images, with rejected images and random places
as controls, is story/make_omega.py.

    python python/examples/08_omega_region.py 40.07 182.36
    python python/examples/08_omega_region.py 40.07 182.36 --map albedo_r1080
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import omega


def story(name: str):
    """A script of story/ as a module: the examples reuse its download step instead of repeating it."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "story" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    mo = story("make_omega")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("lat", type=float, help="planetocentric latitude, degrees")
    ap.add_argument("lon", type=float, help="east longitude, degrees")
    ap.add_argument("--map", default="ferric_bd530", choices=sorted(mo.MAPS), help="which global map")
    ap.add_argument("--cache", type=Path, default=Path("/tmp/omega"), help="folder to keep the map in")
    a = ap.parse_args()
    if not -90 <= a.lat <= 90 or not -360 <= a.lon <= 360:
        raise SystemExit("latitude must be -90 to 90 and longitude -360 to 360")
    a.cache.mkdir(parents=True, exist_ok=True)
    print(f"1. The map {a.map} (downloaded once into {a.cache})")
    lab, values = mo.fetch(a.map, a.cache)
    grid = omega.MapGrid(lab["LINES"], lab["LINE_SAMPLES"], lab["MAP_RESOLUTION"])
    print(f"  {lab['LINES']} x {lab['LINE_SAMPLES']} pixels, {lab['MAP_RESOLUTION']:.0f} a degree; "
          f"value = {lab['OFFSET']} + integer x {lab['SCALING_FACTOR']}")
    print("2. The place (0.25 degrees, 15 km) and the ring around it (1 to 3 degrees, 60 to 180 km)")
    here = omega.disc_median(values, grid, a.lat, a.lon % 360, mo.DISC)
    ring = omega.ring_median(values, grid, a.lat, a.lon % 360, *mo.RING)
    print(f"  place {here:.4f}, ring {ring:.4f}, difference {here - ring:+.4f}")
    print("  A difference means the place differs from its region, not that brain coral differs from its surroundings.")


if __name__ == "__main__":
    main()
