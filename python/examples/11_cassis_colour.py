"""CaSSIS colour over one HiRISE image: is the ground the classifier flags brighter or bluer than the rest?

CaSSIS (ExoMars Trace Gas Orbiter) images Mars at about 4.6 m in four filters (0.50, 0.68, 0.84 and 0.94 µm). The
calibrated images are at ESA's Planetary Science Archive, which asks for a free account, so this example reads
files you have downloaded: each ``.dat`` with its ``.xml`` label beside it (story/data/cassis/coverage.csv lists
the label of every image over a vetted site).

    python 11_cassis_colour.py ESP_057317_2210 blu.dat nir.dat

What it does, and why the numbers are in odd units:
- The files are not map projected and the label only places the first framelet. The strip is laid on the HiRISE
  browse image in each possible arrangement and the one that matches is kept; if none is clear, it says so.
- Every archive image is stretched to 1-255 on its own, so reflectance and filter ratios are not known. The
  comparison is in units of the image's scatter, and colour is the first file's departure from a line in the last.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from brainterrain import cassis, pds

REACH_KM, SMOOTH_KM, MIN_R, MIN_MARGIN, MIN_TILES = 5.0, 0.6, 0.2, 0.05, 30
# The two arrangements every clearly matched image has had (story/make_cassis.py tried all eight).
ARRANGEMENTS = tuple(o for o in cassis.ORIENTATIONS if o.first == "lo" and o.line * o.sample == -1)


def crism_example():
    """Example 07 has the HiRISE label, browse image and mask readers."""
    spec = importlib.util.spec_from_file_location("ex07", Path(__file__).with_name("07_crism_composition.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def placed(path: Path, frame: cassis.Frame, browse: np.ndarray, shape: tuple[int, int], factor: int = 4) -> np.ndarray | None:
    """The image averaged over the mask's tiles, or None when no arrangement clearly matches HiRISE."""
    label_file = path.with_suffix(".xml")
    if not path.is_file() or not label_file.is_file():
        raise SystemExit(f"{path}: needs the .dat file and its .xml label in the same folder")
    lab = cassis.parse_label(label_file.read_text(errors="replace"))
    img = cassis.binned(np.memmap(path, dtype="<u2", mode="r", shape=(lab.lines, lab.samples)), factor)
    km = lab.scale_m * factor / 1000.0
    u, v = cassis.framelet_axes(lab.corners)
    found = cassis.search(
        img, km, [float(c) for c in frame.km(*lab.corners["UL"])], u / np.hypot(*u), v / np.hypot(*v),
        frame.reference(browse, km), reach=round(REACH_KM / km), smooth=SMOOTH_KM / km, guard=round(0.5 / km),
        orientations=ARRANGEMENTS,
    )  # fmt: skip
    if not found:
        print(f"{lab.filter}: does not overlap the image")
        return None
    best = found[0]
    rival = max([best.elsewhere] + [m.r for m in found[1:]])
    clear = best.r >= MIN_R and best.r - rival >= MIN_MARGIN and not best.at_edge
    print(f"{lab.filter} ({cassis.WAVELENGTH_UM.get(lab.filter, float('nan')):.2f} µm, sun {lab.incidence:.0f}° from overhead): "
          f"correlation with HiRISE {best.r:.2f} against {rival:.2f} elsewhere, label off by "
          f"{best.dy * km:+.2f} km south and {best.dx * km:+.2f} km east; {'placed' if clear else 'not clear enough to use'}")
    return cassis.tile_means(img, best, shape, frame.tile_km(shape)) if clear else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obs", help="HiRISE observation, e.g. ESP_057317_2210")
    ap.add_argument("files", nargs="+", type=Path, help="CaSSIS .dat files of one observation, shortest wavelength first")
    ap.add_argument("--cache", type=Path, default=None, help="folder to keep the HiRISE label and browse image in")
    a = ap.parse_args()
    ex = crism_example()
    ex.check_obs(a.obs)
    label = ex.cached(f"{ex.HIRISE}/RDR/{ex.hirise_dir(a.obs)}/{a.obs}_RED.LBL", a.cache and a.cache / f"{a.obs}_RED.LBL")
    frame = cassis.Frame.of(pds.HiriseGeometry.from_label(label.decode("latin-1")))
    brain, valid, browse = ex.repo_mask(a.obs, a.cache)
    tiles = [t for t in (placed(p, frame, browse, brain.shape) for p in a.files)]
    for path, t in zip(a.files, tiles, strict=True):
        if t is None:
            continue
        have = valid & np.isfinite(t)
        if min((have & brain).sum(), (have & ~brain).sum()) < MIN_TILES:
            print(f"{path.name}: fewer than {MIN_TILES} tiles on one side, not compared")
            continue
        z = cassis.standardised_difference(t, have & brain, have & ~brain)
        print(f"{path.name}: flagged ground is {z:+.2f} image scatters {'brighter' if z > 0 else 'darker'} "
              f"({(have & brain).sum()} flagged tiles, {(have & ~brain).sum()} others)")
    if len(tiles) >= 2 and tiles[0] is not None and tiles[-1] is not None:
        res = cassis.colour_residual(tiles[0], tiles[-1])
        have = valid & np.isfinite(res)
        if min((have & brain).sum(), (have & ~brain).sum()) >= MIN_TILES:
            z = cassis.standardised_difference(res, have & brain, have & ~brain)
            print(f"colour ({a.files[0].name} beyond a line in {a.files[-1].name}): {z:+.2f} scatters; "
                  "positive is bluer at the same brightness")
    print("A single image cannot say whether a difference is real: story/make_cassis.py moves the outline about "
          "each image to see what chance gives (often ±1 scatter).")


if __name__ == "__main__":
    main()
