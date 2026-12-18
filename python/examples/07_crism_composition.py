"""CRISM composition over a HiRISE image: is brain coral more hydrated than the rest of the image?

Every step of the reduction, on one image, with what it reads printed as it goes:

  1. The HiRISE label places the classifier's tiles on the ground (brainterrain.pds).
  2. PDS ODE lists the CRISM MTRDRs (map-projected targeted observations, 18 or 36 m) whose footprint meets
     the HiRISE footprint; the one covering most of it is used.
  3. The summary parameters of Viviano-Beck et al. (2014) are read one band at a time, by HTTP range, from the
     MTRDR's refined summary cube (SR): about 3 MB a parameter instead of the 1.5 GB I/F cube.
  4. The 1.9 um water band is also computed here from 20 channels of the I/F cube, as a check on what the
     archive's parameter is: the archive's BD1900_2 band turns out to be the 1930 nm term alone
     (brainterrain.crism.bd1930, equal to 1e-6); the published two-term formula (crism.bd1900_2) is reported too.
  5. The scene is registered to the HiRISE image: CRISM's 0.77 um brightness is correlated with the HiRISE
     browse image at every displacement up to 800 m. The archive's scenes lie about 300 m west of HiRISE
     (two to three tiles), so without this the outline is read in the wrong place.
  6. Each parameter is averaged over every classifier tile (128 m: about 50 CRISM pixels at 18 m). Tiles with
     under 40% of their pixels, or off the HiRISE strip, are dropped.
  7. BD1900R2 has its linear trend with brightness (R770) across the image's tiles removed.
  8. Median over brain coral tiles minus median over the other tiles, against the same outline moved to 200
     other places in the image.

The survey over every vetted image (Mars-Liquid-Water-Climatology scripts/terrain_crism.py, pull 8) found no
difference at 9 places. story/make_crism.py runs this example's `reduce` over all of them for the site.

    python python/examples/07_crism_composition.py ESP_016782_2205
    python python/examples/07_crism_composition.py ESP_016782_2205 --mask /tmp/mask.npz --figure /tmp/crism.png
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import crism, pds

ODE = "https://oderest.rsl.wustl.edu/live2/?query=product&results=m&output=JSON&target=mars"
HIRISE = "https://hirise-pds.lpl.arizona.edu/PDS"
MIN_SHARE = 0.10  # of the HiRISE footprint under the CRISM scene
MIN_COVER = 0.4  # of a tile's expected CRISM pixels
REG_SUB = 4  # registration grid: each tile split 4 x 4 (32 m at 25 cm a pixel)
REG_REACH_M = 800.0  # search this far for the scene's displacement
REG_MIN_R, REG_MARGIN = 0.15, 0.02  # a peak this high, and this far above any other, is taken
OWN = "BD1900_2_if"  # the 1.9 um band computed here from the I/F cube, published formula (two terms)
ARCHIVE = "BD1930_if"  # its 1930 nm term alone, which is what the archive's BD1900_2 band holds
RESID = "BD1900R2_resid"  # BD1900R2 with its albedo trend removed


def get(url: str, headers: dict[str, str] | None = None, tries: int = 5) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=300) as r:
                return r.read()
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def cached(url: str, path: Path | None) -> bytes:
    if path is None:
        return get(url)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(get(url))
    return path.read_bytes()


def http_range(url: str):
    def fetch(start: int, stop: int) -> bytes:
        return get(url, {"Range": f"bytes={start}-{stop - 1}"})

    return fetch


def check_obs(obs: str) -> None:
    if not re.fullmatch(r"(ESP|PSP)_\d{6}_\d{4}", obs):
        raise SystemExit(f"{obs}: expected an observation id such as ESP_016782_2205")


def hirise_dir(obs: str) -> str:
    lo = int(obs[4:10]) // 100 * 100
    return f"{obs[:3]}/ORB_{lo:06d}_{lo + 99:06d}/{obs}"


def ode(**params: str) -> list[dict]:
    res = json.loads(get(ODE + "&" + urllib.parse.urlencode(params)))["ODEResults"]
    prods = res.get("Products")
    if not isinstance(prods, dict):
        return []
    p = prods["Product"]
    return p if isinstance(p, list) else [p]


def find_mtrdrs(obs: str) -> list[dict]:
    """MTRDRs over a HiRISE image, most of the footprint covered first."""
    hi = ode(ihid="MRO", iid="HIRISE", pt="RDRV11", pdsid=f"{obs}_RED")
    if not hi:
        raise SystemExit(f"{obs}: ODE has no HiRISE RDR footprint")
    foot = crism.parse_wkt_polygon(hi[0]["Footprint_C0_geometry"])
    lons, lats = [p[0] for p in foot], [p[1] for p in foot]
    out = []
    for p in ode(ihid="MRO", iid="CRISM", pt="MTRDR", limit="200", minlat=f"{min(lats)}", maxlat=f"{max(lats)}",
                 westlon=f"{min(lons)}", eastlon=f"{max(lons)}"):
        share = crism.polygon_share(foot, crism.parse_wkt_polygon(p["Footprint_C0_geometry"]))
        if share >= MIN_SHARE:
            out.append({"product": p["Product_name"].removesuffix(".img"), "share": round(share, 3),
                        "ls": float(p["Solar_longitude"]), "incidence": float(p["Incidence_angle"]),
                        "label_url": p["LabelURL"], "obs_type": p.get("Observation_type", "")})
    return sorted(out, key=lambda r: -r["share"])


def sibling(if_label_url: str, kind: str, ext: str) -> str:
    """Another file of the same MTRDR: kind 'sr', 'su', 'wv' or 'if'."""
    return re.sub(r"_if(\d+\w)_mtr3\.\w+$", rf"_{kind}\1_mtr3.{ext}", if_label_url)


def load_scene(if_label_url: str, cache: Path | None, log=print) -> tuple[dict, dict[str, np.ndarray]]:
    """Label and parameter images of one MTRDR: the SR parameters and our own BD1900_2 from the I/F cube."""
    sr = sibling(if_label_url, "sr", "img")
    stem = sr.rsplit("/", 1)[1].removesuffix(".img")
    lab = crism.parse_mtrdr_label(cached(sr[:-4] + ".lbl", cache and cache / f"{stem}.lbl").decode("latin-1"))
    lines, samples = lab["LINES"], lab["LINE_SAMPLES"]
    out: dict[str, np.ndarray] = {}
    fetch = http_range(sr)
    for p in crism.PARAMETERS:
        f = cache and cache / f"{stem}_{p}.npy"
        if f and f.exists():
            a = np.load(f)
        else:
            a = crism.read_band(fetch, lab["bands"].index(p), lines, samples)
            if f:
                np.save(f, a)
        out[p] = crism.clean(a)
    log(f"  read {len(out)} summary parameters, {lines} x {samples} pixels of {crism.pixel_size_m(lab):.0f} m")
    f = cache and cache / f"{stem}_k1900.npz"
    if f and f.exists():
        with np.load(f) as z:
            wk, planes = z["wl"], z["planes"]
    else:
        wl = crism.parse_wavelengths(get(sibling(if_label_url, "wv", "tab")).decode("latin-1"))
        need = crism.kernel_channels(wl, crism.KERNELS_1900, 5)
        fetch_if = http_range(sibling(if_label_url, "if", "img"))
        cube = np.stack([crism.clean(crism.read_band(fetch_if, b, lines, samples)) for b in need])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # pixels outside the scene are all NaN
            wk, planes = crism.kernel_stack(wl[need], cube, crism.KERNELS_1900)
        planes = planes.astype(np.float32)
        if f:
            np.savez(f, wl=wk, planes=planes)
        log(f"  read I/F channels {wl[need][0]:.0f}-{wl[need][-1]:.0f} nm ({len(need)} of {len(wl)})")
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        out[OWN] = crism.clean(crism.bd1900_2(wk, planes, width=1))
        out[ARCHIVE] = crism.clean(crism.bd1930(wk, planes, width=1))
    lab["archive_check"] = archive_check(if_label_url, cache, out[ARCHIVE])
    log(f"  our 1930 nm band depth against the archive's BD1900_2 (SU cube): largest difference "
        f"{lab['archive_check']:.1e}")
    return lab, out


def archive_check(if_label_url: str, cache: Path | None, ours: np.ndarray) -> float:
    """Largest difference between our 1930 nm band depth and the BD1900_2 band of the unrefined summary cube (SU)."""
    su = sibling(if_label_url, "su", "img")
    stem = su.rsplit("/", 1)[1].removesuffix(".img")
    lab = crism.parse_mtrdr_label(cached(su[:-4] + ".lbl", cache and cache / f"{stem}.lbl").decode("latin-1"))
    f = cache and cache / f"{stem}_BD1900_2.npy"
    if f and f.exists():
        a = np.load(f)
    else:
        a = crism.read_band(http_range(su), lab["bands"].index("BD1900_2"), lab["LINES"], lab["LINE_SAMPLES"])
        if f:
            np.save(f, a)
    d = np.abs(crism.clean(a) - ours)
    return float(np.nanmax(d)) if np.isfinite(d).any() else float("nan")


def valid_from_thumbnail(thumb: np.ndarray, shape: tuple[int, int], min_fraction: float = 0.95) -> np.ndarray:
    """Tiles that are image data in the RDR's thumbnail (zero outside the strip): the thermal survey's rule."""
    h, w = thumb.shape
    data = thumb > 8
    out = np.zeros(shape, bool)
    for i in range(shape[0]):
        r0 = int(i * h / shape[0])
        r1 = max(int((i + 1) * h / shape[0]), r0 + 1)
        for j in range(shape[1]):
            c0 = int(j * w / shape[1])
            c1 = max(int((j + 1) * w / shape[1]), c0 + 1)
            out[i, j] = data[r0:r1, c0:c1].mean() >= min_fraction
    return out


KIT_MASKS = ROOT / "story" / "data" / "kit_masks"  # masks made with example 05 for images the search left out


def mask_path(obs: str) -> Path | None:
    """The search's own mask if this checkout has one, else the one story/make_kit_masks.py made, else None."""
    for f in (ROOT / "output" / f"{obs}_RED" / f"{obs}_RED_classifier_mask.png", KIT_MASKS / f"{obs}.png"):
        if f.exists():
            return f
    return None


def repo_mask(obs: str, cache: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The search's tile mask from this checkout, valid tiles and the thumbnail (needs pillow)."""
    from PIL import Image

    f = mask_path(obs)
    if f is None:
        raise SystemExit(f"{obs}: no mask in this checkout; make one with example 05 and pass --mask")
    brain = np.array(Image.open(f)) == 255  # a kit mask also marks image data as 128
    thumb = hirise_thumb(obs, cache)
    return brain, valid_from_thumbnail(thumb.astype(float), brain.shape), thumb


def hirise_thumb(obs: str, cache: Path | None) -> np.ndarray:
    """The RDR's browse image (the whole strip, grey), which the registration compares CRISM with."""
    from PIL import Image

    url = f"{HIRISE}/EXTRAS/RDR/{hirise_dir(obs)}/{obs}_RED.thumb.jpg"
    return np.array(Image.open(io.BytesIO(cached(url, cache and cache / f"{obs}_RED.thumb.jpg"))).convert("L"))


def register_scene(geo: pds.HiriseGeometry, shape: tuple[int, int], thumb: np.ndarray, lab: dict,
                   r770: np.ndarray) -> dict:
    """Where the CRISM scene lies against the HiRISE image: CRISM's 0.77 um brightness against the browse image.

    Returns the shift to add to CRISM positions, in HiRISE pixels (``shift_px``) and metres (``north_m``,
    ``east_m``), with the correlation at the peak, with no shift and at the best other place. ``used`` is False
    when the peak is too weak to trust; the shift is then zero.
    """
    from PIL import Image

    grid = crism.resample_to_grid(r770, crism.geometry(lab), geo, shape, REG_SUB)
    ref = np.array(Image.fromarray(thumb).resize(grid.shape[::-1], Image.BILINEAR)).astype(float)
    cell_px = crism.TILE_PX / REG_SUB
    cell_m = cell_px * geo.label["MAP_SCALE"]
    got = crism.register(ref, ref > 8, grid, np.isfinite(grid), max_shift=max(4, round(REG_REACH_M / cell_m)))
    used = bool(got["r"] >= REG_MIN_R and got["r"] >= got["r_elsewhere"] + REG_MARGIN and not got["at_edge"])
    dy, dx = (got["dy"], got["dx"]) if used else (0.0, 0.0)
    return {"used": used, "shift_px": (dy * cell_px, dx * cell_px), "north_m": -dy * cell_m, "east_m": dx * cell_m,
            "found_north_m": -got["dy"] * cell_m, "found_east_m": got["dx"] * cell_m,
            "r": got["r"], "r_zero": got["r_zero"], "r_elsewhere": got["r_elsewhere"]}


def reduce(geo: pds.HiriseGeometry, brain: np.ndarray, valid: np.ndarray, lab: dict, params: dict[str, np.ndarray],
           shift_px: tuple[float, float] = (0.0, 0.0)) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict]]:
    """Steps 5-7: tile means, the valid tiles, and one row of statistics per parameter."""
    cg = crism.geometry(lab)
    r, c = np.mgrid[0 : lab["LINES"], 0 : lab["LINE_SAMPLES"]]
    lat, lon = cg.pixel_to_latlon(r.ravel() + 0.5, c.ravel() + 0.5)
    tiles: dict[str, np.ndarray] = {}
    count = None
    for p, a in params.items():
        tiles[p], n = crism.tile_means(geo, brain.shape, lat, lon, a.ravel(), shift_px=shift_px)
        count = n if count is None else np.minimum(count, n)
    use = valid & (count >= MIN_COVER * crism.expected_pixels(geo, lab))
    tiles[RESID] = crism.albedo_residual(tiles["BD1900R2"], tiles["R770"], use)
    rows = []
    for p, v in tiles.items():
        s = crism.inside_outside(v, brain, use)
        if s is None:
            continue
        lo, mid, hi = crism.moved_mask(v, brain, use)
        rows.append({"factor": p, "brain_tiles": s["n_in"], "other_tiles": s["n_out"], "inside": s["inside"],
                     "around": s["outside"], "random": mid, "random_lo": lo, "random_hi": hi,
                     "difference": s["inside"] - s["outside"]})
    return tiles, use, rows


def figure(path: Path, obs: str, product: dict, thumb: np.ndarray | None, brain: np.ndarray, use: np.ndarray,
           tiles: dict[str, np.ndarray], rows: list[dict]) -> None:
    """Quick look: the image with the mask, three parameter maps on the tile grid, and the differences."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = ["R770", "BD1900R2", "D2300"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 6.2), constrained_layout=True)
    ext = (0, brain.shape[1], brain.shape[0], 0)
    if thumb is not None:
        axes[0].imshow(thumb, cmap="gray", extent=ext, aspect="equal")
    axes[0].contour(np.arange(brain.shape[1]) + 0.5, np.arange(brain.shape[0]) + 0.5, brain.astype(float),
                    levels=[0.5], colors="#f47230", linewidths=1)
    axes[0].set_title("HiRISE, brain coral outlined", fontsize=9)
    for ax, p in zip(axes[1:], show, strict=True):
        v = np.where(use, tiles[p], np.nan)
        lo, hi = np.nanpercentile(v, [2, 98])
        im = ax.imshow(v, cmap="Blues", vmin=lo, vmax=hi, extent=ext, aspect="equal")
        ax.contour(np.arange(brain.shape[1]) + 0.5, np.arange(brain.shape[0]) + 0.5, brain.astype(float),
                   levels=[0.5], colors="#f47230", linewidths=0.8)
        row = next((r for r in rows if r["factor"] == p), None)
        d = f"\nbrain − rest {row['difference']:+.4f}" if row else ""
        ax.set_title(f"{p}{d}", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.6, location="bottom", pad=0.02)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{obs} under CRISM {product['product'][:11].upper()} (Ls {product['ls']:.0f}°); tiles of 128 m",
                 fontsize=10)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("obs")
    ap.add_argument("--mask", type=Path, help="tile mask from example 05 (--save); default: this checkout's mask")
    ap.add_argument("--cache", type=Path, help="folder to keep downloaded bands in")
    ap.add_argument("--no-register", action="store_true", help="skip the correction of the scene's displacement")
    ap.add_argument("--figure", type=Path, help="save a quick-look PNG (needs matplotlib)")
    a = ap.parse_args()
    check_obs(a.obs)
    print(f"1. HiRISE label of {a.obs}")
    label = cached(f"{HIRISE}/RDR/{hirise_dir(a.obs)}/{a.obs}_RED.LBL", a.cache and a.cache / f"{a.obs}_RED.LBL")
    geo = pds.HiriseGeometry.from_label(label.decode("latin-1"))
    if a.mask:
        z = np.load(a.mask)
        brain, valid = z["mask"].astype(bool), z["valid"].astype(bool)
        thumb = hirise_thumb(a.obs, a.cache)
    else:
        brain, valid, thumb = repo_mask(a.obs, a.cache)
    print(f"  {brain.shape[0]} x {brain.shape[1]} tiles of {crism.TILE_PX * geo.label['MAP_SCALE']:.0f} m; "
          f"{int((brain & valid).sum())} brain coral of {int(valid.sum())} with image data")
    print("2. CRISM MTRDRs over its footprint (PDS ODE)")
    found = find_mtrdrs(a.obs)
    if not found:
        raise SystemExit(f"  none cover {MIN_SHARE:.0%} of it: only about 1 vetted image in 10 has one")
    for p in found:
        print(f"  {p['product']}: {p['share']:.0%} of the image, Ls {p['ls']:.0f}°, incidence {p['incidence']:.0f}°")
    prod = found[0]
    print(f"3-4. Reading {prod['product']}")
    lab, params = load_scene(prod["label_url"], a.cache)
    print("5. Where the scene lies against the HiRISE image (CRISM brightness against the browse image)")
    reg = register_scene(geo, brain.shape, thumb, lab, params["R770"])
    print(f"  CRISM lies {-reg['found_east_m']:.0f} m east and {-reg['found_north_m']:.0f} m north of where its label "
          f"puts it: correlation {reg['r']:.2f} there, {reg['r_zero']:.2f} unmoved, {reg['r_elsewhere']:.2f} at the "
          f"best other place; {'corrected' if reg['used'] else 'too weak to use, left unmoved'}")
    if a.no_register:
        reg["shift_px"] = (0.0, 0.0)
        print("  --no-register: left unmoved")
    print("6-8. Tiles, albedo trend, brain coral against the rest and against the outline moved elsewhere")
    tiles, use, rows = reduce(geo, brain, valid, lab, params, reg["shift_px"])
    if not rows:
        raise SystemExit("  too few tiles under the scene on one side of the outline")
    print(f"  {rows[0]['brain_tiles']} brain coral and {rows[0]['other_tiles']} other tiles under the scene")
    print(f"  {'parameter':16s} {'inside':>9s} {'rest':>9s} {'diff':>9s}   moved outline 95% range")
    for r in rows:
        flag = "  <- outside" if not r["random_lo"] <= r["inside"] <= r["random_hi"] else ""
        print(f"  {r['factor']:16s} {r['inside']:9.5f} {r['around']:9.5f} {r['difference']:+9.5f}   "
              f"{r['random_lo']:.5f} to {r['random_hi']:.5f}{flag}")
    print("  Band depths are fractions. One parameter in 20 falls outside its range by chance; CRISM sees the top "
          "millimetre only.")
    if a.figure:
        figure(a.figure, a.obs, prod, thumb, brain, use, tiles, rows)
        print(f"wrote {a.figure}")


if __name__ == "__main__":
    main()
