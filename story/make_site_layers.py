"""Layers for the map's image popup: what was measured at each brain coral image, and where in the image.

Writes under site/public/data/sites/:
  index.json     per image, every inside-versus-outside measurement with its null range (THEMIS thermal inertia
                 and night temperature from the thermal survey, CRISM summary parameters from the CRISM survey,
                 rock density from the rock survey) and which map layers exist
  <id>.json      map layers on the classifier's tile grid (one cell = 512 full-resolution pixels):
                   valid         tiles with image data over 95% of their area (from the browse image)
                   themis_night  night brightness temperature of each tile minus the median of the image's valid
                                 tiles, averaged over THEMIS night images (IRPBT, 100 m), in K
                 and, for rock survey scenes, rock density on the DTM orthoimage's own grid (with its own mask)

    python story/make_site_layers.py measurements
    python story/make_site_layers.py themis [--ids ESP_016287_2205 ...] [--workers 4] [--max-images 6]
    python story/make_site_layers.py rocks --parquet /mnt/project-files/rock-survey
    python story/make_site_layers.py inertia --overlays /mnt/project-files/apart/overlays
    python story/make_site_layers.py rockcrops --overlays /mnt/project-files/rock-survey/overlays

The inertia stage takes the thermal survey's THEMIS inertia maps (Mars-Liquid-Water-Climatology
scripts/site_overlays.py: inertia over the median of the image's other tiles, -1, on +-25%, 100 m cells, north up,
within lat/lon bounds that reach 2-6 km beyond the image), reduces them to 64 colours and places them with the
HiRISE image's own lat/lon bounds (from its label), so the popup can draw them over the browse image.

Each stage is resumable (an image with a layer file is skipped unless --redo).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "src"))
sys.path.insert(0, str(ROOT / "story"))

import pds_fetch
from brainterrain import pds, tiles

DATA = ROOT / "story" / "data"
OUT = ROOT / "site" / "public" / "data" / "sites"
MASKS = ROOT / "site" / "public" / "data" / "masks"
TILE_PX = 512
NIGHT_SCALE = 0.05  # K per step of the int8 night layer
MISSING = -128

THERMAL = {
    "themis_ti": (
        "THEMIS thermal inertia",
        "J m⁻² K⁻¹ s⁻½",
        "Thermal survey (THEMIS 100 m mosaic)",
    ),
    "themis_night_dt": (
        "THEMIS night temperature",
        "K",
        "Thermal survey (THEMIS night images, relative)",
    ),
}
CRISM = {
    "R770": ("CRISM albedo (R770)", ""),
    "BD1900R2_resid": ("CRISM 1.9 µm hydration (albedo removed)", ""),
    "D2300": ("CRISM Fe/Mg clay (D2300)", ""),
    "OLINDEX3": ("CRISM olivine (OLINDEX3)", ""),
    "LCPINDEX2": ("CRISM low-Ca pyroxene (LCPINDEX2)", ""),
}


def _num(x: Any) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def _row(label: str, unit: str, source: str, r: pd.Series) -> dict[str, Any]:
    return {
        "label": label,
        "unit": unit,
        "source": source,
        "inside": _num(r["inside"]),
        "around": _num(r["around"]),
        "random_lo": _num(r.get("random_lo")),
        "random_hi": _num(r.get("random_hi")),
    }


def measurements() -> dict[str, dict[str, Any]]:
    """Inside-versus-outside numbers per image, from the surveys' tables in story/data."""
    out: dict[str, dict[str, Any]] = {}

    def site(name: str, vetting: str | None = None) -> dict[str, Any]:
        s = out.setdefault(name, {"vetting": None, "rows": [], "layers": []})
        if vetting and not s["vetting"]:
            s["vetting"] = vetting
        return s

    th = pd.read_csv(DATA / "thermal_by_site.csv")
    for _, r in th[th.factor.isin(THERMAL)].iterrows():
        label, unit, source = THERMAL[r.factor]
        site(r["name"], r.vetting)["rows"].append(_row(label, unit, source, r))
    cr = pd.read_csv(DATA / "terrain_crism_inside_outside.csv")
    # one CRISM product per image: the one covering the largest share of it
    best = cr.sort_values("share_of_hirise", ascending=False).drop_duplicates(
        ["name", "factor"]
    )
    for _, r in best[best.factor.isin(CRISM)].iterrows():
        label, unit = CRISM[r.factor]
        site(r["name"], r.vetting)["rows"].append(
            _row(label, unit, f"CRISM survey ({r['product'][:11]})", r)
        )
    mr = pd.read_csv(DATA / "rock_survey" / "matched_ratios.csv")
    for _, r in mr[
        (mr.level == "scene") & (mr.comparison == "vs_outside_ge_1.0m")
    ].iterrows():
        site(r.scene)["rows"].append(
            {
                "label": "Rocks ≥ 1 m, brain coral ÷ outside at the same slope, as detected (detector v1.3 finds 0.82× as many inside: corrected 0.90 across sites, not established)",
                "unit": "ratio",
                "source": "Rock survey (DTM orthoimage)",
                "inside": float(r.ratio),
                "around": None,
                "random_lo": float(r.ci_low),
                "random_hi": float(r.ci_high),
                "interval": "95% interval",
            }
        )
    inj_file = DATA / "rock_survey" / "injection_recovery.json"
    if (
        inj_file.exists()
    ):  # Mars-Rock-Detector benchmarks/results/injection_recovery.json
        inj = json.loads(inj_file.read_text())["corrected"]
        for scene, rec in inj["scenes"].items():
            site_key = next((k for k in inj["sites"] if scene[4:] in k), None)
            rows = site(scene)["rows"]
            rows.append(
                {
                    "label": "Detector's recovery of planted 1–1.5 m rocks, inside ÷ outside",
                    "unit": "ratio",
                    "source": "Rock survey, injection test",
                    "inside": float(rec["ratio"]),
                    "around": None,
                    "random_lo": float(rec["ci_low"]),
                    "random_hi": float(rec["ci_high"]),
                    "interval": "95% interval",
                }
            )
            if site_key:
                rows.append(
                    {
                        "label": "Rocks ≥ 1 m, brain coral ÷ outside, corrected for detection",
                        "unit": "ratio",
                        "source": "Rock survey (site: " + site_key + ")",
                        "inside": float(inj["sites"][site_key]["corrected"]),
                        "around": None,
                        "random_lo": None,
                        "random_hi": None,
                    }
                )
    for name, s in out.items():
        f = OUT / f"{name}.json"
        if f.exists():
            s["layers"] = sorted(json.loads(f.read_text()).get("layers", {}))
    return out


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def valid_from_browse(
    browse: np.ndarray, shape: tuple[int, int], lines: int, samples: int
) -> np.ndarray:
    """Tiles with image data over 95% of their area, judged on the browse image (scaled to the RDR)."""
    fy, fx = browse.shape[0] / lines, browse.shape[1] / samples
    v = np.zeros(shape, dtype=bool)
    for i in range(shape[0]):
        for j in range(shape[1]):
            a = browse[
                int(i * TILE_PX * fy) : max(
                    int((i + 1) * TILE_PX * fy), int(i * TILE_PX * fy) + 1
                ),
                int(j * TILE_PX * fx) : max(
                    int((j + 1) * TILE_PX * fx), int(j * TILE_PX * fx) + 1
                ),
            ]
            v[i, j] = a.size > 0 and (a > 8).mean() >= 0.95
    return v


def themis_layer(obs: str, max_images: int) -> dict[str, Any]:
    from PIL import Image

    with Image.open(MASKS / f"{obs}.png") as im:
        mask = np.asarray(im) > 127
    hl = pds.HiriseGeometry.from_label(pds_fetch.hirise_label(obs))
    lab = hl.label
    valid = valid_from_browse(
        pds_fetch.hirise_browse(obs), mask.shape, hl.lines, hl.samples
    )
    lat0 = 0.5 * (lab["MINIMUM_LATITUDE"] + lab["MAXIMUM_LATITUDE"])
    lon0 = 0.5 * (lab["WESTERNMOST_LONGITUDE"] + lab["EASTERNMOST_LONGITUDE"])
    anomalies, used = [], []
    for p in pds_fetch.night_images(lat0, lon0):
        if len(used) >= max_images:
            break
        tl = pds.parse_label(
            pds_fetch.get(p["LabelURL"], {"Range": "bytes=0-16383"}).decode("latin-1")
        )
        if (
            tl.get("MAP_PROJECTION_TYPE") != "SINUSOIDAL"
            or tl.get("SAMPLE_TYPE") != "PC_REAL"
        ):
            continue
        g = pds.SinusoidalGeometry(tl)
        la = np.array([lab["MAXIMUM_LATITUDE"], lab["MINIMUM_LATITUDE"]])
        ll, _ = g.latlon_to_pixel(la, np.array([lon0, lon0]))
        l0, l1 = max(int(ll[0]), 0), min(int(np.ceil(ll[1])), int(tl["LINES"]) - 1)
        if l1 <= l0:
            continue
        bt = pds_fetch.irpbt_rows(p["LabelURL"], tl, l0, l1)
        rr, cc = np.mgrid[l0 : l1 + 1, 0 : bt.shape[1]]
        plat, plon = g.pixel_to_latlon(rr + 0.5, cc + 0.5)
        hline, hsamp = hl.latlon_to_pixel(plat, plon)
        mean, n = tiles.tile_mean(hline, hsamp, bt, mask.shape, TILE_PX)
        ok = valid & (n > 0)
        if ok.sum() < 20:
            continue
        anomalies.append(mean - np.nanmedian(mean[ok]))
        used.append(
            {
                "ls": float(p["Solar_longitude"]),
                "local_time": float(p["Solar_time"]),
                "product": p["LabelURL"].rsplit("/", 1)[-1].split(".")[0],
            }
        )
    layer: dict[str, Any] = {
        "valid": {"encoding": "uint8", "data": _b64(valid.astype(np.uint8))}
    }
    if anomalies:
        with np.errstate(all="ignore"):
            avg = np.nanmean(np.stack(anomalies), axis=0)
        q = np.where(
            np.isfinite(avg), np.clip(np.round(avg / NIGHT_SCALE), -127, 127), MISSING
        ).astype(np.int8)
        layer["themis_night"] = {
            "encoding": "int8",
            "scale": NIGHT_SCALE,
            "missing": MISSING,
            "unit": "K",
            "label": "THEMIS night temperature minus the image's median",
            "images": used,
            "data": _b64(q),
        }
    return {"id": obs, "grid": list(mask.shape), "layers": layer}


def run_themis(ids: list[str], workers: int, max_images: int, redo: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if redo or not (OUT / f"{i}.json").exists()]
    todo = [i for i in todo if (MASKS / f"{i}.png").exists()]
    print(f"{len(todo)} images to do")

    def one(obs: str) -> str:
        res = themis_layer(obs, max_images)
        f = OUT / f"{obs}.json"
        if f.exists():  # keep other layers (rocks) already there
            old = json.loads(f.read_text())
            old["layers"].update(res["layers"])
            res = {**old, "grid": res["grid"], "layers": old["layers"]}
        f.write_text(json.dumps(res, separators=(",", ":")))
        n = len(res["layers"].get("themis_night", {}).get("images", []))
        return f"{obs}: {n} night images"

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, i): i for i in todo}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except (
                RuntimeError,
                OSError,
                ValueError,
                KeyError,
            ) as e:  # one failed image must not stop the rest
                print(f"{futs[f]}: failed ({e})", flush=True)


def rocks_layer(
    scene: str, parquet: Path, info: dict[str, Any], mask_dir: Path
) -> dict[str, Any]:
    """Rocks of 1 m and more per 512-pixel cell of the orthoimage, with the orthoimage's brain coral mask."""
    from PIL import Image

    d = pd.read_parquet(parquet, columns=["row", "col", "diameter_m"])
    d = d[d.diameter_m >= 1.0]
    h, w = info["image_shape"]
    shape = (-(-h // TILE_PX), -(-w // TILE_PX))
    _, n = tiles.tile_mean(
        d.row.to_numpy(), d.col.to_numpy(), np.ones(len(d)), shape, TILE_PX
    )
    if info.get("mask_file"):
        with Image.open(mask_dir / info["mask_file"]) as im:
            m = (
                np.asarray(im.convert("L").resize((shape[1], shape[0]), Image.NEAREST))
                > 127
            )
    else:  # control scenes: no brain coral
        m = np.zeros(shape, dtype=bool)
    cell_km2 = (TILE_PX * info["scale_m"] / 1000) ** 2
    return {
        "grid": list(shape),
        "encoding": "uint16",
        "unit": "rocks per km²",
        "per_count": 1 / cell_km2,
        "label": "Rocks of 1 m and more (DTM orthoimage frame)",
        "kind": info.get("kind", "brain_coral"),
        "data": _b64(np.minimum(n, 65535).astype("<u2")),
        "mask": _b64(m.astype(np.uint8)),
    }


def run_rocks(src: Path, redo: bool) -> None:
    scenes = json.loads((DATA / "rock_survey" / "scenes.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for scene, info in scenes.items():
        f = OUT / f"{scene}.json"
        old = (
            json.loads(f.read_text())
            if f.exists()
            else {"id": scene, "grid": None, "layers": {}}
        )
        if "rocks" in old["layers"] and not redo:
            continue
        pq = src / f"{scene}_rocks.parquet"
        if not pq.exists():
            print(f"{scene}: no {pq.name}")
            continue
        old["layers"]["rocks"] = rocks_layer(scene, pq, info, src / "masks")
        f.write_text(json.dumps(old, separators=(",", ":")))
        print(f"{scene}: rocks layer")


def run_inertia(src: Path, redo: bool) -> None:
    from PIL import Image

    idx = json.loads((src / "index.json").read_text())
    out_dir = OUT / "ti"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, site in sorted(idx["sites"].items()):
        f = OUT / f"{name}.json"
        old = (
            json.loads(f.read_text())
            if f.exists()
            else {"id": name, "grid": None, "layers": {}}
        )
        if "themis_ti" in old["layers"] and not redo:
            continue
        try:
            lab = pds.parse_label(pds_fetch.hirise_label(name))
        except (RuntimeError, ValueError) as e:
            print(f"{name}: {e}")
            continue
        with Image.open(src / site["overlay"]) as im:
            im.convert("RGBA").quantize(64, method=Image.Quantize.FASTOCTREE).save(
                out_dir / f"{name}.png"
            )
        b = site["bounds"]
        old["layers"]["themis_ti"] = {
            "src": f"ti/{name}.png",
            "map": {k: float(b[k]) for k in ("south", "north", "west", "east")},
            "image": {
                "south": float(lab["MINIMUM_LATITUDE"]),
                "north": float(lab["MAXIMUM_LATITUDE"]),
                "west": float(lab["WESTERNMOST_LONGITUDE"]),
                "east": float(lab["EASTERNMOST_LONGITUDE"]),
            },
            "scale": [idx["colour_scale"]["min"], idx["colour_scale"]["max"]],
            "label": "THEMIS thermal inertia over the median of the image's other tiles",
            "ti_brain": site.get("ti_brain"),
            "ti_other": site.get("ti_other"),
            "ti_far_2_6km": site.get("ti_far_2_6km"),
        }
        f.write_text(json.dumps(old, separators=(",", ":")))
    print(f"inertia: {len(idx['sites'])} sites")


def run_rock_crops(src: Path) -> None:
    """The rock survey's crops across the brain coral edge (rocks coloured inside and outside), one per scene."""
    import shutil

    idx = json.loads((src / "index.json").read_text())
    (OUT / "rocks").mkdir(parents=True, exist_ok=True)
    for e in idx:
        f = OUT / f"{e['scene']}.json"
        old = (
            json.loads(f.read_text())
            if f.exists()
            else {"id": e["scene"], "grid": None, "layers": {}}
        )
        shutil.copyfile(src / e["file"], OUT / "rocks" / e["file"])
        old["layers"]["rock_crop"] = {
            "src": f"rocks/{e['file']}",
            "size_m": e["size_px"] * e["scale_m"],
            "image_px": e["image_px"],
            "brain_coral_share": e["brain_coral_share"],
            "density_inside_per_km2": e["density_inside_per_km2"],
            "density_outside_per_km2": e["density_outside_per_km2"],
            "rocks_inside": e["rocks_inside"],
            "rocks_outside": e["rocks_outside"],
        }
        f.write_text(json.dumps(old, separators=(",", ":")))
    print(f"rock crops: {len(idx)} scenes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("measurements")
    t = sub.add_parser("themis")
    t.add_argument("--ids", nargs="*")
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--max-images", type=int, default=6)
    t.add_argument("--redo", action="store_true")
    r = sub.add_parser("rocks")
    r.add_argument("--parquet", type=Path, required=True)
    r.add_argument("--redo", action="store_true")
    t = sub.add_parser("rockcrops")
    t.add_argument("--overlays", type=Path, required=True)
    t = sub.add_parser("inertia")
    t.add_argument("--overlays", type=Path, required=True)
    t.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.stage == "rockcrops":
        if not (a.overlays / "index.json").is_file():
            raise SystemExit(f"{a.overlays}: no index.json")
        run_rock_crops(a.overlays)
    elif a.stage == "inertia":
        if not (a.overlays / "index.json").is_file():
            raise SystemExit(f"{a.overlays}: no index.json")
        run_inertia(a.overlays, a.redo)
    elif a.stage == "themis":
        if not 1 <= a.workers <= 16:
            raise SystemExit("--workers must be 1 to 16")
        if not 1 <= a.max_images <= 50:
            raise SystemExit("--max-images must be 1 to 50")
        ids = a.ids or sorted(
            pd.read_csv(DATA / "thermal_by_site.csv")
            .query("factor == 'themis_night_dt'")
            .name.unique()
        )
        bad = [i for i in ids if not pds_fetch.OBS.fullmatch(i)]
        if bad:
            raise SystemExit(f"not observation ids: {bad}")
        run_themis(ids, a.workers, a.max_images, a.redo)
    elif a.stage == "rocks":
        if not a.parquet.is_dir():
            raise SystemExit(f"{a.parquet}: not a folder")
        run_rocks(a.parquet, a.redo)
    m = measurements()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "index.json").write_text(
        json.dumps(m, separators=(",", ":"), ensure_ascii=False)
    )
    print(
        f"index.json: {len(m)} images, {sum(len(s['layers']) > 0 for s in m.values())} with map layers"
    )


if __name__ == "__main__":
    main()
