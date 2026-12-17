"""Brain coral spacing and relief from HiRISE terrain models, beside the spacing from the image.

For every terrain model of ``story/data/dtm/catalog.json`` over brain coral (11 models, 13 scenes):

1. 256 m windows (256 x 256 posts at 1 m) are laid on the DTM; a window is ``inside`` when all of
   an 8 x 8 grid of points in it falls in the scene's ORTHO classifier mask and ``outside`` when
   none does (both fully valid, no DTM no-data);
2. inside windows: the wavelength of the heights (``brainterrain.cells.measure_wavelength``, 4 to
   40 m: the DTM resolves about 3 posts) and the relief at that wavelength (``ring_relief``);
   the same ground in the co-registered ORTHO image (fetched by packets, ``jp2_stream``) gives the
   image wavelength for a like-for-like check;
3. outside windows: relief at the site's median inside wavelength, so both sides are measured at
   the same scale.

Writes ``cellsize/results/dtm_windows.csv`` and ``cellsize/results/dtm_summary.json``.

    python cellsize/dtm.py --dtm-dir DIR     # DTMs (.IMG) and ORTHO labels (.LBL), as story/dtm_roughness.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "story"))
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import cells
from dtm_roughness import (
    CATALOG,
    MASKS,
    SAME_SITE,
    SCENES,
    parse_proj,
    read_dtm,
    to_grid,
)

import jp2_stream as js

OUT = ROOT / "cellsize" / "results"
WIN_M = 256.0
MAX_INSIDE = 16
MAX_OUTSIDE = 16
LAM_MIN_DTM = 4.0


def window_share(
    mask: np.ndarray, ortho, dtm, r0: int, c0: int, size: int
) -> float | None:
    """Share of an 8 x 8 grid of points of a DTM window inside the ORTHO mask (None off the ORTHO)."""
    pts = (np.arange(8) + 0.5) / 8
    ll, ss = np.meshgrid(r0 + pts * size, c0 + pts * size, indexing="ij")
    ol, os_ = to_grid(ll.ravel(), ss.ravel(), dtm, ortho)
    mi = (ol * mask.shape[0] / ortho.lines).astype(int)
    mj = (os_ * mask.shape[1] / ortho.samples).astype(int)
    ok = (mi >= 0) & (mi < mask.shape[0]) & (mj >= 0) & (mj < mask.shape[1])
    if not ok.all():
        return None
    return float((mask[mi, mj] > 0).mean())


def spread_pick(
    cands: list[tuple[int, int]], count: int, size: int, seed: int = 0
) -> list[tuple[int, int]]:
    """Farthest-first windows that do not overlap."""
    if not cands:
        return []
    pts = np.array(cands)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(pts)))]
    dist = np.full(len(pts), np.inf)
    while len(chosen) < count:
        dist = np.minimum(dist, np.hypot(*(pts - pts[chosen[-1]]).T))
        overlap = np.all(
            np.abs(pts[:, None, :] - pts[chosen][None]) < size, axis=2
        ).any(axis=1)
        cand = np.where(overlap, -1.0, dist)
        best = int(np.argmax(cand))
        if cand[best] < 0:
            break
        chosen.append(best)
    return [tuple(int(v) for v in pts[i]) for i in chosen]


def image_wavelengths(
    ortho_lbl_url: str, ortho, dtm, wins: list[tuple[int, int]], size: int
) -> list[tuple[float, float]]:
    """Wavelength of the ORTHO image over each DTM window, at its own pixels and binned to the DTM's 1 m.

    nan when the ORTHO cannot be read by packets or the window is off it.
    """
    import glymur

    url = ortho_lbl_url.replace(".LBL", ".JP2")
    try:
        layout = js.read_header(url)
    except (js.UnsupportedCodestream, OSError, ValueError) as e:
        print(
            f"  ORTHO not read by packets ({e}); image wavelengths left empty",
            flush=True,
        )
        return [(float("nan"), float("nan"))] * len(wins)
    n = round(WIN_M / ortho.scale)
    regions = []
    for r0, c0 in wins:
        ol, os_ = to_grid(
            np.array([r0 + size / 2]), np.array([c0 + size / 2]), dtm, ortho
        )
        rr, cc = round(ol[0]) - n // 2, round(os_[0]) - n // 2
        regions.append((rr, cc, rr + n, cc + n))
    h, w = layout.height - layout.y0, layout.width - layout.x0
    ok = [0 <= a and 0 <= b and c <= h and d <= w for a, b, c, d in regions]
    stream = js.build_region_codestream(
        layout,
        [r for r, k in zip(regions, ok) if k],
        js.http_fetcher(url),
        max_gap=4096,
    )
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "o.j2k"
        p.write_bytes(stream)
        jp = glymur.Jp2k(str(p))
        for (a, b, c, d), k in zip(regions, ok):
            nan2 = (float("nan"), float("nan"))
            if not k:
                out.append(nan2)
                continue
            patch = jp[a:c, b:d].astype(np.float64)
            if (patch <= 0).mean() > 0.01:
                out.append(nan2)
                continue
            f = max(1, round(dtm.scale / ortho.scale))
            m = (patch.shape[0] // f) * f
            coarse = cells.bin_patch(patch[:m, :m], f)
            out.append(
                (
                    cells.measure_wavelength(patch, ortho.scale).wavelength_m,
                    cells.measure_wavelength(
                        coarse, ortho.scale * f, lam_min=LAM_MIN_DTM
                    ).wavelength_m,
                )
            )
    return out


def run(dtm_dir: Path) -> pd.DataFrame:
    from PIL import Image

    cat = json.loads(CATALOG.read_text())
    scenes = json.loads(SCENES.read_text())
    rows = []
    done: set[str] = set()
    for entry in cat:
        scene = entry["scene"]
        if scenes[scene]["kind"] != "brain_coral":
            continue
        dem_name = entry["dem"].rsplit("/", 1)[1]
        if dem_name in done:
            continue
        done.add(dem_name)
        dem, dp = read_dtm(dtm_dir / dem_name)
        op = parse_proj(
            (dtm_dir / entry["ortho_lbl"].rsplit("/", 1)[1]).read_text(errors="replace")
        )
        mask = np.array(Image.open(MASKS / scenes[scene]["mask_file"]))
        size = round(WIN_M / dp.scale)
        step = size // 2
        ins, outs = [], []
        for r0 in range(0, dp.lines - size, step):
            for c0 in range(0, dp.samples - size, step):
                share = window_share(mask, op, dp, r0, c0, size)
                if share is None or 0 < share < 1:
                    continue
                corners = dem[r0 : r0 + size : 32, c0 : c0 + size : 32]
                if (corners < -1e30).any():
                    continue
                (ins if share == 1 else outs).append((r0, c0))
        site = SAME_SITE.get(scene, scene)
        pick_in = spread_pick(ins, MAX_INSIDE, size)
        lam_dtm = []
        for r0, c0 in pick_in:
            z = np.asarray(dem[r0 : r0 + size, c0 : c0 + size], dtype=np.float64)
            if (z < -1e30).any():
                lam_dtm.append(None)
                continue
            res = cells.measure_wavelength(z, dp.scale, lam_min=LAM_MIN_DTM)
            lam = res.wavelength_m
            rel = cells.ring_relief(z, dp.scale, lam) if math.isfinite(lam) else None
            lam_dtm.append(lam)
            rows.append(
                {
                    "site": site,
                    "scene": scene,
                    "where": "inside",
                    "row0": r0,
                    "col0": c0,
                    "post_m": dp.scale,
                    "lat": entry["lat"],
                    "lon": entry["lon"],
                    "dtm_wavelength_m": round(lam, 3),
                    "dtm_peak_ratio": round(res.peak_ratio, 2),
                    "dtm_significant": res.significant,
                    "dtm_anisotropy": round(res.anisotropy, 3),
                    "relief_m": None if rel is None else round(rel.relief_m, 3),
                    "relief_p95_p5_m": None if rel is None else round(rel.p95_p5_m, 3),
                    "rms_window_m": round(float(np.std(z - z.mean())), 3),
                }
            )
        img_lam = (
            image_wavelengths(entry["ortho_lbl"], op, dp, pick_in, size)
            if pick_in
            else []
        )
        k = 0
        for row in rows:
            if (
                row["site"] == site
                and row["where"] == "inside"
                and "image_wavelength_m" not in row
            ):
                fine, coarse = (
                    img_lam[k] if k < len(img_lam) else (float("nan"), float("nan"))
                )
                row["image_wavelength_m"] = round(fine, 3)
                row["image_wavelength_1m_m"] = round(coarse, 3)
                k += 1
        lam_site = (
            float(np.nanmedian([v for v in lam_dtm if v is not None]))
            if lam_dtm
            else float("nan")
        )
        for r0, c0 in spread_pick(outs, MAX_OUTSIDE, size):
            z = np.asarray(dem[r0 : r0 + size, c0 : c0 + size], dtype=np.float64)
            if (z < -1e30).any() or not math.isfinite(lam_site):
                continue
            rel = cells.ring_relief(z, dp.scale, lam_site)
            res = cells.measure_wavelength(z, dp.scale, lam_min=LAM_MIN_DTM)
            rows.append(
                {
                    "site": site,
                    "scene": scene,
                    "where": "outside",
                    "row0": r0,
                    "col0": c0,
                    "post_m": dp.scale,
                    "lat": entry["lat"],
                    "lon": entry["lon"],
                    "dtm_wavelength_m": round(res.wavelength_m, 3),
                    "dtm_peak_ratio": round(res.peak_ratio, 2),
                    "dtm_significant": res.significant,
                    "dtm_anisotropy": round(res.anisotropy, 3),
                    "relief_m": round(rel.relief_m, 3),
                    "relief_p95_p5_m": round(rel.p95_p5_m, 3),
                    "rms_window_m": round(float(np.std(z - z.mean())), 3),
                }
            )
        n_in = sum(r["site"] == site and r["where"] == "inside" for r in rows)
        n_out = sum(r["site"] == site and r["where"] == "outside" for r in rows)
        print(
            f"{site}: {len(ins)} inside / {len(outs)} outside candidates; measured {n_in} / {n_out}",
            flush=True,
        )
        del dem
    return pd.DataFrame(rows)


def add_anisotropy(t: pd.DataFrame, dtm_dir: Path) -> pd.DataFrame:
    """Anisotropy of the DTM's ring for windows measured before the column existed.

    Measures each listed window again and checks that the wavelength comes back the same.
    """
    cat = json.loads(CATALOG.read_text())
    dem_of = {e["scene"]: e["dem"].rsplit("/", 1)[1] for e in cat}
    out = t.copy()
    out["dtm_anisotropy"] = np.nan
    for scene, g in t.groupby("scene"):
        dem, dp = read_dtm(dtm_dir / dem_of[scene])
        size = round(WIN_M / dp.scale)
        for i, r in g.iterrows():
            z = np.asarray(
                dem[int(r.row0) : int(r.row0) + size, int(r.col0) : int(r.col0) + size],
                dtype=np.float64,
            )
            res = cells.measure_wavelength(z, dp.scale, lam_min=LAM_MIN_DTM)
            same = (
                not res.significant and not math.isfinite(r.dtm_wavelength_m)
            ) or abs(res.wavelength_m - r.dtm_wavelength_m) < 2e-3
            if not same:
                raise SystemExit(
                    f"{scene} window {r.row0},{r.col0} no longer reads {r.dtm_wavelength_m} m"
                )
            out.loc[i, "dtm_anisotropy"] = round(res.anisotropy, 3)
        del dem
    return out


def summarise(t: pd.DataFrame) -> dict:
    ins = t[(t["where"] == "inside") & t["dtm_significant"].astype(bool)]
    per = []
    for site, g in t.groupby("site"):
        gi = g[(g["where"] == "inside") & g["dtm_significant"].astype(bool)]
        go = g[g["where"] == "outside"]
        per.append(
            {
                "site": site,
                "lat": float(g["lat"].iloc[0]),
                "lon": float(g["lon"].iloc[0]),
                "n_inside": len(gi),
                "n_outside": len(go),
                "dtm_wavelength_m": round(float(gi["dtm_wavelength_m"].median()), 2)
                if len(gi)
                else None,
                "image_wavelength_m": round(float(gi["image_wavelength_m"].median()), 2)
                if len(gi) and gi["image_wavelength_m"].notna().any()
                else None,
                "image_wavelength_1m_m": round(
                    float(gi["image_wavelength_1m_m"].median()), 2
                )
                if len(gi) and gi["image_wavelength_1m_m"].notna().any()
                else None,
                "relief_m": round(float(gi["relief_m"].median()), 3)
                if len(gi)
                else None,
                "relief_outside_m": round(float(go["relief_m"].median()), 3)
                if len(go)
                else None,
                "aspect": round(
                    float((gi["relief_m"] / gi["dtm_wavelength_m"]).median()), 4
                )
                if len(gi)
                else None,
                "anisotropy": round(float(gi["dtm_anisotropy"].median()), 3)
                if len(gi) and "dtm_anisotropy" in gi
                else None,
                "relief_inside_over_outside": round(
                    float(gi["relief_m"].median() / go["relief_m"].median()), 3
                )
                if len(gi) and len(go)
                else None,
            }
        )
    sites = pd.DataFrame(per)

    def agreement(col: str) -> dict:
        pair = ins.dropna(subset=[col])
        lr = np.log(pair[col] / pair["dtm_wavelength_m"])
        return {
            "n": len(pair),
            "median_ratio": round(float(np.exp(np.median(lr))), 3),
            "scatter_pct": round(float(100 * np.std(lr)), 1),
            "within_20pct": round(float(np.mean(np.abs(lr) <= math.log(1.2))), 3),
        }

    both = sites.dropna(subset=["relief_m", "relief_outside_m"])
    rr = both["relief_m"] / both["relief_outside_m"]

    def spearman(x: np.ndarray, y: np.ndarray) -> float:
        rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        return float(np.corrcoef(rx, ry)[0, 1])

    return {
        "sites": len(sites),
        "windows_inside": len(ins),
        "windows_inside_total": int((t["where"] == "inside").sum()),
        "windows_outside": int((t["where"] == "outside").sum()),
        "image_over_dtm_wavelength": agreement("image_wavelength_m"),
        "image_1m_over_dtm_wavelength": agreement("image_wavelength_1m_m"),
        "dtm_wavelength_m": {
            "median": round(float(ins["dtm_wavelength_m"].median()), 2),
            "p10": round(float(ins["dtm_wavelength_m"].quantile(0.1)), 2),
            "p90": round(float(ins["dtm_wavelength_m"].quantile(0.9)), 2),
        },
        "relief_m": {
            "median": round(float(ins["relief_m"].median()), 3),
            "p10": round(float(ins["relief_m"].quantile(0.1)), 3),
            "p90": round(float(ins["relief_m"].quantile(0.9)), 3),
            "site_min": round(float(sites["relief_m"].min()), 3),
            "site_max": round(float(sites["relief_m"].max()), 3),
        },
        "aspect_relief_over_wavelength": {
            "median": round(
                float((ins["relief_m"] / ins["dtm_wavelength_m"]).median()), 4
            ),
            "p10": round(
                float((ins["relief_m"] / ins["dtm_wavelength_m"]).quantile(0.1)), 4
            ),
            "p90": round(
                float((ins["relief_m"] / ins["dtm_wavelength_m"]).quantile(0.9)), 4
            ),
        },
        "dtm_anisotropy": {
            "median": round(float(ins["dtm_anisotropy"].median()), 3),
            "p10": round(float(ins["dtm_anisotropy"].quantile(0.1)), 3),
            "p90": round(float(ins["dtm_anisotropy"].quantile(0.9)), 3),
        }
        if "dtm_anisotropy" in ins
        else None,
        # Relief over every scale of the window (plane removed, 2√2 × RMS) against the cells' band alone.
        "whole_window_over_band": round(
            float((2 * math.sqrt(2) * ins["rms_window_m"] / ins["relief_m"]).median()),
            2,
        ),
        "whole_window_aspect": round(
            float(
                (
                    2 * math.sqrt(2) * ins["rms_window_m"] / ins["dtm_wavelength_m"]
                ).median()
            ),
            3,
        ),
        "relief_vs_wavelength_spearman_windows": round(
            spearman(ins["dtm_wavelength_m"].to_numpy(), ins["relief_m"].to_numpy()), 3
        ),
        "relief_inside_over_outside": {
            "sites": len(both),
            "higher_inside": int((rr > 1).sum()),
            "geo_mean": round(float(np.exp(np.log(rr).mean())), 3)
            if len(both)
            else None,
        },
        "per_site": sites.to_dict("records"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dtm-dir",
        type=Path,
        required=True,
        help="folder with the DTMs (.IMG) and ORTHO labels (.LBL)",
    )
    ap.add_argument(
        "--summary-only", action="store_true", help="re-read dtm_windows.csv"
    )
    ap.add_argument(
        "--add-anisotropy",
        action="store_true",
        help="re-read dtm_windows.csv and add the DTM ring's anisotropy (needs the DTMs)",
    )
    args = ap.parse_args()
    if (args.add_anisotropy or not args.summary_only) and not args.dtm_dir.is_dir():
        ap.error(f"{args.dtm_dir} is not a folder")
    csv_path = OUT / "dtm_windows.csv"
    if args.summary_only or args.add_anisotropy:
        t = pd.read_csv(csv_path)
        if args.add_anisotropy:
            t = add_anisotropy(t, args.dtm_dir)
            t.to_csv(csv_path, index=False)
    else:
        t = run(args.dtm_dir)
        t.to_csv(csv_path, index=False)
    s = summarise(t)
    (OUT / "dtm_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "per_site"}, indent=1))


if __name__ == "__main__":
    main()
