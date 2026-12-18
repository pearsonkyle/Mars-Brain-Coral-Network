"""Thin cracks in the 0.25 m images: is there a crack net finer than the cells, which a 1 m DTM cannot see?

The DTM junction test (``cellsize/junctions.py``) found brain coral's troughs open, not a closed crack net, but
a 1 m post DTM misses cracks narrower than about 3 m. Here the HiRISE images themselves, at 0.25 m, are
searched for thin dark lines (``brainterrain.lineaments``) in three sets:

* ``inside``: the survey's brain coral windows (``results/windows.csv``), the central 128 m of each;
* ``outside``: the ground beside brain coral in the same images (``results/controls/outside_windows.csv``);
* ``phoenix``: the Phoenix landing site (68.2 N, 234.3 E), where thermal contraction polygons 3-6 m across
  were seen from orbit and from the lander (Mellon et al. 2008, 2009): the positive control. Images of the
  same season and sun as the brain coral images (incidence 48-51 deg, frost-free northern summer).

Only the JPEG 2000 packets of each window are downloaded (``jp2_stream``). Writes ``results/thin_cracks.csv``,
``results/thin_cracks_summary.json`` and, with ``--figure``, ``figures/fig_thin_cracks.{png,pdf}``.

    python cellsize/thin_cracks.py --per-image 2 --workers 4 --figure
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "python" / "src"))

from brainterrain import cells
from brainterrain import lineaments as ln

import jp2_stream as js
from cellsize.survey import _get, _retry, parse_label, rdr_url

OUT = ROOT / "cellsize" / "results"
FIG = ROOT / "cellsize" / "figures"
CROP = 512  # central 128 m of each 256 m window at 0.25 m
# Phoenix landing site, northern summer, sun 48-51 deg from the zenith (RDR index, RATIONALE "Phoenix ...").
PHOENIX = ["PSP_008591_2485", "ESP_017716_2485", "ESP_026643_2485", "ESP_018138_2485"]
PHOENIX_WINDOWS = 6
FINE_DOMINANT_M = (
    7.0  # the window's strongest ring is itself at the small-polygon scale
)
COLUMNS = [
    "set",
    "id",
    "window",
    "row0",
    "col0",
    "pixel_m",
    "incidence_deg",
    "sun_azimuth_deg",
    "cell_wavelength_m",
    "spacing_m",
    "line_m_per_m2",
    "junctions",
    "junctions_per_cell",
    "ends_per_junction",
    "t_share",
    "y_share",
    "sun_alignment",
    "line_fraction",
    "main_wavelength_m",
    "fine_found",
    "fine_wavelength_m",
    "fine_peak_ratio",
    "fine_significance",
]
_lock = threading.Lock()


def _crop(r0: int, c0: int, size: int) -> tuple[int, int, int, int]:
    off = (size - CROP) // 2
    return r0 + off, c0 + off, r0 + off + CROP, c0 + off + CROP


def phoenix_regions(
    layout: js.CodestreamLayout, n: int
) -> list[tuple[int, int, int, int]]:
    """``n`` crops down the middle column of an image, from a fifth to four fifths of its height."""
    h, w = layout.height - layout.y0, layout.width - layout.x0
    c0 = w // 2 - CROP // 2
    return [
        (int(f * h) - CROP // 2, c0, int(f * h) + CROP // 2, c0 + CROP)
        for f in np.linspace(0.2, 0.8, n)
    ]


def run_image(
    obs: str, jobs: list[dict[str, object]], thumbs: Path | None
) -> list[dict[str, object]]:
    """Fetch the crops of one image and measure their lines."""
    import glymur

    label = parse_label(_get(rdr_url(obs, ".LBL")).decode("latin-1"))
    if abs(label["pixel_m"] - 0.25) > 1e-6:
        return []
    url = rdr_url(obs, ".JP2")
    layout = _retry(lambda: js.read_header(url))
    if not jobs:  # the Phoenix control: crops placed on the image
        jobs = [
            {"set": "phoenix", "window": k, "region": r, "cell_wavelength_m": np.nan}
            for k, r in enumerate(phoenix_regions(layout, PHOENIX_WINDOWS))
        ]
    stream = _retry(
        lambda: js.build_region_codestream(
            layout, [j["region"] for j in jobs], js.http_fetcher(url), max_gap=4096
        )
    )
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{obs}.j2k"
        path.write_bytes(stream)
        jp = glymur.Jp2k(str(path))
        for j in jobs:
            r0, c0, r1, c1 = j["region"]  # type: ignore[misc]
            patch = jp[r0:r1, c0:c1]
            if (patch > 0).mean() < 0.99:
                continue
            data = patch.astype(np.float64)
            res, sk = ln.lines(data, label["pixel_m"], label["sub_solar_azimuth_deg"])
            main = cells.measure_wavelength(data, label["pixel_m"])
            fine = cells.fine_ring(data, label["pixel_m"])
            rows.append(
                {
                    "set": j["set"],
                    "id": obs,
                    "window": j["window"],
                    "row0": r0,
                    "col0": c0,
                    "pixel_m": label["pixel_m"],
                    "incidence_deg": label["incidence_deg"],
                    "sun_azimuth_deg": label["sub_solar_azimuth_deg"],
                    "cell_wavelength_m": j["cell_wavelength_m"],
                    "spacing_m": round(res.spacing_m, 3),
                    "line_m_per_m2": round(res.line_m_per_m2, 4),
                    "junctions": res.junctions,
                    "junctions_per_cell": round(res.junctions_per_cell, 3),
                    "ends_per_junction": round(res.ends_per_junction, 3),
                    "t_share": round(res.t_share, 3),
                    "y_share": round(res.y_share, 3),
                    "sun_alignment": round(res.sun_alignment, 3),
                    "line_fraction": round(res.line_fraction, 4),
                    "main_wavelength_m": round(main.wavelength_m, 3),
                    "fine_found": fine.found,
                    "fine_wavelength_m": round(fine.wavelength_m, 3),
                    "fine_peak_ratio": round(fine.peak_ratio, 2),
                    "fine_significance": round(fine.significance, 1),
                }
            )
            if thumbs is not None:
                np.savez_compressed(
                    thumbs / f"{j['set']}_{obs}_w{j['window']}.npz",
                    img=patch.astype(np.uint16),
                    sk=sk,
                )
    return rows


def plan(per_image: int) -> dict[str, list[dict[str, object]]]:
    """Crops per image: the first ``per_image`` significant brain coral windows and as many beside."""
    jobs: dict[str, list[dict[str, object]]] = {}
    w = pd.read_csv(OUT / "windows.csv")
    w = w[(w["pixel_m"] == 0.25) & w["significant"].astype(bool)]
    o = pd.read_csv(OUT / "controls" / "outside_windows.csv")
    o = o[o["pixel_m"] == 0.25]
    for name, t in (("inside", w), ("outside", o)):
        for obs, g in t.groupby("id"):
            for r in g.sort_values("window").head(per_image).itertuples():
                jobs.setdefault(str(obs), []).append(
                    {
                        "set": name,
                        "window": int(r.window),
                        "region": _crop(int(r.row0), int(r.col0), int(r.size_px)),
                        "cell_wavelength_m": float(r.wavelength_m)
                        if name == "inside"
                        else np.nan,
                    }
                )
    for obs in PHOENIX:
        jobs[obs] = []
    return jobs


def summarise(t: pd.DataFrame) -> dict[str, object]:
    out: dict[str, object] = {"crop_m": CROP * 0.25, "sets": {}}
    for name, g in t.groupby("set"):
        fin = g[np.isfinite(g["spacing_m"])]
        out["sets"][name] = {  # type: ignore[index]
            "windows": len(g),
            "images": int(g["id"].nunique()),
            "spacing_m_median": round(float(fin["spacing_m"].median()), 2)
            if len(fin)
            else None,
            "spacing_m_q25": round(float(fin["spacing_m"].quantile(0.25)), 2)
            if len(fin)
            else None,
            "spacing_m_q75": round(float(fin["spacing_m"].quantile(0.75)), 2)
            if len(fin)
            else None,
            "junctions_per_cell_median": round(
                float(g["junctions_per_cell"].median()), 2
            ),
            "ends_per_junction": round(
                float(g["ends_per_junction"].replace(np.inf, np.nan).median()), 2
            ),
            "sun_alignment_median": round(float(g["sun_alignment"].median()), 3),
            "fine_ring_share": round(float(g["fine_found"].astype(bool).mean()), 3),
            "fine_ring_images": int(g[g["fine_found"].astype(bool)]["id"].nunique()),
            "fine_wavelength_m_median": round(float(g["fine_wavelength_m"].median()), 2)
            if g["fine_found"].astype(bool).any()
            else None,
            "fine_peak_ratio_median": round(float(g["fine_peak_ratio"].median()), 2),
            "main_wavelength_m_median": round(
                float(g["main_wavelength_m"].median()), 2
            ),
            "fine_dominant_share": round(
                float((g["main_wavelength_m"] <= FINE_DOMINANT_M).mean()), 3
            ),
            "fine_dominant_windows": int(
                (g["main_wavelength_m"] <= FINE_DOMINANT_M).sum()
            ),
            "fine_dominant_images": int(
                g[g["main_wavelength_m"] <= FINE_DOMINANT_M]["id"].nunique()
            ),
            "incidence_deg_median": round(float(g["incidence_deg"].median()), 1),
            "closed_net_share": round(
                float(
                    (
                        (g["ends_per_junction"] < 0.5)
                        & (g["sun_alignment"].abs() < 0.2)
                    ).mean()
                ),
                3,
            ),
        }
    fi = t[(t["set"] == "inside") & t["fine_found"].astype(bool)]
    if len(fi):
        q = fi["cell_wavelength_m"] / fi["fine_wavelength_m"]
        out["inside_cell_over_fine"] = round(float(q.median()), 2)
        out["inside_fine_below_5_5m"] = int((fi["fine_wavelength_m"] < 5.5).sum())
        out["inside_fine_near_harmonic_share"] = round(
            float(np.any([np.abs(q / m - 1) < 0.1 for m in (2, 3, 4)], axis=0).mean()),
            3,
        )
    for name in ("outside", "phoenix"):
        g = t[(t["set"] == name) & t["fine_found"].astype(bool)]
        out[f"{name}_fine_below_5_5m"] = int((g["fine_wavelength_m"] < 5.5).sum())
    ins = t[(t["set"] == "inside") & np.isfinite(t["spacing_m"])]
    if len(ins):
        out["inside_spacing_over_cell"] = round(
            float((ins["spacing_m"] / ins["cell_wavelength_m"]).median()), 3
        )
    return out


def figure(t: pd.DataFrame, thumbs: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        ("phoenix", "Phoenix site (3-6 m polygons)"),
        ("inside", "Brain coral"),
        ("outside", "Ground beside brain coral"),
    ]
    colors = {"phoenix": "#1971c2", "inside": "#e8590c", "outside": "#868e96"}
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.6), dpi=150)
    for k, (name, title) in enumerate(names):
        g = t[t["set"] == name]
        if not len(g):
            continue
        r = g.iloc[
            (g["main_wavelength_m"] - g["main_wavelength_m"].median()).abs().argmin()
        ]
        f = thumbs / f"{name}_{r['id']}_w{int(r['window'])}.npz"
        if f.exists():
            img = np.load(f)["img"][:256, :256].astype(float)
            lo, hi = np.percentile(img, [1, 99])
            ax[0, k].imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=(0, 64, 64, 0))
        ax[0, k].set_title(
            f"{title}\n{r['id']}: strongest ring {r['main_wavelength_m']:.1f} m",
            fontsize=9,
        )
        ax[0, k].set_xlabel("Distance (m)")
    ax[0, 0].set_ylabel("Distance (m)")
    bins = np.geomspace(2, 40, 25)
    for name, title in names:
        g = t[t["set"] == name]
        ax[1, 0].hist(
            g["main_wavelength_m"].dropna(),
            bins=bins,
            density=True,
            histtype="step",
            lw=1.8,
            color=colors[name],
            label=title,
        )
    ax[1, 0].axvspan(3, 6, color="#1971c2", alpha=0.08, lw=0)
    ax[1, 0].set(
        xscale="log",
        xlabel="Strongest ring in the window (m)",
        ylabel="Windows (density)",
        title="Dominant scale",
    )
    ax[1, 0].set_xticks([2, 3, 5, 10, 20, 40], ["2", "3", "5", "10", "20", "40"])
    ax[1, 0].minorticks_off()
    ax[1, 0].legend(fontsize=7)
    x = np.arange(3)
    dom = [
        float((t[t["set"] == n]["main_wavelength_m"] <= FINE_DOMINANT_M).mean())
        for n, _ in names
    ]
    any_ = [float(t[t["set"] == n]["fine_found"].astype(bool).mean()) for n, _ in names]
    ax[1, 1].bar(
        x - 0.2,
        dom,
        0.4,
        color=[colors[n] for n, _ in names],
        label="Fine scale dominant",
    )
    ax[1, 1].bar(
        x + 0.2,
        any_,
        0.4,
        color="white",
        edgecolor=[colors[n] for n, _ in names],
        hatch="//",
        label="Fine ring present (1.5-7 m)",
    )
    ax[1, 1].set_xticks(x, ["Phoenix", "Brain coral", "Beside"])
    ax[1, 1].set(ylabel="Share of windows", ylim=(0, 1.05), title="Rings of 1.5-7 m")
    ax[1, 1].legend(fontsize=7)
    ins = t[(t["set"] == "inside") & t["fine_found"].astype(bool)]
    ax[1, 2].scatter(
        ins["cell_wavelength_m"], ins["fine_wavelength_m"], s=12, c=colors["inside"]
    )
    cw = np.array([6, 35])
    for m, ls in ((1, "-"), (2, "--"), (3, ":"), (4, "-.")):
        ax[1, 2].plot(
            cw, cw / m, c="k", lw=0.6, ls=ls, label=f"cell / {m}" if m > 1 else "cell"
        )
    ax[1, 2].set(
        xscale="log",
        yscale="log",
        ylim=(1.5, 8),
        xlabel="Cell wavelength, survey (m)",
        ylabel="Fine ring (m)",
        title="Brain coral windows with a fine ring",
    )
    ax[1, 2].set_xticks([6, 10, 20, 30], ["6", "10", "20", "30"])
    ax[1, 2].set_yticks([2, 3, 4, 6], ["2", "3", "4", "6"])
    ax[1, 2].minorticks_off()
    ax[1, 2].legend(fontsize=7)
    fig.suptitle(
        "HiRISE at 0.25 m: Phoenix-site polygons against brain coral and the ground beside it",
        fontsize=11,
    )
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig_thin_cracks.png", dpi=150, facecolor="white")
    fig.savefig(FIG / "fig_thin_cracks.pdf", facecolor="white")
    plt.close(fig)
    t[
        [
            "set",
            "id",
            "window",
            "cell_wavelength_m",
            "main_wavelength_m",
            "fine_found",
            "fine_wavelength_m",
            "fine_peak_ratio",
        ]
    ].to_csv(FIG / "fig_thin_cracks.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--per-image", type=int, default=2, help="windows per image and set (1-8)"
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N images only (0: all)")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument(
        "--summary-only", action="store_true", help="summarise an existing CSV"
    )
    args = ap.parse_args()
    if not 1 <= args.per_image <= 8:
        ap.error("--per-image must be 1 to 8")
    if not 1 <= args.workers <= 16:
        ap.error("--workers must be 1 to 16")
    out_csv = OUT / "thin_cracks.csv"
    thumbs = Path(tempfile.gettempdir()) / "thin_cracks_thumbs"
    thumbs.mkdir(exist_ok=True)
    if not args.summary_only:
        jobs = plan(args.per_image)
        ids = list(jobs)
        if args.limit:
            ids = PHOENIX + [i for i in ids if i not in PHOENIX][: args.limit]
        with out_csv.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, COLUMNS)
            wr.writeheader()
            with ThreadPoolExecutor(args.workers) as ex:
                futs = {ex.submit(run_image, i, jobs[i], thumbs): i for i in ids}
                for n, f in enumerate(as_completed(futs), 1):
                    try:
                        rows = f.result()
                    except Exception as e:  # noqa: BLE001 - report and go on with the other images
                        print(f"{futs[f]}: {e}", file=sys.stderr)
                        continue
                    with _lock:
                        wr.writerows(rows)
                        fh.flush()
                    print(
                        f"[{n}/{len(ids)}] {futs[f]}: {len(rows)} windows", flush=True
                    )
    t = pd.read_csv(out_csv)
    s = summarise(t)
    (OUT / "thin_cracks_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    if args.figure:
        figure(t, thumbs)


if __name__ == "__main__":
    main()
