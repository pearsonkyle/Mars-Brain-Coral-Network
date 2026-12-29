"""Static figures for the paper: freeze-thaw history by latitude and its match to the detections.

Figures written to figures/paper/:
  freeze_thaw_history.png  obliquity, a latitude-time map of freeze-thaw cycles and band means, last 20 Myr
  freeze_thaw_profiles.png detection rate and freeze-thaw totals by latitude, both hemispheres
  spots_maps.png           freeze-thaw cycles, pore-ice water and surface pressure with elevation, and the
                           detection rate against each (needs scripts/export_spots.py)
  globe_panels.png         explorer globes at four tilts and two perihelion seasons, if
                           figures/paper/globe/ holds the captures (web/scripts/capture.cjs globes)

Run scripts/export_history.py first (it downloads the Laskar solution).
Usage: python scripts/make_paper_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.detections import (  # noqa: E402
    STRONG_SEGMENTATION_PERCENT,
    DetectionPoints,
    detection_bands,
    detection_points,
    latitude_rate,
    load_catalog,
)
from climate.history import (  # noqa: E402
    MIN_CYCLES_PER_YEAR,
    SHALLOW_ICE_M,
    follow_history,
    load_laskar,
    mars_years_per_step,
)

ICE_BLUE, TEXT, TEXT2 = "#257de0", "#191919", "#666666"
NORTH, SOUTH = "#1b6ec2", "#c2410c"
RAMP = ["#fdd49e", "#fc8d59", "#e34a33", "#b30000"]
# detections: same hues as the 3D explorer (green confirmed, yellow candidates), darkened for white paper
CONFIRMED, CANDIDATE, CANDIDATE_WEAK = "#1f9d55", "#e0a800", "#f3d98a"
RES = Path("climate/results")
OUT = Path("figures/paper")

plt.rcParams.update({
    "font.size": 9.5, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "figure.dpi": 100,
})


def pick(stem: str) -> Path:
    polar = RES / f"{stem}_polar.npz"
    return polar if polar.exists() else RES / f"{stem}.npz"


def load_model():
    history = load_laskar(Path("climate/data/INSOLN.LA2004.MARS.ASC")).since(20)
    with np.load(pick("freeze_thaw_grid")) as g, np.load(pick("freeze_thaw_buried_0p02m")) as b:
        lat, obl = g["lat"], g["obliquity"]
        z_grid = np.nan_to_num(g["z_ice"], nan=10.0)
        c_grid = b["cycles"][:, :, list(b["thresholds"]).index(250.0)]
    z, c = follow_history(history, obl, z_grid, c_grid)
    ice = z <= SHALLOW_ICE_M
    active = np.where(ice & (c >= MIN_CYCLES_PER_YEAR), c, 0.0)
    return history, lat, ice, active


def band_mean(values: np.ndarray, lat: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    inside = (lat >= band[0]) & (lat <= band[1])
    return values[:, inside].mean(axis=1)


def history_figure(history, lat, ice, active, bands) -> Path:
    t = history.time_kyr / 1000.0
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 2.6, 1.2], "hspace": 0.24})
    ax0, ax1, ax2 = axes
    ax0.plot(t, history.obliquity, color=TEXT, lw=0.6)
    ax0.set_ylabel("Obliquity (°)")
    ax0.set_ylim(10, 50)
    ax0.axhline(25.19, color="#c8c8c8", lw=0.6, zorder=0)

    # Classes: 0 no shallow ice, 1 shallow ice below 250 K, then cycle bins.
    edges = [1, 10, 20, 40, 1000]
    cls = np.where(active > 0, 1 + np.digitize(active, edges), np.where(ice, 1, 0))
    cmap = ListedColormap(["#f4f4f4", "#bcd6f5", *RAMP])
    norm = BoundaryNorm(np.arange(-0.5, 6.5), cmap.N)
    step = 5  # plot every 5th kyr to keep the file light
    ax1.pcolormesh(t[::step], lat, cls[::step].T, cmap=cmap, norm=norm, shading="nearest", rasterized=True)
    for name, (lo, hi) in bands.items():
        for v in (lo, hi):
            ax1.axhline(v, color=TEXT, lw=0.7, ls=(0, (3, 2)))
        ax1.text(t[0] + 0.15, (lo + hi) / 2, f"{name} band", va="center", fontsize=8, color=TEXT,
                 bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1})
    ax1.set_ylabel("Latitude (°)")
    ax1.set_ylim(lat.min(), lat.max())
    ax1.set_yticks([-90, -60, -30, 0, 30, 60, 90])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ["#bcd6f5", *RAMP]]
    labels = ["Ice ≤1 m, <250 K", "1–10", "10–20", "20–40", ">40 cycles/yr"]
    ax1.legend(handles, labels, ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False,
               handlelength=1.2, columnspacing=1.0)

    for name, band in bands.items():
        ax2.plot(t, band_mean(active, lat, band), lw=0.6, color=NORTH if name == "N" else SOUTH, label=f"{name} band")
    ax2.set_ylabel("Cycles per\nMars year")
    ax2.set_xlabel("Time (Myr before present)")
    ax2.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax2.set_xlim(t[0], t[-1])
    for ax in axes:
        ax.tick_params(labelsize=8.5)
    for ax, letter in zip(axes, "abc", strict=True):
        ax.text(-0.13, 1.0, letter, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")
    path = OUT / "freeze_thaw_history.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def counts_panel(ax, pts: DetectionPoints) -> None:
    """Detections per 1° of latitude, stacked: confirmed, strong candidates, weak candidates."""
    edges = np.arange(-90.0, 91.0, 1.0)
    mids = edges[:-1] + 0.5
    conf = pts.kind == "confirmed"
    strong = (pts.kind == "candidate") & pts.strong
    weak = (pts.kind == "candidate") & ~pts.strong
    groups = [
        (conf, CONFIRMED, f"Confirmed ({int(conf.sum())})"),
        (strong, CANDIDATE, f"Candidates ≥{STRONG_SEGMENTATION_PERCENT}% segmented ({int(strong.sum())})"),
        (weak, CANDIDATE_WEAK, f"Weaker candidates ({int(weak.sum())})"),
    ]
    bottom = np.zeros(mids.size)
    for mask, color, label in groups:
        n, _ = np.histogram(pts.lat[mask], edges)
        ax.bar(mids, n, width=0.9, bottom=bottom, color=color, label=label, lw=0)
        bottom += n
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylabel("Detections\nper 1°")
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.2, columnspacing=1.0)


def profiles_figure(history, lat, ice, active, cat, bands, pts: DetectionPoints) -> Path:
    per_step = mars_years_per_step(float(np.median(np.diff(history.time_kyr))))
    real = cat.select({"unvetted", "confirmed", "maybe"}, STRONG_SEGMENTATION_PERCENT)
    rate = latitude_rate(cat.searched_lat, cat.flagged_lat[real], np.arange(-90.0, 91.0, 1.0))
    fig, (c, a, b) = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"hspace": 0.12})
    counts_panel(c, pts)
    a.bar(rate["lat"], np.nan_to_num(rate["rate"]) * 100, width=0.9, color="#4d4d4d")
    a.set_ylabel("Images with brain\nterrain (%)")
    for myr, ls in ((20, "-"), (5, "--")):
        k = history.time_kyr >= -1000.0 * myr
        b.plot(lat, active[k].sum(axis=0) * per_step / 1e6, color="#b30000", lw=1.2, ls=ls, label=f"Last {myr} Myr")
    b.set_ylabel("Freeze–thaw cycles\n(millions)")
    b.set_xlabel("Latitude (°)")
    b.legend(fontsize=8, frameon=False)
    for ax in (a, b):
        for lo, hi in bands.values():
            ax.axvspan(lo, hi, color="#00b894", alpha=0.15, lw=0)
        ax.tick_params(labelsize=8.5)
    b.set_xlim(-90, 90)
    b.set_xticks(np.arange(-90, 91, 30))
    for ax, letter in zip((c, a, b), "abc", strict=True):
        ax.text(-0.1, 1.0, letter, transform=ax.transAxes, fontweight="bold", fontsize=11, va="top")
    path = OUT / "freeze_thaw_profiles.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def globe_panels(src: Path) -> Path | None:
    files = {(lp, obl): src / f"globe_lp{lp}_obl{obl}.png" for lp in (251, 71) for obl in (15, 25, 35, 45)}
    if not all(f.exists() for f in files.values()):
        return None
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), gridspec_kw={"wspace": 0.02, "hspace": 0.08})
    for r, (lp, season) in enumerate(((251, "Perihelion in\nsouthern summer (today)"),
                                       (71, "Perihelion in\nnorthern summer"))):
        for c, obl in enumerate((15, 25, 35, 45)):
            ax = axes[r, c]
            img = plt.imread(files[(lp, obl)])
            ax.imshow(img)
            ax.set_axis_off()
            if r == 0:
                ax.set_title(f"{obl}° obliquity", fontsize=9, color="#e8e6e1")
        axes[r, 0].text(-0.04, 0.5, season, transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right",
                        fontsize=8, color="#e8e6e1")
    path = OUT / "globe_panels.png"
    fig.savefig(path, bbox_inches="tight", facecolor="#0e1117")
    plt.close(fig)
    return path


def spots_figure(cat, bands, pts: DetectionPoints) -> Path | None:
    path_npz = RES / "spots_1deg.npz"
    if not path_npz.exists():
        return None
    import csv

    from matplotlib.colors import LinearSegmentedColormap

    m = np.load(path_npz)
    lon, lat = m["lon"], m["lat"]
    plon = (pts.lon + 180) % 360 - 180
    weak = (pts.kind == "candidate") & ~pts.strong
    strong = (pts.kind == "candidate") & pts.strong
    conf = pts.kind == "confirmed"
    panels = [
        ("cycles_250", "Freeze–thaw cycles, last 20 Myr (millions)", LinearSegmentedColormap.from_list("c", RAMP)),
        ("water_cm", "Pore-ice water in the top metre, 20 Myr mean (cm)",
         LinearSegmentedColormap.from_list("w", ["#deebf7", "#9ecae1", "#4292c6", "#08458f"])),
        ("elevation", "Elevation (km); contour: 611 Pa", plt.get_cmap("gist_earth")),
    ]
    fig = plt.figure(figsize=(7.2, 8.4))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.9], width_ratios=[1, 0.03], hspace=0.32, wspace=0.03)
    for r, (key, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[r, 0])
        data = m[key] / 1000.0 if key == "elevation" else np.where(m[key] > 0, m[key], np.nan)
        im = ax.imshow(data, extent=(-180, 180, -90, 90), cmap=cmap, aspect="auto", interpolation="nearest")
        if key == "elevation":
            ax.contour(lon, lat, m["pressure"], levels=[611.657], colors="white", linewidths=0.6)
        ax.scatter(plon[weak], pts.lat[weak], s=1.2, c=CANDIDATE_WEAK, linewidths=0, zorder=3)
        ax.scatter(plon[strong], pts.lat[strong], s=3, c=CANDIDATE, edgecolors="#111111", linewidths=0.2, zorder=4)
        ax.scatter(plon[conf], pts.lat[conf], s=6, c=CONFIRMED, edgecolors="#111111", linewidths=0.3, zorder=5)
        for lo, hi in bands.values():
            for v in (lo, hi):
                ax.axhline(v, color="#111111", lw=0.5, ls=(0, (3, 2)))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_yticks([-60, -30, 0, 30, 60])
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.tick_params(labelsize=8)
        fig.colorbar(im, cax=fig.add_subplot(gs[r, 1]))
        ax.text(-0.08, 1.05, "abcd"[r], transform=ax.transAxes, fontweight="bold", fontsize=11)
    marks = [
        plt.Line2D([], [], ls="", marker="o", ms=4, mfc=CONFIRMED, mec="#111111", mew=0.3,
                   label=f"Confirmed ({int(conf.sum())})"),
        plt.Line2D([], [], ls="", marker="o", ms=3, mfc=CANDIDATE, mec="#111111", mew=0.2,
                   label=f"Candidate ≥{STRONG_SEGMENTATION_PERCENT}% segmented ({int(strong.sum())})"),
        plt.Line2D([], [], ls="", marker="o", ms=2, mfc=CANDIDATE_WEAK, mec="none",
                   label=f"Weaker candidate ({int(weak.sum())})"),
        plt.Line2D([], [], color="#111111", lw=0.6, ls=(0, (3, 2)), label="Brain terrain bands"),
    ]
    fig.legend(handles=marks, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=4, fontsize=7, frameon=False,
               handletextpad=0.3, columnspacing=1.0)
    ax = fig.add_subplot(gs[3, :])
    with open(RES / "spots_detection.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["map"] in ("elevation", "water_cm")]
    for name, color, label, scale in (("elevation", "#4d4d4d", "elevation (km)", 1e-3),
                                      ("water_cm", "#2171b5", "pore-ice water (cm)", 1.0)):
        sel = [r for r in rows if r["map"] == name]
        mids = [(float(r["bin_lo"]) + float(r["bin_hi"])) / 2 * scale for r in sel]
        ax.plot(range(len(sel)), [100 * float(r["detection_rate"]) for r in sel], "o-", color=color,
                label=f"{label}: " + ", ".join(f"{v:.1f}" for v in mids))
    ax.set_xticks(range(5), ["lowest fifth", "2nd", "3rd", "4th", "highest fifth"])
    ax.set_ylabel("Images with brain\nterrain (%)")
    ax.set_title("Detection rate in images at 25–60° latitude, by fifths of each map (bin centres in legend)",
                 fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
    ax.text(-0.08, 1.05, "d", transform=ax.transAxes, fontweight="bold", fontsize=11)
    path = OUT / "spots_maps.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cat = load_catalog(Path("output/statevector.json"), Path("Brain Coral Assessment - Revised_Table.csv"))
    pts = detection_points(cat)
    found = detection_bands(pts)
    bands = {"N": found["north"], "S": found["south"]}
    history, lat, ice, active = load_model()
    print(history_figure(history, lat, ice, active, bands))
    print(profiles_figure(history, lat, ice, active, cat, bands, pts))
    print(globe_panels(OUT / "globe"))
    print(spots_figure(cat, bands, pts))
    per_kyr = mars_years_per_step(1.0)
    summary = {}
    for name, band in bands.items():
        for m in (5, 20):
            recent = active[history.time_kyr >= -1000 * m]
            total = band_mean(recent, lat, band).sum() * per_kyr / 1e6
            summary[f"{name}_{m}myr_million_cycles"] = round(float(total), 2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
