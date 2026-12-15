"""Make the climate-vs-detection figures.

Inputs: output/statevector.json, the assessment CSV, climate/results/freeze_thaw_grid.npz
and (optionally) the Mars-Rock-Detector output directory.

Usage: python scripts/make_climate_figures.py --rocks ../Mars-Rock-Detector/output
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from climate.detections import STRONG_SEGMENTATION_PERCENT, latitude_rate, load_catalog  # noqa: E402
from climate.epochs import EPOCHS, arcsine_weights, epoch_average  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
TEXT, TEXT2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", "#9cc3f0", "#257de0", "#0b3d7a"])
BAND = (33.7, 45.4)  # 5-95% of confirmed + strong candidate detections at 25-60°N (detection_bands)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "figure.dpi": 100,
})


def shade_band(ax: plt.Axes, label: bool = False) -> None:
    ax.axvspan(*BAND, color=ORANGE, alpha=0.12, lw=0, label="Confirmed band (35-44°N)" if label else None)


def fig_detection_rate(cat, edges: np.ndarray, purity: float, out: Path) -> dict:
    conf = latitude_rate(cat.searched_lat, cat.vetted_lat[cat.vetted_label == "confirmed"], edges)
    strong = cat.select({"unvetted"}, STRONG_SEGMENTATION_PERCENT)
    cand = latitude_rate(cat.searched_lat, cat.flagged_lat[strong], edges)
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    shade_band(ax, label=True)
    x = conf["lat"]
    err_c = 100 * np.abs(np.vstack([conf["rate"] - conf["lo"], conf["hi"] - conf["rate"]]))
    err_k = 100 * purity * np.abs(np.vstack([cand["rate"] - cand["lo"], cand["hi"] - cand["rate"]]))
    ax.errorbar(x, 100 * conf["rate"], yerr=err_c,
                color=BLUE, lw=2, marker="o", ms=4, capsize=0, label="Confirmed by eye")
    ax.errorbar(x, 100 * purity * cand["rate"], yerr=err_k,
                color=ORANGE, lw=2, marker="s", ms=4, capsize=0, label=f"Unvetted candidates × {purity:.0%} purity")
    ax.set_ylabel("Images with brain terrain (%)")
    ax.set_title("Brain terrain detection rate by latitude, normalised by HiRISE coverage", loc="left", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    axn.bar(x, conf["n_searched"], width=np.diff(edges) * 0.85, color=GREY)
    axn.set_ylabel("Images\nsearched")
    axn.set_xlabel("Latitude (°)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"confirmed": conf, "candidates": cand}


def fig_heatmaps(g: dict, bur: dict, out: Path) -> None:
    """Three lat x obliquity panels: equilibrium ice depth, peak T of shallow ice, brine-range cycles."""
    lat, obl = g["lat"], g["obliquity"]
    z_cm = 100 * np.nanmin(g["z_ice"], axis=0)  # shallowest over the two perihelia
    tmax = np.nanmax(bur["tmax_ice"], axis=0)
    cyc = np.nanmax(bur["cycles"][:, :, 1, :], axis=0)
    depth_cm = 100 * float(bur["probe_depth"].flat[0])
    panels = [
        (z_cm, "Equilibrium ice-table depth (cm)", SEQ.reversed(), (0, 150), "grey = ice not stable"),
        (tmax, f"Peak temperature of ice buried at {depth_cm:.0f} cm (K)", SEQ, (200, 273), None),
        (cyc, f"Cycles per year past 250 K, ice at {depth_cm:.0f} cm", SEQ, (0, max(1.0, np.nanmax(cyc))), None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (data, title, cmap, (vmin, vmax), note) in zip(axes, panels, strict=True):
        cmap = cmap.copy()
        cmap.set_bad("#e4e4e4")
        mesh = ax.pcolormesh(lat, obl, np.ma.masked_invalid(data), cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
        for b in BAND:
            ax.axvline(b, color=ORANGE, lw=1.5, ls="--")
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("Latitude (°)")
        ax.grid(False)
        fig.colorbar(mesh, ax=ax, pad=0.01)
        if note:
            ax.text(0, obl[0] + 0.5, note, ha="center", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("Obliquity (°)")
    fig.suptitle("Ground-ice model over latitude and obliquity, worst case of the two perihelion phases "
                 "(dashed: confirmed brain terrain band)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_rate_fine_and_host(cat, out: Path, csv_out: Path) -> None:
    """Step 1: 1-degree detection rate, and the rate inside vs outside glacial-host images."""
    real = cat.select({"unvetted", "confirmed", "maybe"}, STRONG_SEGMENTATION_PERCENT)
    e1 = np.arange(-70.0, 71.0, 1.0)
    fine = latitude_rate(cat.searched_lat, cat.flagged_lat[real], e1)
    e2 = np.arange(20.0, 62.5, 2.5)
    host = latitude_rate(cat.searched_lat[cat.searched_glacial], cat.flagged_lat[real & cat.flagged_glacial], e2)
    other = latitude_rate(cat.searched_lat[~cat.searched_glacial], cat.flagged_lat[real & ~cat.flagged_glacial], e2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    shade_band(a1, label=True)
    a1.fill_between(fine["lat"], 100 * fine["lo"], 100 * fine["hi"], color=BLUE, alpha=0.18, lw=0, step="mid")
    a1.step(fine["lat"], 100 * fine["rate"], where="mid", color=BLUE, lw=1.6, label="Flagged images, not rejected")
    a1.set_xlim(-70, 70)
    a1.set_xlabel("Latitude (°), 1° bins")
    a1.set_ylabel("Images with brain terrain (%)")
    a1.set_title("Detection rate in 1° bins (band: 68% Wilson interval)", loc="left", fontsize=10, color=TEXT)
    a1.legend(frameon=False, fontsize=8, loc="upper left")
    shade_band(a2)
    for res, col, lab in ((host, ORANGE, "Images targeting LVF / CCF / LDA"), (other, GREY, "All other images")):
        ok = res["n_searched"] >= 10
        a2.errorbar(res["lat"][ok], 100 * res["rate"][ok],
                    yerr=100 * np.abs(np.vstack([res["rate"] - res["lo"], res["hi"] - res["rate"]]))[:, ok],
                    color=col, lw=2, marker="o", ms=4, capsize=0, label=lab)
    a2.set_xlabel("Latitude (°N), 2.5° bins, ≥10 images")
    a2.set_title("Inside vs outside glacial host terrain", loc="left", fontsize=10, color=TEXT)
    a2.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    with open(csv_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lat_centre", "n_searched", "n_detected", "rate", "rate_lo68", "rate_hi68"])
        for i in range(fine["lat"].size):
            w.writerow([fine["lat"][i], fine["n_searched"][i], fine["n_detected"][i],
                        *(round(float(fine[k][i]), 5) for k in ("rate", "lo", "hi"))])
    with open(csv_out.with_name("detection_rate_glacial_host.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lat_centre", "host_searched", "host_detected", "host_rate", "other_searched",
                    "other_detected", "other_rate"])
        for i in range(host["lat"].size):
            w.writerow([host["lat"][i], host["n_searched"][i], host["n_detected"][i], round(float(host["rate"][i]), 5),
                        other["n_searched"][i], other["n_detected"][i], round(float(other["rate"][i]), 5)])


def fig_surfaces(eq: dict, bur: dict, out: Path) -> None:
    """Step 2: ice depth, peak T at that depth, and 2 cm brine-range cycles, for dusty vs rocky ground."""
    lat, obl, names = eq["lat"], eq["obliquity"], [str(n) for n in eq["surfaces"]]
    z = 100 * np.nanmin(eq["z_ice"], axis=0)  # (obl, surf, lat), shallowest over perihelia
    tmax = np.nanmax(eq["tmax_ice"], axis=0)
    cyc = np.nanmax(bur["cycles"][:, :, 1], axis=0)  # threshold 250 K -> (obl, surf, lat)
    rows = [
        (z, "Equilibrium ice-table depth (cm)", SEQ.reversed(), (0, 250)),
        (tmax, "Peak temperature at the ice table (K)", SEQ, (180, 250)),
        (cyc, "Ice at 2 cm: cycles per year past 250 K", SEQ, (0, max(1.0, float(np.nanmax(cyc))))),
    ]
    fig, axes = plt.subplots(3, len(names), figsize=(5.5 * len(names), 10), sharex=True, sharey=True, squeeze=False)
    for r, (data, title, cmap, (vmin, vmax)) in enumerate(rows):
        cmap = cmap.copy()
        cmap.set_bad("#e4e4e4")
        for c, name in enumerate(names):
            ax = axes[r, c]
            mesh = ax.pcolormesh(lat, obl, np.ma.masked_invalid(data[:, c, :]), cmap=cmap, vmin=vmin, vmax=vmax,
                                 shading="nearest")
            for b in BAND:
                ax.axvline(b, color=ORANGE, lw=1.5, ls="--")
            ti, al = float(eq["surface_inertia"][c]), float(eq["surface_albedo"][c])
            ax.set_title(f"{title}\n{name}: thermal inertia {ti:.0f}, albedo {al:.2f}", loc="left", fontsize=9,
                         color=TEXT)
            ax.grid(False)
            fig.colorbar(mesh, ax=ax, pad=0.01)
        axes[r, 0].set_ylabel("Obliquity (°)")
    for ax in axes[-1]:
        ax.set_xlabel("Latitude (°N)")
    fig.suptitle("Dusty vs rocky ground, 25–60°N (grey: no stable ice; dashed: brain terrain band)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def epoch_profiles(g: dict, bur: dict) -> dict[str, dict[str, np.ndarray]]:
    obl = g["obliquity"]
    shallow = (~np.isnan(g["z_ice"])) & (g["z_ice"] <= 1.0)  # (Lp, obl, lat)
    res = {}
    for name, (mean, amp) in EPOCHS.items():
        w = arcsine_weights(obl, mean, amp)
        res[name] = {
            "ice_fraction": epoch_average(shallow.mean(axis=0).astype(float), w),
            "cycles_250_shallow_ice": epoch_average(bur["cycles"][:, :, 1, :].mean(axis=0), w),
            "cycles_273_shallow_ice": epoch_average(bur["cycles"][:, :, 0, :].mean(axis=0), w),
            "cycles_250_equilibrium_ice": epoch_average(g["cycles"][:, :, 1, :].mean(axis=0), w),
            "tmax_shallow_ice": epoch_average(bur["tmax_ice"].mean(axis=0), w),
        }
    return res


def fig_epochs(g: dict, bur: dict, rates: dict, purity: float, out: Path) -> dict:
    prof = epoch_profiles(g, bur)
    lat = g["lat"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    colors = [BLUE, AQUA]
    for (name, p), col in zip(prof.items(), colors, strict=True):
        axes[0].plot(lat, 100 * p["ice_fraction"], color=col, lw=2, label=name)
        axes[1].plot(lat, p["cycles_250_shallow_ice"], color=col, lw=2, label=name)
    for ax in axes:
        shade_band(ax)
    axes[0].set_ylabel("Time with ice\nwithin 1 m (%)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[0].set_title("Where ice is present and warm enough to cycle, versus where brain terrain is found",
                      loc="left", color=TEXT)
    axes[1].set_ylabel("Cycles past 250 K per\nMars yr, ice at 2 cm")
    axes[1].text(-68, 0.92 * axes[1].get_ylim()[1], "time-averaged over obliquity and both perihelion phases;"
                 " no case reaches 273 K", fontsize=8, color=TEXT2, va="top")
    c = rates["confirmed"]
    axes[2].plot(c["lat"], 100 * c["rate"], color=BLUE, lw=2, marker="o", ms=3, label="Confirmed")
    k = rates["candidates"]
    axes[2].plot(k["lat"], 100 * purity * k["rate"], color=ORANGE, lw=2, marker="s", ms=3,
                 label="Candidates (purity-weighted)")
    axes[2].set_ylabel("Images with\nbrain terrain (%)")
    axes[2].set_xlabel("Latitude (°)")
    axes[2].legend(frameon=False, loc="upper left", fontsize=8)
    axes[2].set_xlim(-70, 70)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return prof


def fig_seasonal(g: dict, out: Path, lat_pick: float = 40.0, label: str = "the ice table", lp_index: int = 1) -> None:
    lat, obl = g["lat"], g["obliquity"]
    j = int(np.argmin(np.abs(lat - lat_pick)))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    picks = [(25.19, GREY, "25° (today)"), (35.0, BLUE, "35°"), (45.0, ORANGE, "45°")]
    for o, col, lab in picks:
        i = int(np.argmin(np.abs(obl - o)))
        dm = g["daily_max_ice"][lp_index, i, :-1, j]  # drop the partial last sol
        depth = g["z_ice"][lp_index, i, j] if "z_ice" in g else float(g["probe_depth"].flat[0])
        ax.plot(np.arange(dm.size), dm, color=col, lw=2, label=f"Obliquity {lab}, ice at {depth*100:.0f} cm")
    for thr in (250, 273):
        ax.axhline(thr, color=TEXT2, lw=1, ls=":")
        ax.text(2, thr + 1, f"{thr} K", fontsize=8, color=TEXT2)
    ax.set_xlabel("Sol of year (from northern spring equinox)")
    ax.set_ylabel("Daily max temperature\nof the ice (K)")
    lp = float(g["ls_perihelion"][lp_index])
    ax.set_title(f"Seasonal warming of {label} at {lat[j]:.0f}°N (perihelion at Ls {lp:.0f}°)", loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_map(cat, g: dict, dem_path: Path, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.6))
    if dem_path.exists():
        dem = plt.imread(dem_path)
        ax.imshow(dem, cmap="Greys_r", extent=[-180, 180, -90, 90], alpha=0.55, vmin=0, vmax=255)
    lon = lambda x: ((x + 180) % 360) - 180  # noqa: E731
    strong = cat.select({"unvetted"}, STRONG_SEGMENTATION_PERCENT)
    ax.scatter(lon(cat.flagged_lon[strong]), cat.flagged_lat[strong], s=8, color=ORANGE, edgecolor="white",
               linewidth=0.4, label="Unvetted candidate (≥0.5% of image segmented)")
    m = cat.vetted_label == "confirmed"
    ax.scatter(lon(cat.vetted_lon[m]), cat.vetted_lat[m], s=14, color=BLUE, edgecolor="white", linewidth=0.5,
               label="Confirmed brain terrain")
    # equatorward limit of shallow (<1 m) ice in the model, per hemisphere
    lat = g["lat"]
    for o, ls in ((25.19, "--"), (35.0, "-")):
        i = int(np.argmin(np.abs(g["obliquity"] - o)))
        ok = (~np.isnan(g["z_ice"][0, i])) & (g["z_ice"][0, i] <= 1.0)
        north = lat[ok & (lat > 0)].min() if np.any(ok & (lat > 0)) else np.nan
        south = lat[ok & (lat < 0)].max() if np.any(ok & (lat < 0)) else np.nan
        for y in (north, south):
            if np.isfinite(y):
                ax.axhline(y, color=AQUA, lw=1.6, ls=ls)
        ax.plot([], [], color=AQUA, ls=ls, label=f"Model limit of ice within 1 m, obliquity {o:.0f}°")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-75, 75)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title("Brain terrain detections and the modelled edge of shallow ground ice", loc="left", color=TEXT)
    ax.legend(frameon=True, fontsize=8, loc="lower left", framealpha=0.9)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_rocks(rock_dir: Path, out: Path, csv_out: Path) -> None:
    from climate.rocks import load_rock_image, ridge_fraction_by_size, size_relief_slope

    edges = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0])
    centres = np.sqrt(edges[:-1] * edges[1:])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rows = []
    for p in sorted(rock_dir.glob("*/rock_data.nc")):
        r = load_rock_image(p, min_diameter=1.5)
        b = r.in_brain
        fb, nb = ridge_fraction_by_size(r.diameter[b], r.rel_elevation[b], edges)
        fo, no = ridge_fraction_by_size(r.diameter[~b], r.rel_elevation[~b], edges)
        fb = np.where(nb >= 50, fb, np.nan)
        fo = np.where(no >= 50, fo, np.nan)
        ax.plot(centres, 100 * fo, color=GREY, lw=1.2, alpha=0.8)
        ax.plot(centres, 100 * fb, color=BLUE, lw=1.6, alpha=0.9)
        sb, eb = size_relief_slope(r.diameter[b], r.rel_elevation[b])
        so, eo = size_relief_slope(r.diameter[~b], r.rel_elevation[~b])
        rows.append([r.name, int(b.sum()), int((~b).sum()), r.area_brain, r.area_background,
                     *np.round(fb, 3), *np.round(fo, 3), round(sb, 4), round(eb, 4), round(so, 4), round(eo, 4)])
    ax.axhline(50, color=TEXT2, lw=1, ls=":")
    ax.plot([], [], color=BLUE, lw=1.6, label="Inside brain terrain (one line per image)")
    ax.plot([], [], color=GREY, lw=1.2, label="Background terrain, same images")
    ax.set_xscale("log")
    ax.set_xticks(centres)
    ax.set_xticklabels([f"{c:.1f}" for c in centres])
    ax.minorticks_off()
    ax.set_xlabel("Rock diameter (m)")
    ax.set_ylabel("Rocks above the local plane (%)")
    ax.set_title("Rocks sit on local highs inside brain terrain, more so for larger rocks", loc="left", color=TEXT)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    head = (["image", "n_brain", "n_background", "area_brain_m2", "area_background_m2"]
            + [f"ridge_frac_brain_{c:.1f}m" for c in centres] + [f"ridge_frac_bg_{c:.1f}m" for c in centres]
            + ["relief_vs_size_brain", "err_brain", "relief_vs_size_bg", "err_bg"])
    with open(csv_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", type=Path, default=Path("climate/results/freeze_thaw_grid.npz"))
    ap.add_argument("--buried", type=Path, default=Path("climate/results/freeze_thaw_buried_0p02m.npz"))
    ap.add_argument("--statevector", type=Path, default=Path("output/statevector.json"))
    ap.add_argument("--assessment", type=Path, default=Path("Brain Coral Assessment - Revised_Table.csv"))
    ap.add_argument("--rocks", type=Path, default=None, help="Mars-Rock-Detector output directory")
    ap.add_argument("--outdir", type=Path, default=Path("figures/climate"))
    ap.add_argument("--purity", type=float, default=0.65,
                    help="fraction of strong candidates confirmed when vetted (measured: 116/179)")
    args = ap.parse_args()
    if not 0 < args.purity <= 1:
        raise SystemExit("--purity must be in (0, 1]")
    args.outdir.mkdir(parents=True, exist_ok=True)
    res_dir = args.grid.parent

    cat = load_catalog(args.statevector, args.assessment)
    edges = np.arange(-70.0, 72.5, 5.0)
    rates = fig_detection_rate(cat, edges, args.purity, args.outdir / "detection_rate_latitude.png")
    with open(res_dir / "detection_rate_latitude.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lat_centre", "n_searched", "n_confirmed", "rate_confirmed", "n_candidates", "rate_candidates"])
        for i in range(edges.size - 1):
            c, k = rates["confirmed"], rates["candidates"]
            w.writerow([c["lat"][i], c["n_searched"][i], c["n_detected"][i], round(float(c["rate"][i]), 5),
                        k["n_detected"][i], round(float(k["rate"][i]), 5)])

    with np.load(args.grid) as data:
        g = {k: data[k] for k in data.files}
    with np.load(args.buried) as data:
        bur = {k: data[k] for k in data.files}
    fig_heatmaps(g, bur, args.outdir / "ice_and_freeze_thaw_grid.png")
    prof = fig_epochs(g, bur, rates, args.purity, args.outdir / "climate_vs_detections.png")
    with open(res_dir / "epoch_profiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        names = list(prof)
        w.writerow(["lat"] + [f"{n} | {k}" for n in names for k in prof[n]])
        for j, la in enumerate(g["lat"]):
            w.writerow([la] + [round(float(prof[n][k][j]), 4) for n in names for k in prof[n]])
    fig_seasonal(bur, args.outdir / "shallow_ice_seasonal_40N.png", label="ice buried at 2 cm")
    fig_map(cat, g, Path("figures/Mars_HRSC_MOLA_BlendDEM_Global_200mp_1024.jpeg"), args.outdir / "detections_map.png")
    fig_rate_fine_and_host(cat, args.outdir / "detection_rate_1deg_and_host.png", res_dir / "detection_rate_1deg.csv")
    step2_eq = res_dir / "step2_surfaces_eq.npz"
    step2_bur = res_dir / "step2_surfaces_buried_0p02m.npz"
    if step2_eq.exists() and step2_bur.exists():
        with np.load(step2_eq) as d1, np.load(step2_bur) as d2:
            fig_surfaces({k: d1[k] for k in d1.files}, {k: d2[k] for k in d2.files},
                         args.outdir / "dusty_vs_rocky_ice.png")
    if args.rocks is not None:
        fig_rocks(args.rocks, args.outdir / "rock_sorting.png", res_dir / "rock_sorting.csv")
    print("figures written to", args.outdir)


if __name__ == "__main__":
    main()
