"""The cell size figure for the story and the paper: size, what goes with it, controls, height.

Reads cellsize/results (images.csv, windows.csv, controls/, dtm_windows.csv, summary.json) and, when
given, the frost heave model's observables (``--heave``), and writes
cellsize/figures/fig_cellsize_story.{png,pdf} with the plotted numbers in fig_cellsize_story_*.csv, and a
copy of the PNG for the story page in site/public/data/cellsize.

    python cellsize/story_figure.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "figures"
SITE = (
    HERE.parent / "site" / "public" / "data" / "cellsize"
)  # the story page shows the PNG

REGION_COLORS = {
    "Deuteronilus–Protonilus–Nilosyrtis Mensae": "#1f6f8b",
    "Utopia and Elysium (80–160°E)": "#8c6bb1",
    "Arcadia (160–240°E)": "#d95f02",
    "Other northern": "#666666",
    "Southern hemisphere": "#1b9e77",
}
SHORT = {
    "Deuteronilus–Protonilus–Nilosyrtis Mensae": "Mensae",
    "Utopia and Elysium (80–160°E)": "Utopia/Elysium",
    "Arcadia (160–240°E)": "Arcadia",
    "Other northern": "other north",
    "Southern hemisphere": "south",
}


def load() -> dict[str, pd.DataFrame | dict]:  # type: ignore[type-arg]
    need = [
        RESULTS / n
        for n in ("images.csv", "windows.csv", "summary.json", "dtm_windows.csv")
    ]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(
            f"missing {', '.join(missing)}: run cellsize/survey.py, dtm.py and analyze.py first"
        )
    img = pd.read_csv(RESULTS / "images.csv")
    return {
        "img": img[img["measured"]],
        "win": pd.read_csv(RESULTS / "windows.csv"),
        "out": pd.read_csv(RESULTS / "controls" / "outside_windows.csv"),
        "rej": pd.read_csv(RESULTS / "controls" / "rejected_windows.csv"),
        "dtm": pd.read_csv(RESULTS / "dtm_windows.csv"),
        "s": json.loads((RESULTS / "summary.json").read_text()),
    }


def by_region(
    ax, img: pd.DataFrame, x: str, label: str, rho: dict, note: str = ""
) -> None:  # type: ignore[type-arg]
    for name, c in REGION_COLORS.items():
        sel = img[(img["region"] == name) & img[x].notna()]
        if len(sel):
            ax.errorbar(
                sel[x],
                sel["wavelength_m"],
                yerr=[
                    sel["wavelength_m"] - sel["wavelength_q25"],
                    sel["wavelength_q75"] - sel["wavelength_m"],
                ],
                fmt="o",
                ms=4,
                color=c,
                ecolor=c,
                elinewidth=0.6,
                alpha=0.85,
                label=f"{SHORT[name]} ({len(sel)})",
            )
    ax.set_yscale("log")
    ax.set_yticks([8, 10, 15, 20, 30, 40])
    ax.get_yaxis().set_major_formatter("{x:g}")
    ax.set_ylim(7, 42)
    ax.set_xlabel(label)
    ax.set_ylabel("Cell wavelength (m)")
    ax.text(
        0.02,
        0.04,
        f"{note}Spearman ρ = {rho['rho']:.2f}, n = {rho['n']}",
        transform=ax.transAxes,
        fontsize=9,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--heave",
        type=Path,
        help="observables.json of the frost heave model (optional)",
    )
    args = ap.parse_args()
    if args.heave is not None and not args.heave.exists():
        raise SystemExit(f"{args.heave} not found")
    d = load()
    img, s, dtm = d["img"], d["s"], d["dtm"]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    heave = s.get(
        "heave"
    )  # written by analyze.py from the frost heave model's observables
    rows = 3 if heave else 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 4.4 * rows), dpi=200)
    fig.suptitle(
        "Brain coral cell size and height on Mars (HiRISE images and DTMs)",
        fontsize=13,
        x=0.02,
        ha="left",
    )

    sp = s["spearman"]
    ax = axes[0, 0]
    by_region(
        ax,
        img.assign(abs_lat=img["lat"].abs()),
        "abs_lat",
        "Latitude north or south (°)",
        sp["lat_north_band"],
        "30–50°N: ",
    )
    ax.set_title("a  Size does not follow latitude", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)

    ax = axes[0, 1]
    by_region(ax, img, "ci_0_1", "SWIM ice consistency, 0–1 m (–1 to 1)", sp["ci_0_1"])
    ax.set_title(
        "b  Finer cells where ice is mapped near the surface", loc="left", fontsize=11
    )

    ax = axes[1, 0]
    edges = np.logspace(np.log10(3), np.log10(45), 40)
    sets = [
        ("inside brain coral", d["win"], "#1f6f8b"),
        ("clear ground within 1 km", d["out"], "#999999"),
        ("look-alikes rejected by eye", d["rej"], "#d95f02"),
    ]
    hist_rows = []
    for name, w, c in sets:
        v = w.loc[w["significant"], "wavelength_m"]
        h, _ = np.histogram(v, edges, density=False)
        frac = h / max(len(v), 1)
        ax.stairs(
            frac,
            edges,
            color=c,
            lw=1.8,
            label=f"{name} ({len(v)} windows, median {v.median():.1f} m)",
        )
        hist_rows += [
            {"set": name, "lo_m": a, "hi_m": b, "fraction": f}
            for a, b, f in zip(edges[:-1], edges[1:], frac)
        ]
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 10, 15, 20, 30, 40])
    ax.get_xaxis().set_minor_formatter("")
    ax.get_xaxis().set_major_formatter("{x:g}")
    ax.set_xlabel("Window wavelength (m)")
    ax.set_ylim(0, 0.17)
    ax.set_ylabel("Fraction of windows")
    ax.set_title(
        "c  The 20 m scale is brain coral's texture, not its surroundings'",
        loc="left",
        fontsize=11,
    )
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    ax = axes[1, 1]
    ins = dtm[
        (dtm["where"] == "inside") & dtm["dtm_significant"] & dtm["relief_m"].notna()
    ]
    outs = dtm[(dtm["where"] == "outside") & dtm["relief_m"].notna()]
    ax.scatter(
        ins["dtm_wavelength_m"],
        ins["relief_m"],
        s=14,
        color="#1f6f8b",
        alpha=0.7,
        label=f"inside brain coral ({len(ins)} windows)",
    )
    site_lam = ins.groupby("site")["dtm_wavelength_m"].median()
    ox = outs["site"].map(site_lam)
    ax.scatter(
        ox,
        outs["relief_m"],
        s=14,
        facecolor="none",
        edgecolor="#999999",
        label=f"beside it, at the site's wavelength ({len(outs)})\ndashed: height ÷ spacing 0.05 and 0.1",
    )
    xs = np.array([8, 40])
    for a in (0.05, 0.1):
        ax.plot(xs, a * xs, ls="--", lw=0.8, color="#555555")
        ax.text(
            min(40, 3.2 / a) + 0.3,
            a * min(40, 3.2 / a),
            f"÷ {a}",
            fontsize=8,
            ha="left",
            va="center",
            color="#555555",
        )
    dt = s["dtm"]
    ax.set_xlim(8, 42.5)
    ax.set_ylim(0, 3.4)
    ax.set_xlabel("Cell wavelength in the DTM (m)")
    ax.set_ylabel("Relief, crest to trough (m)")
    ax.set_title(
        "d  Cells stand 1.4 m tall; height ÷ spacing about 0.07",
        loc="left",
        fontsize=11,
    )
    ax.text(
        0.98,
        0.04,
        f"{dt['sites']} DTMs, 1 m posts\nrelief {dt['relief_m']['median']:.2f} m, ratio {dt['aspect_relief_over_wavelength']['median']:.3f}\n"
        f"ρ(relief, wavelength) = {dt['relief_vs_wavelength_spearman_windows']:.2f}\n"
        f"{dt['relief_inside_over_outside']['geo_mean']:.1f}× the ground beside",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    if heave:
        heave_panels(axes[2], heave, s)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_cellsize_story.png")
    fig.savefig(OUT / "fig_cellsize_story.pdf")
    SITE.mkdir(parents=True, exist_ok=True)
    fig.savefig(SITE / "fig_cellsize_story.png", dpi=150)
    img[
        [
            "id",
            "lat",
            "lon360",
            "region",
            "ci_0_1",
            "wavelength_m",
            "wavelength_q25",
            "wavelength_q75",
        ]
    ].to_csv(OUT / "fig_cellsize_story_images.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(OUT / "fig_cellsize_story_controls.csv", index=False)
    pd.concat(
        [ins.assign(set="inside"), outs.assign(set="outside", dtm_wavelength_m=ox)]
    )[["set", "site", "row0", "col0", "dtm_wavelength_m", "relief_m"]].to_csv(
        OUT / "fig_cellsize_story_dtm.csv", index=False
    )
    print(f"wrote {OUT / 'fig_cellsize_story.png'}")


def heave_panels(axes, h: dict, s: dict) -> None:  # type: ignore[type-arg]
    """e: the thickness each process needs for 20 m cells against what thaws; f: shape, model against measured."""
    ax = axes[0]
    L = h["layer_m_for_measured"]
    rows = [
        (
            "frost heave model: freezing layer",
            L["p10"],
            L["p90"],
            L["median"],
            "#d95f02",
        ),
        (
            "Rayleigh convection (Ray et al. 1983)",
            h["rayleigh_layer_m"],
            h["rayleigh_layer_m"],
            h["rayleigh_layer_m"],
            "#d95f02",
        ),
        (
            "cracks: ice table depth (Mellon et al. 2008)",
            *h["crack_ice_table_m"],
            sum(h["crack_ice_table_m"]) / 2,
            "#1f6f8b",
        ),
        (
            "climate model: thaw depth at 40°N, 20 Myr",
            *h["climate_thaw_m"],
            sum(h["climate_thaw_m"]) / 2,
            "#555555",
        ),
    ]
    for y, (name, lo, hi, mid, c) in enumerate(rows):
        ax.plot([lo, hi], [y, y], color=c, lw=6, alpha=0.5, solid_capstyle="butt")
        ax.plot([mid], [y], "o", color=c)
        ax.text(lo / 1.25, y, name, ha="right", va="center", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.0008, 40)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["1 cm", "10 cm", "1 m", "10 m"])
    ax.set_xlabel(
        "Depth or thickness (frost heave bar: the layer for the images' p10–p90 wavelength)"
    )
    ax.set_title(
        "e  Sorting needs metres of freezing ground; cracking needs centimetres",
        loc="left",
        fontsize=11,
    )

    ax = axes[1]
    labels = {
        "Ring width (half width ÷ peak wavenumber)": "ring width",
        "Anisotropy on level ground": "anisotropy (heights)",
        "Relief ÷ wavelength": "relief ÷ wavelength",
        "Spread between images, p90 ÷ p10 of wavelength": "spread p90 ÷ p10 − 1",
    }
    rows2 = [
        r for r in h["rows"] if r["quantity"] in labels and r["measured"] is not None
    ]
    for y, r in enumerate(rows2):
        shift = 1.0 if r["quantity"].startswith("Spread") else 0.0
        lo, hi = r["model"][0] - shift, r["model"][1] - shift
        ax.plot(
            [lo, hi],
            [y, y],
            color="#d95f02",
            lw=6,
            alpha=0.5,
            solid_capstyle="butt",
            label="frost heave model, level ground" if y == 0 else None,
        )
        ax.plot(
            [r["measured"] - shift],
            [y],
            "D",
            color="#1f6f8b",
            ms=7,
            label="brain coral" if y == 0 else None,
        )
    ax.set_yticks(range(len(rows2)))
    ax.set_yticklabels([labels[r["quantity"]] for r in rows2])
    ax.set_xlim(0, 0.65)
    ax.set_xlabel("Value (dimensionless)")
    ax.set_title(
        "f  Same ring, flatter relief than sorting makes", loc="left", fontsize=11
    )
    ax.legend(fontsize=8, frameon=False, loc="upper right")


if __name__ == "__main__":
    main()
