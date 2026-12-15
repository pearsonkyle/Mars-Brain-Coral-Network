# Climate module: ground ice, freeze–thaw and the brain terrain latitude band

Tools to test why brain terrain sits at 34–44°N, using our detections, a 1D ground-ice
thermal model run over past orbital configurations, and rock statistics from
[Mars-Rock-Detector](https://github.com/pearsonkyle/Mars-Rock-Detector).

| Module | What it does |
| --- | --- |
| `orbit.py` | Mars orbit and insolation for any obliquity, eccentricity and perihelion |
| `thermal.py` | Implicit 1D heat conduction with radiative surface, CO2 frost and an ice-cemented layer; vectorised over latitude |
| `ice.py` | Vapour pressure, equilibrium ice-table depth (Schorghofer & Aharonson 2005 criterion), freeze–thaw counting |
| `epochs.py` | Approximate time-weighting over obliquity epochs (sinusoid approximation of Laskar et al. 2004) |
| `detections.py` | Detection rate per latitude bin, normalised by the 58,209 HiRISE images searched |
| `rocks.py` | Fraction of rocks on local highs vs size, inside and outside brain terrain |

## Reproduce

```bash
pip install numpy scipy matplotlib xarray netCDF4 pytest ruff
pytest tests/ -v
python scripts/run_freeze_thaw.py                       # equilibrium ice table, ~15 min
python scripts/run_freeze_thaw.py --buried-depth 0.02 --years 3 --out climate/results/freeze_thaw_buried_0p02m.npz
python scripts/run_freeze_thaw.py --buried-depth 0.10 --years 3 --out climate/results/freeze_thaw_buried_0p10m.npz
python scripts/make_climate_figures.py --rocks ../Mars-Rock-Detector/output   # needs `git lfs pull` there
```

Outputs land in `climate/results/` (npz grids, CSV summaries) and `figures/climate/`.

## Main results (first pass)

* **Detections are a real latitude signal.** Normalised by HiRISE coverage, 4.3% of images at 40–45°N
  contain confirmed brain terrain and ~0% elsewhere; unvetted candidates (≥0.5% of the image segmented,
  65% purity when vetted) follow the same peak and add a weak 35–45°S group.
* **The southern edge of the band is the reach of ground ice at high obliquity.** Ice within 1 m is
  stable poleward of 56°N today (25°), 50°N at 30°, and 37°N at 35° obliquity.
* **No case reaches 273 K at the ice.** Even ice buried at only 2 cm never melts as pure water at any
  obliquity from 15° to 45° (consistent with Lange et al. 2026). With perihelion in northern summer and
  obliquity ≥40°, ice at 2 cm at 39–70°N passes 250 K (the brine / thin-film range) on 50–100 sols a year.
  Ice at 10 cm, or at its equilibrium depth, never reaches 250 K.
* **Rocks inside brain terrain mostly sit on local highs.** In 6 of 10 images, 58–62% of 1.5–2 m rocks inside
  brain terrain sit above the local plane, vs 45–51% outside. For ~6 m rocks it reaches 72–83% in 4 images.
  One stereo pair (ESP_035862/ESP_035928) shows the opposite (46%).

## Next-steps round (steps 1 and 2)

* **1° bins.** The flagged, not-rejected detection rate peaks at 18–22% per 1° bin at 38–42°N
  (`climate/results/detection_rate_1deg.csv`).
* **Host terrain does not explain the northern edge.** Among the 1,519 images whose HiRISE target title names
  LVF, CCF, LDA or similar (`detections.is_glacial_host`, a proxy for a mapped landform layer), the rate peaks
  at 47% at 41°N and falls to 13% at 46°N and ~0% by 51°N. Other images show the same shape at a lower level.
* **Surface type matters more than latitude for warmth.** Dusty ground (TI 100, albedo 0.28) holds ice within
  a few cm at 40°N once obliquity is ≥35°, but ice under it never passes 220 K. Rocky ground (TI 400, albedo
  0.18) keeps equilibrium ice ≥1 m deep at 40°N, but ice placed 2 cm under it passes 250 K on 87–190 sols a
  year at every obliquity, and 273 K only poleward of 47°N at obliquity ≥40°.
* **Equilibrium ice never gets warm.** On either surface the peak temperature at the equilibrium ice table
  stays below ~227 K. Warm ice requires ice out of equilibrium (freshly deposited or exhumed), as in Vos et al. (2026).

The runner now takes `--surfaces nominal dusty rocky`, `--lat-min/--lat-max` and `--workers`; grids are in
`climate/results/step2_*.npz` with the surface axis before latitude.

## Assumptions and limits

Flat surfaces only (no pole-facing slopes); no atmospheric attenuation (down-welling IR = 4% of noon
insolation); one albedo (0.25) and thermal inertia (250); atmospheric water column vs obliquity is an
assumed table (`ice.py`); the epoch weighting is an approximation until the La2004 series is used. The
rock detector works from shadows, so ridge-shadow fragments may be counted as rocks on ridges; the 10 images
are 5–6 sites, with stereo pairs counted twice.

## Packaging, validation and the web explorer

- `pip install -e .[dev]` installs the model as `mars-ground-ice` (version in `pyproject.toml` and `climate/__init__.py`).
- `python scripts/validate_model.py` compares the model with published ice-table results and writes
  [`VALIDATION.md`](VALIDATION.md). Four of six benchmarks pass; the two misses (obliquity sensitivity
  near 25–30° and the shallow ice depth at the Phoenix site) come from using one global humidity value.
- `python scripts/export_web_data.py` writes the JSON used by the 3D explorer in [`web/`](../web/README.md).

## Obliquity history (last 20 Myr)

`python scripts/export_history.py` downloads the Laskar et al. (2004) Mars solution from IMCCE into
`climate/data/` (not committed) and follows the model through it at 1 kyr steps. Each step interpolates
the model grid in obliquity and blends the two perihelion cases (Ls 251 and Ls 71) by where perihelion
falls, scaled by eccentricity; the model is not re-run at each step. Results:
[`results/freeze_thaw_history.csv`](results/freeze_thaw_history.csv) (share of time with ice within 1 m,
with 250 K crossings at 2 cm, and with both, over the last 5 and 20 Myr) and the explorer's timeline.

Over 20 Myr, shallow ice that passes 250 K appears from about 36–39°N poleward: under 1% of the time
south of 36°N, about 19% at 36–38°N and 42–44% at 39–55°N. Over the last 5 Myr it drops to about 8%
at 39–55°N. With only seven obliquities in the grid, these edges move in steps; a denser grid is the fix.
