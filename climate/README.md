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
falls, scaled by eccentricity; the model is not re-run at each step.

The grid used is the pole-to-pole run (`*_polar.npz`: 89°S–89°N, 13 obliquities from 15° to 45°, both
perihelion seasons), made with

```bash
OBL="15 17.5 20 22.5 25.19 27.5 30 32.5 35 37.5 40 42.5 45"
python scripts/run_freeze_thaw.py --out climate/results/freeze_thaw_grid_polar.npz \
    --obliquities $OBL --lat-min -89 --lat-max 89 --workers 4
python scripts/run_freeze_thaw.py --out climate/results/freeze_thaw_buried_0p02m_polar.npz --buried-depth 0.02 \
    --obliquities $OBL --lat-min -89 --lat-max 89 --workers 4
```

The `*_polar.npz` files in the repo drop the `daily_max_ice` array to stay small; re-run to get it.

A freeze-thaw cycle is one warming crossing of 250 K by ice 2 cm below the surface, counted only where
the equilibrium ice table is within 1 m. Outputs: [`results/freeze_thaw_history.csv`](results/freeze_thaw_history.csv)
(share of time with shallow ice, with 250 K crossings and with both, and total cycles, by latitude, over
5 and 20 Myr), [`results/freeze_thaw_bands.json`](results/freeze_thaw_bands.json) (totals for each brain
terrain band) and the explorer's timeline.

All detections are mapped (`climate.detections.detection_points`): 183 confirmed (178 north, 5 south) and
3,150 candidates (2,104 north, 1,046 south): unvetted pipeline detections at any segmentation plus images
vetted as "maybe". Candidates with under 0.5% of the image segmented are drawn smaller and paler: in the vetted
sample only 24–39% of them proved real, against 78% of the stronger ones.

Brain terrain bands are the 5–95% range of confirmed detections and stronger candidates between 25° and 60°
latitude (`climate.detections.detection_bands`): 33.7–45.4°N (696 detections) and 29.8–49.1°S (78). With
confirmed detections alone they were 34.7–44.4°N and 35.7–42.4°S (only 5 in the south). Of the 88 stronger
southern detections at 25–60°S, 69 lie at 35–46°S and 14 equatorward of 35°S.

Main result: over 20 Myr, shallow ice that passes 250 K begins at 35–36° latitude in both hemispheres,
close to where most detections begin (35°N and 35°S), and none occurs equatorward of 34°; the southern band's 14 stronger detections at 30–35°S lie outside it. Totals for the
last 20 Myr: about 45 million cycles averaged over the northern band and 43 million over the southern one;
in the last 5 Myr only 0.5 and 0.4 million, because obliquity has stayed lower since about 4 Myr ago.
Shallow ice keeps cycling poleward of the bands, so the bands' poleward edges are not explained by this
mechanism alone.

`python scripts/make_paper_figures.py` writes the static figures in `figures/paper/`
(`freeze_thaw_history`, `freeze_thaw_profiles`, and `globe_panels` from the explorer captures; see `web/README.md`).

## Elevation, ground-ice water and pressure

- `python scripts/fetch_mola.py` writes a 0.5° elevation grid from the USGS HRSC–MOLA blended DEM
  (`results/mola_elevation_0p5deg.npz`).
- `python scripts/run_ice_elevation.py --workers 4` gives the ice-table depth by latitude and elevation
  (`results/ice_table_elevation.npz`). Surface pressure is P0·exp(−h/H) with P0 = 610 Pa and H = 11.1 km;
  water vapour is taken as well mixed near the ground, so the vapour density scales with pressure. At 0 m the
  result equals the pole-to-pole grid exactly.
- `python scripts/export_spots.py` follows each elevation through the 20 Myr history and maps the totals at 1°
  (`results/spots_1deg.npz`): freeze–thaw cycles at 250 K and 273 K, the share of time cycling, the mean water
  held as pore ice in the top metre (porosity 0.4), and pressure. `results/spots_detection.csv` gives the
  detection rate in images at 25–60° latitude against fifths of each map.

What it shows: elevation moves the ice table by tens of centimetres (at 40°N, 35° tilt: 0.45 m at −8 km,
0.72 m at 0 km, 1.0 m at +6 km), which changes how much water the top metre holds (Hellas and the northern
lowlands hold the most) but hardly changes where freeze–thaw cycles happen: that stays a matter of latitude.
At 273 K there are no cycles anywhere for the nominal surface. Within 25–60° latitude, images with brain
terrain are most common at −3 km (6.6% against 1% above +0.8 km) and where the top metre holds 10–15 cm of
water; latitude is not separated out of these numbers.
