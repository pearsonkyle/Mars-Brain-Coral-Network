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

## Assumptions and limits

Flat surfaces only (no pole-facing slopes); no atmospheric attenuation (down-welling IR = 4% of noon
insolation); one albedo (0.25) and thermal inertia (250); atmospheric water column vs obliquity is an
assumed table (`ice.py`); the epoch weighting is an approximation until the La2004 series is used. The
rock detector works from shadows, so ridge-shadow fragments may be counted as rocks on ridges; the 10 images
are 5–6 sites, with stereo pairs counted twice.
