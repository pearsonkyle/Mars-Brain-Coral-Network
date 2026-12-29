# Two checks of buried ice at the terrain-model sites

Written by `story/ice_checks_dtm.py`; do not edit. Both use tables already in the repository.

## 1. Night temperature, cooling half of the year against warming half

Ice within reach of the yearly heat wave makes the ground above it warmer at night in autumn and winter
and colder in spring and summer (Bandfield & Feldman 2008). Shallower ice under brain coral than beside
it would make inside - outside higher in the cooling half (Ls 180 to 360): a positive change below.
Evening and before-dawn images are kept apart, because the two differ by themselves.

### Images that cover 90% of the site's tiles or more

Of 34 night images at 11 vetted sites, 4 sites have both halves at the same time of night.

| Site | Time of night | Images, cooling / warming | Inside - outside, cooling (K) | Warming (K) | Change (K) |
| --- | --- | --- | --- | --- | --- |
| Arcadia 39.2N 195.6E | evening | 1 / 1 | -1.74 | -4.23 | +2.50 |
| Deuteronilus 41.0N 34.6E | evening | 1 / 1 | -0.77 | -0.86 | +0.09 |
| Deuteronilus 41.0N 34.6E | predawn | 1 / 1 | -0.46 | -0.76 | +0.30 |
| Mamers Valles 37.1N 15.1E | evening | 3 / 3 | +0.87 | +1.22 | -0.36 |
| Protonilus 41.5N 48.7E | evening | 2 / 2 | -0.18 | -0.42 | +0.24 |

Across sites (a site with both times of night counts once, with their mean): 3 of 4 positive, mean 0.645 K, median 0.221 K, sign test p 0.625, sign-flip p 0.5. No seasonal change is shown (p 0.5; with 4 sites the smallest p this test can give is 0.125).

### Adding images that cover 50% to 90% of the tiles

Of 43 night images at 11 vetted sites, 6 sites have both halves at the same time of night.

| Site | Time of night | Images, cooling / warming | Inside - outside, cooling (K) | Warming (K) | Change (K) |
| --- | --- | --- | --- | --- | --- |
| Arcadia 39.2N 195.6E | evening | 1 / 2 | -1.74 | -2.41 | +0.67 |
| Deuteronilus 39.3N 24.7E | evening | 1 / 1 | +0.80 | +0.82 | -0.02 |
| Deuteronilus 40.4N 15.5E | evening | 1 / 1 | -2.30 | -1.58 | -0.72 |
| Deuteronilus 40.4N 15.5E | predawn | 1 / 3 | -2.93 | -4.46 | +1.53 |
| Deuteronilus 41.0N 34.6E | evening | 1 / 2 | -0.77 | -0.91 | +0.14 |
| Deuteronilus 41.0N 34.6E | predawn | 1 / 1 | -0.46 | -0.76 | +0.30 |
| Mamers Valles 37.1N 15.1E | evening | 3 / 3 | +0.87 | +1.22 | -0.36 |
| Protonilus 41.5N 48.7E | evening | 2 / 2 | -0.18 | -0.42 | +0.24 |

Across sites (a site with both times of night counts once, with their mean): 4 of 6 positive, mean 0.194 K, median 0.233 K, sign test p 0.688, sign-flip p 0.25. No seasonal change is shown (p 0.25; with 6 sites the smallest p this test can give is 0.0312).

The second table was added to gain sites; it was not the planned test, and an image that covers part of
a site compares a different set of tiles from one that covers all of it.

**What the archive holds.** 81 THEMIS observations in the dark have these sites in their footprint; 50 have a projected temperature product (PBT), and those are the ones read here. The other 31 exist only as raw records and would have to be projected first (not done).

**Reading.** Neither table shows a seasonal change (4 and 6 sites). The check stays too thin to say whether brain coral sits over shallower ice than the ground beside it.

## 2. Roughness contrast against shallow ice, across sites

| Site | Roughness at 8 m, inside / outside | Hurst, inside / outside | SWIM 0 to 1 m | SWIM 1 to 5 m | SWIM below 5 m | Elevation (m) |
| --- | --- | --- | --- | --- | --- | --- |
| Deuteronilus 40.0N 15.5E | 1.34 | 0.93 | 0.346 | 0.643 | 0.5 | -3221.5 |
| Deuteronilus 40.4N 15.5E | 1.40 | 0.52 | 0.377 | 0.857 | 0.5 | -3124 |
| Erebus Montes 40.1N 182.4E | 2.77 | 0.59 | 0.366 | 0.429 | 0.5 | -4019 |
| Deuteronilus 39.3N 24.7E | 1.74 | 0.87 | - | - | - | - |
| Protonilus 42.1N 18.5E | 1.49 | 0.71 | 0.437 | 0.786 | 1 | -3455 |
| Arcadia 39.1N 192.9E | 1.92 | 0.78 | 0.34 | 0.212 | -0.284 | -3969.5 |
| Protonilus 41.5N 48.7E | 3.58 | 1.33 | 0.186 | 0.429 | 0.5 | -2137 |
| Utopia 40.8N 99.5E | 2.38 | 1.12 | - | - | - | - |
| Arcadia 39.2N 195.6E | 1.30 | 0.97 | 0.457 | 0.429 | 0.5 | -3952 |
| Mamers Valles 37.1N 15.1E | 1.50 | 0.73 | 0.355 | 0.429 | 0.5 | -2190 |
| Deuteronilus 41.0N 34.6E | 1.16 | 0.86 | 0.304 | 0.571 | 1 | -2276 |

| Measure | Against | Spearman rho | Permutation p | Sites |
| --- | --- | --- | --- | --- |
| Roughness at 8 m, inside / outside | SWIM ice consistency 0 to 1 m | -0.28 | 0.463 | 9 |
| Roughness at 8 m, inside / outside | SWIM ice consistency 1 to 5 m | -0.48 | 0.195 | 9 |
| Roughness at 8 m, inside / outside | SWIM ice consistency below 5 m | -0.46 | 0.222 | 9 |
| Roughness at 8 m, inside / outside | MOLA elevation (m) | -0.03 | 0.948 | 9 |
| Hurst exponent, inside / outside | SWIM ice consistency 0 to 1 m | -0.43 | 0.250 | 9 |
| Hurst exponent, inside / outside | SWIM ice consistency 1 to 5 m | -0.37 | 0.320 | 9 |
| Hurst exponent, inside / outside | SWIM ice consistency below 5 m | -0.08 | 0.841 | 9 |
| Hurst exponent, inside / outside | MOLA elevation (m) | +0.32 | 0.410 | 9 |

**Reading.** No measure follows SWIM ice or elevation across these sites (smallest p 0.195, roughness at 8 m against SWIM ice consistency 1 to 5 m, rho -0.48, 9 sites). Cell size follows shallow ice over 119 images; the roughness contrast over 9 sites does not show it, and with so few sites only a strong relation would.

## Not validated

- The season check has few sites and one to three images per half; it cannot exclude a difference of a
  kelvin or two. Times of night are not matched closer than evening or before dawn, and Mars years are mixed.
- Dust is handled by leaving out the global storms only.
- SWIM's consistency is a regional map (tens of km) read at the image centres, not a depth; sites whose
  images are not among the searched images have no value and are left out. Eight correlations are listed
  and none is corrected for the others.
- Neither check has been compared with a thermal model of these sites.
