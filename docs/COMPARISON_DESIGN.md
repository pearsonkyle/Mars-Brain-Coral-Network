# One design for every inside-against-outside comparison

The texture (HiRISE DTM roughness, `docs/TEXTURE.md`), brightness (CTX, `docs/FROST_CTX.md`) and temperature
(THEMIS, `docs/THERMAL_DTM.md`) comparisons at the terrain-model sites share the rules below. The code is
`brainterrain.design` (tests: `tests/test_design.py`); the three scripts import it and none carries its own copy.

| Rule | What it is |
| --- | --- |
| Unit | the 128 m tiles of `story/data/texture_tiles.csv.gz`, labelled inside or outside by the site's mask |
| Strata | slope bin (0, 2, 5, 10, 20, 90 degrees) x facing (north, east, south, west); ground under 2 degrees is one stratum |
| Edge buffer | a tile counts only when its eight neighbours are in the same region (one tile, 128 m) |
| Estimator | median inside minus median outside per stratum, weighted by the inside count; ratios the same on logs; brightness by the stratified AUC on the same strata and tiles |
| Enough tiles | 30 matched tiles on each side, 5 per stratum |
| Sites pooled | vetted brain coral sites; the unvetted site is listed but not pooled |
| Test | sites are the independent units: each site gives one number, tested against zero by the sign test and the sign-flip test (`across_sites`) |
| Dust | images in the global dust storms of Mars years 28 and 34 are flagged and left out (THEMIS, CTX) |
| Look-alikes | the rejected scenes' look-alike patches are too small to have core tiles: they are compared without the buffer and marked so |

What still differs, and why:

- The spatial null is the fake-patch null for texture (clumped patches on scenes without brain coral) and the
  moved mask for THEMIS (2 to 3 km). CTX has no spatial null: its test is seasonal within a site.
- CTX uses ranks (AUC), because raw EDR values are companded and uncalibrated; texture uses ratios, THEMIS kelvin.
- `docs/ROUGHNESS.md` (`story/dtm_roughness.py`, an earlier analysis of 10 sites) keeps its slope-only bins.

## Audit of 2026-12-17

Found, and fixed by reprocessing all three on the rules above:

1. Two site names carried the wrong coordinates (the terrain models and masks were right): "Arcadia 39.4N 196.4E"
   is at 39.1N 192.9E and "Amazonis 40.6N 208.6E" at 40.5N 193.4E; two control names were 0.2 degrees off.
   `texture_dtm.py` now checks every name against its model's label and stops on a mismatch.
2. Texture matched on slope only (five bins), CTX and THEMIS on three slope bins x facing.
3. Only THEMIS left out tiles at the mask edge.
4. THEMIS pooled the unvetted site with the vetted ones and tested images, not sites.
5. CTX did not flag dust-storm images (none of the measured ones falls in a global storm).
6. A change of the design meant reading every CTX image again: per-image tile medians (image and shading model)
   are now cached, and `frost_ctx.py --reuse --recontrast` recomputes every contrast from them.

Effect on the headline numbers (vetted sites):

| Result | Before | After |
| --- | --- | --- |
| Roughness at 8 m, inside / outside | 1.55, 11 of 11 sites, sign-flip p 0.001 | 1.76, 11 of 11, p 0.001 |
| Hurst exponent, inside / outside | 0.88, 9 of 11 lower, p 0.087 | 0.83, 9 of 11 lower, p 0.044 |
| THEMIS night, inside - outside | -0.69 K, 28 of 38 images, sign p 0.005 (unvetted site pooled, images as units) | -1.15 K mean of 11 sites, 8 colder, sign-flip p 0.046 |
| THEMIS day | -0.17 K, not significant | -0.09 K mean of 11 sites, p 0.84 |
| CTX frost-free contrast above 0.5 | 5 of 7 sites | 5 of 7 sites, mean 0.63, sign-flip p 0.06 |
| CTX cold-season darkening | 2 sites at p < 0.01 | 1 site at p < 0.01 (Protonilus 42.1N); all 5 sites with cold images below zero, p 0.06 |
| CTX darkening beyond the shading model | stays at 1 site, gone at 1 | stays at Protonilus 42.1N (p 0.0002); 4 of 5 sites below zero, p 0.19 |

The THEMIS night result is weaker than first reported: the earlier p counted images of one site as independent
and included the unvetted site, whose four night images are all colder.
