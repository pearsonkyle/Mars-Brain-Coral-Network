# brainterrain

The numbers behind the brain coral terrain story, as a Python kit. The site's Analyze tools run the same
calculations in the browser with nothing to install; this package is for building on them.

```
pip install "brainterrain @ git+https://github.com/pearsonkyle/Mars-Brain-Coral-Network#subdirectory=python"
pip install "brainterrain[all] @ git+https://github.com/pearsonkyle/Mars-Brain-Coral-Network#subdirectory=python"  # + crater and climate components
brainterrain estimate --maybe 0.3 --unvetted hemisphere
```

| Module | What it does | Checked against |
|---|---|---|
| `rates` | Tiers from the segmented share, precision from people's vetting, rates by latitude with counting and shared precision errors, half-maximum bands, Wilson intervals for blind labels | `story.json`; the site's port is tested equal |
| `estimate` | The latitude profile under your choices (maybe weight, unvetted images, bin width, SWIM/slope/elevation filters) | defaults equal `story.json` (`tests/test_kit.py`) |
| `cells` | Ridge spacing of an image or DTM patch from its 2D power spectrum; `bin_patch` for coarser pixels; `ring_relief` for the crest-to-trough height at that spacing | synthetic labyrinths, hexagons, shaded relief; 24 hand counts; plane waves for relief (`tests/test_cellsize.py`); equal to the browser port (`site/src/cells/measure.test.ts`) |
| `junctions` | How a pattern's troughs or ridges meet: junctions per cell, free ends, Y and T shares (cracks against a labyrinth) | hexagonal and brick crack nets, labyrinths, stripes, red noise (`tests/test_junctions.py`) |
| `lineaments` | Thin dark lines at full image resolution (Hessian valleys, hysteresis): spacing, closure, alignment with the sun | Voronoi crack nets with and without a cell pattern, scattered segments, white noise, sun-lit relief (`tests/test_lineaments.py`); does not find the Phoenix polygons in summer images |
| `cells.fine_ring` | A ring of its own between 1.5 and 7 m under a larger pattern (small polygons inside larger cells) | two-scale labyrinths, smooth patterns, red noise; a sharp labyrinth's harmonics pass for one (`tests/test_fine_ring.py`) |
| `timeline` | When the bands thawed (climate model history) and when the 40°N ice table sat at the depth for ~20 m cracks (Mellon et al. 2008) | hand cases (`tests/test_story.py`) |
| `contrast` | Brain coral against latitude-matched control ground: stratified AUC, permutation p (`story/make_contrast.py` runs every factor) | equals Mann–Whitney with one stratum; latitude alone is not read as a difference (`tests/test_contrast.py`) |
| `pds` | PDS3 labels: HiRISE equirectangular and THEMIS sinusoidal geometry, sun azimuth in the image, DN to I/F | corners within 1.5 px of the label's bounds; round trips (`tests/test_radiance_pds.py`) |
| `radiance` | Planck, band radiance (a band edge pair or a response table), brightness and kinetic temperature; THEMIS band 9. Ported from Exoplanet Science Lab | Rayleigh–Jeans and Wien limits, Stefan–Boltzmann (`tests/test_radiance_pds.py`) |
| `crism` | CRISM MTRDR labels, one band of a cube from a byte range, the 1.9 µm band depths, classifier-tile means, registration to the HiRISE image, inside against outside with the moved-outline null, reference (type) spectra and their fit to a ratio spectrum, overlays for the site | a real archive label; planted band depths; `bd1930` equals the archive's BD1900_2 to 9e-6 on 14 scenes (`tests/test_crism.py`, `tests/test_crism_story.py`) |
| `omega` | OMEGA global map labels and scaling, the map grid, medians of a disc at a place and of the ring around it, distance to the nearest catalogued detection | a real archive label; planted discs and rings; great-circle distances (`tests/test_omega.py`) |
| `mms` | Tianwen-1 MMS Level 2B (visible, 23 bands): GEO and AUX tables, cube rows by line number, classifier tiles to strip pixels, registration by a whole-pixel shift, each band against the share of brain coral in a pixel | rows of real GEO and AUX files; a planted mapping, shift and band difference (`tests/test_mms.py`). Band wavelengths are not published: not validated |
| `cassis` | ExoMars TGO CaSSIS calibrated stitched images: PDS4 label, the eight ways an unprojected strip can lie on the ground, placement on a reference image by masked correlation (numpy only), tile averages, and the two comparisons a per-image display stretch cannot change (difference in image scatters, colour beyond a line) |
| `agree` | Do two instruments agree image by image: Spearman rank correlation with ties (equal to scipy's), a p value by shuffling, and the count of images with the same sign |
| `tiles`, `classify` | The classifier's tiles, isolated-tile removal, valid tiles (image data over 95%); the ONNX tile classifier (`brainterrain[classify]`) | against `scipy.ndimage.label` (`tests/test_tiles.py`); the search's mask for ESP_016287_2205 |
| `ages` | Poisson crater ages through the crater component | the 5 fresh-crater ages of Morgan et al. (2025) within 5% |
| `data` | `results.json`, `env.json`, `story.json` from a checkout or GitHub (the only module that uses the network) | |
| `components` | The component repositories, pinned by commit, with install hints | |

Examples in `examples/` (07 to 12 are the spectral ones: a CRISM targeted scene, an OMEGA map at a place, the CRISM survey over an image, a Tianwen-1 strip, CaSSIS colour images, one instrument against another or against your own numbers): your own estimate, cell spacing of a patch, crack scale and its timing under the model's
ice-depth bias, crater ages from your own count, a HiRISE image classified from its streamed reduced
resolution (05), THEMIS night temperature over brain coral against the rest of the image (06; equals the
thermal survey within 0.04 K), CRISM composition over an image, every step of the reduction (07; needs
nothing but numpy unless `--figure`, and reads about 100 MB by HTTP range). How each dataset is read and calibrated: the site's Analyze → Process the data.

Component repositories, kept separate with their own tests and validation:
[Mars-Liquid-Water-Climatology](https://github.com/pearsonkyle/Mars-Liquid-Water-Climatology) (`marsclimate`),
[Mars-Crater-Classifier](https://github.com/pearsonkyle/Mars-Crater-Classifier) (`marscrater`),
[Mars-Rock-Detector](https://github.com/pearsonkyle/Mars-Rock-Detector).
