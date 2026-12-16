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
| `cells` | Ridge spacing of an image patch from its 2D power spectrum; `bin_patch` for coarser pixels | synthetic labyrinths, hexagons, shaded relief; 24 hand counts (`tests/test_cellsize.py`) |
| `timeline` | When the bands thawed (climate model history) and when the 40°N ice table sat at the depth for ~20 m cracks (Mellon et al. 2008) | hand cases (`tests/test_story.py`) |
| `contrast` | Brain coral against latitude-matched control ground: stratified AUC, permutation p (`story/make_contrast.py` runs every factor) | equals Mann–Whitney with one stratum; latitude alone is not read as a difference (`tests/test_contrast.py`) |
| `ages` | Poisson crater ages through the crater component | the 5 fresh-crater ages of Morgan et al. (2025) within 5% |
| `data` | `results.json`, `env.json`, `story.json` from a checkout or GitHub (the only module that uses the network) | |
| `components` | The component repositories, pinned by commit, with install hints | |

Examples in `examples/`: your own estimate, cell spacing of a patch, crack scale and its timing under the model's
ice-depth bias, crater ages from your own count.

Component repositories, kept separate with their own tests and validation:
[Mars-Liquid-Water-Climatology](https://github.com/pearsonkyle/Mars-Liquid-Water-Climatology) (`marsclimate`),
[Mars-Crater-Classifier](https://github.com/pearsonkyle/Mars-Crater-Classifier) (`marscrater`),
[Mars-Rock-Detector](https://github.com/pearsonkyle/Mars-Rock-Detector).
