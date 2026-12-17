# Mars Brain Coral site (GitHub Pages)

A Vite + React site with these parts:

- **Map** (`#/map`): all 58,209 HiRISE images the pipeline searched, on a MOLA colour shaded-relief basemap. You can filter by result (searched, flagged by the classifier, checked by a reviewer). A chart shows the share of flagged images by latitude. Click a dot for the HiRISE thumbnail with the classifier mask on top, the reviewer's note, and links to the image.
- **Classify an image** (`#/classify`): run the classifier on your own HiRISE RED `.JP2` in the browser, as described below. The viewer zooms and pans, and its scale bar shows 100 m when zoomed in. The map scale comes from the `.LBL` if you add it, otherwise from the JP2's GeoJP2 header.
- **First-visit guide**: a three-step walkthrough pops up the first time each page is opened (remembered in `localStorage`), and the **?** button in the top bar shows it again.
- **Frost heave** (`#/heave`): a simulation of stone sorting by freeze-thaw cycles, described below.
- **Ice globe** (`globe/`): the ice-stability globe from `web/`, when that folder exists. The Pages workflow builds it separately, so the two build configs never mix.

`.github/workflows/pages.yml` tests and builds the site on every PR that touches `site/` or `web/`, and deploys to GitHub Pages on pushes to `main`.

### Data

```bash
python site/scripts/export_results.py      # output/statevector.json + vetting CSV + masks -> public/data/
python site/scripts/make_basemap.py Mars_MGS_MOLA_ClrShade_merge_global_463m.tif   # public/data/mars_basemap.jpg
```

## Frost heave sorting (`#/heave`)

A simulation of sorted patterned ground that runs in the page, after Kessler & Werner (2003, *Science* 299, 380):
stones are points on a plane, and each freeze-thaw cycle moves them (1) towards higher stone concentration,
(2) by a random step along the stone domain they sit in, and (3) downslope. The code is `src/heave/`:

| File | What it holds |
| --- | --- |
| `model.ts` | the three rules, in cell units (no DOM; runs in Node) |
| `metrics.ts` | pattern class, spacing, direction, ridge ÷ trough stone density |
| `scales.ts` | bodies (Earth, Mars, a Titan placeholder) and the two numbers that turn cells and iterations into metres and cycles: the thickness of the layer that freezes and thaws, and the heave per cycle |
| `mars.ts` | look-ups in `public/data/heave/mars_inputs.json` |
| `scenes.ts` | an edge between ground that freezes and thaws and ground that does not; a crater floor whose slope grows to the wall |
| `relief.ts` | the surface over the pattern, ice lost where stones do not cover the ground, wind and creep smoothing |
| `boulders.ts` | survey-sized rocks tracked one by one: force averaged over the footprint, mobility min(1, layer ÷ diameter), contacts between rocks; they follow the fines and do not push them |

`python site/scripts/export_heave_inputs.py --climate <Mars-Liquid-Water-Climatology> --rocks <Mars-Rock-Detector>`
writes that JSON: ice table, depth reached by 250 K, freeze-thaw crossings per year and over the last 5 and 20 Myr
by latitude, and the ten-scene rock survey (ridge ÷ trough recomputed from each scene's 100 m table, so it differs
by a few percent from the table in that repository's README).

### Checks (`npm test`, `pytest tests/`)

| Claim | Check | Result |
| --- | --- | --- |
| Lateral sorting moves stones as written | growth rate of a ripple against the linear theory, K n₀ k² Ĝ(k) | within 5% |
| Stones are conserved, stacks stay within the limit, runs repeat for a seed | recount from positions after 120 cycles | exact |
| Pattern follows stone concentration (K&W Fig. 3A) | 20%, 50%, 75% stones | islands, labyrinth, circles. Our changes are near 43% and 62% stones; the paper's are near 35% and 50% |
| Slope makes stripes (Fig. 3B) | 0° and 20° | islands, then stripes within 10° of downslope. The creep constant is not in the paper: it is set so the change falls near 10° |
| Confinement makes a net (Fig. 3C, 4) | `csq` 0 and 1 | islands, then a net of narrow stone domains with closed cells |
| Scales return the paper's constants | 1 m active layer, 1 cm heave | cell 0.1 m, D_ls 0.5 m, K_ls 0.005 m² per cycle, 1 iteration per cycle |
| Ice lens pressure | water | 1.12 MPa per K (Dash et al. 2006) |
| A boulder averages the field over its footprint | mean of a wave over a disc against 2 J₁(kR)/(kR) | within 0.03 |
| A lone boulder moves by mobility × K × gradient | uniform field | exact |
| Boulders do not overlap | 300 rocks on a periodic field; two rocks pushed apart by area | overlap under 0.05 cell |
| Terrain model tiles: slope, downhill and ridge direction | planes of 3° to 12° carrying 12 m ridges at known angles, at 1 m and 2 m posts | slope within 0.1°, ridge axis within 3° |
| Classifier masks are placed correctly on the terrain models | brain coral area per scene against the survey's | ESP_016287: 53 km² here, 54.8 km² in the survey |
| Rock counts against distance from an edge | synthetic rocks, half as dense inside a straight edge, 70% on highs inside | ratio 0.5 within 5%, density within 5%, share within 0.02 |
| The edge profile agrees with the survey's whole-area numbers | rocks inside ÷ outside beyond one mask cell | 0.54 here, 0.51 in the survey |
| Inside ÷ outside by score, size, shadow height and position | synthetic rocks with a known ratio per size (0.5, 0.5, 0.25), low scores on one side only, shadows 0.8 as tall inside, 60% on highs inside | each recovered within 6%, 0.02 for shares |
| Rank correlation | scipy's value for a five-point case | 0.8208 |
| Processes on the size spectrum: thinning, shrinking, splitting, a cover | closed forms for an exponential spectrum; splitting also against 400,000 drawn rocks | exact; drawn rocks within 0.05 |
| The fit finds the numbers that made a curve | a curve made with 0.7 kept and 0.3 split | 0.7 and 0.3, misfit 0 |
| Model fields are measured in freezing layers | stripes of 32 and 64 cells on a 10-cell layer | 3.2 and 6.4 layers, exact; the survey's estimator on the same stripes within 5% |
| Coarsening exponent, layer from a wavelength, verdicts | a power law of exponent 0.25; 20 m at 2.5 layers; ranges with known errors | 0.25; 8 m; agrees, within 2 errors, differs |

### Not validated

- The paper's supplement was not available. The uplift and axis rules of squeezing are our reading of its main
  text, and the polygon angle and area distributions of its Figure 5 are not compared.
- Heave per cycle on Mars is a free number. Nothing here computes it from film flow at 250 K.
- The Titan entry is a placeholder (methane in organic sand): no thaw depth or cycle count exists for it.
- Stones in the model are the clasts being sorted. The survey's rocks are 0.75 m and larger; whether such
  boulders follow the sorted clasts is not modelled.
- The terrain models enter as slope statistics; the page does not run on a terrain patch yet
  (`HeaveState.slopeField` takes a gradient per cell).
- Boulders follow the fines and do not push them, and a ridge in the model is a stone domain by construction.
- Ridge directions in the terrain models show no steady pull towards downslope, and stereo artefacts and flow
  lineations are not separated from brain coral ridges. Three scenes have no classifier mask on the site.

### First results for Mars (40°N, obliquity 35°)

- With the squeezed stones confined, the model draws a net of closed cells that looks like brain coral.
- The climate model's 250 K reaches 5.9 cm down. A layer that thin gives cells 10 to 12 cm apart, a hundred times
  smaller than the 12.3 m between brain terrain ridges (Meyer et al. 2022). Ridges 12.3 m apart need a layer of 6 to
  7 m that freezes and thaws.
- Time is not the limit: 54.8 million crossings in 20 Myr sort a 6.6 m layer if each heaves 0.4 µm. The 0.5 million
  crossings of the last 5 Myr would need 38 µm each.
- The model empties its troughs of stones. The survey finds only 1.39 times more rocks on ridges than in troughs
  inside brain coral (0.97 outside), so the surveyed boulders are far less sorted than the model's stones.

## The in-browser classifier

Runs the `mobilenet_128_spatial_2_1` tile classifier on a full HiRISE RED image in the
browser: no server-side compute, no GPU needed.

1. **Read the JPEG 2000 header** (first 256 KB) and its PLT packet-length table.
2. **Fetch only the packets for 1 m/px.** HiRISE RDRs are single-tile PCRL codestreams, so
   the low-resolution packets are spread through the file; we work out where each one is
   and request just those with multi-range HTTP requests (or `File.slice` for a local
   file). For `ESP_016287_2205` that is 85 MB of a 1,061 MB file.
3. **Rebuild a small, valid codestream** with every higher-resolution packet replaced by an
   empty one, and decode it with OpenJPEG compiled to WASM
   (`@cornerstonejs/codec-openjpeg`), dropping 2 levels (1 for 0.5 m images). The pixels are
   identical to decoding the whole file at that level.
4. **Classify 128×128 tiles** with ONNX Runtime Web (WASM threads, or WebGPU), drawing the
   mask as batches finish, then drop isolated tiles as `eval_classifier.py` does.

Measured in headless Chromium on a 4-core cloud VM for `ESP_016287_2205` (7653×15480 at
1 m/px, 7,080 tiles), served as a static site from a local 1 GB file: read 1.5 s, decode 19 s,
classify 7.6 s (3 workers). The mask
matches the Keras model's tile for tile (3,663 brain coral tiles).

Everything runs in a Web Worker (`src/pipeline.worker.ts`); the decode step peaks at about
1.1 GB of WASM memory for a 0.25 m image, so this is a desktop-browser tool.

## Run

```bash
npm install
npm run dev        # http://localhost:5173, then Run with ESP_016287_2205
npm test           # vitest: codestream port, range parsing, tiling, HiRISE helpers
npm run build      # static site in dist/
npm run preview    # serves dist/ with the same HiRISE proxy and isolation headers
```

Type a HiRISE observation id (`ESP_016287_2205`), a uahirise.org page or a PDS `.JP2` URL,
or open a local `.JP2` (add its `.LBL` so the map scale is known; otherwise pick it).

### HiRISE and CORS

`hirise-pds.lpl.arizona.edu` supports range requests, but it only sends CORS headers for
`pds-imaging.jpl.nasa.gov`. So on GitHub Pages, people download the `.JP2` (plus its `.LBL`)
from the links on the site and open it from disk. Only the needed packets are read, using
`File.slice`, and nothing is uploaded anywhere. The dev and preview servers proxy
`/hirise-pds/*`, which turns on a "Stream it from HiRISE" button. A deployed site can do
the same with `proxy/cloudflare-worker.js` if you build it with `VITE_HIRISE_PROXY=https://your-proxy`.

GitHub Pages can't send the COOP/COEP headers that multi-threaded WASM needs. Instead,
inference runs in a pool of single-threaded ONNX Runtime workers (`src/classifier/inferPool.ts`).

## Files

| Path | What |
| --- | --- |
| `src/jp2/codestream.ts` | Header/PLT parser, packet order (LRCP, RLCP, RPCL, PCRL, CPRL), range planning, reduced codestream. Port of `../jp2_stream.py`. |
| `src/jp2/rangeSource.ts` | Range reads from a `File` or URL, multipart/byteranges parsing, single-range fallback. |
| `src/jp2/decode.ts` | OpenJPEG WASM decode at a reduced resolution. |
| `src/classifier/model.ts` | ONNX Runtime Web session (WASM or WebGPU). |
| `src/classifier/tiles.ts` | Tiling, mask clean-up, preview stretch. |
| `src/pipeline.worker.ts` | The whole pipeline, off the main thread. |
| `public/models/` | `mobilenet_128_spatial_2.onnx` (1.7 MB) and its settings. |
| `proxy/cloudflare-worker.js` | CORS proxy for HiRISE, for deployed builds. |

## Regenerating the model and test fixtures

From the repo root (needs TensorFlow, tf2onnx, onnxruntime, glymur and `git lfs pull`):

```bash
python export_classifier_onnx.py      # writes public/models/*.onnx and checks it against Keras
python site/scripts/make_test_fixtures.py
```


### Boulders and real slopes

`npx tsx site/scripts/heave_boulders.mts` carries rocks of the survey's sizes (0.75 to 3 m, numbers falling as
exp(−D / 0.32 m)) through the polygon-net run and writes `public/data/heave/boulder_runs.json`.
`python site/scripts/dtm_slopes.py --catalog <Mars-Rock-Detector>/benchmarks/catalog.json --dtm-dir <DTMs> --rdr-labels <labels>`
cuts the HiRISE terrain models of the ten scenes into 128 m tiles and writes `public/data/heave/dtm_slopes.json`.

- **Boulders sort too well.** For any freezing layer from 1 to 10 m thick the boulders' ridge ÷ trough ratio passes
  the survey's 1.39 after about 7 iterations, is near 10 by 20 iterations and above 40 by 50, when the net is only
  just formed. If freeze-thaw sorting had built ridges 12 m apart, rocks of 0.75 to 3 m would sit almost only on
  ridges. The survey's rocks have moved about as far as the first 2% of a full sorting run (7 of 300 iterations).
- **Brain coral is on flat ground.** In the seven scenes with a mask (18,782 tiles), brain coral tiles have a
  median slope of 1.3° and 0.9% are steeper than 5°; outside, the median is 2.3° and 30% are steeper than 5°.
  The model turns islands into stripes near 10°, so nearly all brain coral lies where it predicts cells, not
  stripes. Because so little brain coral is on steep ground (40 tiles between 5° and 10°), the terrain models
  cannot show whether its ridges turn downslope there.

### Rock distributions, an edge, a crater and erosion

`npx tsx site/scripts/heave_scenes.mts` writes `public/data/heave/scene_runs.json` (6.6 m layer, polygon net).
Checks: diffusion damps a wave by exp(−k²L²/2) within 0.02; bare ground sinks by the ice lost and covered ground
stays; no stone on inactive ground moves; the crater's gradient points to the centre and reaches the wall slope.

- **What the rock distributions constrain.** Each scene's rock density by height (ten equal shares of the terrain,
  lowest to highest) is compared with the boulders' curve at every stage of sorting. Five of ten brain coral areas
  fit best at 8 to 12 iterations, with half the misfit of an unsorted curve; the other five fit best unsorted (0 or
  1). Outside brain coral all ten fit at 0 to 3. A finished net takes about 300, so the rocks allow at most the
  first 4% of a sorting run. Sizes add a second limit: the survey finds nearly the same size mix everywhere, and
  the model sorts all sizes alike only when the freezing layer is thicker than the largest rock (about 3 m).
  The curves do not fix the layer's thickness or the heave per cycle.
- **Edge.** With ground ice on one side only, sorting keeps the number of boulders on both sides (0.91 active to
  inactive) while the survey has 0.51 inside brain coral: sorting cannot make that deficit. Losing 3 m of ice on
  the active side drops it 2.2 m below the other; the terrain models show no such step at the mask's edges
  (median −0.1 m over 5,444 tile pairs, brain coral lower in 53%). The masks are 128 m tiles, not mapped contacts.
- **Crater.** In a bowl, stone domains turn to run down the wall once it passes about 4° (radial share +0.25 to
  +0.7) and the boulders are swept to the centre. In the terrain models, ridges on ground steeper than 5° run
  downslope less often than chance (17 to 24% against 33%), so real ridges there tend to follow contours.
- **Erosion.** Sorting alone leaves 2.0 m of relief with faces of 63° (using 0.3 m of relief per metre of layer,
  from Kessler et al. 2001). Wind smoothing over 2 m gives 1.0 m and 20°; 3 m of ice loss then 2 m of smoothing
  gives 2.6 m and 42°. The page's "Eroded surface" view shows this with two sliders.

### Real rock positions at the brain coral edge

`python site/scripts/rock_edges.py --survey <rock-survey folder>` reads the survey's per-rock tables (ten scenes,
7.4 million rocks of 0.75 m and more within 1 km of an edge; `python -m rockdetector analyze` in Mars-Rock-Detector)
and writes `public/data/heave/rock_edges.json`: density, median diameter and the share of rocks above the local
100 m plane, by distance from the mask's edge. Median of the ten scenes:

| Distance from the edge | Rocks relative to far outside | Share on high ground | Median diameter |
| --- | --- | --- | --- |
| 130 to 1,000 m outside | 0.97 | 46% | 1.37 m |
| 0 to 130 m outside | 0.86 | 47% | 1.40 m |
| 0 to 130 m inside | 0.65 | 54% | 1.35 m |
| 130 to 1,000 m inside | 0.53 | 59% | 1.34 m |

- **The change happens at the edge.** Both numbers step within one or two mask cells (129 m, the finest the masks
  resolve) and are flat beyond. One scene of ten (ESP_033165) has more rocks inside.
- **Sorting matches where the rocks sit.** The model's edge run after 10 iterations has 59% of its boulders on the
  higher half of the active side and 48% on the inactive side; the survey has 59% and 46%. Run to a finished net
  (300 iterations) the model puts 99% on highs, so the rocks again allow only the start of a sorting run.
- **Sorting does not explain how few there are.** The model keeps every boulder (0.91 active to inactive); the
  survey has 0.54. Rock sizes do not change across the edge. Something other than sorting removes or hides about
  half the rocks inside brain coral, such as burial under a younger ice-rich deposit. That is not modelled.
- Not validated: the share on high ground uses each rock's height above a 100 m plane and assumes half the ground
  lies above it; the survey's tables do not hold the ground's own height distribution by distance.

### What the rock classifier's own numbers add

`python site/scripts/rock_classifier.py --survey <rock-survey folder>` compares rocks inside and outside brain coral,
more than a mask cell from the edge, using each rock's classifier score, shadow width and shadow height, and writes
`public/data/heave/rock_classifier.json`. `heave_scenes.mts` adds the model's sorting by rock size. Medians of ten scenes:

| Test | Result | Reading |
| --- | --- | --- |
| Inside ÷ outside density, counting only rocks scored 0, 0.5, 0.8, 0.9, 0.95 and up | 0.51, 0.52, 0.52, 0.53, 0.54 | the deficit is not made by faint detections |
| Median score inside and outside | higher inside in 5 scenes, lower in 5; under 1.3% of rocks score below 0.5 on either side | the classifier is as sure of rocks inside |
| Inside ÷ outside by diameter: 0.75 to 1, 1 to 1.25, 1.25 to 1.5, 1.5 to 2, 2 to 4 m | 0.64, 0.57, 0.51, 0.47, 0.44 | large rocks are missing more often, in all ten scenes (by under a tenth in three) |
| Shadow height ÷ width, inside ÷ outside | 1.03; taller inside in 7 scenes | rocks inside are not half buried |
| Share on high ground inside, smallest to largest class | 59%, 58%, 57%, 56%, 56% (outside 48% in every class) | every size is sorted, large rocks slightly less |
| Same, model after 10 iterations | 57% to 59% if the whole 6.6 m layer moves a rock; 57% to 53% if only the top 1.5 m does | the survey's gentle fall lies between the two |
| Deficit against gain in rocks on high ground, scene by scene | rank correlation −0.03 | scenes with more sorting do not have fewer rocks |

- **The deficit is real as far as the classifier can tell.** Confident detections show it as strongly as all detections.
- **A thin cover does not explain it.** A deposit that hides rocks would hide small ones first and shorten the shadows
  of the rest. The survey shows the opposite in size and no change in shadows. The ground inside brain coral holds
  fewer rocks, and fewer large ones: it is a different material, not the outside ground under a blanket.
- **Sorting and the deficit are separate.** They do not go together from scene to scene. Sorting acts on every size
  class, as the model does when the freezing layer is thicker than the rocks.
- **Ten scenes are eight sites.** ESP_035862 with ESP_035928, and ESP_046707 with ESP_055146, are stereo pairs of
  the same ground (ratios 0.55 and 0.62; 0.48 and 0.44: the repeat scatter). The medians in these sections are over
  scenes, which counts those two sites twice. Averaging each pair first gives nearly the same numbers: inside ÷
  outside 0.52 (0.52 to 0.55 across score cuts); by size 0.65, 0.57, 0.53, 0.48, 0.43, with large rocks rarer at
  all 8 sites; shadow ratio 1.02, taller inside at 5 of 8; on high ground 59% to 56% inside and 48% outside.
  Any test of significance should count 8.
- Not validated: the classifier's detection rate inside against outside brain coral has not been measured on
  hand-counted rocks, so rocks it misses on both sides alike, or misses more on brain coral's texture at every score,
  are not ruled out. Shadow widths and heights of rocks near 3 px are coarse.

### Can the model make the rock deficit?

`npx tsx site/scripts/heave_deficit.mts` writes `public/data/heave/deficit_runs.json`; the processes are in
`src/heave/deficit.ts`. The target is the inside ÷ outside rock density in seven size bins, median of ten scenes:
0.64, 0.57, 0.51, 0.47, 0.47, 0.45, 0.35 for 0.75 to 1, 1 to 1.25, 1.25 to 1.5, 1.5 to 1.75, 1.75 to 2, 2 to 2.5
and 2.5 to 4 m. Each process acts on the survey's own size spectrum (numbers falling as exp(−D / 0.22 m) above 1.5 m).

| Process | Best numbers | Misfit (rms) | Shadow height, inside ÷ outside |
| --- | --- | --- | --- |
| Sorting only, the simulation as built | none | 0.51 | 1 |
| A cover that hides low rocks | any thickness | 0.49 | 0.52 |
| Fewer rocks of every size | 0.49 kept | 0.085 | 1 |
| Every rock shrinks | 90% of its diameter | 0.061 | 1 |
| Frost cracking, rocks split in two | 80% split | 0.15 | 1 |
| Fewer rocks, and frost cracking | 0.66 kept, 46% split | 0.021 | 1 |
| Fewer rocks, and every rock shrinks | 0.74 kept, 94% of diameter | 0.018 | 1 |
| Survey | | | 1.03 |

- **The simulation as built cannot.** Sorting conserves rocks. The one loss it could cause, rocks pushed so close
  that their shadows count as one, hides under 1% of any size class after 10 iterations, and after 300 it hides
  small rocks (16%) more than large ones (2%), the wrong way round.
- **A cover cannot.** It removes only the smallest class and halves the shadows of the rest.
- **What fits has two parts**: ground that holds about a third fewer rocks of every size, and a loss that grows with
  size. Splitting 46% of rocks in two (frost cracking, which the same freeze-thaw cycles would drive) and a 6%
  smaller diameter fit equally well; the scatter between scenes is far larger than the difference between them.
  Neither changes shadow height ÷ width, and neither touches the sorting signal.
- **How firm the size trend is.** The catalogue's counts peak at 1.25 to 1.4 m, so the three smallest bins are
  below its completeness limit. Above 1.5 m the ratio falls with size in 5 scenes and is flat in 5; pooled over all
  rocks it is flat at 0.6 to 0.7. A 6% smaller diameter is 0.08 m on a 1.35 m rock, a third of a pixel, so shadows
  measured slightly narrower on brain coral's texture would give the same curve.
- Not validated: no per-cycle cracking rate is computed; the share split is fitted. The spectrum's detection rate is
  taken to depend on size alone, the same on both sides.

### The model as numbers to measure

`npx tsx site/scripts/heave_observables.mts --fields DIR` sweeps stone share (10 to 50%), free and confined
squeezing, slope (0 to 20°) and run length (3 to 600 iterations) on a 256 grid, two seeds each.
`python site/scripts/heave_wavelength.py --fields DIR --cellsize <checkout with cellsize/>` measures every field
with the estimator the cell size survey ran on 119 HiRISE images (`cellsize.measure.measure_wavelength`, PR 5) and
writes `public/data/heave/observables.json`. The model has one length, the thickness of the layer that freezes and
thaws, so every length below is in layers.

| Number | Model | Measured (error) | Result |
| --- | --- | --- | --- |
| Ridge spacing ÷ freezing layer | 1.3 to 1.9 (net at 20% stones: 1.7) | 20 m (image median; 16 to 25 m) | a layer of 12 m (9 to 15 m) |
| Spread of spacing between images, 90th ÷ 10th percentile | 1.0 to 1.4 from stone share alone | 1.57 (0.10) | within 2 errors; the rest needs layers of different thickness |
| Spacing gained by ten times more sorting | 24% (exponent 0.09) | one image measures spacing to 6% | sorting must differ 1.9 times to show in one image |
| Pattern direction on level ground (0 labyrinth, 1 stripes) | 0.02 to 0.17 | 0.24 (0.05) on terrain heights, 11 sites; 0.50 on images | within 2 errors |
| Pattern direction at 2°, 5°, 10°, 20° | 0.11, 0.65, 0.84, 0.96 | not measured on steep brain coral | |
| Relief ÷ spacing from sorting alone | 0.16 to 0.22 | 0.067 (0.02), 11 terrain models | differs: the model is 2.6 times too tall |
| Rocks on high ground, 10 iterations | 59% | 59% (3%) | agrees |
| Rocks on high ground, finished net | 99% | 59% (3%) | differs |
| Rock density inside ÷ outside | 0.9 to 1 | 0.51 (0.07) | differs |
| Height step at the edge after 3 m of ice loss | −2.2 m | −0.1 m (0.2) | differs |
| Slope where cells form, not stripes | under 10° | 1.3° | agrees |

- **Spacing reads the layer, not the moisture.** In this model moisture enters only through the heave per cycle,
  which sets how fast a pattern forms. Ten times more heave, or ten times more cycles, widens the spacing by a
  quarter. The spread between images (1.57) would take 130 times more sorting but only 1.6 times more layer. So the
  survey's finer cells where ice lies within 1 m (16 m in Arcadia against 21 m) read as a thinner freezing layer
  there, 9 m against 12 m, capped by the ice.
- **What would show ground still forming.** Two numbers change fast early and stop late: the net closes
  (connectivity 0.74 at 30 iterations, 0.30 at 100, 0.23 at 600) and rocks move to high ground (59% at 10
  iterations, 99% at 300). A site with rocks near 50% on high ground and open, unjoined ridges is young or dry; the
  rock survey can measure the first to 3% per site. All 11 surveyed sites sit at the early end.
- **One misfit points away from sorting alone: the ridges are too low.** Sorted ridges on a 12 m layer would stand
  3.5 m; the terrain models give 1.4 m (and 2.3 times the relief of the ground beside, higher inside at 11 of 11
  sites). Zhang et al. (2026) find the reverse, sorting too low, and add 3 m of sublimation. The pattern's
  direction is not a misfit: on terrain heights it is 0.24 (site medians 0.08 to 0.39), a little above the model's
  level ground (up to 0.17) and its 2° case (0.11), and far below its 5° case (0.65). Images under oblique light
  read 0.50, twice the heights. A 2026 wavelet study reads crater fill ridges as buckle folds in a 6 to 8 m debris
  layer; the directions measured here do not call for it.
- **The layer is the problem.** 250 K reaches 5.9 cm at 40°N at 35° obliquity. A 12 m freezing layer is 200 times
  that, and deeper than the annual thermal wave. Sorting by seasonal freeze-thaw cannot set a 20 m spacing unless
  the layer was set by something else, such as the thickness of a debris cover over ice (6 to 8 m in the buckle
  fold reading).
- Not validated: 0.3 m of relief per metre of layer is one number from Kessler et al. (2001) for sorted circles;
  a 256 m window holds about 13 wavelengths, so even a labyrinth with no direction reads above 0 (the model's fields hold about 15);
  which of stone and soil domains stands high is assumed. Earlier sections quote a 6 to 7 m layer for 12.3 m
  ridges: that used a transect count of the model's spacing and the literature's spacing, and this section's
  estimator and the survey's 20 m replace it.

### References

- Kessler & Werner 2003, Science 299, 380, doi:10.1126/science.1077309 (sorting rules).
- Kessler, Murray, Werner & Hallet 2001, J. Geophys. Res. 106, 13287, doi:10.1029/2001JB000279 (relief of sorted ground).
- Dash, Rempel & Wettlaufer 2006, Rev. Mod. Phys. 78, 695, doi:10.1103/RevModPhys.78.695 (ice lens pressure).
- Levy, Head & Marchant 2009, Icarus 202, 462, doi:10.1016/j.icarus.2009.02.018 (brain terrain, ice loss).
- Noe Dobrea et al. 2007, Seventh International Conference on Mars, abstract 3358 (brain coral as sorted ground).
- Meyer et al. 2022, LPSC 53, abstract 1737 (ridge spacing 12.3 m).
- Zhang, Zhang, Ke & Zhang 2026, arXiv:2601.22606 (sorting model of brain terrain; depression share, spacing, width).
- "Wavelet analysis of concentric crater fill surface ridges", Icarus, 2026, pii S0019103525003458 (buckle folds).
- Luzzi et al. 2025, J. Geophys. Res. Planets, doi:10.1029/2024JE008724 (brain coral beside shallow ice, Arcadia).
- Lange et al. 2024, J. Geophys. Res. Planets, doi:10.1029/2024JE008489 (frost and near-surface humidity, THEMIS).
- "Mapping 'Brain Terrain' Regions on Mars Using Deep Learning", Planet. Sci. J. 5, 2024, doi:10.3847/PSJ/ad5673 (masks).
- "Crater Retention Timescales of Brain Coral Terrain Record Past Climatic Change on Mars", Planet. Sci. J., 2025,
  doi:10.3847/PSJ/adf1aa (surface ages).
- HiRISE digital terrain models, University of Arizona, www.uahirise.org/dtm.
