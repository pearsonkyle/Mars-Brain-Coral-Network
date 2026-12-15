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

### Not validated

- The paper's supplement was not available. The uplift and axis rules of squeezing are our reading of its main
  text, and the polygon angle and area distributions of its Figure 5 are not compared.
- Heave per cycle on Mars is a free number. Nothing here computes it from film flow at 250 K.
- The Titan entry is a placeholder (methane in organic sand): no thaw depth or cycle count exists for it.
- Stones in the model are the clasts being sorted. The survey's rocks are 0.75 m and larger; whether such
  boulders follow the sorted clasts is not modelled.
- Real DEMs are not loaded yet. The slope is one regional value; `HeaveState.slopeField` takes a gradient per cell.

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

