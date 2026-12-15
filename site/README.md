# Mars Brain Coral site (GitHub Pages)

A Vite + React site with three parts:

- **Map** (`#/map`): all 58,209 HiRISE images the pipeline searched, on a MOLA colour shaded-relief basemap. You can filter by result (searched, flagged by the classifier, checked by a reviewer). A chart shows the share of flagged images by latitude. Click a dot for the HiRISE thumbnail with the classifier mask on top, the reviewer's note, and links to the image.
- **Classify an image** (`#/classify`): run the classifier on your own HiRISE RED `.JP2` in the browser, as described below. The viewer zooms and pans, and its scale bar shows 100 m when zoomed in. The map scale comes from the `.LBL` if you add it, otherwise from the JP2's GeoJP2 header.
- **First-visit guide**: a three-step walkthrough pops up the first time each page is opened (remembered in `localStorage`), and the **?** button in the top bar shows it again.
- **Ice globe** (`globe/`): the ice-stability globe from `web/`, when that folder exists. The Pages workflow builds it separately, so the two build configs never mix.

`.github/workflows/pages.yml` tests and builds the site on every PR that touches `site/` or `web/`, and deploys to GitHub Pages on pushes to `main`.

### Data

```bash
python site/scripts/export_results.py      # output/statevector.json + vetting CSV + masks -> public/data/
python site/scripts/make_basemap.py Mars_MGS_MOLA_ClrShade_merge_global_463m.tif   # public/data/mars_basemap.jpg
```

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

