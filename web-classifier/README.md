# Brain coral classifier (web)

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
1 m/px, 7,080 tiles): header 0.5 s, fetch 2.8 s, decode 17.5 s, classify 13.9 s. The mask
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

`hirise-pds.lpl.arizona.edu` supports range requests but only sends CORS headers for
`pds-imaging.jpl.nasa.gov`. The dev and preview servers proxy `/hirise-pds/*` to it (see
`vite.config.ts`). For a static deployment, deploy `proxy/cloudflare-worker.js` (or any
proxy that forwards `Range`) and build with `VITE_HIRISE_PROXY=https://your-proxy npm run build`.

The site also sends `Cross-Origin-Opener-Policy` / `Cross-Origin-Embedder-Policy` so ONNX
Runtime can use several WASM threads; without them it runs on one thread.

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
python web-classifier/scripts/make_test_fixtures.py
```

## Using it in the explorer app

`web/` (the globe explorer) can import this as-is: copy or reference `src/jp2`,
`src/classifier`, `src/pipeline*.ts` and `public/models/`, and add the same `server.proxy`,
`headers` and `optimizeDeps.exclude: ["onnxruntime-web"]` entries to its `vite.config.ts`.
