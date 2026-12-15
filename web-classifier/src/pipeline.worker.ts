/// <reference lib="webworker" />
import { loadClassifier } from "./classifier/model";
import { coralMask, extractTiles, makePreview, removeIsolated, tileGrid } from "./classifier/tiles";
import { assembleReduced, planReduced, reducedSize, UnsupportedCodestream, type CodestreamLayout } from "./jp2/codestream";
import { decodeJ2k } from "./jp2/decode";
import { fileSource, httpSource, readLayout, type RangeSource } from "./jp2/rangeSource";
import { parseLabel, reduceForScale, type LabelInfo } from "./hirise";
import type { RunRequest, Stage, WorkerMessage } from "./pipeline";
import openjpegWasm from "@cornerstonejs/codec-openjpeg/decodewasm?url";

const post = (msg: WorkerMessage, transfer: Transferable[] = []) => self.postMessage(msg, transfer);

async function readLabel(req: RunRequest): Promise<LabelInfo> {
  try {
    if (req.source.kind === "file") return req.source.label ? parseLabel(await req.source.label.text()) : {};
    const url = req.source.url.replace(/\.JP2$/i, ".LBL");
    if (url === req.source.url) return {};
    const resp = await fetch(url);
    return resp.ok ? parseLabel(await resp.text()) : {};
  } catch {
    return {};
  }
}

async function run(req: RunRequest): Promise<void> {
  const timings: Record<Stage, number> = { header: 0, download: 0, decode: 0, classify: 0 };
  let t = performance.now();
  const lap = (stage: Stage) => {
    const now = performance.now();
    timings[stage] = (now - t) / 1000;
    t = now;
  };

  const source: RangeSource =
    req.source.kind === "file" ? fileSource(req.source.file, req.source.file.name) : httpSource(req.source.url);
  const fileBytes = req.source.kind === "file" ? req.source.file.size : null;

  post({ type: "progress", stage: "header", done: 0, total: 1 });
  const [label, layoutOrError] = await Promise.all([
    readLabel(req),
    readLayout(source).catch((e: unknown) => e),
  ]);
  const mapScale = req.mapScale ?? label.mapScale ?? 0.25;
  const reduce = reduceForScale(mapScale);
  lap("header");

  let codestream: Uint8Array;
  if (layoutOrError instanceof UnsupportedCodestream) {
    // No packet table: fall back to reading the whole file.
    post({
      type: "info", width: 0, height: 0, levels: 0, progression: "?", reduce, mapScale, fileBytes,
      fetchBytes: fileBytes ?? 0, ranges: 1, streamed: false, ...label,
    });
    let got = 0;
    codestream = await source.readAll((n) => post({ type: "progress", stage: "download", done: (got += n), total: fileBytes ?? 0 }));
  } else if (layoutOrError instanceof Error || !layoutOrError) {
    throw layoutOrError;
  } else {
    const layout = layoutOrError as CodestreamLayout;
    const plan = planReduced(layout, reduce);
    const [w, h] = reducedSize(layout, reduce);
    post({
      type: "info", width: w, height: h, levels: layout.levels, progression: layout.progression, reduce, mapScale,
      fileBytes, fetchBytes: plan.bytes, ranges: plan.ranges.length, streamed: true, ...label,
    });
    let got = 0;
    const chunks = await source.read(plan.ranges, (n) =>
      post({ type: "progress", stage: "download", done: (got += n), total: plan.bytes }),
    );
    codestream = assembleReduced(layout, plan.packets, reduce, plan.ranges, chunks);
  }
  lap("download");

  post({ type: "progress", stage: "decode", done: 0, total: 1 });
  const image = await decodeJ2k(codestream, reduce, openjpegWasm);
  codestream = new Uint8Array(0);
  const preview = makePreview(image.pixels, image.width, image.height);
  post(
    { type: "preview", ...preview, imageWidth: image.width, imageHeight: image.height },
    [preview.rgba.buffer],
  );
  lap("decode");

  const model = await loadClassifier(req.modelUrl, req.backend);
  const grid = tileGrid(image.width, image.height, model.info.size);
  const n = grid.nx * grid.ny;
  post({ type: "grid", ...grid, backend: model.backend });
  const scores = new Float32Array(n * 2);
  const batch = new Float32Array(req.batchSize * grid.size * grid.size);
  for (let start = 0; start < n; start += req.batchSize) {
    const count = Math.min(req.batchSize, n - start);
    extractTiles(image.pixels, image.width, grid, start, count, batch);
    const out = await model.run(batch, count);
    scores.set(out.subarray(0, count * 2), start * 2);
    post({ type: "scores", start, scores: out.slice(0, count * 2) });
    post({ type: "progress", stage: "classify", done: start + count, total: n });
  }
  await model.release();
  lap("classify");

  // Tiles that are all no-data (0) don't count toward the coverage fraction.
  let dataTiles = 0;
  const area = grid.size * grid.size;
  const probe = new Float32Array(area);
  for (let i = 0; i < n; i++) {
    extractTiles(image.pixels, image.width, grid, i, 1, probe);
    let nonzero = 0;
    for (let k = 0; k < area; k += 97) if (probe[k]) nonzero++;
    if (nonzero > (area / 97) * 0.5) dataTiles++;
  }
  const mask = removeIsolated(coralMask(scores, n), grid.nx, grid.ny);
  const coralTiles = mask.reduce((a, b) => a + b, 0);
  post({ type: "done", timings, mask, coralTiles, dataTiles });
}

// ONNX Runtime's WASM threads load this same bundle as their worker script
// (named "em-pthread"); they install their own message handler, so don't
// replace it, and only answer "run" requests here.
if (self.name !== "em-pthread") {
  self.addEventListener("message", (e: MessageEvent<RunRequest>) => {
    if (e.data?.type !== "run") return;
    run(e.data).catch((err: unknown) =>
      post({ type: "error", message: err instanceof Error ? err.message : String(err) }),
    );
  });
}
