import { useEffect, useRef, useState, type DragEvent, type PointerEvent as ReactPointerEvent } from "react";
import type { Backend } from "../classifier/model";
import { chooseScaleBar } from "../components/scaleBar";
import { DEFAULT_PROXY, parseObservationId, pdsPaths, resolveImageUrl } from "../hirise";
import type { Info, RunRequest, Source, Stage, WorkerMessage } from "../pipeline";

// HiRISE doesn't send CORS headers for other sites, so a static host (GitHub
// Pages) can't fetch images itself: people download the .JP2 and open it here.
// The dev/preview server proxies HiRISE, and a deployed proxy can be set with
// VITE_HIRISE_PROXY, in which case the page can stream images directly.
const HIRISE_PROXY: string = import.meta.env.VITE_HIRISE_PROXY || (import.meta.env.DEV ? DEFAULT_PROXY : "");
const MODEL_URL = `${import.meta.env.BASE_URL}models/mobilenet_128_spatial_2.onnx`;
const STAGES: { key: Stage; label: string }[] = [
  { key: "header", label: "Read header" },
  { key: "download", label: "Read 1 m/px packets" },
  { key: "decode", label: "Decode (OpenJPEG WASM)" },
  { key: "classify", label: "Classify tiles" },
];
const CORAL: [number, number, number] = [46, 230, 168];
const SCALE_SOURCE = { label: "from .LBL", header: "from JP2 header", manual: "set by hand", default: "assumed" };

type Grid = Extract<WorkerMessage, { type: "grid" }>;
type Done = Extract<WorkerMessage, { type: "done" }>;
type PreviewMsg = Extract<WorkerMessage, { type: "preview" }>;

const mb = (n: number) => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;

/** Pan/zoom state of the image viewer. */
interface ViewState {
  zoom: number;
  x: number;
  y: number;
}

function Viewer({ preview, grid, opacity, maskRef }: {
  preview: PreviewMsg;
  grid: Grid | null;
  opacity: number;
  maskRef: React.RefObject<HTMLCanvasElement | null>;
}) {
  const box = useRef<HTMLDivElement>(null);
  const imageCanvas = useRef<HTMLCanvasElement>(null);
  const [fit, setFit] = useState({ w: 1, h: 1, bw: 1, bh: 1 });
  const [view, setView] = useState<ViewState>({ zoom: 1, x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; view: ViewState } | null>(null);

  useEffect(() => {
    const c = imageCanvas.current!;
    c.width = preview.width;
    c.height = preview.height;
    c.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(preview.rgba), preview.width, preview.height), 0, 0);
  }, [preview]);

  useEffect(() => {
    const el = box.current!;
    const ro = new ResizeObserver(([e]) => {
      const bw = e.contentRect.width, bh = e.contentRect.height;
      const s = Math.min(bw / preview.width, bh / preview.height);
      setFit({ w: preview.width * s, h: preview.height * s, bw, bh });
      setView({ zoom: 1, x: (bw - preview.width * s) / 2, y: (bh - preview.height * s) / 2 });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [preview]);

  const zoomAt = (sx: number, sy: number, factor: number) =>
    setView((v) => {
      const zoom = Math.min(64, Math.max(1, v.zoom * factor));
      const k = zoom / v.zoom;
      return { zoom, x: sx - (sx - v.x) * k, y: sy - (sy - v.y) * k };
    });
  const local = (e: { clientX: number; clientY: number }) => {
    const r = box.current!.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };

  const groundWidth = preview.imageWidth * preview.metresPerPixel;
  const bar = chooseScaleBar(groundWidth / (fit.w * view.zoom));
  const overlay = grid
    ? { width: `${(100 * grid.nx * grid.size) / preview.imageWidth}%`, height: `${(100 * grid.ny * grid.size) / preview.imageHeight}%`, opacity }
    : { opacity };

  return (
    <div
      className="viewer-box"
      ref={box}
      onWheel={(e) => {
        const p = local(e);
        zoomAt(p.x, p.y, Math.exp(-e.deltaY * 0.0015));
      }}
      onDoubleClick={(e) => {
        const p = local(e);
        zoomAt(p.x, p.y, 2);
      }}
      onPointerDown={(e: ReactPointerEvent) => {
        (e.target as Element).setPointerCapture(e.pointerId);
        const p = local(e);
        drag.current = { x: p.x, y: p.y, view };
      }}
      onPointerMove={(e) => {
        const d = drag.current;
        if (!d) return;
        const p = local(e);
        setView({ ...d.view, x: d.view.x + p.x - d.x, y: d.view.y + p.y - d.y });
      }}
      onPointerUp={() => (drag.current = null)}
    >
      <div
        className="stage"
        style={{ width: fit.w, height: fit.h, transform: `translate(${view.x}px, ${view.y}px) scale(${view.zoom})` }}
      >
        <canvas ref={imageCanvas} className="image" />
        <canvas ref={maskRef} className="mask" style={overlay} />
      </div>
      {bar && (
        <div className="scalebar" aria-label={`Scale bar: ${bar.label}`}>
          <div className="bar" style={{ width: bar.px }} />
          <span>{bar.label}</span>
        </div>
      )}
      <div className="zoom">
        <button aria-label="Zoom in" onClick={() => zoomAt(fit.bw / 2, fit.bh / 2, 2)}>+</button>
        <button aria-label="Zoom out" onClick={() => zoomAt(fit.bw / 2, fit.bh / 2, 0.5)}>−</button>
        <button aria-label="Fit" onClick={() => setView({ zoom: 1, x: (fit.bw - fit.w) / 2, y: (fit.bh - fit.h) / 2 })}>⟲</button>
      </div>
    </div>
  );
}

export function ClassifyPage({ initialId }: { initialId?: string }) {
  const [query, setQuery] = useState(initialId ?? "ESP_016287_2205");
  const [scale, setScale] = useState<string>("auto");
  const [backend, setBackend] = useState<Backend>("wasm");
  const [fileName, setFileName] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<Partial<Record<Stage, [number, number]>>>({});
  const [info, setInfo] = useState<Info | null>(null);
  const [grid, setGrid] = useState<Grid | null>(null);
  const [preview, setPreview] = useState<PreviewMsg | null>(null);
  const [done, setDone] = useState<Done | null>(null);
  const [opacity, setOpacity] = useState(0.55);
  const workerRef = useRef<Worker | null>(null);
  const maskCanvas = useRef<HTMLCanvasElement>(null);
  const gridRef = useRef<Grid | null>(null);
  const pending = useRef<{ start: number; scores: Float32Array }[]>([]);

  useEffect(() => () => workerRef.current?.terminate(), []);

  const id = parseObservationId(query);
  const links = id ? pdsPaths(id) : null;

  function paintScores(start: number, scores: Float32Array) {
    const g = gridRef.current;
    const c = maskCanvas.current;
    if (!g || !c) {
      pending.current.push({ start, scores });
      return;
    }
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = `rgb(${CORAL.join(",")})`;
    for (let i = 0; i < scores.length / 2; i++) {
      const t = start + i;
      if (scores[2 * i] > scores[2 * i + 1]) ctx.fillRect(t % g.nx, Math.floor(t / g.nx), 1, 1);
    }
  }

  function paintMask(mask: Uint8Array) {
    const g = gridRef.current;
    const c = maskCanvas.current;
    if (!g || !c) return;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(g.nx, g.ny);
    mask.forEach((m, i) => {
      if (m) img.data.set([...CORAL, 255], i * 4);
    });
    ctx.putImageData(img, 0, 0);
  }

  // The mask canvas appears with the preview; paint anything that arrived first.
  useEffect(() => {
    const g = gridRef.current;
    const c = maskCanvas.current;
    if (!g || !c) return;
    if (c.width !== g.nx) {
      c.width = g.nx;
      c.height = g.ny;
    }
    if (done) paintMask(done.mask);
    else for (const p of pending.current.splice(0)) paintScores(p.start, p.scores);
  });

  function start(source: Source) {
    workerRef.current?.terminate();
    setError(null);
    setProgress({});
    setInfo(null);
    setGrid(null);
    setPreview(null);
    setDone(null);
    gridRef.current = null;
    pending.current = [];
    setRunning(true);
    const worker = new Worker(new URL("../pipeline.worker.ts", import.meta.url), { type: "module", name: "pipeline" });
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent<WorkerMessage>) => {
      const m = e.data;
      switch (m.type) {
        case "progress":
          setProgress((p) => ({ ...p, [m.stage]: [m.done, m.total] }));
          break;
        case "info":
          setInfo(m);
          break;
        case "preview":
          setPreview(m);
          break;
        case "grid":
          gridRef.current = m;
          setGrid(m);
          break;
        case "scores":
          paintScores(m.start, m.scores);
          break;
        case "done":
          setDone(m);
          paintMask(m.mask);
          setRunning(false);
          worker.terminate();
          break;
        case "error":
          setError(m.message);
          setRunning(false);
          worker.terminate();
          break;
      }
    };
    worker.onerror = (e) => {
      setError(e.message || "worker failed");
      setRunning(false);
    };
    const req: RunRequest = {
      type: "run",
      source,
      mapScale: scale === "auto" ? undefined : Number(scale),
      modelUrl: new URL(MODEL_URL, location.href).toString(),
      backend,
      batchSize: 32,
    };
    worker.postMessage(req);
  }

  function runUrl() {
    const url = resolveImageUrl(query, HIRISE_PROXY);
    if (!url) {
      setError("Enter a HiRISE observation id such as ESP_016287_2205, or a URL ending in .JP2.");
      return;
    }
    setFileName(null);
    start({ kind: "url", url: new URL(url, location.href).toString() });
  }

  function takeFiles(list: FileList | null) {
    if (!list || running) return;
    const all = Array.from(list);
    const image = all.find((f) => /\.(jp2|j2k|j2c)$/i.test(f.name));
    const label = all.find((f) => /\.lbl$/i.test(f.name));
    if (!image) {
      setError("Choose a .JP2 file (and, if you have it, its .LBL label).");
      return;
    }
    setFileName(image.name);
    const fromName = parseObservationId(image.name);
    if (fromName) setQuery(fromName);
    start({ kind: "file", file: image, label });
  }

  function downloadMask() {
    if (!done || !grid) return;
    const c = document.createElement("canvas");
    c.width = grid.nx;
    c.height = grid.ny;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(grid.nx, grid.ny);
    done.mask.forEach((m, i) => img.data.set(m ? [255, 255, 255, 255] : [0, 0, 0, 255], i * 4));
    ctx.putImageData(img, 0, 0);
    const a = document.createElement("a");
    const base = (fileName ?? id ?? "image").replace(/[^\w.-]+/g, "_").replace(/\.(jp2|j2k|j2c)$/i, "");
    a.download = `${base}_classifier_mask.png`;
    a.href = c.toDataURL("image/png");
    a.click();
  }

  const coverage = done && done.dataTiles ? (100 * done.coralTiles) / done.dataTiles : null;

  return (
    <div
      className={`classify-page${dragging ? " dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e: DragEvent) => {
        e.preventDefault();
        setDragging(false);
        takeFiles(e.dataTransfer.files);
      }}
    >
      <main className="viewer">
        {preview ? (
          <Viewer preview={preview} grid={grid} opacity={opacity} maskRef={maskCanvas} />
        ) : (
          <div className="dropzone">
            <div className="drop-icon" aria-hidden="true">⇪</div>
            <p className="big">{running ? "Working…" : "Drop a HiRISE RED .JP2 here"}</p>
            <p className="muted">Add its .LBL too and the map scale comes from the label. Nothing is uploaded: the image stays on your computer.</p>
            {!running && (
              <label className="button">
                Choose files
                <input
                  type="file"
                  hidden
                  accept=".jp2,.JP2,.j2k,.j2c,.lbl,.LBL"
                  multiple
                  onChange={(e) => takeFiles(e.target.files)}
                />
              </label>
            )}
          </div>
        )}
      </main>
      <aside className="panel">
        <header>
          <h1>Run the classifier</h1>
          <p className="lede">
            MobileNetV3 on 128 m tiles, in your browser. Only the 1 m/px part of the JPEG 2000 file is read, so a
            1 GB image needs about 85 MB of it.
          </p>
        </header>

        <div className="step">
          <span className="step-n">1</span>
          <div>
            <label htmlFor="obs">HiRISE observation</label>
            <input id="obs" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="ESP_016287_2205" />
            {links ? (
              <p className="links">
                Download <a href={links.jp2}>RED .JP2</a> and <a href={links.lbl}>.LBL</a> ·{" "}
                <a href={links.page} target="_blank" rel="noreferrer">HiRISE page ↗</a>
              </p>
            ) : (
              <p className="links muted">Type an id like ESP_016287_2205 to get its download links.</p>
            )}
            {HIRISE_PROXY && (
              <button type="button" onClick={runUrl} disabled={running}>Stream it from HiRISE</button>
            )}
          </div>
        </div>

        <div className="step">
          <span className="step-n">2</span>
          <div>
            <label className="button secondary">
              Open .JP2 (+ .LBL)
              <input type="file" hidden accept=".jp2,.JP2,.j2k,.j2c,.lbl,.LBL" multiple onChange={(e) => takeFiles(e.target.files)} disabled={running} />
            </label>
            {fileName && <p className="links muted">{fileName}</p>}
          </div>
        </div>

        <details className="options">
          <summary>Options</summary>
          <label>
            Map scale
            <select value={scale} onChange={(e) => setScale(e.target.value)}>
              <option value="auto">Label, else JP2 header</option>
              <option value="0.25">0.25 m/px</option>
              <option value="0.5">0.5 m/px</option>
              <option value="1">1 m/px</option>
            </select>
          </label>
          <label>
            Backend
            <select value={backend} onChange={(e) => setBackend(e.target.value as Backend)}>
              <option value="wasm">WASM (CPU, several workers)</option>
              <option value="webgpu">WebGPU (falls back to WASM)</option>
            </select>
          </label>
        </details>

        {error && <p className="error" role="alert">{error}</p>}

        <ol className="stages">
          {STAGES.map(({ key, label }) => {
            const p = progress[key];
            const frac = p ? (p[1] ? p[0] / p[1] : 0) : 0;
            const finished = done || (p && p[1] && p[0] >= p[1]);
            return (
              <li key={key} className={p ? "on" : ""}>
                <span>{label}</span>
                <span className="num">
                  {done
                    ? `${done.timings[key].toFixed(1)} s`
                    : key === "download" && p
                      ? `${mb(p[0])} / ${mb(p[1])}`
                      : key === "classify" && p
                        ? `${p[0].toLocaleString()} / ${p[1].toLocaleString()}`
                        : ""}
                </span>
                <progress value={finished ? 1 : frac} max={1} />
              </li>
            );
          })}
        </ol>

        {info && (
          <dl className="facts">
            {info.title && <div className="wide"><dt>Target</dt><dd>{info.title}</dd></div>}
            <div><dt>Decoded size</dt><dd>{info.width ? `${info.width.toLocaleString()} × ${info.height.toLocaleString()}` : "?"}</dd></div>
            <div><dt>Map scale</dt><dd>{info.mapScale} m/px ({SCALE_SOURCE[info.scaleSource]})</dd></div>
            <div><dt>Read</dt><dd>{mb(info.fetchBytes)}{info.fileBytes ? ` of ${mb(info.fileBytes)}` : ""}</dd></div>
            {info.latitude !== undefined && <div><dt>Lat, lon</dt><dd>{info.latitude.toFixed(2)}°, {info.longitude?.toFixed(2)}°E</dd></div>}
            {grid && <div><dt>Inference</dt><dd>{grid.backend}{grid.workers > 1 ? ` × ${grid.workers} workers` : ""}</dd></div>}
            {info.scaleSource === "default" && <div className="wide"><dt>Note</dt><dd className="warn">No label or GeoJP2 header: assuming 0.25 m/px. Set the scale under Options if that's wrong.</dd></div>}
            {!info.streamed && <div className="wide"><dt>Note</dt><dd>No packet table in this file, so it was read whole.</dd></div>}
          </dl>
        )}

        {done && (
          <dl className="stats">
            <div><dt>Tiles</dt><dd>{done.dataTiles.toLocaleString()}</dd></div>
            <div><dt>Brain coral</dt><dd>{done.coralTiles.toLocaleString()}</dd></div>
            <div><dt>Coverage</dt><dd>{coverage === null ? "–" : `${coverage.toFixed(1)}%`}</dd></div>
          </dl>
        )}

        {grid && (
          <label className="slider">
            Mask opacity
            <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
          </label>
        )}
        {done && <button onClick={downloadMask}>Download mask PNG</button>}

        <footer>
          Scroll to zoom, drag to pan. The mask has one pixel per 128 m tile, with isolated tiles removed as in{" "}
          <code>eval_classifier.py</code>. The model is <code>mobilenet_128_spatial_2_1</code> exported to ONNX.
        </footer>
      </aside>
    </div>
  );
}
