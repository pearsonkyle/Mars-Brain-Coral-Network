import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import type { Backend } from "./classifier/model";
import { DEFAULT_PROXY, resolveImageUrl } from "./hirise";
import type { RunRequest, Source, Stage, WorkerMessage } from "./pipeline";

// Where HiRISE requests go: the dev/preview server proxy, or a deployed one
// such as proxy/cloudflare-worker.js (set VITE_HIRISE_PROXY at build time).
const HIRISE_PROXY: string = import.meta.env.VITE_HIRISE_PROXY || DEFAULT_PROXY;
const MODEL_URL = `${import.meta.env.BASE_URL}models/mobilenet_128_spatial_2.onnx`;
const STAGES: { key: Stage; label: string }[] = [
  { key: "header", label: "Read header" },
  { key: "download", label: "Fetch 1 m/px packets" },
  { key: "decode", label: "Decode (OpenJPEG WASM)" },
  { key: "classify", label: "Classify tiles" },
];
const CORAL: [number, number, number] = [0, 184, 148];

type Info = Extract<WorkerMessage, { type: "info" }>;
type Grid = Extract<WorkerMessage, { type: "grid" }>;
type Done = Extract<WorkerMessage, { type: "done" }>;
type PreviewMsg = Extract<WorkerMessage, { type: "preview" }>;

const mb = (n: number) => `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} MB`;

function initialQuery(): string {
  const q = new URLSearchParams(location.search).get("image");
  return q && q.length < 300 ? q : "ESP_016287_2205";
}

export function App() {
  const [query, setQuery] = useState(initialQuery);
  const [scale, setScale] = useState<string>("auto");
  const [backend, setBackend] = useState<Backend>("wasm");
  const [files, setFiles] = useState<{ image?: File; label?: File }>({});
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<Partial<Record<Stage, [number, number]>>>({});
  const [info, setInfo] = useState<Info | null>(null);
  const [grid, setGrid] = useState<Grid | null>(null);
  const [preview, setPreview] = useState<PreviewMsg | null>(null);
  const [done, setDone] = useState<Done | null>(null);
  const [opacity, setOpacity] = useState(0.55);
  const workerRef = useRef<Worker | null>(null);
  const imageCanvas = useRef<HTMLCanvasElement>(null);
  const maskCanvas = useRef<HTMLCanvasElement>(null);
  const gridRef = useRef<Grid | null>(null);

  useEffect(() => () => workerRef.current?.terminate(), []);

  useEffect(() => {
    const c = imageCanvas.current;
    if (!c || !preview) return;
    c.width = preview.width;
    c.height = preview.height;
    c.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(preview.rgba), preview.width, preview.height), 0, 0);
  }, [preview]);

  function paintScores(start: number, scores: Float32Array) {
    const g = gridRef.current;
    const c = maskCanvas.current;
    if (!g || !c) return;
    const ctx = c.getContext("2d")!;
    const n = scores.length / 2;
    for (let i = 0; i < n; i++) {
      const t = start + i;
      const coral = scores[2 * i] > scores[2 * i + 1];
      ctx.fillStyle = coral ? `rgb(${CORAL.join(",")})` : "rgba(0,0,0,0)";
      ctx.clearRect(t % g.nx, Math.floor(t / g.nx), 1, 1);
      if (coral) ctx.fillRect(t % g.nx, Math.floor(t / g.nx), 1, 1);
    }
  }

  function paintMask(mask: Uint8Array) {
    const g = gridRef.current;
    const c = maskCanvas.current;
    if (!g || !c) return;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(g.nx, g.ny);
    mask.forEach((m, i) => {
      if (!m) return;
      img.data.set([...CORAL, 255], i * 4);
    });
    ctx.putImageData(img, 0, 0);
  }

  function start(source: Source) {
    workerRef.current?.terminate();
    setError(null);
    setProgress({});
    setInfo(null);
    setGrid(null);
    setPreview(null);
    setDone(null);
    gridRef.current = null;
    setRunning(true);
    const worker = new Worker(new URL("./pipeline.worker.ts", import.meta.url), { type: "module" });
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
        case "grid": {
          gridRef.current = m;
          setGrid(m);
          const c = maskCanvas.current;
          if (c) {
            c.width = m.nx;
            c.height = m.ny;
          }
          break;
        }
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
    start({ kind: "url", url: new URL(url, location.href).toString() });
  }

  function takeFiles(list: FileList | null) {
    if (!list) return;
    const all = Array.from(list);
    const image = all.find((f) => /\.(jp2|j2k|j2c)$/i.test(f.name));
    const label = all.find((f) => /\.lbl$/i.test(f.name));
    if (!image) {
      setError("Choose a .JP2 file (and optionally its .LBL label).");
      return;
    }
    setFiles({ image, label });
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
    const base = (files.image?.name ?? query).replace(/[^\w.-]+/g, "_").replace(/\.(jp2|j2k)$/i, "");
    a.download = `${base}_classifier_mask.png`;
    a.href = c.toDataURL("image/png");
    a.click();
  }

  const coverage = done && done.dataTiles ? (100 * done.coralTiles) / done.dataTiles : null;
  const overlayStyle =
    grid && preview
      ? {
          width: `${(100 * grid.nx * grid.size) / preview.imageWidth}%`,
          height: `${(100 * grid.ny * grid.size) / preview.imageHeight}%`,
          opacity,
        }
      : { opacity };

  return (
    <div className="app" onDragOver={(e) => e.preventDefault()} onDrop={(e: DragEvent) => { e.preventDefault(); takeFiles(e.dataTransfer.files); }}>
      <main className="viewer">
        {preview ? (
          <div className="stage" style={{ aspectRatio: `${preview.width} / ${preview.height}` }}>
            <canvas ref={imageCanvas} className="image" />
            <canvas ref={maskCanvas} className="mask" style={overlayStyle} />
          </div>
        ) : (
          <div className="empty">
            <p>{running ? "Working…" : "Enter a HiRISE observation or drop a RED .JP2 file here."}</p>
            <canvas ref={imageCanvas} hidden />
            <canvas ref={maskCanvas} hidden />
          </div>
        )}
      </main>
      <aside className="panel">
        <header>
          <h1>Brain coral classifier</h1>
          <p className="lede">
            MobileNetV3 on 128×128 tiles at 1 m/px, run in your browser. Only the packets for that resolution are
            fetched from the JPEG 2000 file.
          </p>
        </header>

        <form onSubmit={(e) => { e.preventDefault(); runUrl(); }} className="row">
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="ESP_016287_2205" aria-label="HiRISE observation id or URL" />
          <button type="submit" disabled={running}>Run</button>
        </form>
        <label className="file">
          <input type="file" accept=".jp2,.JP2,.j2k,.lbl,.LBL" multiple onChange={(e: ChangeEvent<HTMLInputElement>) => takeFiles(e.target.files)} disabled={running} />
          <span>…or open a local .JP2 (+ .LBL)</span>
        </label>

        <div className="options">
          <label>
            Map scale
            <select value={scale} onChange={(e) => setScale(e.target.value)}>
              <option value="auto">From label</option>
              <option value="0.25">0.25 m/px</option>
              <option value="0.5">0.5 m/px</option>
              <option value="1">1 m/px</option>
            </select>
          </label>
          <label>
            Backend
            <select value={backend} onChange={(e) => setBackend(e.target.value as Backend)}>
              <option value="wasm">WASM (CPU threads)</option>
              <option value="webgpu">WebGPU (falls back to WASM)</option>
            </select>
          </label>
        </div>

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
                  {done ? `${done.timings[key].toFixed(1)} s` : key === "download" && p ? `${mb(p[0])} / ${mb(p[1])}` : key === "classify" && p ? `${p[0]} / ${p[1]}` : ""}
                </span>
                <progress value={finished ? 1 : frac} max={1} />
              </li>
            );
          })}
        </ol>

        {info && (
          <dl className="facts">
            {info.title && <div className="wide"><dt>Target</dt><dd>{info.title}</dd></div>}
            <div><dt>Decoded size</dt><dd>{info.width ? `${info.width}×${info.height}` : "?"}</dd></div>
            <div><dt>Scale</dt><dd>{info.mapScale} m/px, drop {info.reduce}</dd></div>
            <div><dt>Fetched</dt><dd>{mb(info.fetchBytes)}{info.fileBytes ? ` of ${mb(info.fileBytes)}` : ""} in {info.ranges} ranges</dd></div>
            {info.latitude !== undefined && <div><dt>Lat, lon</dt><dd>{info.latitude.toFixed(2)}°, {info.longitude?.toFixed(2)}°E</dd></div>}
            {grid && <div><dt>Backend</dt><dd>{grid.backend}</dd></div>}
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
          Mask: one pixel per 128 m tile, isolated tiles removed, same as <code>eval_classifier.py</code>.
          Model: <code>mobilenet_128_spatial_2_1</code> exported to ONNX.
        </footer>
      </aside>
    </div>
  );
}
