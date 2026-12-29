import { useEffect, useMemo, useRef, useState } from "react";
import { cropWindow, greyFromRgba, gridFromInt16mm, type Grid, largestWindow, parseHeightGrid, parsePixel, WINDOW_SIZES } from "../cells/input";
import { type Measurement, measureWavelength, type ReliefResult, ringRelief } from "../cells/measure";
import { scale } from "../story/data";

const BASE = import.meta.env.BASE_URL;
const REPO_DOC = "https://github.com/pearsonkyle/Mars-Brain-Coral-Network/blob/main/docs/CELLSIZE.md";

interface ImageRow {
  id: string;
  lat: number;
  lon: number;
  region: string;
  wavelength_m: number;
  q25: number;
  q75: number;
  windows: number;
  elev_m: number | null;
  ci_0_1: number | null;
  slope_deg_2km: number | null;
  pixel_m: number;
  incidence_deg: number | null;
}
interface Corr { label: string; rho: number; p: number; n: number }
interface Ci { median: number; lo: number; hi: number; n: number }
interface ControlSet { images: number; windows: number; ring_fraction: number; peak_ratio_median: number; window_wavelength_median: number; window_wavelength_p10: number; window_wavelength_p90: number; image_median: Ci }
interface DtmSite { site: string; lat: number; lon: number; n_inside: number; n_outside: number; dtm_wavelength_m: number; image_wavelength_1m_m: number; relief_m: number; relief_outside_m: number; aspect: number }
interface CellData {
  images: ImageRow[];
  summary: {
    images: { measured: number };
    regions: Record<string, Ci>;
    wavelength_images: Ci & { p10: number; p90: number };
    spearman: Record<string, Corr>;
    holm: Record<string, number>;
    hand_check: { n_rated: number; wavelength_m: { median_ratio: number; scatter_pct: number } };
    controls: { inside: ControlSet; outside: ControlSet; rejected: ControlSet; paired_inside_over_outside: { images: number; median_ratio: number; longer_inside: number } } | null;
    dtm: {
      sites: number;
      windows_inside: number;
      dtm_wavelength_m: { median: number; p10: number; p90: number };
      relief_m: { median: number; p10: number; p90: number };
      aspect_relief_over_wavelength: { median: number; p10: number; p90: number };
      relief_vs_wavelength_spearman_windows: number;
      relief_inside_over_outside: { geo_mean: number; higher_inside: number };
      image_1m_over_dtm_wavelength: { median_ratio: number; scatter_pct: number };
      per_site: DtmSite[];
      dtm_anisotropy?: { median: number; p10: number; p90: number };
    } | null;
    heave: {
      layer_m_for_measured: { median: number; p10: number; p90: number };
      wavelength_over_layer: [number, number];
      climate_thaw_m: [number, number];
      crack_ice_table_m: [number, number];
      rows: { quantity: string; model: [number, number]; measured: number | null; verdict: string }[];
    } | null;
  };
}
interface Examples {
  images: { file: string; scene: string; pixel_m: number; survey_wavelength_m: number; lat: number; lon: number }[];
  dtms: { file: string; scene: string; n: number; pixel_m: number; survey_wavelength_m: number; survey_relief_m: number }[];
}

const REGION_COLOR: Record<string, string> = {
  "Deuteronilus–Protonilus–Nilosyrtis Mensae": "#2ee6a8",
  "Arcadia (160–240°E)": "#e0703a",
  "Utopia and Elysium (80–160°E)": "#7aa8ff",
  "Other northern": "#c9a8ff",
  "Southern hemisphere": "#ffd166",
};
const X_KEYS = ["ci_0_1", "elev_m", "lat", "slope_deg_2km", "pixel_m"] as const;
type XKey = (typeof X_KEYS)[number];
const X_LABEL: Record<XKey, string> = {
  ci_0_1: "SWIM ice consistency, 0–1 m",
  elev_m: "MOLA elevation (m)",
  lat: "Latitude (°)",
  slope_deg_2km: "MOLA slope at 2 km (°)",
  pixel_m: "Image pixel scale (m)",
};

const fmtP = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));
const W = 760;
const H = 340;
const M = { l: 52, r: 14, t: 16, b: 40 };

function Scatter({ rows, x, pick, on }: { rows: ImageRow[]; x: XKey; pick: (id: string) => void; on: string | null }) {
  const pts = rows.filter((r) => r[x] !== null);
  const xs = pts.map((r) => r[x] as number);
  const pad = (Math.max(...xs) - Math.min(...xs)) * 0.04 || 0.1;
  const sx = scale(Math.min(...xs) - pad, Math.max(...xs) + pad, M.l, W - M.r);
  const sy = scale(Math.log(6), Math.log(40), H - M.b, M.t);
  const ticks = [8, 10, 15, 20, 30, 40];
  const xt = Array.from({ length: 6 }, (_, i) => Math.min(...xs) + ((Math.max(...xs) - Math.min(...xs)) * i) / 5);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Cell wavelength of each image against ${X_LABEL[x]}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={M.l} x2={W - M.r} y1={sy(Math.log(t))} y2={sy(Math.log(t))} stroke="rgba(255,255,255,0.08)" />
          <text x={M.l - 6} y={sy(Math.log(t)) + 3} fontSize={10} fill="#98a2ae" textAnchor="end">{t}</text>
        </g>
      ))}
      {xt.map((t) => (
        <text key={t} x={sx(t)} y={H - M.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{Math.abs(t) >= 100 ? t.toFixed(0) : t.toFixed(2)}</text>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 6} fontSize={11} fill="#98a2ae" textAnchor="middle">{X_LABEL[x]}</text>
      <text x={12} y={(M.t + H - M.b) / 2} fontSize={11} fill="#98a2ae" textAnchor="middle" transform={`rotate(-90 12 ${(M.t + H - M.b) / 2})`}>Cell wavelength (m)</text>
      {pts.map((r) => {
        const cx = sx(r[x] as number);
        const c = REGION_COLOR[r.region] ?? "#ccc";
        return (
          <g key={r.id} onClick={() => pick(r.id)} style={{ cursor: "pointer" }}>
            <line x1={cx} x2={cx} y1={sy(Math.log(r.q25))} y2={sy(Math.log(r.q75))} stroke={c} opacity={0.35} />
            <circle cx={cx} cy={sy(Math.log(r.wavelength_m))} r={r.id === on ? 6 : 3.6} fill={c} stroke={r.id === on ? "#fff" : "rgba(0,0,0,0.5)"}>
              <title>{`${r.id}: ${r.wavelength_m.toFixed(1)} m (windows ${r.q25.toFixed(1)}–${r.q75.toFixed(1)} m), ${r.lat.toFixed(1)}°, ${r.region}`}</title>
            </circle>
          </g>
        );
      })}
    </svg>
  );
}

function SpectrumChart({ m }: { m: Measurement }) {
  const { k, p } = m.spectrum;
  const fit = Array.from(m.fitIndex);
  const lam = fit.map((i) => 1 / k[i]);
  const lp = fit.map((i) => Math.log10(p[i]));
  const lb = Array.from(m.background, (v) => Math.log10(v));
  const lo = Math.min(...lp, ...lb);
  const hi = Math.max(...lp, ...lb);
  const sx = scale(Math.log10(Math.max(...lam)), Math.log10(Math.min(...lam)), M.l, W - M.r);
  const sy = scale(lo, hi, H - M.b, M.t);
  const path = (ys: number[]) => ys.map((y, j) => `${j ? "L" : "M"}${sx(Math.log10(lam[j])).toFixed(1)},${sy(y).toFixed(1)}`).join("");
  const r = m.result;
  const ticks = [1, 2, 5, 10, 20, 50, 100].filter((t) => t >= Math.min(...lam) && t <= Math.max(...lam));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Radially averaged power spectrum with the fitted background and the measured wavelength">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={sx(Math.log10(t))} x2={sx(Math.log10(t))} y1={M.t} y2={H - M.b} stroke="rgba(255,255,255,0.08)" />
          <text x={sx(Math.log10(t))} y={H - M.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{t}</text>
        </g>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 6} fontSize={11} fill="#98a2ae" textAnchor="middle">Wavelength (m)</text>
      <text x={12} y={(M.t + H - M.b) / 2} fontSize={11} fill="#98a2ae" textAnchor="middle" transform={`rotate(-90 12 ${(M.t + H - M.b) / 2})`}>Power (log10)</text>
      <path d={path(lb)} fill="none" stroke="#98a2ae" strokeDasharray="4 3" strokeWidth={1.5} />
      <path d={path(lp)} fill="none" stroke="#2ee6a8" strokeWidth={1.8} />
      {r.significant && (
        <line x1={sx(Math.log10(r.wavelengthM))} x2={sx(Math.log10(r.wavelengthM))} y1={M.t} y2={H - M.b} stroke="#e0703a" strokeWidth={2}>
          <title>{`Peak over the background: ${r.wavelengthM.toFixed(2)} m`}</title>
        </line>
      )}
      <text x={W - M.r} y={M.t + 10} fontSize={11} fill="#98a2ae" textAnchor="end">green: spectrum · dashed: power law + floor · orange: wavelength</text>
    </svg>
  );
}

function DtmChart({ sites }: { sites: DtmSite[] }) {
  const sx = scale(12, 26, M.l, W - M.r);
  const sy = scale(0, 2.6, H - M.b, M.t);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Relief of the cells against their wavelength at 11 HiRISE DTM sites, with the relief beside brain coral">
      {[0.5, 1, 1.5, 2, 2.5].map((t) => (
        <g key={t}>
          <line x1={M.l} x2={W - M.r} y1={sy(t)} y2={sy(t)} stroke="rgba(255,255,255,0.08)" />
          <text x={M.l - 6} y={sy(t) + 3} fontSize={10} fill="#98a2ae" textAnchor="end">{t}</text>
        </g>
      ))}
      {[14, 16, 18, 20, 22, 24].map((t) => (
        <text key={t} x={sx(t)} y={H - M.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{t}</text>
      ))}
      {[0.05, 0.1].map((a) => (
        <g key={a}>
          <line x1={sx(12)} x2={sx(26)} y1={sy(12 * a)} y2={sy(26 * a)} stroke="rgba(255,255,255,0.25)" strokeDasharray="3 4" />
          <text x={sx(26) - 4} y={sy(26 * a) - 4} fontSize={10} fill="#98a2ae" textAnchor="end">{`height ÷ spacing ${a}`}</text>
        </g>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 6} fontSize={11} fill="#98a2ae" textAnchor="middle">Cell wavelength in the DTM (m)</text>
      <text x={12} y={(M.t + H - M.b) / 2} fontSize={11} fill="#98a2ae" textAnchor="middle" transform={`rotate(-90 12 ${(M.t + H - M.b) / 2})`}>Relief, crest to trough (m)</text>
      {sites.map((s) => (
        <g key={s.site}>
          <line x1={sx(s.dtm_wavelength_m)} x2={sx(s.dtm_wavelength_m)} y1={sy(s.relief_outside_m)} y2={sy(s.relief_m)} stroke="rgba(255,255,255,0.2)" />
          <circle cx={sx(s.dtm_wavelength_m)} cy={sy(s.relief_outside_m)} r={3.5} fill="none" stroke="#98a2ae">
            <title>{`${s.site}: ground beside brain coral, ${s.relief_outside_m.toFixed(2)} m at the same wavelength`}</title>
          </circle>
          <circle cx={sx(s.dtm_wavelength_m)} cy={sy(s.relief_m)} r={5} fill="#2ee6a8" stroke="rgba(0,0,0,0.5)">
            <title>{`${s.site} (${s.lat.toFixed(1)}°N): ${s.dtm_wavelength_m.toFixed(1)} m cells, relief ${s.relief_m.toFixed(2)} m over ${s.n_inside} windows`}</title>
          </circle>
        </g>
      ))}
    </svg>
  );
}

function GridView({ g, win, n, onPick }: { g: Grid; win: { x0: number; y0: number }; n: number; onPick: (x: number, y: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = g.width;
    c.height = g.height;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    let lo = Infinity, hi = -Infinity;
    for (const v of g.values) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const im = ctx.createImageData(g.width, g.height);
    for (let i = 0; i < g.values.length; i++) {
      const v = hi > lo ? ((g.values[i] - lo) / (hi - lo)) * 255 : 128;
      im.data.set([v, v, v, 255], 4 * i);
    }
    ctx.putImageData(im, 0, 0);
    ctx.strokeStyle = "#e0703a";
    ctx.lineWidth = Math.max(2, g.width / 300);
    ctx.strokeRect(win.x0, win.y0, n, n);
  }, [g, win, n]);
  return (
    <canvas
      ref={ref}
      style={{ width: "100%", maxWidth: 512, borderRadius: 8, cursor: "crosshair", display: "block" }}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onPick(((e.clientX - r.left) / r.width) * g.width, ((e.clientY - r.top) / r.height) * g.height);
      }}
      aria-label="The input; click to move the measured window"
    />
  );
}

async function imageGrid(blob: Blob): Promise<Grid> {
  const bmp = await createImageBitmap(blob);
  const side = Math.min(bmp.width, bmp.height, 4096);
  const scaleBy = Math.min(1, 4096 / Math.max(bmp.width, bmp.height));
  const w = Math.round(bmp.width * scaleBy);
  const h = Math.round(bmp.height * scaleBy);
  if (side < 64) throw new Error("The image must be at least 64 pixels on each side.");
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  if (!ctx) throw new Error("This browser cannot read the image.");
  ctx.drawImage(bmp, 0, 0, w, h);
  return greyFromRgba(ctx.getImageData(0, 0, w, h).data, w, h);
}

function Measure({ examples }: { examples: Examples }) {
  const [g, setG] = useState<Grid | null>(null);
  const [kind, setKind] = useState<"image" | "heights">("image");
  const [label, setLabel] = useState("");
  const [pixelText, setPixelText] = useState("0.5");
  const [n, setN] = useState(512);
  const [centre, setCentre] = useState<[number, number]>([0, 0]);
  const [lamMin, setLamMin] = useState(2);
  const [error, setError] = useState<string | null>(null);
  const [survey, setSurvey] = useState<string | null>(null);

  const load = (grid: Grid, k: "image" | "heights", px: number, name: string, note: string | null) => {
    setG(grid);
    setKind(k);
    setPixelText(String(Number(px.toFixed(4))));
    setLabel(name);
    setSurvey(note);
    setN(largestWindow(grid));
    setCentre([grid.width / 2, grid.height / 2]);
    setLamMin(k === "heights" ? 4 : 2);
    setError(largestWindow(grid) ? null : "The input must be at least 128 pixels on each side.");
  };
  const loadExample = async (i: number) => {
    try {
      if (i < examples.images.length) {
        const e = examples.images[i];
        const blob = await fetch(`${BASE}data/cellsize/${e.file}`).then((r) => r.blob());
        load(await imageGrid(blob), "image", e.pixel_m, `${e.scene} (HiRISE, 0.5 m)`, `The survey measured ${e.survey_wavelength_m.toFixed(1)} m on this window at its full 0.25 m.`);
      } else {
        const e = examples.dtms[i - examples.images.length];
        const buf = await fetch(`${BASE}data/cellsize/${e.file}`).then((r) => r.arrayBuffer());
        load(gridFromInt16mm(buf, e.n), "heights", e.pixel_m, `${e.scene} DTM (1 m posts)`, `The DTM survey measured ${e.survey_wavelength_m.toFixed(1)} m and ${e.survey_relief_m.toFixed(2)} m relief here.`);
      }
    } catch (err) {
      setError(`Could not load the example (${(err as Error).message}).`);
    }
  };
  const onFile = async (f: File) => {
    try {
      if (f.size > 64e6) throw new Error("Files up to 64 MB.");
      if (/\.(csv|txt|tsv|asc)$/i.test(f.name)) {
        const grid = parseHeightGrid(await f.text(), -32768);
        if (typeof grid === "string") throw new Error(grid);
        load(grid, "heights", 1, f.name, null);
      } else {
        load(await imageGrid(f), "image", 0.25, f.name, null);
      }
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const px = parsePixel(pixelText);
  const out = useMemo((): { m: Measurement; relief: ReliefResult | null; win: { x0: number; y0: number } } | string | null => {
    if (!g || !n) return null;
    if (typeof px === "string") return px;
    try {
      const win = cropWindow(g, n, centre[0], centre[1]);
      const m = measureWavelength(win.values, n, px, { lamMin, lamMax: Math.min(40, (n * px) / 3) });
      const lam = m.result.wavelengthM;
      const relief = kind === "heights" && Number.isFinite(lam) && lam <= (n * px) / 3 && lam >= 4 * px ? ringRelief(win.values, n, px, lam) : null;
      return { m, relief, win };
    } catch (err) {
      return (err as Error).message;
    }
  }, [g, n, px, centre, lamMin, kind]);

  return (
    <>
      <div className="seg" role="group" aria-label="Examples">
        {examples.images.map((e, i) => (
          <button key={e.file} className="button secondary" onClick={() => loadExample(i)}>{`${e.scene} · ${e.survey_wavelength_m.toFixed(0)} m`}</button>
        ))}
        {examples.dtms.map((e, i) => (
          <button key={e.file} className="button secondary" onClick={() => loadExample(examples.images.length + i)}>{`${e.scene} DTM · ${e.survey_relief_m.toFixed(1)} m relief`}</button>
        ))}
      </div>
      <p className="muted">
        Or your own: an image (PNG, JPEG) of ground seen from above, or a grid of heights in metres as CSV or text (one row per line, rows
        running south, no gaps; −32768 counts as a gap). Nothing leaves your browser.
      </p>
      <input type="file" accept="image/png,image/jpeg,.csv,.txt,.tsv,.asc" onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      {error && <p className="error">{error}</p>}
      {g && (
        <>
          <div className="estimate-controls">
            <label className="slider">
              Pixel scale (m)
              <input type="number" inputMode="decimal" step="0.05" value={pixelText} onChange={(e) => setPixelText(e.target.value)} style={{ fontSize: 16 }} />
            </label>
            <label className="slider">
              Window
              <select value={n} onChange={(e) => setN(Number(e.target.value))}>
                {WINDOW_SIZES.filter((s) => s <= g.width && s <= g.height).map((s) => (
                  <option key={s} value={s}>{`${s} px${typeof px === "number" ? ` (${(s * px).toFixed(0)} m)` : ""}`}</option>
                ))}
              </select>
            </label>
            <label className="slider">
              Shortest wavelength searched (m)
              <select value={lamMin} onChange={(e) => setLamMin(Number(e.target.value))}>
                {[2, 3, 4, 6].map((v) => <option key={v} value={v}>{v === 4 ? "4 (as for DTMs)" : v === 2 ? "2 (as for images)" : v}</option>)}
              </select>
            </label>
          </div>
          <p className="muted">{label}{survey ? `. ${survey}` : ""} Click the picture to move the window.</p>
          {out && typeof out !== "string" && <GridView g={g} win={out.win} n={n} onPick={(x, y) => setCentre([x, y])} />}
          {typeof out === "string" && <p className="error">{out}</p>}
          {out && typeof out !== "string" && (
            <>
              <dl className="stats">
                <div><dt>Wavelength</dt><dd>{out.m.result.significant ? `${out.m.result.wavelengthM.toFixed(1)} m` : "no ring"}</dd></div>
                <div><dt>Peak over background</dt><dd>{`${out.m.result.peakRatio.toFixed(1)}× · ${out.m.result.significance.toFixed(1)}σ`}</dd></div>
                <div><dt>Anisotropy · direction</dt><dd style={{ fontSize: 15 }}>{`${out.m.result.anisotropy.toFixed(2)} · ${out.m.result.orientationDeg.toFixed(0)}° from N`}</dd></div>
                {out.relief && <div><dt>Relief (crest to trough)</dt><dd>{`${out.relief.reliefM.toFixed(2)} m`}</dd></div>}
                {out.relief && <div><dt>Height ÷ spacing</dt><dd>{(out.relief.reliefM / out.m.result.wavelengthM).toFixed(3)}</dd></div>}
              </dl>
              <figure className="chart wide">
                <figcaption>The window's radially averaged power spectrum. A ring counts when it stands 2× and 6σ above the background.</figcaption>
                <SpectrumChart m={out.m} />
              </figure>
              <p className="muted">
                The same measurement in Python: <code>brainterrain.cells.measure_wavelength(window, {typeof px === "number" ? px : "pixel_m"}, lam_min={lamMin})</code>
                {kind === "heights" && <>, then <code>ring_relief(window, pixel_m, wavelength)</code></>}. The two codes agree to a millionth on
                the test windows (<code>site/src/cells/measure.test.ts</code>). An image under oblique light reads the slope of the relief,
                which shortens a broad ring by a few percent; heights do not.
              </p>
            </>
          )}
        </>
      )}
    </>
  );
}

export function CellsPage() {
  const [d, setD] = useState<CellData | null>(null);
  const [ex, setEx] = useState<Examples | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [x, setX] = useState<XKey>("ci_0_1");
  const [on, setOn] = useState<string | null>(null);
  useEffect(() => {
    const get = (u: string) => fetch(`${BASE}${u}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${u}: HTTP ${r.status}`))));
    Promise.all([get("data/cellsize.json"), get("data/cellsize/examples.json")])
      .then(([a, b]) => { setD(a); setEx(b); })
      .catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="message">Could not load the cell sizes ({error}).</div>;
  if (!d || !ex) return <div className="message">Loading…</div>;
  const s = d.summary;
  const w = s.wavelength_images;
  const corr = s.spearman[x];
  const holm = s.holm[x];
  const pickRow = d.images.find((r) => r.id === on);
  const c = s.controls;
  const t = s.dtm;
  return (
    <article className="about story estimate">
      <h1>Cell size</h1>
      <p className="lede">
        How far apart brain coral's ridges are, measured on {s.images.measured} HiRISE images by the ring in each
        window's 2D Fourier spectrum, and how tall they are, from {t?.sites ?? 0} HiRISE elevation models. Every number here comes from
        files in the repository; the last section runs the same measurement on any image you give it.
      </p>
      <dl className="stats">
        <div><dt>Median cell wavelength</dt><dd>{`${w.median.toFixed(1)} m`}</dd></div>
        <div><dt>95% interval · images 10–90%</dt><dd style={{ fontSize: 15 }}>{`${w.lo.toFixed(1)}–${w.hi.toFixed(1)} m · ${w.p10.toFixed(1)}–${w.p90.toFixed(1)} m`}</dd></div>
        <div><dt>Against hand counts</dt><dd style={{ fontSize: 15 }}>{`${s.hand_check.wavelength_m.median_ratio.toFixed(2)}× (±${s.hand_check.wavelength_m.scatter_pct.toFixed(0)}%, ${s.hand_check.n_rated} windows)`}</dd></div>
      </dl>

      <h2>What goes with it</h2>
      <div className="seg" role="tablist" aria-label="Compare with">
        {X_KEYS.map((k) => (
          <button key={k} role="tab" aria-selected={k === x} className={k === x ? "button" : "button secondary"} onClick={() => setX(k)}>{X_LABEL[k].replace(/ \(.*\)/, "")}</button>
        ))}
      </div>
      <figure className="chart wide">
        <figcaption>
          One dot per image (median of its windows; the bar spans its middle half), coloured by region:{" "}
          {Object.entries(REGION_COLOR).map(([r, col]) => (
            <span key={r} style={{ whiteSpace: "nowrap", marginRight: 10 }}><span className="swatch" style={{ background: col }} /> {r}</span>
          ))}
        </figcaption>
        <Scatter rows={d.images} x={x} pick={setOn} on={on} />
      </figure>
      <p>
        {corr ? `Spearman ρ = ${corr.rho.toFixed(2)} over ${corr.n} images (p ${fmtP(corr.p)}${holm !== undefined ? `, ${fmtP(holm)} after Holm's correction for ${Object.keys(s.holm).length} tests` : ""}).` : ""}{" "}
        {pickRow && <a href={`#/analyze/classify?id=${pickRow.id}`}>{`Open ${pickRow.id} in the classifier`}</a>}
      </p>
      <p className="muted">
        Latitude does not order the cells (every latitude test fails after correction). Finer cells go with ice that SWIM maps within a metre
        of the surface and with lower ground, Arcadia above all ({s.regions["Arcadia (160–240°E)"]?.median.toFixed(1)} m against the
        Mensae's {s.regions["Deuteronilus–Protonilus–Nilosyrtis Mensae"]?.median.toFixed(1)} m). SWIM counts mapped landforms, brain
        coral among them, so that correlation is partly circular. Pixel scale correlates too, but re-measuring 0.25 m windows at 0.5 m changes
        nothing: 0.5 m images were taken in other places.
      </p>

      {c && (
        <>
          <h2>Is the 20 m scale brain coral's own?</h2>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Ground</th><th>Images</th><th>Windows</th><th>With a ring</th><th>Peak over background</th><th>Median (10–90%)</th></tr></thead>
              <tbody>
                {([["Inside brain coral", c.inside], ["Clear ground within 1 km", c.outside], ["Look-alikes rejected by eye", c.rejected]] as const).map(([name, r]) => (
                  <tr key={name}>
                    <td>{name}</td><td className="num">{r.images}</td><td className="num">{r.windows}</td>
                    <td className="num">{`${(100 * r.ring_fraction).toFixed(0)}%`}</td><td className="num">{`${r.peak_ratio_median.toFixed(0)}×`}</td>
                    <td className="num">{`${r.window_wavelength_median.toFixed(1)} m (${r.window_wavelength_p10.toFixed(1)}–${r.window_wavelength_p90.toFixed(1)})`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted">
            Almost every window has some ring, so a ring alone proves nothing. Brain coral's is 3–4× stronger and {c.paired_inside_over_outside.median_ratio.toFixed(1)}× longer
            than the ground beside it (longer in {c.paired_inside_over_outside.longer_inside} of {c.paired_inside_over_outside.images} images).
            Ground that people judged not to be brain coral shares the 20 m scale: the number describes the texture, not the identification.
          </p>
        </>
      )}

      {t && (
        <>
          <h2>How tall the cells are</h2>
          <figure className="chart wide">
            <figcaption>
              Filled: relief of the cells in HiRISE DTMs (1 m posts), band-passed within a factor 2 of each window's wavelength; open: the
              ground beside brain coral at the same wavelength. Dashed: height ÷ spacing of 0.05 and 0.1.
            </figcaption>
            <DtmChart sites={t.per_site} />
          </figure>
          <dl className="stats">
            <div><dt>Relief, crest to trough</dt><dd style={{ fontSize: 15 }}>{`${t.relief_m.median.toFixed(2)} m (${t.relief_m.p10.toFixed(1)}–${t.relief_m.p90.toFixed(1)})`}</dd></div>
            <div><dt>Height ÷ spacing</dt><dd style={{ fontSize: 15 }}>{`${t.aspect_relief_over_wavelength.median.toFixed(3)} (${t.aspect_relief_over_wavelength.p10.toFixed(3)}–${t.aspect_relief_over_wavelength.p90.toFixed(3)})`}</dd></div>
            <div><dt>Over the ground beside (geometric mean)</dt><dd style={{ fontSize: 15 }}>{`${t.relief_inside_over_outside.geo_mean.toFixed(1)}× (${t.relief_inside_over_outside.higher_inside} of ${t.sites} sites)`}</dd></div>
          </dl>
          <p className="muted">
            Wider cells are taller (ρ = {t.relief_vs_wavelength_spearman_windows.toFixed(2)} over {t.windows_inside} windows), so the shape holds
            while the size changes. The DTM's wavelength agrees with the image binned to 1 m ({t.image_1m_over_dtm_wavelength.median_ratio.toFixed(2)}×,
            ±{t.image_1m_over_dtm_wavelength.scatter_pct.toFixed(0)}%), but DTMs smooth below about 3 m and read fine cells long: at four sites the
            image sees 10–13 m cells that the DTM puts at 15–20 m.
          </p>
        </>
      )}

      {s.heave && (
        <>
          <h2>Against the frost heave model</h2>
          <p>
            Measured with the same estimator on the <a href="#/analyze/heave">frost heave model</a>'s stone fields, the model's cells are{" "}
            {s.heave.wavelength_over_layer[0].toFixed(1)}–{s.heave.wavelength_over_layer[1].toFixed(1)} times as wide as its freezing layer, so
            20 m cells need ground that freezes and thaws {s.heave.layer_m_for_measured.median.toFixed(0)} m deep (
            {s.heave.layer_m_for_measured.p10.toFixed(0)}–{s.heave.layer_m_for_measured.p90.toFixed(0)} m across the images). Our climate model
            thaws {(s.heave.climate_thaw_m[0] * 100).toFixed(0)}–{(s.heave.climate_thaw_m[1] * 100).toFixed(0)} cm at 40°N; cracking needs an
            ice table {(s.heave.crack_ice_table_m[0] * 100).toFixed(0)}–{(s.heave.crack_ice_table_m[1] * 100).toFixed(0)} cm down.
          </p>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Quantity</th><th>Model</th><th>Brain coral</th><th></th></tr></thead>
              <tbody>
                {s.heave.rows.map((r) => (
                  <tr key={r.quantity}>
                    <td>{r.quantity}</td>
                    <td className="num">{r.model[0] === r.model[1] ? r.model[0] : `${r.model[0]}–${r.model[1]}`}</td>
                    <td className="num">{r.measured ?? "–"}</td>
                    <td>{r.verdict}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="muted">
            Finer cells over shallower ice is what the model gives if an ice table caps its layer, but cracks over ice predict the same
            sign, so that correlation does not choose between them. The scale and the flat relief do. The model's relief is Kessler et
            al.'s (2001) 0.3 m per metre of layer, not simulated.
          </p>
        </>
      )}

      <h2>Measure it yourself</h2>
      <Measure examples={ex} />
      <p className="muted">
        Method, checks and what is not validated: <a href={REPO_DOC}>docs/CELLSIZE.md</a>. The survey itself (933 windows streamed from HiRISE
        JPEG 2000 files) runs with <code>python cellsize/survey.py</code> and <code>python cellsize/analyze.py</code>; the DTMs with{" "}
        <code>python cellsize/dtm.py</code>.
      </p>
    </article>
  );
}
