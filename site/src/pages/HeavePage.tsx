import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { siteAt, surveySummary, type MarsInputs } from "../heave/mars";
import { measure, ridgeTroughRatio, type PatternMetrics } from "../heave/metrics";
import { KW2003, createState, step, type HeaveParams, type HeaveState } from "../heave/model";
import { paint } from "../heave/render";
import { BODIES, activeLayerForSpacing, clapeyronSlope, heaveNeeded, scales, skinDepth } from "../heave/scales";

const GRID = 192;
/** Ridge-to-ridge distance of brain terrain profiles (Meyer et al. 2022, LPSC 1737). */
const BRAIN_SPACING_M = 12.3;

interface Controls {
  body: string;
  fill: number;
  csq: number;
  ksq: number;
  hMax: number;
  slopeDeg: number;
  slopeDir: number;
  activeLayerM: number;
  heaveM: number;
  lat: number;
  obliquity: number;
  seed: number;
}

const PRESETS: { name: string; hint: string; set: Partial<Controls> }[] = [
  { name: "Stone islands", hint: "few stones, flat ground", set: { fill: 0.2, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Labyrinth", hint: "half stones", set: { fill: 0.5, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Sorted circles", hint: "mostly stones", set: { fill: 0.75, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Stripes", hint: "few stones, 20° slope", set: { fill: 0.1, csq: 0, ksq: 2, hMax: 20, slopeDeg: 20 } },
  { name: "Polygon net", hint: "stones held in their domains", set: { fill: 0.2, csq: 1, ksq: 3, hMax: 10, slopeDeg: 0 } },
];

const START: Controls = { body: "mars", ...PRESETS[4].set, slopeDir: 0, activeLayerM: 0.05, heaveM: 1e-6, lat: 40, obliquity: 35, seed: 1 } as Controls;

function paramsOf(c: Controls): HeaveParams {
  const g = Math.tan((c.slopeDeg * Math.PI) / 180);
  const a = (c.slopeDir * Math.PI) / 180;
  return { ...KW2003, nx: GRID, ny: GRID, fill: c.fill, csq: c.csq, ksq: c.ksq, hMax: c.hMax, slopeX: g * Math.cos(a), slopeY: g * Math.sin(a), seed: c.seed };
}

/** 12300 -> "12 km", 0.034 -> "3.4 cm". */
export function formatLength(m: number): string {
  if (!Number.isFinite(m)) return "none";
  const a = Math.abs(m);
  const sig = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2));
  if (a >= 1000) return `${sig(m / 1000)} km`;
  if (a >= 1) return `${sig(m)} m`;
  if (a >= 0.01) return `${sig(m * 100)} cm`;
  if (a >= 1e-3) return `${sig(m * 1e3)} mm`;
  if (a >= 1e-6) return `${sig(m * 1e6)} µm`;
  return `${sig(m * 1e9)} nm`;
}

export function formatCount(n: number): string {
  if (!Number.isFinite(n)) return "none";
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} billion`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} million`;
  if (n >= 1e4) return `${Math.round(n / 1e3)} thousand`;
  return Math.round(n).toLocaleString("en-US");
}

function Slider(props: { label: string; value: number; min: number; max: number; step: number; show: string; onChange: (v: number) => void }) {
  return (
    <label className="slider">
      <span>
        {props.label} <b className="num">{props.show}</b>
      </span>
      <input type="range" min={props.min} max={props.max} step={props.step} value={props.value} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

export function HeavePage() {
  const [c, setC] = useState<Controls>(START);
  const [running, setRunning] = useState(true);
  const [inputs, setInputs] = useState<MarsInputs | null>(null);
  const [failed, setFailed] = useState(false);
  const [stats, setStats] = useState<{ m: PatternMetrics; cycle: number; ratio: number; visible0: number } | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const sim = useRef<{ state: HeaveState; visible0: number; scratch: { z: Float32Array; tmp: Float32Array }; image: ImageData | null } | null>(null);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/heave/mars_inputs.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: MarsInputs) => setInputs(d))
      .catch(() => setFailed(true));
  }, []);

  const survey = useMemo(() => (inputs ? surveySummary(inputs.survey) : null), [inputs]);
  const tail = survey?.tailShare ?? 0.1;

  // A new run whenever something that shapes the pattern changes.
  const key = [c.fill, c.csq, c.ksq, c.hMax, c.slopeDeg, c.slopeDir, c.seed].join(",");
  const reset = useCallback(() => {
    const state = createState(paramsOf(c));
    const n = GRID * GRID;
    sim.current = { state, visible0: measure(state).visible, scratch: { z: new Float32Array(n), tmp: new Float32Array(n) }, image: null };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  useEffect(reset, [reset]);

  useEffect(() => {
    let frame = 0;
    let last = 0;
    const draw = () => {
      const s = sim.current;
      const cv = canvas.current;
      if (!s || !cv) return;
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      if (!s.image) s.image = ctx.createImageData(GRID, GRID);
      paint(s.state, s.image.data, s.scratch);
      ctx.putImageData(s.image, 0, 0);
    };
    const tick = (now: number) => {
      const s = sim.current;
      if (s) {
        if (running) {
          const t0 = performance.now();
          do step(s.state);
          while (performance.now() - t0 < 14);
        }
        draw();
        if (now - last > 400) {
          last = now;
          const { nx, ny } = s.state.params;
          setStats({ m: measure(s.state), cycle: s.state.cycle, ratio: ridgeTroughRatio(s.state.count, nx, ny, 2, tail), visible0: s.visible0 });
        }
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [running, tail]);

  const body = BODIES[c.body];
  const sc = scales({ activeLayerM: c.activeLayerM, heaveM: c.heaveM });
  const mars = inputs && c.body === "mars" ? siteAt(inputs, c.lat, c.obliquity) : null;
  const set = (patch: Partial<Controls>) => setC((old) => ({ ...old, ...patch }));
  const spacingM = stats && Number.isFinite(stats.m.spacing) ? stats.m.spacing * sc.cellM : null;
  const usedCycles = (stats?.cycle ?? 0) * sc.cyclesPerStep;
  const sortedAt = 300;
  const needLayer = stats && Number.isFinite(stats.m.spacing) ? activeLayerForSpacing(BRAIN_SPACING_M, stats.m.spacing) : null;

  return (
    <div className="classify-page heave-page">
      <div className="viewer heave-view">
        <div className="heave-frame">
          <canvas ref={canvas} width={GRID} height={GRID} className="heave-canvas" aria-label="Simulated ground seen from above: stones light, soil dark" />
          <div className="heave-scale">
            <span />
            {formatLength(sc.cellM * GRID * 0.25)}
          </div>
        </div>
      </div>
      <aside className="panel">
        <div>
          <h1>Frost heave sorting</h1>
          <p className="lede">
            Stones and soil sorted by freeze-thaw cycles, after Kessler &amp; Werner (2003). Light is stone, brown is soil. The
            whole view is {formatLength(sc.cellM * GRID)} across.
          </p>
        </div>

        <div className="heave-buttons">
          {PRESETS.map((p) => (
            <button key={p.name} className="button secondary" title={p.hint} onClick={() => set({ ...p.set, seed: c.seed + 1 })}>
              {p.name}
            </button>
          ))}
        </div>
        <div className="row">
          <button onClick={() => setRunning((r) => !r)}>{running ? "Pause" : "Run"}</button>
          <button className="button secondary" onClick={() => set({ seed: c.seed + 1 })}>
            Start again
          </button>
        </div>

        <dl className="stats">
          <div>
            <dt>Pattern</dt>
            <dd className="heave-word">{stats?.m.pattern ?? "…"}</dd>
          </div>
          <div>
            <dt>Spacing</dt>
            <dd>{spacingM === null ? "…" : formatLength(spacingM)}</dd>
          </div>
          <div>
            <dt>Cycles so far</dt>
            <dd>{formatCount(usedCycles)}</dd>
          </div>
        </dl>

        <section className="options">
          <h2>Ground</h2>
          <Slider label="Stones, share of the layer" value={c.fill} min={0.05} max={0.85} step={0.05} show={`${Math.round(c.fill * 100)}%`} onChange={(v) => set({ fill: v })} />
          <Slider label="Stones held in their domains" value={c.csq} min={0} max={1} step={0.1} show={c.csq.toFixed(1)} onChange={(v) => set({ csq: v })} />
          <Slider label="Slope" value={c.slopeDeg} min={0} max={30} step={1} show={`${c.slopeDeg}°`} onChange={(v) => set({ slopeDeg: v })} />
          <Slider label="Downhill direction" value={c.slopeDir} min={0} max={350} step={10} show={`${c.slopeDir}°`} onChange={(v) => set({ slopeDir: v })} />
        </section>

        <section className="options">
          <h2>World</h2>
          <label className="slider">
            <span>Body</span>
            <select value={c.body} onChange={(e) => set({ body: e.target.value, ...(e.target.value === "earth" ? { activeLayerM: 1, heaveM: 0.01 } : {}) })}>
              {Object.values(BODIES).map((b) => (
                <option key={b.id} value={b.id}>
                  {b.name}
                  {b.status === "placeholder" ? " (placeholder)" : ""}
                </option>
              ))}
            </select>
          </label>
          <p className={body.status === "placeholder" ? "warn heave-note" : "muted heave-note"}>{body.note}</p>
          <Slider
            label="Layer that freezes and thaws"
            value={Math.log10(c.activeLayerM)}
            min={-2}
            max={1.3}
            step={0.01}
            show={formatLength(c.activeLayerM)}
            onChange={(v) => set({ activeLayerM: 10 ** v })}
          />
          <Slider label="Heave per cycle" value={Math.log10(c.heaveM)} min={-8} max={-1.3} step={0.05} show={formatLength(c.heaveM)} onChange={(v) => set({ heaveM: 10 ** v })} />
          <dl className="facts">
            <div>
              <dt>Lens pressure</dt>
              <dd className="num">{(clapeyronSlope(body.volatile) / 1e6).toFixed(2)} MPa per K ({body.volatile.name})</dd>
            </div>
            <div>
              <dt>Yearly wave reaches</dt>
              <dd className="num">{formatLength(skinDepth(body.diffusivity, body.yearS))}</dd>
            </div>
          </dl>
        </section>

        {c.body === "mars" && (
          <section className="options">
            <h2>Mars site</h2>
            {failed && <p className="error">The climate and survey tables did not load.</p>}
            <Slider label="Latitude" value={c.lat} min={-70} max={70} step={1} show={`${c.lat}°`} onChange={(v) => set({ lat: v })} />
            <Slider label="Obliquity" value={c.obliquity} min={15} max={45} step={2.5} show={`${mars?.obliquity ?? c.obliquity}°`} onChange={(v) => set({ obliquity: v })} />
            {mars && (
              <>
                <dl className="facts">
                  <div>
                    <dt>250 K reaches</dt>
                    <dd className="num">{mars.thawDepthM === null ? "no data" : formatLength(mars.thawDepthM)}</dd>
                  </div>
                  <div>
                    <dt>Ice table</dt>
                    <dd className="num">{mars.iceTableM === null ? "no stable ice" : formatLength(mars.iceTableM)}</dd>
                  </div>
                  <div>
                    <dt>Cycles, last 20 Myr</dt>
                    <dd className="num">{formatCount(mars.cycles20Myr)}</dd>
                  </div>
                  <div>
                    <dt>Cycles, last 5 Myr</dt>
                    <dd className="num">{formatCount(mars.cycles5Myr)}</dd>
                  </div>
                </dl>
                <div className="row">
                  <button className="button secondary" disabled={mars.thawDepthM === null} onClick={() => mars.thawDepthM !== null && set({ activeLayerM: Math.max(0.01, mars.thawDepthM) })}>
                    Use this thaw depth
                  </button>
                  <button className="button secondary" disabled={needLayer === null} onClick={() => needLayer !== null && set({ activeLayerM: Math.min(20, needLayer) })}>
                    Fit {BRAIN_SPACING_M} m ridges
                  </button>
                </div>
                <p className="muted heave-note">
                  Sorting this pattern takes about {formatCount(sortedAt * sc.cyclesPerStep)} cycles at {formatLength(c.heaveM)} of heave.{" "}
                  {mars.cycles20Myr > 0
                    ? `To finish within the cycles of the last 20 Myr here, each cycle must heave ${formatLength(heaveNeeded(c.activeLayerM, sortedAt, mars.cycles20Myr))}.`
                    : "The climate model gives no freeze-thaw of shallow ice at this latitude."}
                </p>
              </>
            )}
          </section>
        )}

        {survey && stats && (
          <section className="options">
            <h2>Against the rock survey</h2>
            <dl className="facts">
              <div>
                <dt>Ridge ÷ trough, model</dt>
                <dd className="num">{Number.isFinite(stats.ratio) ? stats.ratio.toFixed(2) : "troughs empty"}</dd>
              </div>
              <div>
                <dt>Ridge ÷ trough, survey</dt>
                <dd className="num">
                  {survey.ridgeTroughBrainCoral.toFixed(2)} in brain coral, {survey.ridgeTroughOutside.toFixed(2)} outside
                </dd>
              </div>
              <div>
                <dt>Stones in view, model</dt>
                <dd className="num">{(stats.m.visible / stats.visible0).toFixed(2)} of the unsorted start</dd>
              </div>
              <div>
                <dt>Rocks, survey</dt>
                <dd className="num">{survey.densityRatio.toFixed(2)} of the ground outside</dd>
              </div>
            </dl>
            <p className="muted heave-note">
              Survey: median of {survey.scenes} HiRISE scenes, rocks of 0.75 m and more. The model's ridge and trough are the
              highest and lowest {Math.round(tail * 100)}% of the ground, the share the survey's ±0.9 m takes.
            </p>
          </section>
        )}
        <footer>
          Model and checks: <code>site/src/heave/</code>. Thaw depths and cycle counts: Mars-Liquid-Water-Climatology. Rock
          counts: Mars-Rock-Detector.
        </footer>
      </aside>
    </div>
  );
}
