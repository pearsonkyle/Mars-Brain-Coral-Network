import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { boulderRidgeTrough, createBoulders, stepBoulders, type Boulders } from "../heave/boulders";
import { binRatios, exponential, fragmented, thinned } from "../heave/deficit";
import { freezeVerdict, type FreezeDepth, rangeText, type Observables, edgeSummary, ends, type RockClassifier, type RockEdges, siteAt, surveySummary, type MarsInputs } from "../heave/mars";
import { measure, ridgeTroughRatio, type PatternMetrics } from "../heave/metrics";
import { KW2003, boxMean, createState, step, type HeaveParams, type HeaveState } from "../heave/model";
import { makeRng } from "../heave/rng";
import { RELIEF_PER_LAYER, armour, diffuse, reliefStats, shade, sortedRelief, sublimate } from "../heave/relief";
import { paint } from "../heave/render";
import { craterFloor, edgeActivity } from "../heave/scenes";
import { BODIES, DLS_PER_ACTIVE, activeLayerForSpacing, clapeyronSlope, heaveNeeded, scales, skinDepth } from "../heave/scales";

const GRID = 192;
/** Ridge-to-ridge distance of brain terrain profiles (Meyer et al. 2022, LPSC 1737). */
const BRAIN_SPACING_M = 12.3;
/** The survey's rocks: 0.75 m and up, N(>D) falling as exp(-D / 0.32 m), about 13,000 per km². */
const ROCKS = { dMin: 0.75, d0: 0.32, dMax: 3, perKm2: 13000 };

interface SlopeStats {
  tiles: number;
  slope_median_deg?: number;
  slope_p90_deg?: number;
  share_above_5deg?: number;
}
interface DtmSlopes {
  pooled: { brain_coral: SlopeStats; outside: SlopeStats };
  scenes: { has_mask: boolean }[];
}

interface DeficitRuns {
  edges_m: number[];
  target: number[];
  d0_m: number;
  scenes: number;
  scenes_falling_above_complete: number;
  complete_from_m: number;
  shadow_ratio_survey: number;
  processes: { name: string; rms: number; shadow_ratio: number }[];
}
interface SceneRuns {
  sizes: { grip_6_6_m: { share: number[] }; grip_1_5_m: { share: number[] } };
  edge: {
    boulder_density_active_over_inactive: number;
    share_on_highs: { early_iterations: number; early: { active: number; inactive: number } };
  };
}

/** What the model and its inputs rest on, in the order the page uses them. */
const REFERENCES: { cite: string; use: string; url: string }[] = [
  { cite: "Kessler & Werner 2003, Science 299, 380", use: "the sorting rules", url: "https://doi.org/10.1126/science.1077309" },
  { cite: "Kessler, Murray, Werner & Hallet 2001, JGR 106, 13287", use: "relief of sorted ground", url: "https://doi.org/10.1029/2001JB000279" },
  { cite: "Dash, Rempel & Wettlaufer 2006, Rev. Mod. Phys. 78, 695", use: "ice lens pressure", url: "https://doi.org/10.1103/RevModPhys.78.695" },
  { cite: "El-Maarry et al. 2010, J. Geophys. Res. 115, E10006", use: "thermal contraction crack depths and polygon sizes by latitude", url: "https://doi.org/10.1029/2010JE003609" },
  { cite: "Mellon et al. 2008, J. Geophys. Res. 113, E00A23", use: "polygon size against ice table depth", url: "https://doi.org/10.1029/2007JE003039" },
  { cite: "Levy, Marchant & Head 2008, Geophys. Res. Lett.", use: "sublimation polygons over buried ice, Beacon Valley", url: "https://doi.org/10.1029/2007GL032813" },
  { cite: "Levy, Head & Marchant 2009, Icarus 202, 462", use: "brain terrain and its ice loss", url: "https://doi.org/10.1016/j.icarus.2009.02.018" },
  { cite: "Noe Dobrea et al. 2007, 7th Int. Conf. on Mars, 3358", use: "brain coral as sorted ground", url: "https://www.lpi.usra.edu/meetings/7thmars2007/pdf/3358.pdf" },
  { cite: "Meyer et al. 2022, LPSC 53, 1737", use: "12.3 m ridge spacing", url: "https://www.hou.usra.edu/meetings/lpsc2022/pdf/1737.pdf" },
  { cite: "Zhang et al. 2026, arXiv:2601.22606", use: "sorting model of brain terrain; depression share, spacing and width", url: "https://arxiv.org/abs/2601.22606" },
  { cite: "Wavelet analysis of concentric crater fill surface ridges, Icarus (2026)", use: "ridges as buckle folds, a rival to sorting", url: "https://www.sciencedirect.com/science/article/pii/S0019103525003458" },
  { cite: "Luzzi et al. 2025, JGR Planets, 2024JE008724", use: "brain coral beside shallow ice in Arcadia", url: "https://doi.org/10.1029/2024JE008724" },
  { cite: "Lange et al. 2024, JGR Planets, 2024JE008489", use: "frost and near-surface humidity from THEMIS", url: "https://doi.org/10.1029/2024JE008489" },
  { cite: "Mapping “Brain Terrain” Regions on Mars Using Deep Learning, Planet. Sci. J. 5 (2024)", use: "the brain coral masks", url: "https://doi.org/10.3847/PSJ/ad5673" },
  { cite: "Crater Retention Timescales of Brain Coral Terrain, Planet. Sci. J. (2025)", use: "surface ages", url: "https://doi.org/10.3847/PSJ/adf1aa" },
  { cite: "HiRISE terrain models, University of Arizona", use: "slopes and ridge directions", url: "https://www.uahirise.org/dtm/" },
];

/** How many survey-sized boulders fit the view, or 0 when they are too large or too few to show. */
export function boulderCount(cellM: number, grid: number): number {
  const sideM = cellM * grid;
  if (ROCKS.dMin / cellM > grid / 8) return 0;
  const n = Math.round((ROCKS.perKm2 * sideM * sideM) / 1e6);
  return n < 5 ? 0 : Math.min(600, n);
}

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
  /** Uniform ground, an edge of the ground that freezes and thaws, or a crater floor. */
  scene: "uniform" | "edge" | "crater";
  /** Shown as sorted stones or as the shaded surface. */
  view: "stones" | "terrain";
  /** Ice lost to sublimation where stones do not cover the ground, as a share of the freezing layer. */
  iceLoss: number;
  /** Wind and creep smoothing length, cells. */
  wind: number;
}

const PRESETS: { name: string; hint: string; set: Partial<Controls> }[] = [
  { name: "Stone islands", hint: "few stones, flat ground", set: { fill: 0.2, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Labyrinth", hint: "half stones", set: { fill: 0.5, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Sorted circles", hint: "mostly stones", set: { fill: 0.75, csq: 0, ksq: 2, hMax: 20, slopeDeg: 0 } },
  { name: "Stripes", hint: "few stones, 20° slope", set: { fill: 0.1, csq: 0, ksq: 2, hMax: 20, slopeDeg: 20 } },
  { name: "Polygon net", hint: "stones held in their domains", set: { fill: 0.2, csq: 1, ksq: 3, hMax: 10, slopeDeg: 0 } },
];

const START: Controls = { body: "mars", ...PRESETS[4].set, slopeDir: 0, activeLayerM: 6.6, heaveM: 1e-6, lat: 40, obliquity: 35, seed: 1, scene: "uniform", view: "stones", iceLoss: 0.4, wind: 2 } as Controls;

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
  const [stats, setStats] = useState<{ m: PatternMetrics; cycle: number; ratio: number; visible0: number; rocks: { ratio: number; n: number } | null } | null>(null);
  const [slopes, setSlopes] = useState<DtmSlopes | null>(null);
  const [rockEdges, setRockEdges] = useState<RockEdges | null>(null);
  const [sceneRuns, setSceneRuns] = useState<SceneRuns | null>(null);
  const [classifier, setClassifier] = useState<RockClassifier | null>(null);
  const [deficit, setDeficit] = useState<DeficitRuns | null>(null);
  const [observables, setObservables] = useState<Observables | null>(null);
  const [freeze, setFreeze] = useState<FreezeDepth | null>(null);
  const [kept, setKept] = useState(0.6);
  const [split, setSplit] = useState(0);
  const [showRocks, setShowRocks] = useState(true);
  const [relief, setRelief] = useState<{ range: number; steepest: number } | null>(null);
  const surface = useRef<{ range: number; steepest: number } | null>(null);
  const live = useRef(c);
  live.current = c;
  const canvas = useRef<HTMLCanvasElement>(null);
  const sim = useRef<{ state: HeaveState; visible0: number; scratch: { z: Float32Array; tmp: Float32Array }; image: ImageData | null; rocks: Boulders | null } | null>(null);

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/heave/mars_inputs.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: MarsInputs) => setInputs(d))
      .catch(() => setFailed(true));
    fetch(`${import.meta.env.BASE_URL}data/heave/dtm_slopes.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: DtmSlopes) => setSlopes(d))
      .catch(() => setSlopes(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/rock_edges.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: RockEdges) => setRockEdges(d))
      .catch(() => setRockEdges(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/scene_runs.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: SceneRuns) => setSceneRuns(d))
      .catch(() => setSceneRuns(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/rock_classifier.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: RockClassifier) => setClassifier(d))
      .catch(() => setClassifier(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/deficit_runs.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: DeficitRuns) => setDeficit(d))
      .catch(() => setDeficit(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/observables.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: Observables) => setObservables(d))
      .catch(() => setObservables(null));
    fetch(`${import.meta.env.BASE_URL}data/heave/freeze_depth.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((d: FreezeDepth) => {
        freezeVerdict(d, 250);
        setFreeze(d);
      })
      .catch(() => setFreeze(null));
  }, []);

  const tried = useMemo(() => {
    if (!deficit) return null;
    try {
      const n = exponential(1, deficit.d0_m);
      const ratios = binRatios(n, thinned(fragmented(n, split, 2), kept), deficit.edges_m);
      const rms = Math.sqrt(ratios.reduce((s, r, k) => s + (r - deficit.target[k]) ** 2, 0) / ratios.length);
      return { ratios, rms };
    } catch {
      return null;
    }
  }, [deficit, kept, split]);

  const detector = useMemo(() => {
    if (!classifier || !sceneRuns?.sizes) return null;
    try {
      const pct = (pair: [number, number]) => pair.map((v) => `${(v * 100).toFixed(0)}%`).join(", then ");
      const two = (pair: [number, number]) => pair.map((v) => v.toFixed(2)).join(", then ");
      const sizes = classifier.size_edges_m;
      return {
        byScore: two(ends(classifier.summary.ratio_by_min_score.median)),
        topCut: classifier.score_cuts[classifier.score_cuts.length - 1],
        bySize: two(ends(classifier.summary.ratio_by_size.median)),
        bySizeFixed: classifier.summary.ratio_by_size_corrected ? two(ends(classifier.summary.ratio_by_size_corrected.median)) : null,
        smallest: `${sizes[0]} to ${sizes[1]} m`,
        largest: `${sizes[sizes.length - 2]} to ${sizes[sizes.length - 1]} m`,
        shadow: classifier.summary.height_ratio_median.toFixed(2),
        highs: pct(ends(classifier.summary.highs_by_size_inside.median)),
        highsDeep: pct(ends(sceneRuns.sizes.grip_6_6_m.share)),
        highsShallow: pct(ends(sceneRuns.sizes.grip_1_5_m.share)),
        scenes: classifier.summary.scenes,
      };
    } catch {
      return null;
    }
  }, [classifier, sceneRuns]);

  const realEdge = useMemo(() => {
    try {
      return rockEdges ? edgeSummary(rockEdges) : null;
    } catch {
      return null;
    }
  }, [rockEdges]);

  const survey = useMemo(() => (inputs ? surveySummary(inputs.survey) : null), [inputs]);
  const tail = survey?.tailShare ?? 0.1;

  // A new run whenever something that shapes the pattern changes.
  // Boulders are sized in metres, so the scale of the view starts a new run too.
  const key = [c.fill, c.csq, c.ksq, c.hMax, c.slopeDeg, c.slopeDir, c.seed, c.activeLayerM.toPrecision(3), c.scene].join(",");
  const reset = useCallback(() => {
    const state = createState(paramsOf(c));
    if (c.scene === "edge") state.activity = edgeActivity(GRID, GRID, GRID / 2, 8);
    if (c.scene === "crater") {
      const bowl = craterFloor(GRID, GRID, c.slopeDeg || 5);
      state.slopeField = bowl.slope;
      state.activity = bowl.activity;
    }
    const n = GRID * GRID;
    const cellM = scales({ activeLayerM: c.activeLayerM, heaveM: 1 }).cellM;
    const count = boulderCount(cellM, GRID);
    const rocks = count
      ? createBoulders(state, { count, dMin: ROCKS.dMin / cellM, d0: ROCKS.d0 / cellM, dMax: ROCKS.dMax / cellM, layer: KW2003.dls / DLS_PER_ACTIVE }, makeRng(c.seed + 7919))
      : null;
    sim.current = { state, visible0: measure(state).visible, scratch: { z: new Float32Array(n), tmp: new Float32Array(n) }, image: null, rocks };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  useEffect(reset, [reset]);

  useEffect(() => {
    let frame = 0;
    let last = 0;
    let lastDraw = 0;
    const draw = () => {
      const s = sim.current;
      const cv = canvas.current;
      if (!s || !cv) return;
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      if (!s.image) s.image = ctx.createImageData(GRID, GRID);
      const now = live.current;
      if (now.view === "terrain") {
        // The surface: sorting's own relief, then ice lost where stones do not cover it, then wind.
        const cellM = scales({ activeLayerM: now.activeLayerM, heaveM: 1 }).cellM;
        const { hMax } = s.state.params;
        const cover = armour(s.state.count, GRID, GRID, hMax);
        const z = sortedRelief(s.state.count, GRID, GRID, hMax, RELIEF_PER_LAYER * now.activeLayerM);
        if (s.state.activity) for (let k = 0; k < cover.length; k++) cover[k] = 1 - s.state.activity[k] * (1 - cover[k]);
        sublimate(z, cover, now.iceLoss * now.activeLayerM);
        diffuse(z, GRID, GRID, now.wind);
        shade(z, GRID, GRID, cellM, s.image.data, 1.5);
        const st = reliefStats(z, GRID, GRID, cellM);
        surface.current = { range: st.range, steepest: st.maxSlopeDeg };
      } else {
        paint(s.state, s.image.data, s.scratch);
        surface.current = null;
      }
      ctx.putImageData(s.image, 0, 0);
      if (s.rocks && showRocks) {
        ctx.fillStyle = "#1c1410";
        ctx.strokeStyle = "rgba(255,255,255,0.55)";
        ctx.lineWidth = 0.5;
        for (let k = 0; k < s.rocks.x.length; k++) {
          ctx.beginPath();
          ctx.arc(s.rocks.x[k], s.rocks.y[k], Math.max(0.8, s.rocks.d[k] / 2), 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        }
      }
    };
    const tick = (now: number) => {
      const s = sim.current;
      if (s) {
        if (running) {
          const t0 = performance.now();
          do {
            step(s.state);
            if (s.rocks) stepBoulders(s.rocks, s.state);
          } while (performance.now() - t0 < 14);
        }
        // The shaded surface costs more than the stones: draw it a few times a second.
        if (live.current.view === "stones" || now - lastDraw > 250) {
          lastDraw = now;
          draw();
        }
        if (now - last > 400) {
          last = now;
          setRelief(surface.current);
          const { nx, ny } = s.state.params;
          let rocks: { ratio: number; n: number } | null = null;
          if (s.rocks && s.state.cycle > 0) {
            boxMean(s.state.count, nx, ny, 2, s.scratch.tmp, s.scratch.z);
            rocks = { ratio: boulderRidgeTrough(s.rocks, s.scratch.z, nx, ny, tail).ratio, n: s.rocks.x.length };
          }
          setStats({ m: measure(s.state), cycle: s.state.cycle, ratio: ridgeTroughRatio(s.state.count, nx, ny, 2, tail), visible0: s.visible0, rocks });
        }
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [running, tail, showRocks]);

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
          <canvas ref={canvas} width={GRID} height={GRID} className={c.view === "terrain" ? "heave-canvas smooth" : "heave-canvas"} aria-label="Simulated ground seen from above: stones light, soil dark" />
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
          <label className="toggle">
            <input type="checkbox" checked={showRocks} onChange={(e) => setShowRocks(e.target.checked)} /> Show boulders
          </label>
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
          <h2>Setting and surface</h2>
          <label className="slider">
            <span>Setting</span>
            <select value={c.scene} onChange={(e) => set({ scene: e.target.value as Controls["scene"] })}>
              <option value="uniform">Uniform ground</option>
              <option value="edge">Edge: ground ice on the left only</option>
              <option value="crater">Crater floor (slope grows to the wall)</option>
            </select>
          </label>
          {c.scene === "crater" && <p className="muted heave-note">The Slope slider sets the slope at the wall ({c.slopeDeg || 5}°).</p>}
          <div className="row">
            <button className={c.view === "stones" ? "" : "button secondary"} onClick={() => set({ view: "stones" })}>
              Stones
            </button>
            <button className={c.view === "terrain" ? "" : "button secondary"} onClick={() => set({ view: "terrain" })}>
              Eroded surface
            </button>
          </div>
          {c.view === "terrain" && (
            <>
              <Slider label="Ice lost where no stones cover the ground" value={c.iceLoss} min={0} max={1} step={0.05} show={formatLength(c.iceLoss * c.activeLayerM)} onChange={(v) => set({ iceLoss: v })} />
              <Slider label="Wind and creep smoothing, over" value={c.wind} min={0} max={8} step={0.5} show={formatLength(c.wind * sc.cellM)} onChange={(v) => set({ wind: v })} />
              <dl className="facts">
                <div>
                  <dt>Relief (5% to 95%)</dt>
                  <dd className="num">{relief ? formatLength(relief.range) : "…"}</dd>
                </div>
                <div>
                  <dt>Steepest face</dt>
                  <dd className="num">{relief ? `${relief.steepest.toFixed(0)}°` : "…"}</dd>
                </div>
              </dl>
            </>
          )}
        </section>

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
              <div className="wide">
                <dt>Boulders ridge ÷ trough, model</dt>
                <dd className="num">
                  {stats.rocks === null
                    ? "boulders of 0.75 m do not fit this view: make the layer 0.4 m or thicker"
                    : `${Number.isFinite(stats.rocks.ratio) ? stats.rocks.ratio.toFixed(2) : "none left in troughs"} (${stats.rocks.n} boulders of 0.75 to 3 m)`}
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
        {slopes && slopes.pooled.brain_coral.tiles > 0 && (
          <section className="options">
            <h2>Real slopes</h2>
            <dl className="facts">
              <div>
                <dt>Brain coral ground</dt>
                <dd className="num">
                  median {slopes.pooled.brain_coral.slope_median_deg}°, {((slopes.pooled.brain_coral.share_above_5deg ?? 0) * 100).toFixed(0)}% steeper than 5°
                </dd>
              </div>
              <div>
                <dt>Ground outside</dt>
                <dd className="num">
                  median {slopes.pooled.outside.slope_median_deg}°, {((slopes.pooled.outside.share_above_5deg ?? 0) * 100).toFixed(0)}% steeper than 5°
                </dd>
              </div>
            </dl>
            <p className="muted heave-note">
              From {formatCount(slopes.pooled.brain_coral.tiles + slopes.pooled.outside.tiles)} tiles of 128 m in the HiRISE terrain models of{" "}
              {slopes.scenes.filter((s) => s.has_mask).length} surveyed scenes. Set the slope slider to these values to see what the model does there.
            </p>
          </section>
        )}
        {realEdge && sceneRuns && (
          <section className="options">
            <h2>Real edges</h2>
            <dl className="facts">
              <div>
                <dt>Rocks inside ÷ outside, survey</dt>
                <dd className="num">
                  {(realEdge.densityInside / realEdge.densityOutside).toFixed(2)} ({(realEdge.densityFirstCell / realEdge.densityOutside).toFixed(2)} in the first {realEdge.cellM} m)
                </dd>
              </div>
              <div>
                <dt>Rocks inside ÷ outside, model</dt>
                <dd className="num">{sceneRuns.edge.boulder_density_active_over_inactive.toFixed(2)}</dd>
              </div>
              <div>
                <dt>Rocks on high ground, survey</dt>
                <dd className="num">
                  {(realEdge.highsInside * 100).toFixed(0)}% inside, {(realEdge.highsOutside * 100).toFixed(0)}% outside
                </dd>
              </div>
              <div>
                <dt>Rocks on high ground, model</dt>
                <dd className="num">
                  {(sceneRuns.edge.share_on_highs.early.active * 100).toFixed(0)}% inside, {(sceneRuns.edge.share_on_highs.early.inactive * 100).toFixed(0)}% outside
                </dd>
              </div>
            </dl>
            <p className="muted heave-note">
              Survey: rocks of 0.75 m and more in 13 scenes, by distance from the brain coral edge. The edge is known to{" "}
              {realEdge.cellM} m. Model: the "Edge" setting after {sceneRuns.edge.share_on_highs.early_iterations} iterations. Sorting
              reproduces where the rocks sit. How few there are is mostly slope and detection: matched and corrected, the rock survey finds 0.90 (0.77 to 1.06).
            </p>
          </section>
        )}
        {detector && (
          <section className="options">
            <h2>Rock classifier</h2>
            <dl className="facts">
              <div>
                <dt>Inside ÷ outside: all rocks, then score {detector.topCut} and up</dt>
                <dd className="num">{detector.byScore}</dd>
              </div>
              <div>
                <dt>Inside ÷ outside: rocks of {detector.smallest}, then {detector.largest}</dt>
                <dd className="num">
                  {detector.bySize}
                  {detector.bySizeFixed ? ` (${detector.bySizeFixed} after the detector's recovery)` : ""}
                </dd>
              </div>
              <div>
                <dt>Shadow height ÷ width, inside ÷ outside</dt>
                <dd className="num">{detector.shadow}</dd>
              </div>
              <div>
                <dt>On high ground: smallest rocks, then largest, survey</dt>
                <dd className="num">{detector.highs}</dd>
              </div>
              <div className="wide">
                <dt>On high ground: smallest rocks, then largest, model</dt>
                <dd className="num">
                  {detector.highsDeep} if the whole layer moves a rock, {detector.highsShallow} if only the top 1.5 m does
                </dd>
              </div>
            </dl>
            <p className="muted heave-note">
              Median of {detector.scenes} scenes, more than a mask cell from the edge. The missing rocks are not faint detections and are not half buried: confident detections are missing as often and
              shadows are as tall. Large rocks look rarer, but the detector finds fewer planted large rocks on brain coral, which accounts
              for most of that. On slope-matched ground with each site's own recovery the rock survey finds 0.90 (0.77 to 1.06): a deficit is not established.
            </p>
          </section>
        )}
        {observables && (
          <section className="options">
            <h2>Model against measurement</h2>
            <table className="heave-table">
              <thead>
                <tr>
                  <th>Number</th>
                  <th>Model</th>
                  <th>Measured</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {observables.comparison.map((c) => (
                  <tr key={c.quantity} title={[c.source, c.note].filter(Boolean).join(". ")}>
                    <td>{c.quantity}</td>
                    <td className="num">{rangeText(c.model, c.unit)}</td>
                    <td className="num">{c.measured === null || c.error === null ? "none" : `${c.measured} ± ${c.error}`}</td>
                    <td>{c.verdict}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted heave-note">
              The ridge spacing is {observables.derived.wavelength_over_layer_range[0].toFixed(1)} to {observables.derived.wavelength_over_layer_range[1].toFixed(1)} times
              the freezing layer's thickness, measured on the model as on {observables.survey.images} HiRISE images. The measured{" "}
              {observables.survey.wavelength_m.median.toFixed(0)} m needs a layer of {observables.derived.layer_m.median.toFixed(0)} m (
              {observables.derived.layer_m.p10.toFixed(0)} to {observables.derived.layer_m.p90.toFixed(0)} m across images). Ten times more sorting, from wetter ground
              or more cycles, widens the spacing by {((observables.derived.wavelength_gain_per_tenfold_sorting - 1) * 100).toFixed(0)}%; one image measures it to{" "}
              {(observables.derived.image_wavelength_error * 100).toFixed(0)}%. Hover a row for its source.
            </p>
          </section>
        )}
        {freeze && (
          <section className="options">
            <h2>Could freezing reach that deep?</h2>
            <dl className="facts">
              <div>
                <dt>Layer the measured spacing needs</dt>
                <dd className="num">
                  {freeze.layer_needed_m[0].toFixed(0)} to {freeze.layer_needed_m[freeze.layer_needed_m.length - 1].toFixed(0)} m
                </dd>
              </div>
              <div>
                <dt>Deepest 250 K at any obliquity, 15 to 45°</dt>
                <dd className="num">
                  {freezeVerdict(freeze, 250).deepestM.toFixed(1)} m ({freezeVerdict(freeze, 250).ground})
                </dd>
              </div>
              <div>
                <dt>Warming of the yearly mean that would be needed</dt>
                <dd className="num">{freezeVerdict(freeze, 250).meanGapK.toFixed(0)} K or more</dd>
              </div>
              <div>
                <dt>Crack depth for the same spacing by thermal contraction</dt>
                <dd className="num">
                  {freeze.thermal_contraction.crack_depth_for_measured_spacing_m[0].toFixed(1)} to{" "}
                  {freeze.thermal_contraction.crack_depth_for_measured_spacing_m[1].toFixed(1)} m
                </dd>
              </div>
            </dl>
            <p className="muted heave-note">
              An upper bound from the annual temperature wave at 30 to 50° latitude. No orbit freezes and thaws the ground deep enough for
              sorting to set the cell size. Cracking of cold, ice-cemented ground needs no thaw, but our stress model cracks the ground at 40°N only at
              obliquity 35° or more with ice within 5 to 10 cm. It gives 20 m cells only if the cracks then run 2 to 4 m deep, which is not computed. The climate model keeps ice in balance with the air at 0.7 m or deeper there, where the ground never cracks. Sublimation of dirty ice can make the measured relief
              in 1 to 8 million years but does not set the spacing. What sets the 20 m is open; sorting stays a candidate only for where the
              rocks sit.
            </p>
          </section>
        )}
        {deficit && tried && (
          <section className="options">
            <h2>Can the model make the deficit?</h2>
            <table className="heave-table">
              <thead>
                <tr>
                  <th>Process</th>
                  <th>Misfit</th>
                  <th>Shadows</th>
                </tr>
              </thead>
              <tbody>
                {deficit.processes.map((p) => (
                  <tr key={p.name}>
                    <td>{p.name}</td>
                    <td className="num">{p.rms.toFixed(2)}</td>
                    <td className="num">{p.shadow_ratio.toFixed(2)}</td>
                  </tr>
                ))}
                <tr>
                  <td>Survey</td>
                  <td className="num">0</td>
                  <td className="num">{deficit.shadow_ratio_survey.toFixed(2)}</td>
                </tr>
              </tbody>
            </table>
            <Slider label="Share of rocks the ground has" value={kept} min={0.2} max={1} step={0.01} show={kept.toFixed(2)} onChange={setKept} />
            <Slider label="Share of rocks split in two by frost" value={split} min={0} max={1} step={0.01} show={split.toFixed(2)} onChange={setSplit} />
            <table className="heave-table">
              <thead>
                <tr>
                  <th>Rock size (m)</th>
                  <th>Survey</th>
                  <th>Sliders</th>
                </tr>
              </thead>
              <tbody>
                {deficit.target.map((t, k) => (
                  <tr key={deficit.edges_m[k]}>
                    <td>
                      {deficit.edges_m[k]} to {deficit.edges_m[k + 1]}
                    </td>
                    <td className="num">{t.toFixed(2)}</td>
                    <td className="num">{tried.ratios[k].toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted heave-note">
              Inside ÷ outside rock density, median of {deficit.scenes} scenes; misfit is the root mean square difference (the sliders give{" "}
              {tried.rms.toFixed(2)}). The survey's ratios are divided by the detector's recovery of planted rocks inside against outside. Sorting keeps
              every rock, so the model as built cannot make the deficit. Ground with about 0.6 of the rocks of every size nearly does; the fall
              above 2 m, where the detector finds half as many planted rocks inside, is the least certain part. These ratios are not matched in slope; matched, and with each site's own recovery, the rock survey finds 0.90 (0.77 to 1.06), so there may be no deficit to make.
            </p>
          </section>
        )}
        <section className="options">
          <h2>References</h2>
          <ul className="heave-refs">
            {REFERENCES.map((r) => (
              <li key={r.url}>
                <a href={r.url} target="_blank" rel="noreferrer">
                  {r.cite}
                </a>
                : {r.use}
              </li>
            ))}
          </ul>
          <p className="muted heave-note">
            Every part of the model has a check against a published value or an exact limit, listed with what is not validated in{" "}
            <a href="https://github.com/pearsonkyle/Mars-Brain-Coral-Network/blob/main/site/README.md" target="_blank" rel="noreferrer">
              the site's README
            </a>
            .
          </p>
        </section>
        <footer>
          Model and checks: <code>site/src/heave/</code>. Thaw depths and cycle counts: Mars-Liquid-Water-Climatology. Rock
          counts: Mars-Rock-Detector.
        </footer>
      </aside>
    </div>
  );
}
