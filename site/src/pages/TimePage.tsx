import { useEffect, useMemo, useRef, useState } from "react";
import { scale, type Story } from "../story/data";
import { crackSpacing, iceDepthAt, polygonScale } from "../time/scale";

const BASE = import.meta.env.BASE_URL;
const W = 760;
const H = 330;
const M = { l: 46, r: 14, t: 24, b: 34 };
/** Two panels on one time axis: obliquity on top, the share of each band that thaws below. */
const TOP_B = 196;
const LOW_T = 216;
const BIASES = [1, 2, 4, 8];

function Chart({ s, bias, t, onPick }: { s: Story; bias: number; t: number; onPick: (t: number) => void }) {
  const fr = s.obliquity_frames;
  const sx = scale(-20000, 0, M.l, W - M.r);
  const so = scale(12, 50, TOP_B, M.t);
  const p = polygonScale(s.ice_40N_by_obliquity, fr.obliquity.map((_, i) => fr.t0_kyr + i * fr.dt_kyr), fr.obliquity, [0.1, 0.2], bias);
  const line = fr.obliquity.map((o, i) => `${i ? "L" : "M"}${sx(fr.t0_kyr + i * fr.dt_kyr).toFixed(1)},${so(o).toFixed(1)}`).join("");
  const tl = s.timeline;
  const top = Math.max(0.2, ...tl.smoothed.N, ...tl.smoothed.S);
  const sa = scale(0, top, H - M.b, LOW_T);
  const thaw = (h: "N" | "S") => tl.t_kyr.map((x, i) => `${i ? "L" : "M"}${sx(x + 125).toFixed(1)},${sa(tl.smoothed[h][i]).toFixed(1)}`).join("");
  const fresh = s.morgan2025_fresh.filter((r) => r.fit === 1);
  const svg = useRef<SVGSVGElement>(null);
  const pick = (clientX: number) => {
    const r = svg.current?.getBoundingClientRect();
    if (!r) return;
    const x = ((clientX - r.left) / r.width) * W;
    onPick(Math.round(Math.min(0, Math.max(-20000, -20000 + ((x - M.l) / (W - M.l - M.r)) * 20000)) / 5) * 5);
  };
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label="Obliquity of Mars over 20 Myr, with the tilt at which the 40°N ice table sits 10–20 cm deep, the share of the bands that thaw, and fresh-crater ages"
      onPointerDown={(e) => pick(e.clientX)}
      onPointerMove={(e) => e.buttons && pick(e.clientX)}
      style={{ touchAction: "none", cursor: "ew-resize" }}
    >
      {p.obliquityRange && (
        <rect x={M.l} width={W - M.l - M.r} y={so(p.obliquityRange[1])} height={so(p.obliquityRange[0]) - so(p.obliquityRange[1])} fill="rgba(46,230,168,0.28)">
          <title>{`Tilt ${p.obliquityRange[0].toFixed(1)}–${p.obliquityRange[1].toFixed(1)}°: ice 10–20 cm down at 40°N, ~20 m cracks`}</title>
        </rect>
      )}
      {fresh.map((r) => (
        <g key={`${r.region}${r.landform}`}>
          <rect x={sx(-1000 * (r.age_ma + r.age_err_ma))} width={sx(-1000 * (r.age_ma - r.age_err_ma)) - sx(-1000 * (r.age_ma + r.age_err_ma))} y={M.t} height={H - M.t - M.b} fill="rgba(224,112,58,0.10)" />
          <line x1={sx(-1000 * r.age_ma)} x2={sx(-1000 * r.age_ma)} y1={M.t} y2={H - M.b} stroke="#e0703a" strokeDasharray="3 3">
            <title>{`${r.region} ${r.landform}: fresh craters ${r.age_ma} ± ${r.age_err_ma} Ma (Morgan et al. 2025)`}</title>
          </line>
        </g>
      ))}
      {[0.25, 0.5].filter((v) => v < top).map((v) => (
        <g key={`a${v}`}>
          <line x1={M.l} x2={W - M.r} y1={sa(v)} y2={sa(v)} stroke="rgba(255,255,255,0.08)" />
          <text x={M.l - 6} y={sa(v) + 3} fontSize={10} fill="#98a2ae" textAnchor="end">{`${v * 100}%`}</text>
        </g>
      ))}
      <line x1={M.l} x2={W - M.r} y1={sa(0)} y2={sa(0)} stroke="rgba(255,255,255,0.35)" />
      <text x={M.l} y={LOW_T - 6} fontSize={10} fill="#98a2ae">Share of the band whose buried ice thaws (250 K): north, south</text>
      <text x={M.l} y={M.t - 10} fontSize={10} fill="#98a2ae">Obliquity</text>
      {[20, 30, 40].map((v) => (
        <g key={v}>
          <line x1={M.l} x2={W - M.r} y1={so(v)} y2={so(v)} stroke="rgba(255,255,255,0.08)" />
          <text x={M.l - 6} y={so(v) + 3} fontSize={10} fill="#98a2ae" textAnchor="end">{v}°</text>
        </g>
      ))}
      <path d={thaw("N")} fill="none" stroke="#2ee6a8" strokeWidth={1.5} opacity={0.6} />
      <path d={thaw("S")} fill="none" stroke="#7aa8ff" strokeWidth={1.5} opacity={0.6} />
      <path d={line} fill="none" stroke="#eceae6" strokeWidth={1} />
      <line x1={sx(t)} x2={sx(t)} y1={M.t} y2={H - M.b} stroke="#fff" strokeWidth={2} />
      {[-20, -15, -10, -5, 0].map((m) => (
        <text key={m} x={sx(m * 1000)} y={H - M.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{m === 0 ? "today" : `${-m} Ma`}</text>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 4} fontSize={10} fill="#98a2ae" textAnchor="middle">Time before present (drag to move)</text>
    </svg>
  );
}

export function TimePage() {
  const [s, setS] = useState<Story | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [t, setT] = useState(-4100);
  const [bias, setBias] = useState(1);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    fetch(`${BASE}data/story.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`story.json: HTTP ${r.status}`))))
      .then(setS)
      .catch((e: Error) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => setT((x) => (x >= 0 ? -20000 : Math.min(0, x + 50))), 40);
    return () => clearInterval(id);
  }, [playing]);
  const at = useMemo(() => {
    if (!s) return null;
    const fr = s.obliquity_frames;
    const i = Math.round((t - fr.t0_kyr) / fr.dt_kyr);
    const obl = fr.obliquity[Math.max(0, Math.min(fr.obliquity.length - 1, i))];
    const model = iceDepthAt(s.ice_40N_by_obliquity, obl);
    const real = model === null ? null : model / bias;
    const k = Math.max(0, Math.min(s.timeline.t_kyr.length - 1, Math.floor((t - s.timeline.t_kyr[0]) / 250)));
    const craters = s.morgan2025_fresh.filter((r) => r.fit === 1 && Math.abs(-t / 1000 - r.age_ma) <= r.age_err_ma);
    return { obl, real, crack: crackSpacing(real), thawN: s.timeline.smoothed.N[k], thawS: s.timeline.smoothed.S[k], craters };
  }, [s, t, bias]);
  if (error) return <div className="message">Could not load the story's numbers ({error}).</div>;
  if (!s || !at) return <div className="message">Loading…</div>;
  return (
    <article className="about story estimate">
      <h1>Through time</h1>
      <p className="lede">
        Mars' tilt over the last 20 Myr <a href="#/methods/references">(Laskar et al. 2004)</a>, and what it did to the ice under brain
        coral at 40°N in our climate model. Drag across the chart or press play.
      </p>
      <figure className="chart wide">
        <figcaption>
          Top: obliquity, with the tilt at which ice at 40°N sits 10–20 cm down, the depth for ~20 m cracks (green). Below: share
          of each band whose buried ice thaws, north (green) and south (blue). Orange: fresh-crater ages with 1σ.
        </figcaption>
        <Chart s={s} bias={bias} t={t} onPick={setT} />
      </figure>
      <div className="estimate-controls">
        <button className="button" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
        <label className="slider">
          Correct the model's ice depth
          <select value={bias} onChange={(e) => setBias(Number(e.target.value))}>
            {BIASES.map((b) => <option key={b} value={b}>{b === 1 ? "As modelled" : `Model ${b}× too deep${b === 8 ? " (as at Phoenix)" : ""}`}</option>)}
          </select>
        </label>
      </div>
      <dl className="stats">
        <div><dt>{(-t / 1000).toFixed(2)} Ma: obliquity</dt><dd>{at.obl.toFixed(1)}°</dd></div>
        <div><dt>Ice table at 40°N</dt><dd>{at.real === null ? "none stable" : at.real < 1 ? `${(at.real * 100).toFixed(0)} cm` : `${at.real.toFixed(1)} m`}</dd></div>
        <div><dt>Cracks</dt><dd style={{ fontSize: 15 }}>{at.crack}</dd></div>
      </dl>
      <p>
        Thawing (250 K) somewhere in the band: north {(100 * at.thawN).toFixed(0)}%, south {(100 * at.thawS).toFixed(0)}% of its latitudes.{" "}
        {at.craters.length
          ? `Inside the fresh-crater age of ${at.craters.map((r) => `${r.region} ${r.landform} (${r.age_ma} Ma)`).join(", ")}.`
          : "Outside every fresh-crater age."}
      </p>
      <p className="muted">
        Crack sizes are read from Mellon et al. (2008); the ice depths are our climate model's with Chamberlain and Boynton's (2007) water
        vapour. Its equilibrium ice at 40°N is never 10–20 cm down at any tilt, so the green band does not appear: the depth those cracks
        need is reached only by relic ice out of equilibrium, which the model does not follow. The model also puts ice about 8 times too deep
        at the Phoenix site. The same numbers in Python: <code>brainterrain.timeline.polygon_scale</code>.
      </p>
    </article>
  );
}
