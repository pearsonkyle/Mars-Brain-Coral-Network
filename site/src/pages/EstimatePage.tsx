import { useEffect, useMemo, useState } from "react";
import { loadResults, type Results } from "../map/data";
import { DEFAULTS, type Env, estimate, type Options, TIERS, type Unvetted } from "../estimate/rates";
import { scale } from "../story/data";

const BASE = import.meta.env.BASE_URL;
const pct = (v: number, d = 1) => `${(100 * v).toFixed(d)}%`;
const UNVETTED: Record<Unvetted, string> = {
  tier: "Tier precision (as the story)",
  hemisphere: "Tier precision × each hemisphere's calibration",
  zero: "Count only images people checked",
};

function num(v: string, lo: number, hi: number): number | null {
  if (v.trim() === "") return null;
  const x = Number(v);
  return Number.isFinite(x) ? Math.min(hi, Math.max(lo, x)) : null;
}

function Chart({ rows }: { rows: ReturnType<typeof estimate>["rows"] }) {
  const W = 720;
  const H = 240;
  const m = { l: 44, r: 12, t: 12, b: 32 };
  const sx = scale(-60, 60, m.l, W - m.r);
  const top = Math.max(0.02, ...rows.map((r) => r.rate + r.err));
  const sy = scale(0, top, H - m.b, m.t);
  const ticks = [0.05, 0.1, 0.15, 0.2, 0.3].filter((v) => v < top);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Your estimate of the share of images with brain coral by latitude">
      {ticks.map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} stroke="rgba(255,255,255,0.08)" />
          <text x={m.l - 6} y={sy(v) + 3} fontSize={10} fill="#98a2ae" textAnchor="end">{pct(v, 0)}</text>
        </g>
      ))}
      {rows.map((r) => {
        const x = sx(r.lo) + 1;
        const w = Math.max(1, sx(r.hi) - sx(r.lo) - 2);
        return (
          <g key={r.lo}>
            <rect x={x} y={sy(r.rate)} width={w} height={sy(0) - sy(r.rate)} rx={2} fill={r.lo >= 0 ? "#2ee6a8" : "#7aa8ff"} opacity={0.85} />
            {r.err > 0 && <line x1={x + w / 2} x2={x + w / 2} y1={sy(Math.max(0, r.rate - r.err))} y2={sy(r.rate + r.err)} stroke="#eceae6" />}
            <rect x={x - 1} y={m.t} width={w + 2} height={H - m.t - m.b} fill="transparent">
              <title>{`${r.lo}° to ${r.hi}°: ${pct(r.rate)} ± ${pct(r.err)} of ${r.n} images (${r.expected.toFixed(1)} with brain coral)`}</title>
            </rect>
          </g>
        );
      })}
      <line x1={m.l} x2={W - m.r} y1={sy(0)} y2={sy(0)} stroke="rgba(255,255,255,0.35)" />
      {[-60, -40, -20, 0, 20, 40, 60].map((t) => (
        <text key={t} x={sx(t)} y={H - m.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{`${Math.abs(t)}°${t > 0 ? "N" : t < 0 ? "S" : ""}`}</text>
      ))}
      <text x={(m.l + W - m.r) / 2} y={H - 4} fontSize={10} fill="#98a2ae" textAnchor="middle">Latitude</text>
    </svg>
  );
}

export function EstimatePage() {
  const [data, setData] = useState<{ r: Results; env: Env } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [o, setO] = useState<Options>(DEFAULTS);
  const [text, setText] = useState({ ci: "", slope: "", elevMin: "", elevMax: "" });
  useEffect(() => {
    Promise.all([loadResults(`${BASE}data/results.json`), fetch(`${BASE}data/env.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`env.json: HTTP ${r.status}`))))])
      .then(([r, env]) => setData({ r, env: env as Env }))
      .catch((e: Error) => setError(e.message));
  }, []);
  const opts: Options = useMemo(
    () => ({
      ...o,
      ci15Min: num(text.ci, -1, 1),
      slopeMax: num(text.slope, 0, 90),
      elevMin: num(text.elevMin, -9000, 22000),
      elevMax: num(text.elevMax, -9000, 22000),
    }),
    [o, text],
  );
  const e = useMemo(() => {
    if (!data) return null;
    try {
      return { ok: estimate(data.r, data.env, opts) } as const;
    } catch (err) {
      return { fail: (err as Error).message } as const;
    }
  }, [data, opts]);
  if (error) return <div className="message">Could not load the search results ({error}).</div>;
  if (!data || !e) return <div className="message">Loading 9,000+ images…</div>;
  const est = "ok" in e ? e.ok : null;
  const ratio = est && est.bandRate.S > 0 ? est.bandRate.N / est.bandRate.S : null;
  return (
    <article className="about story estimate">
      <h1>Your own estimate</h1>
      <p className="lede">
        The story's latitude profile depends on choices: how much a "maybe" counts, how to treat the images nobody has checked, which
        ground to keep. Change them here and see what moves. With the defaults this page gives the story's numbers exactly (a test checks it).
      </p>
      <div className="estimate-controls">
        <label className="slider">
          A "maybe" counts as {o.maybeWeight.toFixed(2)}
          <input type="range" min={0} max={1} step={0.05} value={o.maybeWeight} onChange={(ev) => setO({ ...o, maybeWeight: Number(ev.target.value) })} />
        </label>
        <label className="slider">
          Bin width {o.binDeg}°
          <input type="range" min={1} max={10} step={0.5} value={o.binDeg} onChange={(ev) => setO({ ...o, binDeg: Number(ev.target.value) })} />
        </label>
        <label className="slider">
          Images nobody checked
          <select value={o.unvetted} onChange={(ev) => setO({ ...o, unvetted: ev.target.value as Unvetted })}>
            {(Object.keys(UNVETTED) as Unvetted[]).map((k) => (
              <option key={k} value={k}>{UNVETTED[k]}</option>
            ))}
          </select>
        </label>
        <details className="options">
          <summary>Keep only some ground</summary>
          <label>SWIM ice consistency 1–5 m at least (−1 to 1)<input inputMode="decimal" value={text.ci} onChange={(ev) => setText({ ...text, ci: ev.target.value })} placeholder="any" /></label>
          <label>MOLA slope over 2 km at most (°)<input inputMode="decimal" value={text.slope} onChange={(ev) => setText({ ...text, slope: ev.target.value })} placeholder="any" /></label>
          <label>Elevation from (m)<input inputMode="decimal" value={text.elevMin} onChange={(ev) => setText({ ...text, elevMin: ev.target.value })} placeholder="any" /></label>
          <label>Elevation to (m)<input inputMode="decimal" value={text.elevMax} onChange={(ev) => setText({ ...text, elevMax: ev.target.value })} placeholder="any" /></label>
        </details>
        <button className="button secondary" onClick={() => { setO(DEFAULTS); setText({ ci: "", slope: "", elevMin: "", elevMax: "" }); }}>Back to the story's choices</button>
      </div>
      {"fail" in e && <p className="warn">{e.fail}</p>}
      {est && (
        <>
          <dl className="stats">
            <div><dt>Band, north (half max)</dt><dd>{est.band.N[0].toFixed(1)}–{est.band.N[1].toFixed(1)}°N</dd></div>
            <div><dt>Band, south (half max)</dt><dd>{Math.abs(est.band.S[1]).toFixed(1)}–{Math.abs(est.band.S[0]).toFixed(1)}°S</dd></div>
            <div><dt>Rate at 30–50°, N ÷ S</dt><dd>{ratio ? `${ratio.toFixed(1)}×` : "–"}</dd></div>
          </dl>
          <figure className="chart wide">
            <figcaption>Share of images with brain coral, {est.kept.toLocaleString()} images kept (hover a bar)</figcaption>
            <Chart rows={est.rows} />
          </figure>
          <p className="muted">
            Error bars are the counting error only. The story's figures also add each tier's precision error, which is shared by every
            image of a tier and so does not shrink with more images.
          </p>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Tier</th><th>Checked</th><th>Called brain coral</th></tr></thead>
              <tbody>
                {TIERS.map((t) => (
                  <tr key={t}><td>{t}</td><td>{est.precision[t].n}</td><td>{pct(est.precision[t].precision)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            Calibration, found ÷ predicted among checked images: north {est.calibration.N?.toFixed(2) ?? "–"}, south{" "}
            {est.calibration.S?.toFixed(2) ?? "–"}. The tier precisions were measured almost only at 30–50°N, and only 11 checked images
            are in the south, so the south's figure is uncertain. More labels outside the northern band would settle it: see{" "}
            <a href="#/analyze/label">Label images</a>.
          </p>
          <p className="muted">
            Rates at 30–50° count images with SWIM and MOLA values ({est.bandImages.N.toLocaleString()} north,{" "}
            {est.bandImages.S.toLocaleString()} south). Every rate is a lower bound: the segmentation found nothing in 11 of the 137 images
            people called brain coral.
          </p>
        </>
      )}
    </article>
  );
}
