// Pure SVG charts for the Story page. Each takes story.json's numbers and draws on the page's dark theme.

import { latTip, type Story, scale, youngFreshAges } from "./data";

const C = {
  north: "#2ee6a8",
  south: "#7aa8ff",
  model: "#e0703a",
  ice: "rgba(122, 168, 255, 0.12)",
  axis: "rgba(255,255,255,0.35)",
  grid: "rgba(255,255,255,0.08)",
  text: "#98a2ae",
};

function Axis({ x0, x1, y, ticks, fmt, sx }: { x0: number; x1: number; y: number; ticks: number[]; fmt: (v: number) => string; sx: (v: number) => number }) {
  return (
    <g fontSize={10} fill={C.text}>
      <line x1={x0} x2={x1} y1={y} y2={y} stroke={C.axis} />
      {ticks.map((t) => (
        <text key={t} x={sx(t)} y={y + 13} textAnchor="middle">
          {fmt(t)}
        </text>
      ))}
    </g>
  );
}

/** Detection rate by latitude, with the model's thaw share and the present stable-ice zone. */
export function LatitudeChart({ s }: { s: Story }) {
  const W = 720;
  const H = 260;
  const m = { l: 44, r: 48, t: 14, b: 34 };
  const rows = s.latitude.rows;
  const sx = scale(-60, 60, m.l, W - m.r);
  const maxRate = Math.max(...rows.map((r) => r.rate + r.err));
  const sy = scale(0, maxRate, H - m.b, m.t);
  const sm = scale(0, 0.6, H - m.b, m.t);
  const iceN = s.latitude.model_edges.N.present_ice_edge ?? 90;
  const iceS = s.latitude.model_edges.S.present_ice_edge ?? 90;
  const line = rows.map((r, i) => `${i ? "L" : "M"}${sx((r.lo + r.hi) / 2).toFixed(1)},${sm(r.thaw_share_20myr).toFixed(1)}`).join("");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Share of HiRISE images with brain coral by latitude, with the model's freeze–thaw share">
      <rect x={sx(iceN)} y={m.t} width={sx(60) - sx(iceN)} height={H - m.t - m.b} fill={C.ice} />
      <rect x={sx(-60)} y={m.t} width={sx(-iceS) - sx(-60)} height={H - m.t - m.b} fill={C.ice} />
      {[0.05, 0.1, 0.15].filter((v) => v < maxRate).map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} stroke={C.grid} />
          <text x={m.l - 6} y={sy(v) + 3} fontSize={10} fill={C.text} textAnchor="end">{`${v * 100}%`}</text>
        </g>
      ))}
      {rows.map((r) => {
        const x = sx(r.lo) + 1;
        const w = sx(r.hi) - sx(r.lo) - 2;
        const col = r.lo >= 0 ? C.north : C.south;
        return (
          <g key={r.lo}>
            <rect x={x} y={sy(r.rate)} width={w} height={sy(0) - sy(r.rate)} fill={col} opacity={0.85} />
            {r.err > 0 && <line x1={x + w / 2} x2={x + w / 2} y1={sy(r.rate - r.err)} y2={sy(r.rate + r.err)} stroke="#eceae6" strokeWidth={1} />}
            <rect x={x - 1} y={m.t} width={w + 2} height={H - m.t - m.b} fill="transparent">
              <title>{latTip(r)}</title>
            </rect>
          </g>
        );
      })}
      <path d={line} fill="none" stroke={C.model} strokeWidth={2} />
      {[0, 0.2, 0.4].map((v) => (
        <text key={v} x={W - m.r + 6} y={sm(v) + 3} fontSize={10} fill={C.model}>{`${v * 100}%`}</text>
      ))}
      <text x={W - 4} y={sm(0.6) + 3} fontSize={10} fill={C.model} textAnchor="end">model</text>
      <text x={m.l} y={m.t - 2} fontSize={10} fill={C.text}>images with brain coral</text>
      <Axis x0={m.l} x1={W - m.r} y={H - m.b} ticks={[-60, -40, -20, 0, 20, 40, 60]} sx={sx} fmt={(v) => (v === 0 ? "0°" : `${Math.abs(v)}°${v > 0 ? "N" : "S"}`)} />
      <text x={(m.l + W - m.r) / 2} y={H - 4} fontSize={11} fill={C.text} textAnchor="middle">Latitude</text>
    </svg>
  );
}

/** Rate in each class of a factor, divided by the hemisphere's 30–50° average, north beside south. */
export function FactorChart({ s, factor, classes }: { s: Story; factor: "ci_1_5" | "ci_0_1" | "slope_deg_2km" | "elev_m"; classes: string[] }) {
  const W = 340;
  const H = 170;
  const m = { l: 34, r: 8, t: 10, b: 40 };
  const n = s.factors.N[factor].rows;
  const so = s.factors.S[factor].rows;
  const rel = (rows: typeof n, avg: number) => rows.map((r) => (r.n >= 30 ? r.rate / avg : null));
  const rn = rel(n, s.factors.N.band_rate);
  const rs = rel(so, s.factors.S.band_rate);
  const top = Math.max(2, ...rn.filter((v): v is number => v !== null), ...rs.filter((v): v is number => v !== null));
  const sy = scale(0, top, H - m.b, m.t);
  const bw = (W - m.l - m.r) / n.length;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Brain coral rate by ${s.factors.N[factor].label}, relative to each hemisphere's average`}>
      {[1, 2, 3].filter((v) => v <= top).map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={sy(v)} y2={sy(v)} stroke={v === 1 ? C.axis : C.grid} strokeDasharray={v === 1 ? "3 3" : undefined} />
          <text x={m.l - 5} y={sy(v) + 3} fontSize={10} fill={C.text} textAnchor="end">{`${v}×`}</text>
        </g>
      ))}
      {n.map((_, i) => {
        const x = m.l + i * bw;
        return (
          <g key={i}>
            {rn[i] !== null && (
              <rect x={x + bw * 0.12} y={sy(rn[i]!)} width={bw * 0.36} height={sy(0) - sy(rn[i]!)} fill={C.north}>
                <title>{`North, ${classes[i]}: ${rn[i]!.toFixed(2)}× the band average (${n[i].n} images)`}</title>
              </rect>
            )}
            {rs[i] !== null && (
              <rect x={x + bw * 0.52} y={sy(rs[i]!)} width={bw * 0.36} height={sy(0) - sy(rs[i]!)} fill={C.south}>
                <title>{`South, ${classes[i]}: ${rs[i]!.toFixed(2)}× the band average`}</title>
              </rect>
            )}
            <text x={x + bw / 2} y={H - m.b + 13} fontSize={9.5} fill={C.text} textAnchor="middle">{classes[i]}</text>
          </g>
        );
      })}
      <line x1={m.l} x2={W - m.r} y1={sy(0)} y2={sy(0)} stroke={C.axis} />
      <text x={(m.l + W - m.r) / 2} y={H - 6} fontSize={10.5} fill={C.text} textAnchor="middle">{s.factors.N[factor].label}</text>
    </svg>
  );
}

/** Obliquity and the model's thaw in each band over 20 Myr, with the crater ages of Morgan et al. (2025). */
export function TimelineChart({ s }: { s: Story }) {
  const W = 720;
  const H = 330;
  const m = { l: 44, r: 16, t: 26, b: 34 };
  const tl = s.timeline;
  const sx = scale(-20000, 0, m.l, W - m.r);
  const mid = 150;
  const so = scale(15, 50, mid - 8, m.t);
  const sa = scale(0, 0.5, 235, mid + 14);
  const agesTop = 252;
  const obl = tl.t_kyr.map((t, i) => `${i ? "L" : "M"}${sx(t + 125).toFixed(1)},${so(tl.obliquity[i]).toFixed(1)}`).join("");
  const act = (k: "N" | "S") => tl.t_kyr.map((t, i) => `${i ? "L" : "M"}${sx(t + 125).toFixed(1)},${sa(tl.smoothed[k][i]).toFixed(1)}`).join("");
  const thr = s.ice_40N_min_obliquity;
  const ages = youngFreshAges(s.morgan2025_fresh);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Obliquity, model freeze–thaw in the brain coral bands, and fresh-crater ages over the last 20 million years">
      <text x={m.l} y={m.t - 12} fontSize={10} fill={C.text}>Obliquity, 250 kyr mean</text>
      {[25, 35, 45].map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={so(v)} y2={so(v)} stroke={C.grid} />
          <text x={m.l - 5} y={so(v) + 3} fontSize={10} fill={C.text} textAnchor="end">{`${v}°`}</text>
        </g>
      ))}
      {thr !== null && <line x1={m.l} x2={W - m.r} y1={so(thr)} y2={so(thr)} stroke={C.model} strokeDasharray="4 3" />}
      {thr !== null && <text x={W - m.r} y={so(thr) - 3} fontSize={10} fill={C.model} textAnchor="end">{`model: ice stable at 40°N above ${thr}°`}</text>}
      <path d={obl} fill="none" stroke="#eceae6" strokeWidth={1} />
      <text x={m.l} y={mid + 6} fontSize={10} fill={C.text}>Share of each band where buried ice thaws (model, 1 Myr mean)</text>
      {[0.2, 0.4].map((v) => (
        <g key={v}>
          <line x1={m.l} x2={W - m.r} y1={sa(v)} y2={sa(v)} stroke={C.grid} />
          <text x={m.l - 5} y={sa(v) + 3} fontSize={10} fill={C.text} textAnchor="end">{`${v * 100}%`}</text>
        </g>
      ))}
      <line x1={m.l} x2={W - m.r} y1={sa(0)} y2={sa(0)} stroke={C.axis} />
      <path d={act("N")} fill="none" stroke={C.north} strokeWidth={1.6} />
      <path d={act("S")} fill="none" stroke={C.south} strokeWidth={1.2} opacity={0.8} />
      <text x={m.l} y={agesTop - 4} fontSize={10} fill={C.text}>Fresh-crater retention ages, ±1σ (Morgan et al. 2025)</text>
      {ages.map((a, i) => {
        const y = agesTop + 6 + i * 10;
        return (
          <g key={`${a.region}${a.landform}`}>
            <line x1={sx(-(a.age_ma + a.age_err_ma) * 1000)} x2={sx(-(a.age_ma - a.age_err_ma) * 1000)} y1={y} y2={y} stroke={C.model} strokeWidth={2} />
            <circle cx={sx(-a.age_ma * 1000)} cy={y} r={6} fill="transparent">
              <title>{`${a.landform}, ${a.region}: ${a.age_ma} ± ${a.age_err_ma} Ma (${a.n} fresh craters, ${a.d_min_m}–${a.d_max_m} m)`}</title>
            </circle>
            <circle cx={sx(-a.age_ma * 1000)} cy={y} r={3} fill={C.model} pointerEvents="none" />
            <text x={sx(-(a.age_ma + a.age_err_ma) * 1000) - 4} y={y + 3} fontSize={9} fill={C.model} textAnchor="end">{`${a.landform}, ${a.region.split(" ")[0]}`}</text>
          </g>
        );
      })}
      <Axis x0={m.l} x1={W - m.r} y={H - m.b} ticks={[-20000, -15000, -10000, -5000, 0]} sx={sx} fmt={(v) => (v === 0 ? "today" : `${-v / 1000} Ma`)} />
      <text x={(m.l + W - m.r) / 2} y={H - 4} fontSize={11} fill={C.text} textAnchor="middle">Time before present (Laskar et al. 2004 orbit)</text>
    </svg>
  );
}

export const COLORS = C;
