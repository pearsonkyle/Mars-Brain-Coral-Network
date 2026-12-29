import { useState } from "react";
import { COLORS, CYCLE_RAMP_MAX } from "./colors";
import { cycleColor, cyclesOf, hasIce, rgb, type Band, type Rate } from "./data";

const LAT_MIN = -90;
const LAT_MAX = 90;
const W = 340;
const PANEL_H = 100;
const GAP = 34;
const M = { left: 40, right: 10, top: 18 };

const x = (lat: number) => M.left + ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN)) * (W - M.left - M.right);

/** Running freeze–thaw totals for the history view. */
export interface Cumulative {
  soFar: Float32Array;
  total: Float32Array;
  marsYearsPerFrame: number;
  elapsedMyr: number;
}

interface ProfileProps {
  rate: Rate;
  lat: number[];
  bands: Band[];
  codes: Uint8Array | null;
  cumulative?: Cumulative;
}

const niceMax = (v: number) => {
  const p = 10 ** Math.floor(Math.log10(Math.max(v, 1e-9)));
  return [1, 2, 5, 10].map((m) => m * p).find((m) => m >= v) ?? v;
};

/** Two stacked panels on one latitude axis: detection rate, then freeze–thaw cycles. */
export function Profile({ rate, lat, bands, codes, cumulative }: ProfileProps) {
  const [hover, setHover] = useState<number | null>(null);
  const rateMax = 0.25;
  const top2 = M.top + PANEL_H + GAP;
  const yRate = (v: number) => M.top + PANEL_H - (Math.min(v, rateMax) / rateMax) * PANEL_H;
  const barW = Math.max(0.8, (x(1) - x(0)) * 0.8);

  const millions = (v: number) => (v * (cumulative?.marsYearsPerFrame ?? 0)) / 1e6;
  const lowerMax = cumulative
    ? niceMax(Math.max(...Array.from(cumulative.total, millions), 0.001))
    : CYCLE_RAMP_MAX;
  const yLow = (v: number) => top2 + PANEL_H - (Math.min(v, lowerMax) / lowerMax) * PANEL_H;
  const lowerTicks = [0, lowerMax / 2, lowerMax];
  const totalPath = cumulative
    ? lat.map((l, i) => `${i ? "L" : "M"}${x(l).toFixed(1)},${yLow(millions(cumulative.total[i])).toFixed(1)}`).join("")
    : "";

  const height = top2 + PANEL_H + 30;
  const near = (arr: number[], v: number) => arr.findIndex((l) => Math.abs(l - v) <= 0.5);
  const hr = hover === null ? -1 : near(rate.lat, hover);
  const hl = hover === null ? -1 : near(lat, Math.round(hover));

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const f = (e.clientX - box.left) / box.width;
    setHover(LAT_MIN + f * (LAT_MAX - LAT_MIN));
  };

  let readout = "Hover the chart to read values. Shaded: brain terrain bands.";
  if (hover !== null) {
    const parts = [`${Math.abs(hover).toFixed(0)}°${hover >= 0 ? "N" : "S"}`];
    if (hr >= 0) parts.push(`${(rate.rate[hr] * 100).toFixed(1)}% of ${rate.n[hr]} images`);
    if (hl >= 0 && codes) {
      parts.push(cumulative
        ? `${millions(cumulative.soFar[hl]).toFixed(2)} M cycles so far`
        : hasIce(codes[hl]) ? `${cyclesOf(codes[hl])} cycles/yr` : "no shallow ice");
    }
    readout = parts.join(" · ");
  }

  return (
    <figure className="profile">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label="Detection rate and freeze–thaw cycles by latitude">
        {bands.map((b) =>
          [M.top, top2].map((t) => (
            <rect key={`${b.name}${t}`} x={x(b.range[0])} y={t} width={x(b.range[1]) - x(b.range[0])} height={PANEL_H} fill={COLORS.band} opacity={0.1} />
          )),
        )}
        {[-90, -60, -30, 0, 30, 60, 90].map((l) => (
          <g key={l}>
            <line x1={x(l)} x2={x(l)} y1={M.top} y2={top2 + PANEL_H} stroke={COLORS.grid} strokeWidth={0.5} />
            <text x={x(l)} y={top2 + PANEL_H + 14} className="tick" textAnchor="middle">
              {l === 0 ? "0°" : `${Math.abs(l)}°${l > 0 ? "N" : "S"}`}
            </text>
          </g>
        ))}
        <text x={M.left} y={M.top - 6} className="label">Brain terrain found per HiRISE image</text>
        {[0, 0.1, 0.2].map((v) => (
          <text key={v} x={M.left - 6} y={yRate(v) + 3} className="tick" textAnchor="end">{Math.round(v * 100)}%</text>
        ))}
        <line x1={M.left} x2={W - M.right} y1={yRate(0)} y2={yRate(0)} stroke={COLORS.muted} strokeWidth={0.6} />
        {rate.lat.map((l, i) => (
          <rect key={l} x={x(l) - barW / 2} y={yRate(rate.rate[i])} width={barW} height={yRate(0) - yRate(rate.rate[i])}
            fill={COLORS.text} opacity={hr === i ? 1 : 0.7} />
        ))}

        <text x={M.left} y={top2 - 6} className="label">
          {cumulative
            ? `Freeze–thaw cycles, last ${cumulative.elapsedMyr.toFixed(1)} Myr (millions)`
            : "Freeze–thaw cycles per Mars year in this climate"}
        </text>
        {lowerTicks.map((v) => (
          <text key={v} x={M.left - 6} y={yLow(v) + 3} className="tick" textAnchor="end">
            {cumulative ? +v.toPrecision(2) : Math.round(v)}
          </text>
        ))}
        <line x1={M.left} x2={W - M.right} y1={yLow(0)} y2={yLow(0)} stroke={COLORS.muted} strokeWidth={0.6} />
        {codes &&
          lat.map((l, i) => {
            const v = cumulative ? millions(cumulative.soFar[i]) : cyclesOf(codes[i]);
            if (v <= 0) return null;
            const fill = cumulative ? rgb(cycleColor(45, CYCLE_RAMP_MAX)) : rgb(cycleColor(v, CYCLE_RAMP_MAX));
            return <rect key={l} x={x(l) - barW / 2} y={yLow(v)} width={barW} height={yLow(0) - yLow(v)} fill={fill} />;
          })}
        {cumulative && <path d={totalPath} fill="none" stroke={COLORS.text} strokeWidth={1} strokeDasharray="3 2" />}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={M.top} y2={top2 + PANEL_H} stroke={COLORS.text} strokeWidth={0.6} />}
        <rect x={M.left} y={M.top} width={W - M.left - M.right} height={top2 + PANEL_H - M.top} fill="transparent"
          onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      <figcaption className="readout" aria-live="polite">
        {readout}
        {cumulative && hover === null ? " Dashed: total over the full 20 Myr." : ""}
      </figcaption>
    </figure>
  );
}
