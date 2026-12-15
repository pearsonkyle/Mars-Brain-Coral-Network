import { useState } from "react";
import { COLORS } from "./colors";
import type { IceCase, Rate, Segment } from "./data";

const LAT_MIN = 20;
const LAT_MAX = 70;
const W = 340;
const PANEL_H = 110;
const GAP = 34;
const M = { left: 44, right: 10, top: 18 };
const DEPTH_MAX = 1;

const x = (lat: number) => M.left + ((lat - LAT_MIN) / (LAT_MAX - LAT_MIN)) * (W - M.left - M.right);

/** Share of elapsed time, per latitude, with shallow ice passing 250 K; shown in place of ice depth. */
export interface FreezeThaw {
  lat: number[];
  soFar: number[];
  total: number[];
  elapsedMyr: number;
}

interface ProfileProps {
  rate: Rate;
  iceCase: IceCase | undefined;
  lat: number[];
  band: Segment;
  freeze?: FreezeThaw;
}

/** Two stacked panels on one latitude axis: detection rate, then ice-table depth for the chosen climate. */
export function Profile({ rate, iceCase, lat, band, freeze }: ProfileProps) {
  const [hover, setHover] = useState<number | null>(null);
  const rows = rate.lat.map((l, i) => ({ lat: l, rate: rate.rate[i], n: rate.n[i] })).filter((r) => r.lat >= LAT_MIN && r.lat <= LAT_MAX);
  const rateMax = Math.max(0.25, ...rows.map((r) => r.rate));
  const top2 = M.top + PANEL_H + GAP;
  const yRate = (v: number) => M.top + PANEL_H - (v / rateMax) * PANEL_H;
  const yDepth = (v: number) => top2 + (Math.min(v, DEPTH_MAX) / DEPTH_MAX) * PANEL_H;
  const depthPath = iceCase
    ? lat
        .map((l, i) => ({ l, z: iceCase.z_ice[i] }))
        .filter((p) => p.l >= LAT_MIN && p.l <= LAT_MAX)
        .map((p, i, arr) => {
          if (p.z === null || p.z > DEPTH_MAX) return "";
          const prev = arr[i - 1];
          const move = !prev || prev.z === null || prev.z > DEPTH_MAX ? "M" : "L";
          return `${move}${x(p.l).toFixed(1)},${yDepth(p.z).toFixed(1)}`;
        })
        .join("")
    : "";
  const FRAC_MAX = 0.75;
  const yFrac = (v: number) => top2 + PANEL_H - (Math.min(v, FRAC_MAX) / FRAC_MAX) * PANEL_H;
  const freezePath = freeze
    ? freeze.lat
        .map((l, i) => ({ l, v: freeze.total[i] }))
        .filter((p) => p.l >= LAT_MIN && p.l <= LAT_MAX)
        .map((p, i) => `${i ? "L" : "M"}${x(p.l).toFixed(1)},${yFrac(p.v).toFixed(1)}`)
        .join("")
    : "";
  const barW = (x(1) - x(0)) * 0.8;
  const height = top2 + PANEL_H + 34;
  const hoverRow = hover === null ? undefined : rows.find((r) => Math.abs(r.lat - hover) < 0.51);
  const hoverIdx = hover === null ? -1 : lat.findIndex((l) => Math.abs(l - Math.round(hover)) < 0.01);
  const hoverDepth = iceCase && hoverIdx >= 0 ? iceCase.z_ice[hoverIdx] : null;

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * (W - M.left - M.right);
    setHover(LAT_MIN + (px / (W - M.left - M.right)) * (LAT_MAX - LAT_MIN));
  };

  return (
    <figure className="profile">
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label="Detection rate and ice-table depth by latitude">
        {[M.top, top2].map((t) => (
          <rect key={t} x={x(band[0])} y={t} width={x(band[1]) - x(band[0])} height={PANEL_H} fill={COLORS.band} opacity={0.14} />
        ))}
        {[20, 30, 40, 50, 60, 70].map((l) => (
          <g key={l}>
            <line x1={x(l)} x2={x(l)} y1={M.top} y2={top2 + PANEL_H} stroke={COLORS.grid} strokeWidth={0.5} />
            <text x={x(l)} y={top2 + PANEL_H + 14} className="tick" textAnchor="middle">{l}°N</text>
          </g>
        ))}
        <text x={M.left} y={M.top - 6} className="label">Brain terrain found per HiRISE image</text>
        {[0, 0.1, 0.2].map((v) => (
          <text key={v} x={M.left - 6} y={yRate(v) + 3} className="tick" textAnchor="end">{Math.round(v * 100)}%</text>
        ))}
        <line x1={M.left} x2={W - M.right} y1={yRate(0)} y2={yRate(0)} stroke={COLORS.muted} strokeWidth={0.6} />
        {rows.map((r) => (
          <rect key={r.lat} x={x(r.lat) - barW / 2} y={yRate(r.rate)} width={barW} height={yRate(0) - yRate(r.rate)} rx={1}
            fill={COLORS.confirmed} opacity={hoverRow && hoverRow.lat === r.lat ? 1 : 0.75} />
        ))}
        {freeze ? (
          <>
            <text x={M.left} y={top2 - 6} className="label">
              Time with shallow ice above 250 K, last {freeze.elapsedMyr.toFixed(1)} Myr
            </text>
            {[0, 0.25, 0.5].map((v) => (
              <text key={v} x={M.left - 6} y={yFrac(v) + 3} className="tick" textAnchor="end">{Math.round(v * 100)}%</text>
            ))}
            <line x1={M.left} x2={W - M.right} y1={yFrac(0)} y2={yFrac(0)} stroke={COLORS.muted} strokeWidth={0.6} />
            {freeze.lat.map((l, i) =>
              l < LAT_MIN || l > LAT_MAX ? null : (
                <rect key={l} x={x(l) - barW / 2} y={yFrac(freeze.soFar[i])} width={barW} height={yFrac(0) - yFrac(freeze.soFar[i])} rx={1} fill={COLORS.brine} />
              ),
            )}
            <path d={freezePath} fill="none" stroke={COLORS.text} strokeWidth={1} strokeDasharray="3 2" />
          </>
        ) : (
          <>
            <text x={M.left} y={top2 - 6} className="label">Ice-table depth in this climate (top 1 m)</text>
          {[0, 0.5, 1].map((v) => (
            <text key={v} x={M.left - 6} y={yDepth(v) + 3} className="tick" textAnchor="end">{v} m</text>
          ))}
          <line x1={M.left} x2={W - M.right} y1={top2} y2={top2} stroke={COLORS.muted} strokeWidth={0.6} />
          {iceCase?.brine.map(([a, b]) => (
            <rect key={a} x={x(Math.max(a, LAT_MIN))} y={top2} width={Math.max(0, x(Math.min(b, LAT_MAX)) - x(Math.max(a, LAT_MIN)))} height={4} fill={COLORS.brine} />
          ))}
          <path d={depthPath} fill="none" stroke={COLORS.ice} strokeWidth={2} strokeLinejoin="round" />
          </>
        )}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={M.top} y2={top2 + PANEL_H} stroke={COLORS.text} strokeWidth={0.6} />}
        <rect x={M.left} y={M.top} width={W - M.left - M.right} height={top2 + PANEL_H - M.top} fill="transparent"
          onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
      </svg>
      <figcaption className="readout" aria-live="polite">
        {hoverRow && freeze
          ? `${hoverRow.lat.toFixed(1)}°: ${(hoverRow.rate * 100).toFixed(1)}% of ${hoverRow.n} images · shallow ice above 250 K ${pct(freeze, hoverRow.lat)} of the time so far`
          : hoverRow
          ? `${hoverRow.lat.toFixed(1)}°: ${(hoverRow.rate * 100).toFixed(1)}% of ${hoverRow.n} images · ice ${hoverDepth === null || hoverDepth === undefined ? "not stable" : `${(hoverDepth * 100).toFixed(0)} cm`}`
          : freeze ? "Orange: share of time so far. Dashed: over the full 20 Myr. Green band: where brain terrain clusters." : "Hover the chart to read values. Green band: where brain terrain clusters."}
      </figcaption>
    </figure>
  );
}

function pct(freeze: FreezeThaw, lat: number): string {
  const i = freeze.lat.findIndex((l) => Math.abs(l - Math.round(lat)) < 0.01);
  return i < 0 ? "–" : `${Math.round(freeze.soFar[i] * 100)}%`;
}
