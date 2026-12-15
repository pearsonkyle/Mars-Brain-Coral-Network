import { useMemo, useRef } from "react";
import { COLORS } from "./colors";
import { inSegments, type HistoryFrame } from "./data";

const VB_W = 1000;
const VB_H = 70;
const OBL_MIN = 10;
const OBL_MAX = 50;
const STRIP_LAT = 40;

export const SPEEDS = [
  { kyrPerSecond: 125, label: "Slow" },
  { kyrPerSecond: 500, label: "Normal" },
  { kyrPerSecond: 2000, label: "Fast" },
];

interface TimelineProps {
  frames: HistoryFrame[];
  index: number | null;
  playing: boolean;
  speed: number;
  onSeek: (index: number) => void;
  onTogglePlay: () => void;
  onSpeed: (kyrPerSecond: number) => void;
}

export function Timeline({ frames, index, playing, speed, onSeek, onTogglePlay, onSpeed }: TimelineProps) {
  const track = useRef<HTMLDivElement>(null);
  const t0 = frames[0].t;
  const t1 = frames[frames.length - 1].t;
  const xOf = (t: number) => ((t - t0) / (t1 - t0)) * VB_W;
  const yOf = (o: number) => VB_H - ((o - OBL_MIN) / (OBL_MAX - OBL_MIN)) * VB_H;

  const path = useMemo(
    () => frames.map((f, i) => `${i ? "L" : "M"}${xOf(f.t).toFixed(1)},${yOf(f.obl).toFixed(1)}`).join(""),
    [frames],
  );
  // Runs of frames where ice at 40°N is shallow and passes 250 K.
  const runs = useMemo(() => {
    const out: [number, number][] = [];
    frames.forEach((f, i) => {
      const on = inSegments(STRIP_LAT, f.ice) && inSegments(STRIP_LAT, f.brine);
      if (!on) return;
      const last = out[out.length - 1];
      if (last && last[1] === i - 1) last[1] = i;
      else out.push([i, i]);
    });
    return out;
  }, [frames]);

  const seekFromPointer = (clientX: number) => {
    const box = track.current?.getBoundingClientRect();
    if (!box) return;
    const f = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
    onSeek(Math.round(f * (frames.length - 1)));
  };

  const frame = index === null ? null : frames[index];
  const step = frames.length > 1 ? frames[1].t - frames[0].t : 1;

  return (
    <div className="timeline">
      <div className="timeline-head">
        <button className="play" onClick={onTogglePlay} aria-label={playing ? "Pause" : "Play obliquity history"}>
          {playing ? "❚❚" : "▶"}
        </button>
        <div className="readouts">
          <span><b>{frame ? `${(frame.t / 1000).toFixed(2)} Myr` : "Today"}</b> time</span>
          <span><b>{frame ? `${frame.obl.toFixed(1)}°` : "25.2°"}</b> obliquity</span>
          <span><b>{frame ? `Ls ${frame.lsp.toFixed(0)}°` : "Ls 251°"}</b> perihelion</span>
        </div>
        <div className="speeds" role="radiogroup" aria-label="Playback speed">
          {SPEEDS.map((s) => (
            <button key={s.kyrPerSecond} role="radio" aria-checked={s.kyrPerSecond === speed}
              className={s.kyrPerSecond === speed ? "on" : ""} onClick={() => onSpeed(s.kyrPerSecond)}>
              {s.label}
            </button>
          ))}
        </div>
      </div>
      <div className="track">
        <span className="axis-label" style={{ top: 0 }}>45°</span>
        <span className="axis-label" style={{ top: `${(yOf(25) / (VB_H + 12)) * 100}%` }}>25°</span>
      <div
        className="plot"
        ref={track}
        role="slider"
        tabIndex={0}
        aria-label="Time in the past"
        aria-valuemin={t0}
        aria-valuemax={t1}
        aria-valuenow={frame?.t ?? t1}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          seekFromPointer(e.clientX);
        }}
        onPointerMove={(e) => {
          if (e.buttons) seekFromPointer(e.clientX);
        }}
        onKeyDown={(e) => {
          const i = index ?? frames.length - 1;
          const jump = e.shiftKey ? Math.round(1000 / step) : Math.round(100 / step);
          if (e.key === "ArrowLeft") onSeek(Math.max(0, i - jump));
          if (e.key === "ArrowRight") onSeek(Math.min(frames.length - 1, i + jump));
        }}
      >
        <svg viewBox={`0 0 ${VB_W} ${VB_H + 12}`} preserveAspectRatio="none" aria-hidden="true">
          <line x1={0} x2={VB_W} y1={yOf(25.19)} y2={yOf(25.19)} stroke={COLORS.grid} vectorEffect="non-scaling-stroke" />
          <path d={path} fill="none" stroke={COLORS.text} strokeWidth={1.2} vectorEffect="non-scaling-stroke" />
          {runs.map(([a, b]) => (
            <rect key={a} x={xOf(frames[a].t)} y={VB_H + 4} width={Math.max(1, xOf(frames[b].t) - xOf(frames[a].t))} height={8} fill={COLORS.brine} />
          ))}
          {frame && (
            <line x1={xOf(frame.t)} x2={xOf(frame.t)} y1={0} y2={VB_H + 12} stroke={COLORS.band} strokeWidth={2} vectorEffect="non-scaling-stroke" />
          )}
        </svg>
      </div>
      </div>
      <div className="ticks">
        {[-20, -15, -10, -5, 0].map((m) => (
          <span key={m} style={{ left: `${(xOf(m * 1000) / VB_W) * 100}%` }}>{m === 0 ? "Today" : `${m} Myr`}</span>
        ))}
      </div>
      <p className="timeline-note">
        <span className="swatch" style={{ background: COLORS.brine }} /> Times when ice at 40°N is within 1 m and would pass 250 K.
        Obliquity from Laskar et al. 2004.
      </p>
    </div>
  );
}
