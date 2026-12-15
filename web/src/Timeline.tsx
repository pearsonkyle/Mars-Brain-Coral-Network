import { useEffect, useMemo, useRef } from "react";
import { COLORS, CYCLE_RAMP_MAX } from "./colors";
import { bandCycles, cycleColor, type Band, type HistoryFrame } from "./data";

const VB_W = 1000;
const VB_H = 60;
const OBL_MIN = 10;
const OBL_MAX = 50;

export const SPEEDS = [
  { kyrPerSecond: 20, label: "Slow" },
  { kyrPerSecond: 50, label: "Normal" },
  { kyrPerSecond: 200, label: "Fast" },
];

interface TimelineProps {
  frames: HistoryFrame[];
  states: Uint8Array[];
  lat: number[];
  bands: Band[];
  /** Fractional frame position, or null when a single climate is shown. */
  position: number | null;
  playing: boolean;
  speed: number;
  onSeek: (position: number) => void;
  onTogglePlay: () => void;
  onSpeed: (kyrPerSecond: number) => void;
}

/** One pixel per frame: freeze–thaw cycles a year averaged over a band, on the cycle ramp. */
function BandStrip({ states, lat, band }: { states: Uint8Array[]; lat: number[]; band: Band }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const img = ctx.createImageData(states.length, 1);
    states.forEach((codes, k) => {
      const n = bandCycles(codes, lat, band.range);
      if (n >= 0.5) img.data.set([...cycleColor(n, CYCLE_RAMP_MAX), 255], k * 4);
      else img.data.set([42, 48, 59, 255], k * 4);
    });
    ctx.putImageData(img, 0, 0);
  }, [states, lat, band]);
  return <canvas ref={ref} width={states.length} height={1} className="strip" aria-hidden="true" />;
}

export function Timeline(props: TimelineProps) {
  const { frames, states, lat, bands, position, playing, speed, onSeek, onTogglePlay, onSpeed } = props;
  const plot = useRef<HTMLDivElement>(null);
  const t0 = frames[0].t;
  const t1 = frames[frames.length - 1].t;
  const xOfIndex = (i: number) => (i / (frames.length - 1)) * VB_W;
  const yOf = (o: number) => VB_H - ((o - OBL_MIN) / (OBL_MAX - OBL_MIN)) * VB_H;

  const path = useMemo(
    () => frames.map((f, i) => `${i ? "L" : "M"}${((i / (frames.length - 1)) * VB_W).toFixed(1)},${(VB_H - ((f.obl - OBL_MIN) / (OBL_MAX - OBL_MIN)) * VB_H).toFixed(1)}`).join(""),
    [frames],
  );

  const seekFromPointer = (clientX: number) => {
    const box = plot.current?.getBoundingClientRect();
    if (!box) return;
    const f = Math.min(1, Math.max(0, (clientX - box.left) / box.width));
    onSeek(f * (frames.length - 1));
  };

  const idx = position === null ? null : Math.min(frames.length - 1, Math.floor(position));
  const frame = idx === null ? null : frames[idx];
  const stepKyr = frames.length > 1 ? frames[1].t - frames[0].t : 1;
  const pct = (i: number) => `${(i / (frames.length - 1)) * 100}%`;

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
              className={s.kyrPerSecond === speed ? "on" : ""} onClick={() => onSpeed(s.kyrPerSecond)}
              title={`${s.kyrPerSecond} thousand years per second`}>
              {s.label}
            </button>
          ))}
        </div>
      </div>
      <div className="track">
        <div className="gutter">
          <div className="gcurve">
            <span style={{ top: `${(yOf(45) / VB_H) * 100}%` }}>Tilt 45°</span>
            <span style={{ top: `${(yOf(25) / VB_H) * 100}%` }}>25°</span>
          </div>
          {bands.map((b) => (
            <span key={b.name} className="gstrip">{b.name === "north" ? "N band" : "S band"}</span>
          ))}
        </div>
        <div
          className="plot"
          ref={plot}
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
            const i = position ?? frames.length - 1;
            const jump = (e.shiftKey ? 1000 : 100) / stepKyr;
            if (e.key === "ArrowLeft") onSeek(Math.max(0, i - jump));
            if (e.key === "ArrowRight") onSeek(Math.min(frames.length - 1, i + jump));
          }}
        >
          <svg viewBox={`0 0 ${VB_W} ${VB_H}`} preserveAspectRatio="none" aria-hidden="true" className="curve">
            <line x1={0} x2={VB_W} y1={yOf(25.19)} y2={yOf(25.19)} stroke={COLORS.grid} vectorEffect="non-scaling-stroke" />
            <path d={path} fill="none" stroke={COLORS.text} strokeWidth={1.1} vectorEffect="non-scaling-stroke" />
          </svg>
          {bands.map((b) => (
            <BandStrip key={b.name} states={states} lat={lat} band={b} />
          ))}
          {idx !== null && <div className="playhead" style={{ left: pct(position ?? idx) }} />}
        </div>
      </div>
      <div className="ticks">
        {[-20, -15, -10, -5, 0].map((m) => (
          <span key={m} style={{ left: `${(xOfIndex(((m * 1000 - t0) / (t1 - t0)) * (frames.length - 1)) / VB_W) * 100}%` }}>
            {m === 0 ? "Today" : `${m} Myr`}
          </span>
        ))}
      </div>
      <p className="timeline-note">
        White line: axial tilt. The two strips under it colour each moment by the freeze–thaw cycles per year in the northern and
        southern brain terrain bands (grey: none). Obliquity from Laskar et al. 2004.
      </p>
    </div>
  );
}
