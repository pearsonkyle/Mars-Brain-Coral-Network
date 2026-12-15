import { COLORS, CYCLE_RAMP_MAX } from "./colors";
import { cycleColor, rgb, type Band } from "./data";

const fmtBand = (b: Band) => {
  const [lo, hi] = b.range.map(Math.abs).sort((x, y) => x - y);
  return `${lo.toFixed(1)}–${hi.toFixed(1)}°${b.name === "north" ? "N" : "S"}`;
};

export function Legend({ bands, showUnmodelled }: { bands: Band[]; showUnmodelled: boolean }) {
  const stops = [1, 15, 30, 45, CYCLE_RAMP_MAX].map((n) => rgb(cycleColor(n, CYCLE_RAMP_MAX)));
  return (
    <div className="legend" aria-label="Map legend">
      <div className="legend-row">
        <span className="chip" style={{ background: COLORS.ice, opacity: 0.75 }} />
        Ice within 1 m that stays below 250 K
      </div>
      <div className="legend-row ramp-row">
        <span>Ice within 1 m that warms past 250 K: freeze–thaw cycles per Mars year</span>
        <span className="ramp" style={{ background: `linear-gradient(90deg, ${stops.join(", ")})` }} />
        <span className="ramp-ticks"><span>1</span><span>30</span><span>{CYCLE_RAMP_MAX}+</span></span>
      </div>
      <div className="legend-row">
        <span className="dash" />
        Brain terrain bands: {bands.map(fmtBand).join(" and ")}
      </div>
      <div className="legend-row">
        <span className="dot" style={{ background: COLORS.confirmed }} /> Confirmed
        <span className="dot small" style={{ background: COLORS.candidate, marginLeft: 12 }} /> Candidate detections
      </div>
      {showUnmodelled && (
        <div className="legend-row">
          <span className="chip" style={{ background: COLORS.unmodelled }} /> Outside the model runs
        </div>
      )}
    </div>
  );
}
