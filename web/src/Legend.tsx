import { COLORS, CYCLE_RAMP_MAX, RAMPS, rampAt } from "./colors";
import { cycleColor, mapValue, rgb, type Band, type Maps, type Threshold } from "./data";

export type Shading = "climate" | "cycles" | "water" | "pressure";

const MAP_TITLES: Record<Exclude<Shading, "climate">, string> = {
  cycles: "Freeze–thaw cycles over the last 20 Myr, with elevation (millions)",
  water: "Water held as pore ice in the top metre, 20 Myr average (cm)",
  pressure: "Annual-mean surface pressure where it is above 611 Pa, the triple point (Pa)",
};

const fmt = (v: number) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2));

const fmtBand = (b: Band) => {
  const [lo, hi] = b.range.map(Math.abs).sort((x, y) => x - y);
  return `${lo.toFixed(1)}–${hi.toFixed(1)}°${b.name === "north" ? "N" : "S"}`;
};

interface LegendProps {
  bands: Band[];
  showUnmodelled: boolean;
  shading: Shading;
  threshold: Threshold;
  maps: Maps | null;
}

function MapKey({ shading, threshold, maps }: { shading: Exclude<Shading, "climate">; threshold: Threshold; maps: Maps }) {
  const layer = maps.layers[shading === "cycles" ? `cycles_${threshold}` : shading === "water" ? "water_cm" : "pressure"];
  if (!layer) return null;
  const ramp = RAMPS[shading];
  const stops = [0, 0.25, 0.5, 0.75, 1].map((f) => rgb(rampAt(ramp, f)));
  const lo = shading === "pressure" ? maps.triple_point_pa : mapValue(layer, 1);
  return (
    <div className="legend-row ramp-row">
      <span>{MAP_TITLES[shading]}{shading === "cycles" ? `, ${threshold} K` : ""}</span>
      <span className="ramp" style={{ background: `linear-gradient(90deg, ${stops.join(", ")})` }} />
      <span className="ramp-ticks">
        <span>{fmt(lo)}</span><span>{fmt(mapValue(layer, 128))}</span><span>{fmt(layer.max)}</span>
      </span>
      {layer.max <= 1e-5 && <span className="hint">No cycles anywhere at this threshold.</span>}
    </div>
  );
}

export function Legend({ bands, showUnmodelled, shading, threshold, maps }: LegendProps) {
  const stops = [1, 15, 30, 45, CYCLE_RAMP_MAX].map((n) => rgb(cycleColor(n, CYCLE_RAMP_MAX)));
  return (
    <div className="legend" aria-label="Map legend">
      {shading !== "climate" && maps ? (
        <MapKey shading={shading} threshold={threshold} maps={maps} />
      ) : (
        <>
          <div className="legend-row">
            <span className="chip" style={{ background: COLORS.ice, opacity: 0.75 }} />
            Ice within 1 m that stays below {threshold} K
          </div>
          <div className="legend-row ramp-row">
            <span>Ice within 1 m that warms past {threshold} K: freeze–thaw cycles per Mars year</span>
            <span className="ramp" style={{ background: `linear-gradient(90deg, ${stops.join(", ")})` }} />
            <span className="ramp-ticks"><span>1</span><span>30</span><span>{CYCLE_RAMP_MAX}+</span></span>
          </div>
        </>
      )}
      <div className="legend-row">
        <span className="dash" />
        Brain terrain bands: {bands.map(fmtBand).join(" and ")}
      </div>
      <div className="legend-row">
        <span className="dot" style={{ background: COLORS.confirmed }} /> Confirmed
        <span className="dot small" style={{ background: COLORS.candidate, marginLeft: 12 }} /> Candidate
      </div>
      <div className="legend-row">
        <span className="dot tiny" style={{ background: COLORS.candidateWeak }} /> Weaker candidate (&lt;0.5% segmented)
      </div>
      {showUnmodelled && (
        <div className="legend-row">
          <span className="chip" style={{ background: COLORS.unmodelled }} /> Outside the model runs
        </div>
      )}
    </div>
  );
}
