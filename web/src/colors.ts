/** Shared palette. Freeze–thaw cycles use the sequential ramp in data.ts (cycleColor). */
export const COLORS = {
  ice: "#257de0",
  band: "#f5f3ee",
  confirmed: "#3ddc84",
  candidate: "#ffd23f",
  candidateWeak: "#bfa45a",
  unmodelled: "#5b616b",
  marsTint: "#d9946a",
  axis: "#e8e6e1",
  surface: "#0e1117",
  panel: "#161a22",
  text: "#e8e6e1",
  muted: "#9aa3ad",
  grid: "#2a303b",
} as const;

/** Cycles a year at which the ramp reaches its darkest step. */
export const CYCLE_RAMP_MAX = 60;

export type Ramp = [number, number, number][];
export const RAMPS: Record<string, Ramp> = {
  cycles: [[253, 212, 158], [252, 141, 89], [227, 74, 51], [179, 0, 0]],
  water: [[222, 235, 247], [158, 202, 225], [66, 146, 198], [8, 69, 148]],
  pressure: [[239, 237, 245], [188, 189, 220], [128, 125, 186], [84, 39, 143]],
};

/** Colour at fraction f (0..1) along a ramp. */
export function rampAt(ramp: Ramp, f: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, f)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(x));
  const t = x - i;
  return ramp[i].map((c, k) => Math.round(c + (ramp[i + 1][k] - c) * t)) as [number, number, number];
}
