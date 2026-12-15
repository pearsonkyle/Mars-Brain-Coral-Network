/** Shared palette. Freeze–thaw cycles use the sequential ramp in data.ts (cycleColor). */
export const COLORS = {
  ice: "#257de0",
  band: "#f5f3ee",
  confirmed: "#3ddc84",
  candidate: "#ffd23f",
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
