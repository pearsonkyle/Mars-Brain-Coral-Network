/** Look-ups in the exported climate grids and rock survey (public/data/heave/mars_inputs.json). */

export interface SurveyScene {
  scene: string;
  brain_coral_per_km2: number;
  outside_per_km2: number;
  density_ratio: number;
  brain_coral_ridge_trough: number;
  outside_ridge_trough: number;
  brain_coral_tail_share: number;
  outside_tail_share: number;
}

export interface MarsInputs {
  climate: {
    lat: number[];
    obliquity: number[];
    /** [obliquity][latitude]; null where no ice table exists. */
    ice_table_m: (number | null)[][];
    thaw_depth_250_m: (number | null)[][];
    cycles_per_year_250: (number | null)[][];
    history: { lat: number[]; cycles_5myr: number[]; cycles_20myr: number[] };
  };
  survey: SurveyScene[];
}

export interface MarsSite {
  lat: number;
  obliquity: number;
  iceTableM: number | null;
  thawDepthM: number | null;
  cyclesPerYear: number;
  cycles5Myr: number;
  cycles20Myr: number;
}

export function nearest(values: number[], v: number): number {
  if (values.length === 0) throw new RangeError("empty axis");
  let best = 0;
  for (let i = 1; i < values.length; i++) if (Math.abs(values[i] - v) < Math.abs(values[best] - v)) best = i;
  return best;
}

export function siteAt(inputs: MarsInputs, lat: number, obliquity: number): MarsSite {
  if (!Number.isFinite(lat) || Math.abs(lat) > 90) throw new RangeError(`latitude must be from -90 to 90, got ${lat}`);
  if (!Number.isFinite(obliquity) || obliquity < 0 || obliquity > 90) throw new RangeError(`obliquity must be from 0 to 90, got ${obliquity}`);
  const c = inputs.climate;
  const i = nearest(c.lat, lat);
  const o = nearest(c.obliquity, obliquity);
  const h = nearest(c.history.lat, lat);
  return {
    lat: c.lat[i],
    obliquity: c.obliquity[o],
    iceTableM: c.ice_table_m[o][i],
    thawDepthM: c.thaw_depth_250_m[o][i],
    cyclesPerYear: c.cycles_per_year_250[o][i] ?? 0,
    cycles5Myr: c.history.cycles_5myr[h],
    cycles20Myr: c.history.cycles_20myr[h],
  };
}

export function median(values: number[]): number {
  if (values.length === 0) throw new RangeError("median of nothing");
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

export interface SurveySummary {
  scenes: number;
  ridgeTroughBrainCoral: number;
  ridgeTroughOutside: number;
  densityRatio: number;
  /** Share of the terrain the survey counts as ridge (or as trough), median over scenes. */
  tailShare: number;
}

export function surveySummary(survey: SurveyScene[]): SurveySummary {
  return {
    scenes: survey.length,
    ridgeTroughBrainCoral: median(survey.map((s) => s.brain_coral_ridge_trough)),
    ridgeTroughOutside: median(survey.map((s) => s.outside_ridge_trough)),
    densityRatio: median(survey.map((s) => s.density_ratio)),
    tailShare: median(survey.map((s) => s.brain_coral_tail_share)),
  };
}
