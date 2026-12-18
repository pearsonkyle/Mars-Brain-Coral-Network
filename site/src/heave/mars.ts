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

/** Rocks binned by distance from the brain coral edge (site/scripts/rock_edges.py); distance is positive inside. */
export interface RockEdges {
  edges_m: number[];
  summary: Record<"relative_density" | "share_on_highs", { median: (number | null)[]; scenes: number[] }>;
}

export interface EdgeSummary {
  /** Width of a distance bin: the mask's cell, the finest step the edge is known to. */
  cellM: number;
  /** Rock density relative to ground far outside: beyond one cell outside, the first cell inside, beyond one cell inside. */
  densityOutside: number;
  densityFirstCell: number;
  densityInside: number;
  /** Share of rocks standing above the local 100 m plane. */
  highsOutside: number;
  highsInside: number;
}

/** The survey's rocks on each side of the brain coral edge: the median scene, bins that most scenes reach. */
export function edgeSummary(edges: RockEdges): EdgeSummary {
  const n = edges.edges_m.length - 1;
  if (n < 6) throw new Error(`edge profile needs at least 6 bins, got ${n}`);
  const cellM = edges.edges_m[1] - edges.edges_m[0];
  const centre = (k: number) => 0.5 * (edges.edges_m[k] + edges.edges_m[k + 1]);
  const mean = (key: "relative_density" | "share_on_highs", keep: (c: number) => boolean): number => {
    const { median: values, scenes } = edges.summary[key];
    const most = 0.7 * Math.max(...scenes);
    const got = values.filter((v, k): v is number => v !== null && scenes[k] >= most && keep(centre(k)));
    if (!got.length) throw new Error(`edge profile has no ${key} bins on one side`);
    return got.reduce((a, b) => a + b, 0) / got.length;
  };
  const outside = (c: number) => c < -cellM;
  const inside = (c: number) => c > cellM;
  return {
    cellM,
    densityOutside: mean("relative_density", outside),
    densityFirstCell: mean("relative_density", (c) => c > 0 && c < cellM),
    densityInside: mean("relative_density", inside),
    highsOutside: mean("share_on_highs", outside),
    highsInside: mean("share_on_highs", inside),
  };
}

/** Inside against outside brain coral from the rock classifier's own numbers (site/scripts/rock_classifier.py). */
export interface RockClassifier {
  size_edges_m: number[];
  score_cuts: number[];
  summary: {
    scenes: number;
    ratio_by_min_score: { median: (number | null)[] };
    ratio_by_size: { median: (number | null)[] };
    /** The same divided by the detector's recovery of planted rocks inside against outside, where the survey measured it. */
    ratio_by_size_corrected?: { median: (number | null)[] };
    highs_by_size_inside: { median: (number | null)[] };
    highs_by_size_outside: { median: (number | null)[] };
    scenes_larger_rocks_rarer: number;
    scenes_taller_inside: number;
    height_ratio_median: number;
    ratio_against_highs_gain_spearman: number | null;
  };
}

/** First and last value of a list that may hold gaps; throws when either end is missing. */
export function ends(values: (number | null)[]): [number, number] {
  const first = values[0];
  const last = values[values.length - 1];
  if (values.length < 2 || first === null || last === null) throw new Error("the list needs a value at both ends");
  return [first, last];
}

/** The model reduced to measurable numbers and set against measurements (site/scripts/heave_wavelength.py). */
export interface Observables {
  survey: { wavelength_m: { median: number; p10: number; p90: number }; images: number; relief_m: number };
  derived: {
    wavelength_over_layer_net: number;
    wavelength_over_layer_range: [number, number];
    coarsening_exponent: number;
    image_wavelength_error: number;
    wavelength_gain_per_tenfold_sorting: number;
    layer_m: { median: number; p10: number; p90: number };
    sorted_relief_m: number;
  };
  comparison: { quantity: string; unit: string; model: [number, number]; measured: number | null; error: number | null; verdict: string; source: string; note: string }[];
}

/** A model range as text: one number when both ends round alike. */
export function rangeText(range: [number, number], unit: string): string {
  const digits = Math.max(Math.abs(range[0]), Math.abs(range[1])) >= 10 ? 0 : 2;
  const [a, b] = range.map((v) => v.toFixed(digits));
  const tail = unit === "°" ? "°" : unit && unit !== "ratio" && unit !== "share" ? ` ${unit}` : "";
  return (a === b ? a : `${a} to ${b}`) + tail;
}

/** Upper bounds on how deep a temperature reaches, from `site/scripts/freeze_depth.py`. */
export interface FreezeDepth {
  layer_needed_m: number[];
  cases: { ground: string; skin_depth_m: number; threshold_K: number; deepest_m: number; warmest_mean_K: number; mean_needed_K: Record<string, number> }[];
  thermal_contraction: { crack_depth_for_measured_spacing_m: number[]; crack_depth_m: Record<string, number[]>; spacing_m: Record<string, number[]> };
}

/** The deepest any ground type lets a temperature reach, and the layer the cells need: the page's one-line verdict. */
export function freezeVerdict(f: FreezeDepth, thresholdK: number): { deepestM: number; ground: string; neededM: number[]; meanGapK: number } {
  const cases = f.cases.filter((c) => c.threshold_K === thresholdK);
  if (cases.length === 0) throw new Error(`no case at ${thresholdK} K`);
  const best = cases.reduce((a, b) => (b.deepest_m > a.deepest_m ? b : a));
  const needed = Math.min(...Object.values(best.mean_needed_K));
  return { deepestM: best.deepest_m, ground: best.ground, neededM: f.layer_needed_m, meanGapK: needed - best.warmest_mean_K };
}
