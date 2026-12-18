// Types and small pure helpers for story.json (written by story/make_story.py).

export interface RateRow {
  lo: number;
  hi: number;
  n: number;
  expected: number;
  rate: number;
  err: number;
}

export interface LatRow extends RateRow {
  swim_ci_1_5: number | null;
  ice_table_today_m: number | null;
  thaw_share_20myr: number;
  thaw_share_5myr: number;
}

export interface Factor {
  label: string;
  rows: RateRow[];
}

export interface HemiFactors {
  ci_1_5: Factor;
  ci_0_1: Factor;
  slope_deg_2km: Factor;
  elev_m: Factor;
  band_rate: number;
  n: number;
}

export interface MorganRow {
  region: string;
  landform: string;
  fit: number;
  age_ma: number;
  age_err_ma: number;
  n: number;
  d_min_m: number;
  d_max_m: number;
}

export interface Edges {
  past_thaw_edge: number | null;
  present_ice_edge: number | null;
  plateau_share: number;
}

export interface ThermalStat {
  median_yes: number;
  median_no: number;
  n_yes: number;
  n_no: number;
  p: number;
}

export interface Story {
  climate_commit: string;
  counts: { searched: number; statuses: Record<string, number>; with_env: number; tiers: Record<string, number> };
  tier_precision: Record<string, { n: number; precision: number }>;
  latitude: {
    rows: LatRow[];
    observed_band: { N: [number, number]; S: [number, number] };
    model_edges: { N: Edges; S: Edges };
  };
  factors: { N: HemiFactors; S: HemiFactors };
  ice_40N_by_obliquity: { obliquity: number; ice_table_m: number | null }[];
  ice_40N_min_obliquity: number | null;
  timeline: { t_kyr: number[]; obliquity: number[]; N: number[]; S: number[]; smoothed: { N: number[]; S: number[] } };
  model_end_of_thaw_kyr: { N: number | null; S: number | null };
  last_obliquity_above_ice40_kyr: number | null;
  polygon_scale: PolygonScale;
  polygon_scale_phoenix_bias: PolygonScale;
  obliquity_frames: { t0_kyr: number; dt_kyr: number; obliquity: number[] };
  morgan2025_fresh: MorganRow[];
  thermal: { n_sites: number; tes_lambert_albedo: ThermalStat; themis_night_dn_contrast: ThermalStat };
  model_albedo: number;
  model_inertia: number;
  checks: Checks;
}

export interface Calibration {
  n: number;
  observed: number;
  expected: number;
  ratio: number | null;
}

export interface Setting {
  n: number;
  elev_median_m: number;
  slope_median_deg: number;
  share_slope_le_max: number;
}

export interface PolygonScale {
  depth_m: [number, number];
  model_bias: number;
  obliquity_range: [number, number] | null;
  last_kyr: number | null;
  share_20myr: number | null;
}

/** "38.5–40.8°" from an obliquity window, or a dash. */
export const tiltRange = (p: PolygonScale): string =>
  p.obliquity_range ? `${p.obliquity_range[0].toFixed(1)}–${p.obliquity_range[1].toFixed(1)}°` : "–";

export interface Checks {
  calibration: { N: Calibration; S: Calibration };
  missed_by_segmentation: { yes: number; maybe: number; vetted_yes: number };
  south_band_rate_calibrated: number | null;
  setting: { brain_coral: Setting; searched_band: Setting };
  training_transfer: { n: number; spearman_coverage_wavelength: number; median_coverage: { Arcadia: number; other: number }; mann_whitney_p: number };
}

export const pct = (x: number, digits = 1): string => `${(x * 100).toFixed(digits)}%`;

/** "36.5–45.3°N" or "37.5–44.2°S" from a band in signed degrees. */
export function bandLabel([a, b]: [number, number]): string {
  const lo = Math.min(Math.abs(a), Math.abs(b));
  const hi = Math.max(Math.abs(a), Math.abs(b));
  return `${lo.toFixed(1)}–${hi.toFixed(1)}°${a + b >= 0 ? "N" : "S"}`;
}

/** Ages in kyr (negative = ago) as "3.5 Ma". */
export const ma = (kyr: number | null): string => (kyr === null ? "never" : `${(-kyr / 1000).toFixed(1)} Ma`);

/** Fresh-crater ages that fall inside the explorer's 20 Myr, youngest fit per surface. */
export function youngFreshAges(rows: MorganRow[]): MorganRow[] {
  return rows.filter((r) => r.fit === 1 && r.age_ma <= 20);
}

/** Map a value into a pixel range, for the charts. */
export const scale =
  (d0: number, d1: number, r0: number, r1: number) =>
  (v: number): number =>
    r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/** Hover text for one latitude bin of the detection chart. */
export function latTip(r: LatRow): string {
  const band = bandLabel([r.lo, r.hi]);
  const ice = r.ice_table_today_m === null ? "no stable ice in the top metre today" : `ice table at ${r.ice_table_today_m.toFixed(2)} m today`;
  return `${band}: ${pct(r.rate)} ± ${pct(r.err)} of ${r.n} images; model thaws ${pct(r.thaw_share_20myr)} of the last 20 Myr; ${ice}`;
}
