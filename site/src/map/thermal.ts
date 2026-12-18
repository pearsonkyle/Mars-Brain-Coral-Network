/**
 * Per-image thermal inertia contrast (story/make_thermal_checks.py → data/thermal_checks.json): THEMIS inertia
 * under the classifier's brain coral tiles relative to the rest of the same image, for vetted images and
 * unvetted candidates north and south. Used to colour the Explore map's dots.
 */
import type { Results } from "./data";
import { diverging } from "./layers";

export interface ContrastColumns {
  id: string[];
  lat: number[];
  lon: number[];
  group: string[];
  rel: number[];
  diff: number[];
}

export interface ThermalChecks {
  climate_commit: string;
  contrast: ContrastColumns;
  contrast_groups: { group: string; hemisphere: string; n: number; median_rel: number; share_lower: number }[];
  controls: {
    published: {
      name: string;
      kind: string;
      lat: number;
      lon: number;
      published_ti: number;
      published_lo: number | null;
      published_hi: number | null;
      published_dataset: string;
      source: string;
      themis: number | null;
      tes_night: number | null;
      tes_day: number | null;
      model_dry?: number;
      model_ice?: number;
      model_dry_day?: number;
      model_ice_day?: number;
      ice_depth_m?: number;
    }[];
    exposures: Record<string, Record<string, { difference: number | null; p: number | null; n_a: number; n_b: number; n_bins: number }>>;
    ice_depth_signal: { ice_depth_m: number; apparent_ti: number; excess: number; lat: number; dry_ti: number }[];
  };
  ice_signature: {
    lat: number;
    dry_ti: number;
    local_hour: number;
    depths: { ice_depth_m: number; apparent_ti_median: number; apparent_ti_5: number; apparent_ti_95: number; excess_median: number }[];
  };
  candidate_seasons?: CandidateSeasons;
  contrast_vs_ice_depth?: IceDepthComparison;
  contrast_by_latitude?: { group: string; hemisphere: string; n_locations: number; spearman: number; p: number; bins: { lat0: number; n: number; median_rel: number }[] }[];
}

/** Contrast at each place against the climate model's ice-table depth there (story/make_thermal_checks.py). */
export interface IceDepthComparison {
  model_inertia: number;
  model_albedo: number;
  cases: {
    case: string;
    obliquity: number;
    ls_perihelion: number;
    results: {
      group: string;
      hemisphere: string;
      n_locations: number;
      spearman: number | null;
      p: number | null;
      p_within_latitude: number | null;
      bins: { depth: string; n: number; median_rel: number }[];
    }[];
  }[];
}

export interface SeasonGroup {
  time: "dawn" | "dusk";
  ls: [number, number];
  n: number;
  n_places?: number;
  median: number;
  interval_68: [number, number];
  templates: Record<string, number>;
}

export interface CandidateSeasons {
  per_place?: boolean;
  surface: Record<string, { base_ti: number; fine_fraction: number }>;
  hemispheres: Record<string, Record<string, { n_images: number; n_sites: number; n_places?: number; median_difference: number; groups: SeasonGroup[]; group_chi2?: Record<string, { chi2: number; dof: number }> }>>;
}

/** Relative contrast at which the colour saturates (±10%). */
export const CONTRAST_LIMIT = 0.1;

/** The map's tint: results index and colour of each image with a contrast whose group is shown. */
export function contrastTint(results: Results, c: ContrastColumns, groups: (g: string) => boolean): { index: number[]; color: string[] } {
  const where = new Map<string, number>();
  results.id.forEach((id, i) => where.set(id, i));
  const index: number[] = [];
  const color: string[] = [];
  c.id.forEach((id, k) => {
    const i = where.get(id);
    if (i === undefined || !groups(c.group[k]) || !Number.isFinite(c.rel[k])) return;
    index.push(i);
    color.push(`rgb(${diverging(c.rel[k], CONTRAST_LIMIT).join(",")})`);
  });
  return { index, color };
}
