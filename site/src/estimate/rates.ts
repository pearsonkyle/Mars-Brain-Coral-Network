/**
 * Detection rates as story/make_story.py computes them, so a reader can change the choices and see
 * what moves. The tests check that the default choices give make_story.py's numbers exactly.
 */
import type { Results } from "../map/data";

export type Tier = "strong" | "moderate" | "weak" | "none";
export const TIERS: Exclude<Tier, "none">[] = ["strong", "moderate", "weak"];

/** Status codes of results.json: searched, flagged, vetted_no, vetted_maybe, vetted_yes. */
const VETTED_NO = 2;
const VETTED_MAYBE = 3;
const VETTED_YES = 4;

/** Tier from the share of the image the segmentation marked, in percent (make_story.tier_of). */
export function tierOf(coveragePct: number): Tier {
  if (coveragePct > 2) return "strong";
  if (coveragePct >= 0.5) return "moderate";
  if (coveragePct >= 0.05) return "weak";
  return "none";
}

export const isVetted = (status: number): boolean => status >= VETTED_NO;

export function vettedWeight(status: number, maybeWeight: number): number {
  if (status === VETTED_YES) return 1;
  if (status === VETTED_MAYBE) return maybeWeight;
  return 0;
}

export type Precision = Record<Exclude<Tier, "none">, { n: number; precision: number }>;

/** Share of vetted images in each tier that people called brain coral. */
export function tierPrecision(r: Results, maybeWeight: number, keep: (i: number) => boolean = () => true): Precision {
  const sum = { strong: 0, moderate: 0, weak: 0 };
  const n = { strong: 0, moderate: 0, weak: 0 };
  for (let i = 0; i < r.count; i++) {
    if (!isVetted(r.status[i]) || !keep(i)) continue;
    const t = tierOf(r.coverage[i]);
    if (t === "none") continue;
    sum[t] += vettedWeight(r.status[i], maybeWeight);
    n[t]++;
  }
  const out = {} as Precision;
  for (const t of TIERS) out[t] = { n: n[t], precision: n[t] ? sum[t] / n[t] : 0 };
  return out;
}

export interface RateRow {
  lo: number;
  hi: number;
  n: number;
  expected: number;
  rate: number;
  err: number;
}

/** Share of images with brain coral per bin of x, with the Bernoulli counting error. NaN in x is skipped. */
export function rateBy(x: ArrayLike<number>, w: ArrayLike<number>, edges: number[]): RateRow[] {
  const rows: RateRow[] = [];
  for (let k = 0; k + 1 < edges.length; k++) {
    const lo = edges[k];
    const hi = edges[k + 1];
    let n = 0;
    let s = 0;
    let v = 0;
    for (let i = 0; i < x.length; i++) {
      if (!(x[i] >= lo && x[i] < hi)) continue;
      n++;
      s += w[i];
      v += w[i] * (1 - w[i]);
    }
    rows.push({ lo, hi, n, expected: s, rate: n ? s / n : 0, err: n ? Math.sqrt(v) / n : 0 });
  }
  return rows;
}

/** Where a peaked profile crosses half its maximum, by linear interpolation (make_story.half_max_band). */
export function halfMaxBand(centres: number[], rate: number[]): [number, number] {
  let k = 0;
  for (let i = 1; i < rate.length; i++) if (rate[i] > rate[k]) k = i;
  const half = rate[k] / 2;
  let lo = k;
  while (lo > 0 && rate[lo - 1] >= half) lo--;
  let hi = k;
  while (hi < rate.length - 1 && rate[hi + 1] >= half) hi++;
  const cross = (a: number, b: number): number =>
    a < 0 || a >= rate.length || rate[a] === rate[b]
      ? centres[b]
      : centres[a] + ((half - rate[a]) * (centres[b] - centres[a])) / (rate[b] - rate[a]);
  return [cross(lo - 1, lo), cross(hi + 1, hi)];
}

export interface Env {
  count: number;
  columns: { ci_0_1: (number | null)[]; ci_1_5: (number | null)[]; ci_5: (number | null)[]; elev_m: (number | null)[]; slope_deg_2km: (number | null)[] };
}

export type Unvetted = "tier" | "hemisphere" | "zero";

export interface Options {
  /** Weight of a "maybe" from people's vetting. */
  maybeWeight: number;
  /** Unvetted images: the tier's precision, the tier's precision scaled to each hemisphere's vetting, or nothing (vetted only). */
  unvetted: Unvetted;
  binDeg: number;
  /** Keep only images whose SWIM 1–5 m ice consistency is at least this (null: no filter). */
  ci15Min: number | null;
  slopeMax: number | null;
  elevMin: number | null;
  elevMax: number | null;
}

export const DEFAULTS: Options = { maybeWeight: 0.5, unvetted: "tier", binDeg: 2.5, ci15Min: null, slopeMax: null, elevMin: null, elevMax: null };

export interface Estimate {
  rows: RateRow[];
  band: { N: [number, number]; S: [number, number] };
  bandRate: { N: number; S: number };
  bandImages: { N: number; S: number };
  precision: Precision;
  /** Brain coral found per brain coral predicted among each hemisphere's vetted, tiered images. */
  calibration: { N: number | null; S: number | null };
  kept: number;
}

const LAT_EDGE = 60;
const BAND: [number, number] = [30, 50];

export function estimate(r: Results, env: Env, o: Options): Estimate {
  if (env.count !== r.count) throw new Error(`env.json has ${env.count} images, results.json ${r.count}`);
  if (!(o.binDeg > 0 && o.binDeg <= 10)) throw new RangeError("bin width must be from 0 to 10 degrees");
  if (!(o.maybeWeight >= 0 && o.maybeWeight <= 1)) throw new RangeError("maybe weight must be from 0 to 1");
  const c = env.columns;
  const filtered = o.ci15Min !== null || o.slopeMax !== null || o.elevMin !== null || o.elevMax !== null;
  const keep = (i: number): boolean => {
    if (!filtered) return true;
    const elev = c.elev_m[i];
    if (elev === null) return false;
    if (o.ci15Min !== null && (c.ci_1_5[i] ?? -1) < o.ci15Min) return false;
    if (o.slopeMax !== null && (c.slope_deg_2km[i] ?? Infinity) > o.slopeMax) return false;
    if (o.elevMin !== null && elev < o.elevMin) return false;
    if (o.elevMax !== null && elev > o.elevMax) return false;
    return true;
  };
  const precision = tierPrecision(r, o.maybeWeight);
  const tierWeight = (i: number) => {
    const t = tierOf(r.coverage[i]);
    return t === "none" ? 0 : precision[t].precision;
  };
  const calibration = { N: null as number | null, S: null as number | null };
  for (const h of ["N", "S"] as const) {
    let found = 0;
    let predicted = 0;
    for (let i = 0; i < r.count; i++) {
      if (!isVetted(r.status[i]) || tierOf(r.coverage[i]) === "none" || (h === "N") !== r.lat[i] > 0) continue;
      found += vettedWeight(r.status[i], o.maybeWeight);
      predicted += tierWeight(i);
    }
    calibration[h] = predicted > 0 ? found / predicted : null;
  }
  const w = new Float64Array(r.count);
  const lat = new Float64Array(r.count).fill(NaN);
  let kept = 0;
  for (let i = 0; i < r.count; i++) {
    if (!keep(i)) continue;
    kept++;
    lat[i] = r.lat[i];
    if (isVetted(r.status[i])) w[i] = vettedWeight(r.status[i], o.maybeWeight);
    else if (o.unvetted === "zero") w[i] = 0;
    else {
      const scale = o.unvetted === "hemisphere" ? (r.lat[i] > 0 ? calibration.N : calibration.S) ?? 1 : 1;
      w[i] = Math.min(1, tierWeight(i) * scale);
    }
  }
  const edges: number[] = [];
  for (let e = -LAT_EDGE; e <= LAT_EDGE + 1e-9; e += o.binDeg) edges.push(Math.round(e * 1000) / 1000);
  const rows = rateBy(lat, w, edges);
  const centres = rows.map((q) => (q.lo + q.hi) / 2);
  const north = centres.map((x, k) => [x, k] as const).filter(([x]) => x > 0);
  const south = centres.map((x, k) => [x, k] as const).filter(([x]) => x < 0).reverse();
  const bN = halfMaxBand(north.map(([x]) => x), north.map(([, k]) => rows[k].rate));
  const bS = halfMaxBand(south.map(([x]) => -x), south.map(([, k]) => rows[k].rate));
  // The 30–50° band rate counts images with SWIM and MOLA values, as make_story.py's factor table does.
  const bandRate = { N: 0, S: 0 };
  const bandImages = { N: 0, S: 0 };
  for (let i = 0; i < r.count; i++) {
    if (Number.isNaN(lat[i]) || c.elev_m[i] === null) continue;
    const a = Math.abs(lat[i]);
    if (a < BAND[0] || a >= BAND[1]) continue;
    const h = lat[i] > 0 ? "N" : "S";
    bandRate[h] += w[i];
    bandImages[h]++;
  }
  for (const h of ["N", "S"] as const) bandRate[h] = bandImages[h] ? bandRate[h] / bandImages[h] : 0;
  return { rows, band: { N: bN, S: [-bS[1], -bS[0]] }, bandRate, bandImages, precision, calibration, kept };
}
