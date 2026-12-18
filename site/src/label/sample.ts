/**
 * Blind labelling of a stratified sample, to measure the classifier's precision where it was never
 * calibrated (outside 30–50°N) and its recall (brain coral in images it did not flag).
 */
import type { Results } from "../map/data";
import { tierOf, TIERS } from "../estimate/rates";

export type Zone = "N30-50" | "S30-50" | "below30" | "above50";
export const ZONES: Zone[] = ["N30-50", "S30-50", "below30", "above50"];
export type Label = "yes" | "maybe" | "no" | "skip";
export const LABELS: Label[] = ["yes", "maybe", "no", "skip"];

export interface Item {
  i: number;
  id: string;
  stratum: string;
}

export interface LabelRow {
  id: string;
  label: Label;
  stratum: string;
  labeler: string;
  date: string;
}

export function zoneOf(lat: number): Zone {
  const a = Math.abs(lat);
  if (a < 30) return "below30";
  if (a >= 50) return "above50";
  return lat > 0 ? "N30-50" : "S30-50";
}

/** mulberry32: a small seeded generator, so everyone who uses the same seed labels the same images. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(a: T[], rand: () => number): T[] {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/**
 * Up to `perStratum` unvetted images from each zone × tier, plus as many unflagged images at 30–50° in either
 * hemisphere ("recall"). The strata take turns in the list, so a labeller who stops early has covered all of them.
 */
export function stratifiedSample(r: Results, perStratum: number, seed: number): Item[] {
  if (!(Number.isInteger(perStratum) && perStratum > 0 && perStratum <= 500)) throw new RangeError("per stratum must be 1 to 500");
  const groups = new Map<string, number[]>();
  for (const z of ZONES) for (const t of TIERS) groups.set(`${z}/${t}`, []);
  groups.set("recall", []);
  for (let i = 0; i < r.count; i++) {
    if (r.status[i] >= 2) continue;
    const t = tierOf(r.coverage[i]);
    if (t !== "none") groups.get(`${zoneOf(r.lat[i])}/${t}`)!.push(i);
    else if (Math.abs(r.lat[i]) >= 30 && Math.abs(r.lat[i]) < 50) groups.get("recall")!.push(i);
  }
  const rand = rng(seed);
  const picks = [...groups.entries()].filter(([, v]) => v.length).map(([k, v]) => [k, shuffle(v, rand).slice(0, perStratum)] as const);
  const out: Item[] = [];
  for (let k = 0; k < perStratum; k++) for (const [s, v] of picks) if (k < v.length) out.push({ i: v[k], id: r.id[v[k]], stratum: s });
  return out;
}

const ID_RE = /^(PSP|ESP)_\d{6}_\d{4}$/;

/** A fixed list of images chosen by a script for one question (site/public/data/label_sets/<name>.json). */
export interface LabelSet {
  name: string;
  title: string;
  description: string;
  items: { id: string; stratum: string }[];
}

export function isSetName(s: string): boolean {
  return /^[a-z0-9][a-z0-9-]{0,39}$/.test(s);
}

/** The set's images in its order, as sample items; images the results lack are dropped. */
export function setItems(r: Results, set: LabelSet): Item[] {
  if (!set || !Array.isArray(set.items)) throw new Error("label set has no items");
  const at = new Map(r.id.map((id, i) => [id, i]));
  return set.items.flatMap((x) => {
    if (!ID_RE.test(x.id) || typeof x.stratum !== "string") throw new Error(`label set: bad item ${JSON.stringify(x).slice(0, 60)}`);
    const i = at.get(x.id);
    return i === undefined ? [] : [{ i, id: x.id, stratum: x.stratum.slice(0, 60) }];
  });
}

export function cleanLabeler(s: string): string {
  return s.replace(/[^\p{L}\p{N} ._-]/gu, " ").replace(/\s+/g, " ").trim().slice(0, 40);
}

export function labelsToCsv(rows: LabelRow[]): string {
  const lines = ["id,label,stratum,labeler,date"];
  for (const r of rows) lines.push([r.id, r.label, r.stratum, cleanLabeler(r.labeler), r.date].join(","));
  return lines.join("\n") + "\n";
}

export function parseLabelsCsv(text: string): LabelRow[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines[0] !== "id,label,stratum,labeler,date") throw new Error("first line must be id,label,stratum,labeler,date");
  return lines.slice(1).map((line, k) => {
    const [id, label, stratum, labeler, date] = line.split(",");
    if (!ID_RE.test(id ?? "")) throw new Error(`row ${k + 2}: id "${id}" is not a HiRISE observation`);
    if (!LABELS.includes(label as Label)) throw new Error(`row ${k + 2}: label must be yes, maybe, no or skip`);
    if (!/^[\w./-]{1,40}$/.test(stratum ?? "")) throw new Error(`row ${k + 2}: bad stratum`);
    return { id, label: label as Label, stratum, labeler: cleanLabeler(labeler ?? ""), date: (date ?? "").slice(0, 10) };
  });
}

/** Wilson score interval at 1σ (z = 1), the same width as the ± errors elsewhere on the site. */
export function wilson(k: number, n: number, z = 1): [number, number] {
  if (n === 0) return [0, 1];
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

export interface StratumSummary {
  stratum: string;
  n: number;
  value: number;
  lo: number;
  hi: number;
}

/** Share called brain coral per stratum (maybe counts ½, skips are left out), with its Wilson interval. */
export function summarise(rows: LabelRow[]): StratumSummary[] {
  const m = new Map<string, { n: number; k: number }>();
  for (const r of rows) {
    if (r.label === "skip") continue;
    const s = m.get(r.stratum) ?? { n: 0, k: 0 };
    s.n++;
    s.k += r.label === "yes" ? 1 : r.label === "maybe" ? 0.5 : 0;
    m.set(r.stratum, s);
  }
  return [...m.entries()].sort().map(([stratum, { n, k }]) => {
    const [lo, hi] = wilson(k, n);
    return { stratum, n, value: k / n, lo, hi };
  });
}
