/** The search results shown on the map (written by scripts/export_results.py). */

export const STATUS = ["searched", "flagged", "vetted_no", "vetted_maybe", "vetted_yes"] as const;
export type Status = (typeof STATUS)[number];

export const STATUS_LABEL: Record<Status, string> = {
  searched: "Searched, nothing found",
  flagged: "Flagged by the classifier",
  vetted_no: "Checked: not brain coral",
  vetted_maybe: "Checked: maybe",
  vetted_yes: "Checked: brain coral",
};

export interface Results {
  count: number;
  id: string[];
  lat: Float32Array;
  lon: Float32Array;
  status: Uint8Array;
  scale: (number | null)[];
  tiles: Int32Array;
  coverage: Float32Array;
  date: string[];
  title: string[];
  mask: Uint8Array;
  comment: string[];
}

interface RawResults {
  statuses: string[];
  count: number;
  columns: {
    id: string[]; lat: number[]; lon: number[]; status: number[]; scale: (number | null)[]; tiles: number[];
    coverage: number[]; date: string[]; title: string[]; mask: number[]; comment: string[];
  };
}

export function parseResults(raw: RawResults): Results {
  const c = raw.columns;
  const n = raw.count;
  for (const [k, v] of Object.entries(c)) if (v.length !== n) throw new Error(`column ${k} has ${v.length} rows, expected ${n}`);
  if (raw.statuses.join() !== STATUS.join()) throw new Error("unexpected status codes");
  return {
    count: n,
    id: c.id,
    lat: Float32Array.from(c.lat),
    lon: Float32Array.from(c.lon),
    status: Uint8Array.from(c.status),
    scale: c.scale,
    tiles: Int32Array.from(c.tiles),
    coverage: Float32Array.from(c.coverage),
    date: c.date,
    title: c.title,
    mask: Uint8Array.from(c.mask),
    comment: c.comment,
  };
}

export async function loadResults(url: string): Promise<Results> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  return parseResults((await resp.json()) as RawResults);
}

export interface LatBin {
  lat0: number;
  searched: number;
  flagged: number;
  confirmed: number;
}

/** Images per latitude bin; "flagged" counts flagged and vetted, "confirmed" only vetted yes. */
export function latitudeBins(r: Results, width = 5): LatBin[] {
  const bins: LatBin[] = [];
  for (let lat0 = -90; lat0 < 90; lat0 += width) bins.push({ lat0, searched: 0, flagged: 0, confirmed: 0 });
  for (let i = 0; i < r.count; i++) {
    const b = bins[Math.min(bins.length - 1, Math.max(0, Math.floor((r.lat[i] + 90) / width)))];
    b.searched++;
    if (r.status[i] !== 0 && r.status[i] !== 2) b.flagged++;
    if (r.status[i] === 4) b.confirmed++;
  }
  return bins;
}

/** Index of the image whose id matches ``query`` (case-insensitive, prefix ok), or -1. */
export function findImage(r: Results, query: string): number {
  const q = query.trim().toUpperCase();
  if (!/^(ESP|PSP)_\d{1,6}(_\d{0,4})?$/.test(q)) return -1;
  const exact = r.id.indexOf(q);
  return exact >= 0 ? exact : r.id.findIndex((id) => id.startsWith(q));
}
