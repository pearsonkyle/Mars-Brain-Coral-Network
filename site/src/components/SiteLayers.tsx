import { useCallback, useEffect, useMemo, useState } from "react";
import { decodeGrid, diverging, placeBox, type Measurement, outsideRange, sequential, type SiteEntry, type SiteIndex, type SiteLayers } from "../map/layers";
import { GridCanvas, useMaskGrid, usePngGrid } from "./GridOverlay";

const BASE = import.meta.env.BASE_URL;
export const NIGHT_LIMIT = 1; // K at the ends of the colour ramp
const ROCK_MAX = 40000; // rocks of 1 m and more per km² at the bright end (the surveyed scenes' 95th percentile is 23,000 to 35,000)

let indexPromise: Promise<SiteIndex> | null = null;
export function loadSiteIndex(): Promise<SiteIndex> {
  indexPromise ??= fetch(`${BASE}data/sites/index.json`).then((r) => {
    if (!r.ok) throw new Error(`index.json: ${r.status}`);
    return r.json();
  });
  return indexPromise;
}

export function useSite(id: string): { entry: SiteEntry | null; layers: SiteLayers | null } {
  const [entry, setEntry] = useState<SiteEntry | null>(null);
  const [layers, setLayers] = useState<SiteLayers | null>(null);
  useEffect(() => {
    let cancelled = false;
    setEntry(null);
    setLayers(null);
    loadSiteIndex()
      .then((idx) => {
        if (cancelled) return;
        const e = idx[id] ?? null;
        setEntry(e);
        if (e?.layers.length) {
          return fetch(`${BASE}data/sites/${id}.json`).then((r) => (r.ok ? r.json() : null)).then((l) => !cancelled && setLayers(l));
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [id]);
  return { entry, layers };
}

export type LayerChoice = "mask" | "inertia" | "night" | "crism" | "survey" | "mms" | "cassis" | "valid" | "none";

/** An overlay set on the classifier's tile grid (story/overlays.py and make_crism.py write them). */
export interface CrismIndex {
  sub: number;
  params: Record<string, { label: string; lo: number; hi: number }>;
  images: Record<string, { vetting: string; product?: string; ls?: number; pixel_m?: number; share_of_image?: number; shape: [number, number];
    caption?: string; files: Record<string, string>; stats?: Record<string, { inside: number; around: number; random_lo: number; random_hi: number }> }>;
}

/** The overlay sets the image panel offers: folder under data/, button label and the parameter shown first. */
export const OVERLAY_SETS = {
  crism: { dir: "crism", label: "CRISM", first: "BD1900R2" },
  survey: { dir: "survey", label: "CRISM survey", first: "BD1900R2" },
  mms: { dir: "mms", label: "Tianwen-1", first: "BRIGHT" },
  cassis: { dir: "cassis", label: "CaSSIS", first: "COLOUR" },
} as const;
export type OverlaySet = keyof typeof OVERLAY_SETS;

/** The parameter to show: the one asked for when this image has it, else the first it does have (sets differ per image). */
export function overlayParam(files: Record<string, string>, wanted: string): string {
  return wanted in files ? wanted : (Object.keys(files)[0] ?? wanted);
}

const overlayPromises = new Map<string, Promise<CrismIndex | null>>();
/** The index of one overlay set, if it holds this image. */
export function useOverlays(set: OverlaySet, id: string): CrismIndex | null {
  const [idx, setIdx] = useState<CrismIndex | null>(null);
  const dir = OVERLAY_SETS[set].dir;
  useEffect(() => {
    if (!overlayPromises.has(dir))
      overlayPromises.set(dir, fetch(`${BASE}data/${dir}/index.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null));
    let cancelled = false;
    overlayPromises.get(dir)!.then((d) => !cancelled && setIdx(d));
    return () => {
      cancelled = true;
    };
  }, [dir, id]);
  return idx && idx.images[id] ? idx : null;
}
export const useCrism = (id: string) => useOverlays("crism", id);

export const CRISM_DEFAULT = "BD1900R2";

/** 2nd and 98th percentiles of the data bytes (255 = no data), so each image's own range fills the colour ramp. */
export function byteStretch(v: Uint8Array): [number, number] | null {
  const hist = new Array(255).fill(0);
  let n = 0;
  for (const b of v) if (b !== 255) { hist[b]++; n++; }
  if (!n) return null;
  const at = (q: number) => {
    let c = 0;
    for (let k = 0; k < 255; k++) if ((c += hist[k]) >= q * n) return k;
    return 254;
  };
  const lo = at(0.02), hi = at(0.98);
  return [lo, Math.max(hi, lo + 1)];
}

/** One CRISM summary parameter over the image, on the mask's tiles split sub x sub, with the brain coral outline. */
export function CrismLayer({ id, crism, param, dir = "crism" }: { id: string; crism: CrismIndex; param: string; dir?: string }) {
  const im = crism.images[id];
  const p = crism.params[param];
  const g = usePngGrid(im.files[param] ? `${BASE}data/${dir}/${im.files[param]}` : null);
  const mask = useMaskGrid(`${BASE}data/masks/${id}.png`);
  const stretch = useMemo(() => (g ? byteStretch(g.v) : null), [g]);
  const color = useCallback(
    (i: number) => (g && stretch && g.v[i] !== 255 ? sequential(g.v[i], stretch[0], stretch[1]) : null),
    [g, stretch],
  );
  if (!g || !p) return null;
  return (
    <>
      <GridCanvas w={g.w} h={g.h} color={color} alpha={225} sizeAs={[g.w / crism.sub, g.h / crism.sub]} />
      {mask && <GridCanvas w={mask.w} h={mask.h} color={() => null} outline={mask.on} />}
    </>
  );
}

export function CrismControls({ id, crism, param, setParam, dir = "crism" }: { id: string; crism: CrismIndex; param: string; setParam: (p: string) => void; dir?: string }) {
  const im = crism.images[id];
  const p = crism.params[param];
  const st = im.stats?.[param];
  const g = usePngGrid(im.files[param] ? `${BASE}data/${dir}/${im.files[param]}` : null);
  const stretch = useMemo(() => (g ? byteStretch(g.v) : null), [g]);
  const val = (b: number) => fmt(p.lo + (b / 254) * (p.hi - p.lo));
  return (
    <div className="layer-legend">
      <label className="crism-pick">
        Parameter{" "}
        <select value={param} onChange={(e) => setParam(e.target.value)}>
          {Object.keys(im.files).map((k) => <option key={k} value={k}>{crism.params[k]?.label ?? k} ({k})</option>)}
        </select>
      </label>
      <div className="ramp" style={{ background: `linear-gradient(90deg, rgb(${sequential(0, 0, 1).join(",")}), rgb(${sequential(1, 0, 1).join(",")}))` }} />
      <div className="ramp-ticks"><span>{stretch ? val(stretch[0]) : p.lo}</span><span>this image's 2–98% range</span><span>{stretch ? val(stretch[1]) : p.hi}</span></div>
      {st && (
        <p className="muted">
          Brain coral {fmt(st.inside)}, rest {fmt(st.around)}, moved outlines {fmt(st.random_lo)} to {fmt(st.random_hi)}.
        </p>
      )}
      {im.caption ? (
        <p className="muted">{im.caption}</p>
      ) : (
        <p className="muted">
          CRISM {im.product} ({im.pixel_m} m pixels, Ls {im.ls?.toFixed(0)}, {Math.round((im.share_of_image ?? 0) * 100)}% of the image),
          averaged over quarter tiles. White line: brain coral. Across 9 places CRISM finds no hydration, mineral, dust or grain
          size difference; it sees only the top millimetre.
        </p>
      )}
    </div>
  );
}

/** The chosen layer drawn over the browse image, on the classifier's tile grid. */
export function ImageLayer({ id, choice, layers, hasMask }: { id: string; choice: LayerChoice; layers: SiteLayers | null; hasMask: boolean }) {
  const mask = useMaskGrid(hasMask ? `${BASE}data/masks/${id}.png` : null);
  const grid = layers?.grid;
  const n = grid ? grid[0] * grid[1] : 0;
  const night = useMemo(() => (layers?.layers.themis_night && n ? decodeGrid(layers.layers.themis_night, n) : null), [layers, n]);
  const valid = useMemo(() => (layers?.layers.valid && n ? decodeGrid(layers.layers.valid, n) : null), [layers, n]);
  const outline = mask && grid && mask.w === grid[1] && mask.h === grid[0] ? mask.on : null;
  const nightColor = useCallback(
    (i: number) => (night && Number.isFinite(night[i]) && (!valid || valid[i]) ? diverging(night[i], NIGHT_LIMIT) : null),
    [night, valid],
  );
  const validColor = useCallback((i: number) => (valid && !valid[i] ? ([230, 80, 80] as [number, number, number]) : null), [valid]);
  const maskColor = useCallback((i: number) => (mask?.on[i] ? ([46, 230, 168] as [number, number, number]) : null), [mask]);
  if (choice === "none") return null;
  const ti = layers?.layers.themis_ti;
  if (choice === "inertia" && ti) {
    const b = placeBox(ti.map, ti.image);
    return (
      <>
        <img className="ti-overlay" src={`${BASE}data/sites/${ti.src}`} alt="" aria-hidden="true"
          style={{ left: `${b.left}%`, top: `${b.top}%`, width: `${b.width}%`, height: `${b.height}%` }} />
        {mask && <GridCanvas w={mask.w} h={mask.h} color={() => null} outline={mask.on} />}
      </>
    );
  }
  if (choice === "mask" && mask) return <GridCanvas w={mask.w} h={mask.h} color={maskColor} alpha={170} />;
  if (choice === "night" && grid && night) return <GridCanvas w={grid[1]} h={grid[0]} color={nightColor} outline={outline} />;
  if (choice === "valid" && grid && valid) return <GridCanvas w={grid[1]} h={grid[0]} color={validColor} outline={outline} alpha={150} />;
  return null;
}

export function InertiaLegend({ layers }: { layers: SiteLayers }) {
  const l = layers.layers.themis_ti;
  if (!l) return null;
  const pct = (v: number | null) => (v === null || !l.ti_other ? "–" : `${v.toFixed(0)} (${(100 * (v / l.ti_other - 1)).toFixed(1)}%)`);
  return (
    <div className="layer-legend">
      <div className="ramp" style={{ background: "linear-gradient(90deg, rgb(40,90,220), rgb(245,245,245), rgb(220,50,40))" }} />
      <div className="ramp-ticks"><span>{Math.round(l.scale[0] * 100)}%</span><span>image median</span><span>+{Math.round(l.scale[1] * 100)}%</span></div>
      <p className="muted">
        THEMIS thermal inertia (100 m) over the median of the image's other tiles. White line: brain coral. Brain coral{" "}
        {pct(l.ti_brain)}, rest of the image {l.ti_other?.toFixed(0) ?? "–"}, ground 2–6 km out {pct(l.ti_far_2_6km)}: the
        ground further away is not lower, so the low inertia belongs to the patches themselves. Map: thermal survey
        (Mars-Liquid-Water-Climatology, site_overlays.py).
      </p>
    </div>
  );
}

export function NightLegend({ layers }: { layers: SiteLayers }) {
  const l = layers.layers.themis_night;
  if (!l) return null;
  const stops = [-1, -0.5, 0, 0.5, 1];
  return (
    <div className="layer-legend">
      <div className="ramp" style={{ background: `linear-gradient(90deg, ${stops.map((s) => `rgb(${diverging(s, NIGHT_LIMIT).join(",")})`).join(", ")})` }} />
      <div className="ramp-ticks"><span>−{NIGHT_LIMIT} K colder</span><span>image median</span><span>+{NIGHT_LIMIT} K</span></div>
      <p className="muted">
        Night brightness temperature per 128 m tile minus the image's median, averaged over {l.images.length} THEMIS night
        image{l.images.length === 1 ? "" : "s"} (100 m pixels, so neighbouring tiles share them). White line: brain coral.
        Tiles without image data are left out.
      </p>
    </div>
  );
}

const fmt = (v: number | null): string => (v === null ? "–" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(2));

export function Measurements({ rows }: { rows: Measurement[] }) {
  if (!rows.length) return null;
  return (
    <div className="site-measure">
      <h3>Measured here</h3>
      <table>
        <thead>
          <tr><th>Factor</th><th>Brain coral</th><th>Rest of image</th><th>Chance range</th></tr>
        </thead>
        <tbody>
          {rows.map((m) => {
            const out = outsideRange(m);
            return (
              <tr key={m.label + m.source}>
                <td>{m.label}{m.unit && m.unit !== "ratio" ? ` (${m.unit})` : ""}<br /><span className="muted">{m.source}</span></td>
                <td className={out ? "flag" : undefined}>{fmt(m.inside)}{out ? (out === "below" ? " ▼" : " ▲") : ""}</td>
                <td>{fmt(m.around)}</td>
                <td>{m.random_lo === null ? "–" : `${fmt(m.random_lo)} to ${fmt(m.random_hi)}`}{m.interval ? <span className="muted"> ({m.interval})</span> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted">
        Chance range: the brain coral outline moved to random places in the same image (2.5–97.5%), except where a confidence
        interval is named. ▼▲ mark a value outside it. One image is one sample: the tests across images are on{" "}
        <a href="#/analyze/apart">What sets it apart</a>.
      </p>
    </div>
  );
}

export function RockCropPanel({ layers }: { layers: SiteLayers }) {
  const c = layers.layers.rock_crop;
  if (!c) return null;
  return (
    <figure className="site-rocks rock-crop">
      <h3>Rocks across the brain coral edge</h3>
      <img src={`${BASE}data/sites/${c.src}`} alt={`Rocks detected in a ${Math.round(c.size_m)} m crop across the brain coral edge`} loading="lazy" />
      <figcaption className="muted">
        A {Math.round(c.size_m)} m square of the DTM orthoimage, {Math.round(c.brain_coral_share * 100)}% brain coral, rocks coloured
        inside and outside it: {Math.round(c.density_inside_per_km2).toLocaleString()} per km² inside ({c.rocks_inside}) against{" "}
        {Math.round(c.density_outside_per_km2).toLocaleString()} outside ({c.rocks_outside}), as detected, not matched for slope.
      </figcaption>
    </figure>
  );
}

export function RocksPanel({ layers }: { layers: SiteLayers }) {
  const r = layers.layers.rocks;
  const n = r ? r.grid[0] * r.grid[1] : 0;
  const counts = useMemo(() => (r ? decodeGrid(r, n) : null), [r, n]);
  const mask = useMemo(() => (r ? Uint8Array.from(decodeGrid({ encoding: "uint8", data: r.mask }, n)) : null), [r, n]);
  const color = useCallback(
    (i: number) => (counts && counts[i] > 0 && r ? sequential(counts[i] * r.per_count, 0, ROCK_MAX) : null),
    [counts, r],
  );
  if (!r || !counts) return null;
  return (
    <div className="site-rocks">
      <h3>Rocks of 1 m and more</h3>
      <div className="grid-wrap"><GridCanvas w={r.grid[1]} h={r.grid[0]} color={color} outline={r.kind === "control" ? null : mask} overlay={false} alpha={255} /></div>
      <div className="layer-legend">
        <div className="ramp" style={{ background: `linear-gradient(90deg, ${[0, ROCK_MAX / 2, ROCK_MAX].map((v) => `rgb(${sequential(v, 0, ROCK_MAX).join(",")})`).join(", ")})` }} />
        <div className="ramp-ticks"><span>0</span><span>{(ROCK_MAX / 2).toLocaleString()}</span><span>{ROCK_MAX.toLocaleString()} per km²</span></div>
        <p className="muted">
          {r.kind === "control" ? "A control scene with no brain coral. " : "White line: brain coral. "}
          Rocks found from their shadows on the DTM orthoimage, per 128 m cell, in the orthoimage's own frame (north up, cropped
          to the DTM, so it does not line up exactly with the image above).
        </p>
      </div>
    </div>
  );
}
