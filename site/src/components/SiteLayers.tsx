import { useCallback, useEffect, useMemo, useState } from "react";
import { decodeGrid, diverging, placeBox, type Measurement, outsideRange, sequential, type SiteEntry, type SiteIndex, type SiteLayers } from "../map/layers";
import { GridCanvas, useMaskGrid } from "./GridOverlay";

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

export type LayerChoice = "mask" | "inertia" | "night" | "valid" | "none";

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

const fmt = (v: number | null) => (v === null ? "–" : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toPrecision(2));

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
