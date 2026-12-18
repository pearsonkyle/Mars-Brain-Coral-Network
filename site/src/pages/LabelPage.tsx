import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { pdsPaths } from "../hirise";
import { loadResults, type Results } from "../map/data";
import {
  cleanLabeler, isSetName, type Item, type Label, LABELS, type LabelRow, type LabelSet, labelsToCsv, parseLabelsCsv, setItems,
  stratifiedSample, summarise,
} from "../label/sample";

const BASE = import.meta.env.BASE_URL;
const STORE = "bcn-labels-v1";
const KEYS: Record<string, Label> = { y: "yes", m: "maybe", n: "no", s: "skip" };
const NAMES: Record<Label, string> = { yes: "Brain coral (Y)", maybe: "Maybe (M)", no: "Not brain coral (N)", skip: "Can't tell (S)" };

interface Saved {
  labeler: string;
  seed: number;
  per: number;
  labels: Record<string, LabelRow>;
}

function load(): Saved {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE) ?? "null") as Saved | null;
    if (raw && typeof raw.seed === "number" && typeof raw.per === "number" && raw.labels) return raw;
  } catch {
    /* a damaged store starts over */
  }
  return { labeler: "", seed: 1, per: 10, labels: {} };
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  URL.revokeObjectURL(url);
}

function Zoomable({ srcs, alt }: { srcs: string[]; alt: string }) {
  const [zoom, setZoom] = useState(false);
  const [k, setK] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { setZoom(false); setK(0); box.current?.scrollTo(0, 0); }, [srcs]);
  const click = (ev: MouseEvent<HTMLImageElement>) => {
    const r = ev.currentTarget.getBoundingClientRect();
    const fx = (ev.clientX - r.left) / r.width;
    const fy = (ev.clientY - r.top) / r.height;
    setZoom(!zoom);
    // At full size the browse image is 2048 px wide: scroll so the clicked spot stays under the pointer.
    requestAnimationFrame(() => {
      const b = box.current;
      const img = b?.querySelector("img");
      if (!b || !img) return;
      b.scrollTo(fx * img.clientWidth - b.clientWidth / 2, fy * img.clientHeight - b.clientHeight / 2);
    });
  };
  if (k >= srcs.length) return <p className="muted">HiRISE has no browse image for this observation. Open it on HiRISE's site, or skip it.</p>;
  return (
    <div className="label-image" ref={box}>
      <img src={srcs[k]} alt={alt} referrerPolicy="no-referrer" onClick={click} onError={() => setK(k + 1)} className={zoom ? "zoomed" : ""} />
    </div>
  );
}

/** `set`: the name of a fixed list in data/label_sets/ (e.g. "south-thermal") instead of the stratified sample. */
export function LabelPage({ set }: { set?: string } = {}) {
  const [r, setR] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [labelSet, setLabelSet] = useState<LabelSet | null>(null);
  const [saved, setSaved] = useState<Saved>(load);
  const [at, setAt] = useState(0);
  const [blind, setBlind] = useState(true);
  const [note, setNote] = useState<string | null>(null);
  useEffect(() => { loadResults(`${BASE}data/results.json`).then(setR, (e: Error) => setError(e.message)); }, []);
  useEffect(() => {
    setLabelSet(null);
    if (set === undefined) return;
    if (!isSetName(set)) { setError(`No labelling set called "${set.slice(0, 40)}".`); return; }
    fetch(`${BASE}data/label_sets/${set}.json`)
      .then((res) => { if (!res.ok) throw new Error(`No labelling set called "${set}".`); return res.json() as Promise<LabelSet>; })
      .then(setLabelSet, (e: Error) => setError(e.message));
  }, [set]);
  useEffect(() => { localStorage.setItem(STORE, JSON.stringify(saved)); }, [saved]);
  const items: Item[] = useMemo(() => {
    if (!r) return [];
    if (set !== undefined) return labelSet ? setItems(r, labelSet) : [];
    return stratifiedSample(r, saved.per, saved.seed);
  }, [r, set, labelSet, saved.per, saved.seed]);
  useEffect(() => {
    // Open on the first image not yet labelled.
    const k = items.findIndex((x) => !saved.labels[x.id]);
    setAt(k < 0 ? 0 : k);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [items]);
  const item = items[at];
  const srcs = useMemo(() => (item ? [pdsPaths(item.id).nomap, pdsPaths(item.id).browse] : []), [item]);
  const put = useCallback(
    (label: Label) => {
      if (!item) return;
      const row: LabelRow = { id: item.id, label, stratum: item.stratum, labeler: cleanLabeler(saved.labeler), date: new Date().toISOString().slice(0, 10) };
      setSaved((s) => ({ ...s, labels: { ...s.labels, [item.id]: row } }));
      setAt((k) => Math.min(items.length - 1, k + 1));
    },
    [item, items.length, saved.labeler],
  );
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement || ev.metaKey || ev.ctrlKey) return;
      const k = ev.key.toLowerCase();
      if (KEYS[k]) put(KEYS[k]);
      else if (ev.key === "ArrowLeft") setAt((a) => Math.max(0, a - 1));
      else if (ev.key === "ArrowRight") setAt((a) => Math.min(items.length - 1, a + 1));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [put, items.length]);
  const rows = useMemo(() => items.map((x) => saved.labels[x.id]).filter(Boolean), [items, saved.labels]);
  const summary = useMemo(() => summarise(rows), [rows]);
  const importCsv = async (f: File | undefined) => {
    if (!f) return;
    if (f.size > 2e6) return setNote("That file is over 2 MB; a labels file is a few kB.");
    try {
      const got = parseLabelsCsv(await f.text());
      setSaved((s) => ({ ...s, labels: { ...s.labels, ...Object.fromEntries(got.map((x) => [x.id, x])) } }));
      setNote(`Read ${got.length} labels.`);
    } catch (e) {
      setNote((e as Error).message);
    }
  };
  if (error) return <div className="message">Could not load the search results ({error}).</div>;
  if (!r) return <div className="message">Loading…</div>;
  const i = item ? r.id.indexOf(item.id) : -1;
  const p = item ? pdsPaths(item.id) : null;
  const next = items[at + 1];
  const done = rows.length;
  return (
    <article className="about story label">
      <h1>{labelSet ? labelSet.title : "Label images"}</h1>
      {labelSet ? (
        <p className="lede">
          {labelSet.description} Labels stay in this browser until you download them, and count in the general sample too.{" "}
          <a href="#/analyze/label">Back to the general sample</a>.
        </p>
      ) : (
        <p className="lede">
          The classifier's precision was measured almost only at 30–50°N, and nobody has looked for brain coral it missed. This draws a
          fixed sample: unchecked images from every latitude zone and confidence tier, plus images at 30–50° the classifier did not flag.
          Labels stay in this browser until you download them. Send the CSV (or open a pull request adding it to{" "}
          <code>story/data/labels/</code>) and the story's precision and recall take it in. A set for one question:{" "}
          <a href="#/analyze/label?set=south-thermal">southern candidates for the thermal tests</a> (30 images).
        </p>
      )}
      <div className="estimate-controls">
        <label className="slider">Your name or initials<input value={saved.labeler} maxLength={40} onChange={(e) => setSaved({ ...saved, labeler: e.target.value })} placeholder="for the CSV" /></label>
        {!labelSet && (
          <>
            <label className="slider">Sample seed (everyone with the same seed sees the same images)
              <input inputMode="numeric" value={saved.seed} onChange={(e) => { const v = Math.floor(Number(e.target.value)); if (Number.isFinite(v) && v >= 0 && v < 1e9) setSaved({ ...saved, seed: v }); }} />
            </label>
            <label className="slider">Images per group
              <select value={saved.per} onChange={(e) => setSaved({ ...saved, per: Number(e.target.value) })}>
                {[5, 10, 20, 40].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </label>
          </>
        )}
        <label className="toggle"><input type="checkbox" checked={blind} onChange={(e) => setBlind(e.target.checked)} />Blind (hide latitude and the classifier's tier)</label>
      </div>
      {item && p && (
        <section className="label-card" aria-label="Image to label">
          <div className="label-head">
            <strong>{at + 1} of {items.length}</strong>
            <span className="muted">{item.id}{!blind && ` · ${r.lat[i].toFixed(1)}° · ${item.stratum}`}</span>
            {saved.labels[item.id] && <span className="chip" style={{ background: "#98a2ae" }}>{saved.labels[item.id].label}</span>}
          </div>
          <Zoomable srcs={srcs} alt={`HiRISE browse image ${item.id}`} />
          {next && <link rel="prefetch" as="image" href={pdsPaths(next.id).nomap} />}
          <p className="muted">Click to see it at full size and scroll. This is HiRISE's unprojected browse image, about 3 m per pixel, so 20 m cells are some 7 pixels across: if in doubt, <a href={p.page} target="_blank" rel="noreferrer">open the full image ↗</a> or answer "Can't tell".</p>
          <div className="label-buttons">
            {LABELS.map((l) => (
              <button key={l} className={l === "yes" ? "button" : "button secondary"} onClick={() => put(l)}>{NAMES[l]}</button>
            ))}
          </div>
          <div className="label-buttons">
            <button className="button secondary" onClick={() => setAt(Math.max(0, at - 1))} disabled={at === 0}>← Back</button>
            <button className="button secondary" onClick={() => setAt(Math.min(items.length - 1, at + 1))} disabled={at >= items.length - 1}>Next →</button>
          </div>
        </section>
      )}
      <section>
        <h2>Your labels so far ({done} of {items.length})</h2>
        {summary.length ? (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Group</th><th>Labelled</th><th>Brain coral</th><th>1σ range</th></tr></thead>
              <tbody>
                {summary.map((s) => (
                  <tr key={s.stratum}><td>{s.stratum === "recall" ? "Not flagged, 30–50°" : s.stratum}</td><td>{s.n}</td><td>{(100 * s.value).toFixed(0)}%</td><td>{(100 * s.lo).toFixed(0)}–{(100 * s.hi).toFixed(0)}%</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <p className="muted">Nothing yet. Keys: Y yes, M maybe, N no, S can't tell, ← → to move.</p>}
        <p className="muted">Precision per group is the share called brain coral (maybe counts ½); "Not flagged" estimates what the classifier misses. The range is Wilson's score interval.</p>
        <div className="label-buttons">
          <button className="button" disabled={!done} onClick={() => download(`brain-coral-labels-${cleanLabeler(saved.labeler).replace(/ /g, "_") || "anon"}-${labelSet ? labelSet.name : `seed${saved.seed}`}.csv`, labelsToCsv(rows))}>Download CSV</button>
          <label className="button secondary">Add labels from a CSV<input type="file" accept=".csv,text/csv" hidden onChange={(e) => importCsv(e.target.files?.[0])} /></label>
        </div>
        {note && <p className="muted" role="status">{note}</p>}
      </section>
    </article>
  );
}
