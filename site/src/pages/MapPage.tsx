import { useEffect, useMemo, useState } from "react";
import { pdsPaths } from "../hirise";
import { findImage, latitudeBins, loadResults, STATUS, STATUS_LABEL, type Results } from "../map/data";
import { MarsMap, STATUS_STYLE } from "../map/MarsMap";
import { CrismControls, CrismLayer, ImageLayer, InertiaLegend, type LayerChoice, Measurements, NightLegend, OVERLAY_SETS, overlayParam, type OverlaySet, RockCropPanel, RocksPanel, useOverlays, useSite } from "../components/SiteLayers";
import { diverging, SITE_NOTES } from "../map/layers";
import { CONTRAST_LIMIT, contrastTint, type ThermalChecks } from "../map/thermal";

const BASE = import.meta.env.BASE_URL;

function LatitudeChart({ results }: { results: Results }) {
  const bins = useMemo(() => latitudeBins(results, 5), [results]);
  const max = Math.max(...bins.map((b) => (b.searched ? b.flagged / b.searched : 0)));
  const w = 300, h = 150, pad = 26;
  const bw = (w - pad) / bins.length;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Share of searched images flagged, by latitude">
        {bins.map((b, i) => {
          const frac = b.searched ? b.flagged / b.searched : 0;
          const bh = max ? (frac / max) * (h - 30) : 0;
          const conf = b.searched ? ((b.confirmed / b.searched) / (max || 1)) * (h - 30) : 0;
          return (
            <g key={b.lat0}>
              <rect x={pad + i * bw + 0.5} y={h - 18 - bh} width={bw - 1} height={bh} fill={STATUS_STYLE[1].color} opacity={0.85}>
                <title>{`${b.lat0}° to ${b.lat0 + 5}°: ${b.flagged} of ${b.searched} images flagged`}</title>
              </rect>
              <rect x={pad + i * bw + 0.5} y={h - 18 - conf} width={bw - 1} height={conf} fill={STATUS_STYLE[4].color} />
            </g>
          );
        })}
        {[-60, -30, 0, 30, 60].map((lat) => (
          <text key={lat} x={pad + ((lat + 90) / 5) * bw} y={h - 4} className="tick" textAnchor="middle">{`${lat}°`}</text>
        ))}
        <text x={pad - 4} y={14} className="tick" textAnchor="end">{`${Math.round(max * 100)}%`}</text>
        <text x={pad - 4} y={h - 18} className="tick" textAnchor="end">0</text>
      </svg>
      <figcaption>Share of searched images flagged (orange) and confirmed (green), by latitude.</figcaption>
    </figure>
  );
}

function Detail({ results, i, onClose }: { results: Results; i: number; onClose: () => void }) {
  const id = results.id[i];
  const p = pdsPaths(id);
  const [choice, setChoice] = useState<LayerChoice>("mask");
  const { entry, layers } = useSite(id);
  const sets = { crism: useOverlays("crism", id), survey: useOverlays("survey", id), mms: useOverlays("mms", id), cassis: useOverlays("cassis", id) };
  // An overlay chosen on one image may not exist for the next: fall back to the mask there.
  const set = choice in OVERLAY_SETS && sets[choice as OverlaySet] ? (choice as OverlaySet) : null;
  const shown: LayerChoice = set || !(choice in OVERLAY_SETS) ? choice : "mask";
  const overlay = set ? sets[set] : null;
  const [picked, setPicked] = useState<Partial<Record<OverlaySet, string>>>({});
  const param = set && overlay ? overlayParam(overlay.images[id]?.files ?? {}, picked[set] ?? OVERLAY_SETS[set].first) : "";
  const setParam = (v: string) => set && setPicked((old) => ({ ...old, [set]: v }));
  const [thumbOk, setThumbOk] = useState(true);
  useEffect(() => setThumbOk(true), [id]);
  const s = results.status[i];
  const hasMask = results.mask[i] === 1;
  return (
    <aside className="detail" aria-label={`Details for ${id}`}>
      <button className="close" onClick={onClose} aria-label="Close">×</button>
      <span className="chip" style={{ background: STATUS_STYLE[s].color }}>{STATUS_LABEL[STATUS[s]]}</span>
      <h2>{id}</h2>
      {results.title[i] && <p className="lede">{results.title[i]}</p>}
      <div className="thumb">
        {thumbOk ? (
          <img src={p.thumb} alt={`HiRISE browse image ${id}`} loading="lazy" onError={() => setThumbOk(false)} referrerPolicy="no-referrer" />
        ) : (
          <p className="muted">No preview image.</p>
        )}
        {thumbOk && !set && <ImageLayer id={id} choice={shown} layers={layers} hasMask={hasMask} />}
        {thumbOk && set && overlay && <CrismLayer id={id} crism={overlay} param={param} dir={OVERLAY_SETS[set].dir} />}
      </div>
      {(hasMask || layers || sets.crism || sets.survey || sets.mms || sets.cassis) && (
        <div className="seg layer-seg" role="group" aria-label="Layer over the image">
          {([
            ["mask", "Brain coral", hasMask],
            ["inertia", "Thermal inertia", !!layers?.layers.themis_ti],
            ["night", "Night temperature", !!layers?.layers.themis_night],
            ["crism", OVERLAY_SETS.crism.label, !!sets.crism],
            ["survey", OVERLAY_SETS.survey.label, !!sets.survey],
            ["mms", OVERLAY_SETS.mms.label, !!sets.mms],
            ["cassis", OVERLAY_SETS.cassis.label, !!sets.cassis],
            ["valid", "No-data tiles", !!layers?.layers.valid],
            ["none", "Image only", true],
          ] as [LayerChoice, string, boolean][]).filter(([, , ok]) => ok).map(([k, label]) => (
            <button key={k} className={shown === k ? "button" : "button secondary"} aria-pressed={shown === k} onClick={() => setChoice(k)}>{label}</button>
          ))}
        </div>
      )}
      {shown === "mask" && hasMask && <p className="muted small">Classifier mask: each square is a 128 m tile.</p>}
      {shown === "inertia" && layers && <InertiaLegend layers={layers} />}
      {shown === "night" && layers && <NightLegend layers={layers} />}
      {set && overlay && <CrismControls id={id} crism={overlay} param={param} setParam={setParam} dir={OVERLAY_SETS[set].dir} />}
      {shown === "valid" && <p className="muted small">Red: tiles with image data over less than 95% of their area, left out of every inside-versus-outside comparison.</p>}
      <dl className="facts">
        <div><dt>Latitude</dt><dd>{results.lat[i].toFixed(2)}°</dd></div>
        <div><dt>Longitude</dt><dd>{results.lon[i].toFixed(2)}°E</dd></div>
        <div><dt>Acquired</dt><dd>{results.date[i] || "–"}</dd></div>
        <div><dt>Map scale</dt><dd>{results.scale[i] ? `${results.scale[i]} m/px` : "–"}</dd></div>
        <div><dt>Flagged tiles</dt><dd>{results.tiles[i].toLocaleString()}</dd></div>
        <div><dt>Segmented area</dt><dd>{results.coverage[i] ? `${results.coverage[i].toFixed(1)}%` : "–"}</dd></div>
        {results.comment[i] && <div className="wide"><dt>Reviewer note</dt><dd>{results.comment[i]}</dd></div>}
      </dl>
      {entry && <Measurements rows={entry.rows} />}
      {SITE_NOTES[id] && <p className="note">{SITE_NOTES[id]}</p>}
      {layers?.layers.rock_crop && <RockCropPanel layers={layers} />}
      {layers?.layers.rocks && <RocksPanel layers={layers} />}
      <div className="actions">
        <a className="button" href={`#/analyze/classify?id=${id}`}>Run the classifier on it</a>
        <a href={p.page} target="_blank" rel="noreferrer">HiRISE page ↗</a>
        <a href={p.jp2} rel="noreferrer">RED .JP2</a>
        <a href={p.lbl} rel="noreferrer">.LBL</a>
      </div>
    </aside>
  );
}

function pctOf(t: ThermalChecks, group: string, hemisphere: string): string {
  const g = t.contrast_groups.find((x) => x.group === group && x.hemisphere === hemisphere);
  return g ? `${(100 * g.median_rel).toFixed(1)}% (${g.n})` : "–";
}

export function MapPage({ initialId }: { initialId?: string }) {
  const [results, setResults] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [visible, setVisible] = useState([true, true, true, true, true]);
  const [selected, setSelected] = useState<number | null>(null);
  const [query, setQuery] = useState(initialId ?? "");
  const [focus, setFocus] = useState<{ lon: number; lat: number; token: number } | null>(null);
  const [thermalOn, setThermalOn] = useState(false);
  const [thermal, setThermal] = useState<ThermalChecks | null>(null);
  const [thermalError, setThermalError] = useState<string | null>(null);

  useEffect(() => {
    loadResults(`${BASE}data/results.json`).then(setResults, (e: Error) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!thermalOn || thermal) return;
    fetch(`${BASE}data/thermal_checks.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setThermal, (e: Error) => setThermalError(e.message));
  }, [thermalOn, thermal]);
  const tint = useMemo(
    () => (thermalOn && thermal && results ? contrastTint(results, thermal.contrast, (g) => g !== "maybe") : null),
    [thermalOn, thermal, results],
  );

  const counts = useMemo(() => {
    const c = [0, 0, 0, 0, 0];
    if (results) for (let i = 0; i < results.count; i++) c[results.status[i]]++;
    return c;
  }, [results]);

  const select = (i: number | null, fly = false) => {
    setSelected(i);
    if (i !== null && results) {
      history.replaceState(null, "", `#/explore?id=${results.id[i]}`);
      if (fly) setFocus({ lon: results.lon[i], lat: results.lat[i], token: Date.now() });
    }
  };

  useEffect(() => {
    if (results && initialId) {
      const i = findImage(results, initialId);
      if (i >= 0) select(i, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results]);

  if (error) return <div className="message">Could not load results: {error}</div>;
  if (!results) return <div className="message">Loading 58,000 HiRISE images…</div>;

  const flagged = counts[1] + counts[2] + counts[3] + counts[4];
  return (
    <div className="map-page">
      <MarsMap
        results={results}
        visible={visible}
        selected={selected}
        onSelect={(i) => select(i)}
        basemap={`${BASE}data/mars_basemap.jpg`}
        focus={focus}
        tint={tint}
      />
      <section className="panel floating" aria-label="Results">
        <h1>Brain coral on Mars</h1>
        <p className="lede">
          A neural network searched every HiRISE image it could reach for brain coral terrain, a patterned
          ground linked to ice in the shallow subsurface. Click a dot to see the image.
        </p>
        <dl className="stats">
          <div><dt>Images searched</dt><dd>{results.count.toLocaleString()}</dd></div>
          <div><dt>Flagged</dt><dd>{flagged.toLocaleString()}</dd></div>
          <div><dt>Confirmed</dt><dd>{counts[4].toLocaleString()}</dd></div>
        </dl>
        <form
          className="row"
          onSubmit={(e) => {
            e.preventDefault();
            const i = findImage(results, query);
            if (i >= 0) select(i, true);
            else setError(null);
          }}
        >
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find an image, e.g. ESP_016287_2205" aria-label="Find a HiRISE image" />
          <button type="submit">Find</button>
        </form>
        <fieldset className="legend">
          <legend>Layers</legend>
          {[...STATUS].reverse().map((name) => {
            const s = STATUS.indexOf(name);
            return (
              <label key={name}>
                <input
                  type="checkbox"
                  checked={visible[s]}
                  onChange={(e) => setVisible((v) => v.map((x, k) => (k === s ? e.target.checked : x)))}
                />
                <span className="swatch" style={{ background: STATUS_STYLE[s].color }} />
                <span className="grow">{STATUS_LABEL[name]}</span>
                <span className="num">{counts[s].toLocaleString()}</span>
              </label>
            );
          })}
        </fieldset>
        <fieldset className="legend">
          <legend>Thermal inertia</legend>
          <label>
            <input type="checkbox" checked={thermalOn} onChange={(e) => setThermalOn(e.target.checked)} />
            <span className="grow">Colour images by brain coral's inertia against the rest of the image</span>
            {tint && <span className="num">{tint.index.length.toLocaleString()}</span>}
          </label>
          {thermalOn && thermalError && <p className="muted small">Could not load the contrasts ({thermalError}).</p>}
          {thermalOn && thermal && (
            <div className="layer-legend">
              <div
                className="ramp"
                style={{ background: `linear-gradient(90deg, ${[-1, -0.5, 0, 0.5, 1].map((t) => `rgb(${diverging(t * CONTRAST_LIMIT, CONTRAST_LIMIT).join(",")})`).join(", ")})` }}
              />
              <div className="ramp-ticks"><span>−{100 * CONTRAST_LIMIT}% less inert</span><span>same</span><span>+{100 * CONTRAST_LIMIT}%</span></div>
              <p className="muted small">
                THEMIS inertia (100 m) under the classifier's brain coral tiles over the rest of the same image, for confirmed and
                rejected images and unvetted candidates at 25–60° north and south. Medians: confirmed{" "}
                {pctOf(thermal, "confirmed", "north")}; strong candidates {pctOf(thermal, "candidate strong", "north")} north and{" "}
                {pctOf(thermal, "candidate strong", "south")} south; rejected {pctOf(thermal, "rejected", "north")}. Candidates are
                not vetted; <a href="#/analyze/apart">What sets it apart</a> has the checks of the maps themselves.
              </p>
            </div>
          )}
        </fieldset>
        <LatitudeChart results={results} />
      </section>
      {selected !== null && <Detail results={results} i={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}
