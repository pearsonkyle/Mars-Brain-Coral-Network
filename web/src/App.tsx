import { Suspense, useEffect, useMemo, useState } from "react";
import { COLORS } from "./colors";
import {
  bandSummary,
  extendToPoles,
  findCase,
  freezeThawPrefix,
  intersectSegments,
  subtractSegments,
  loadData,
  loadHistory,
  type Detections,
  type History,
  type IceData,
} from "./data";
import { Globe, type Layers } from "./Globe";
import { Profile, type FreezeThaw } from "./Profile";
import { SPEEDS, Timeline } from "./Timeline";

const TICK_MS = 40;

const PERIHELIA = [
  { value: 251, label: "Today", hint: "Perihelion in southern summer (Ls 251°)" },
  { value: 71, label: "Flipped", hint: "Perihelion in northern summer (Ls 71°)" },
];

const LAYER_LABELS: { key: keyof Layers; label: string; color: string }[] = [
  { key: "ice", label: "Ice within 1 m, stays below 250 K", color: COLORS.ice },
  { key: "brine", label: "Ice within 1 m that passes 250 K at 2 cm", color: COLORS.brine },
  { key: "band", label: "Brain terrain band", color: COLORS.band },
  { key: "confirmed", label: "Confirmed detections", color: COLORS.confirmed },
  { key: "candidates", label: "Candidate detections", color: COLORS.candidate },
];

export function App() {
  const [data, setData] = useState<{ ice: IceData; detections: Detections } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [obliquity, setObliquity] = useState(25.19);
  const [perihelion, setPerihelion] = useState(251);
  const [spinning, setSpinning] = useState(true);
  const [layers, setLayers] = useState<Layers>({ ice: true, brine: true, band: true, confirmed: true, candidates: true });

  const [history, setHistory] = useState<History | null>(null);
  const [frameIdx, setFrameIdx] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(SPEEDS[1].kyrPerSecond);

  useEffect(() => {
    loadData().then(setData).catch((e: unknown) => setError(String(e)));
    // The globe works without the history, so a failure here only hides the timeline.
    loadHistory().then(setHistory).catch(() => setHistory(null));
  }, []);

  useEffect(() => {
    if (!playing || !history) return;
    const perTick = Math.max(1, Math.round((speed * TICK_MS) / 1000 / history.frame_kyr));
    const id = window.setInterval(() => {
      setFrameIdx((i) => {
        const next = (i ?? 0) + perTick;
        if (next >= history.frames.length - 1) {
          setPlaying(false);
          return history.frames.length - 1;
        }
        return next;
      });
    }, TICK_MS);
    return () => window.clearInterval(id);
  }, [playing, speed, history]);

  const prefix = useMemo(() => (history ? freezeThawPrefix(history) : null), [history]);
  const frame = history && frameIdx !== null ? history.frames[frameIdx] : null;
  const freeze: FreezeThaw | undefined = useMemo(() => {
    if (!history || !prefix || frameIdx === null) return undefined;
    const n = frameIdx + 1;
    const last = prefix[prefix.length - 1];
    return {
      lat: history.lat,
      soFar: Array.from(prefix[n], (c) => c / n),
      total: Array.from(last, (c) => c / history.frames.length),
      elapsedMyr: (n * history.frame_kyr) / 1000,
    };
  }, [history, prefix, frameIdx]);

  const togglePlay = () => {
    if (!history) return;
    if (!playing && (frameIdx === null || frameIdx >= history.frames.length - 1)) setFrameIdx(0);
    setPlaying(!playing);
  };
  const chooseObliquity = (o: number) => {
    setPlaying(false);
    setFrameIdx(null);
    setObliquity(o);
  };
  const choosePerihelion = (p: number) => {
    setPlaying(false);
    setFrameIdx(null);
    setPerihelion(p);
  };

  const iceCase = useMemo(() => (data ? findCase(data.ice, perihelion, obliquity) : undefined), [data, perihelion, obliquity]);
  const summary = useMemo(() => (data ? bandSummary(data.detections.rate, data.detections.band) : null), [data]);
  const shownIce = extendToPoles((frame ? frame.ice : iceCase?.ice) ?? []);
  // Freeze–thaw needs ice that is both shallow and warm enough, so the orange layer is the overlap.
  const active = intersectSegments(shownIce, (frame ? frame.brine : iceCase?.brine) ?? []);
  const coldIce = subtractSegments(shownIce, active);
  const northEdge = shownIce.filter(([, b]) => b > 0).map(([a]) => Math.max(a, 0))[0];

  if (error) return <main className="message">Could not load data: {error}</main>;
  if (!data) return <main className="message">Loading Mars…</main>;
  const { band } = data.detections;

  return (
    <div className="app">
      <section className="viewer" aria-label="3D globe">
        <Suspense fallback={null}>
          <Globe
            obliquity={frame ? frame.obl : obliquity}
            ice={coldIce}
            brine={active}
            points={data.detections.points} band={band} layers={layers} spinning={spinning} />
        </Suspense>
        <p className="sun">Sun →</p>
        {history && (
          <Timeline frames={history.frames} index={frameIdx} playing={playing} speed={speed}
            onSeek={(i) => { setPlaying(false); setFrameIdx(i); }} onTogglePlay={togglePlay} onSpeed={setSpeed} />
        )}
      </section>
      <aside className="panel">
        <header>
          <h1>Brain terrain and Mars ground ice</h1>
          <p className="lede">
            Brain terrain clusters between {band[0]}° and {band[1]}°N. Tilt the planet to see where shallow ice sits, and where it
            would get warm enough for thin films of brine, in past climates.
          </p>
        </header>

        <fieldset>
          <legend>Axial tilt (obliquity)</legend>
          <div className="segmented" role="radiogroup">
            {data.ice.obliquities.map((o) => (
              <button key={o} role="radio" aria-checked={!frame && o === obliquity} className={!frame && o === obliquity ? "on" : ""} onClick={() => chooseObliquity(o)}>
                {Math.round(o)}°
              </button>
            ))}
          </div>
          <p className="hint">
            Today is 25°. Press play under the globe to run the last 20 Myr; picking a tilt here returns to a single climate.
          </p>
        </fieldset>

        <fieldset>
          <legend>Season of closest approach to the Sun</legend>
          <div className="segmented" role="radiogroup">
            {PERIHELIA.map((p) => (
              <button key={p.value} role="radio" aria-checked={!frame && p.value === perihelion} title={p.hint}
                className={!frame && p.value === perihelion ? "on" : ""} onClick={() => choosePerihelion(p.value)}>
                {p.label}
              </button>
            ))}
          </div>
        </fieldset>

        <dl className="stats">
          <div><dt>Ice reaches</dt><dd>{northEdge === undefined ? "No N ice" : northEdge === 0 ? "Equator" : `${northEdge.toFixed(0)}°N`}</dd></div>
          <div><dt>Band detection rate</dt><dd>{summary ? `${(summary.rate * 100).toFixed(1)}%` : "–"}</dd></div>
          <div><dt>Images searched</dt><dd>{data.detections.n_searched.toLocaleString()}</dd></div>
        </dl>

        <Profile rate={data.detections.rate} iceCase={iceCase} lat={data.ice.lat} band={band} freeze={freeze} />

        <fieldset className="layers">
          <legend>Layers</legend>
          {LAYER_LABELS.map(({ key, label, color }) => (
            <label key={key}>
              <input type="checkbox" checked={layers[key]} onChange={() => setLayers({ ...layers, [key]: !layers[key] })} />
              <span className="swatch" style={{ background: color }} />
              {label}
            </label>
          ))}
          <label>
            <input type="checkbox" checked={spinning} onChange={() => setSpinning(!spinning)} />
            <span className="swatch" style={{ background: "transparent" }} />
            Rotate the planet
          </label>
        </fieldset>

        <footer>
          Model: 1D thermal model with an equilibrium ice table (mars-ground-ice 0.2.0), checked against Vos et al. 2023 and
          Schorghofer 2007 in <code>climate/VALIDATION.md</code>. Obliquity history: Laskar et al. 2004 (IMCCE); each step blends the model grid by obliquity and perihelion
          rather than re-running it. Detections: Mars Brain Coral Network over HiRISE. Basemap:
          HRSC–MOLA blended DEM (USGS). Drag to orbit, scroll to zoom.
        </footer>
      </aside>
    </div>
  );
}
