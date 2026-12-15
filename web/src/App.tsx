import { Suspense, useEffect, useMemo, useState } from "react";
import { COLORS } from "./colors";
import { bandSummary, findCase, loadData, type Detections, type IceData } from "./data";
import { Globe, type Layers } from "./Globe";
import { Profile } from "./Profile";

const PERIHELIA = [
  { value: 251, label: "Today", hint: "Perihelion in southern summer (Ls 251°)" },
  { value: 71, label: "Flipped", hint: "Perihelion in northern summer (Ls 71°)" },
];

const LAYER_LABELS: { key: keyof Layers; label: string; color: string }[] = [
  { key: "ice", label: "Ice within 1 m", color: COLORS.ice },
  { key: "brine", label: "Ice at 2 cm passes 250 K", color: COLORS.brine },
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

  useEffect(() => {
    loadData().then(setData).catch((e: unknown) => setError(String(e)));
  }, []);

  const iceCase = useMemo(() => (data ? findCase(data.ice, perihelion, obliquity) : undefined), [data, perihelion, obliquity]);
  const summary = useMemo(() => (data ? bandSummary(data.detections.rate, data.detections.band) : null), [data]);
  const northEdge = iceCase?.ice.filter(([, b]) => b > 0).map(([a]) => Math.max(a, 0))[0];

  if (error) return <main className="message">Could not load data: {error}</main>;
  if (!data) return <main className="message">Loading Mars…</main>;
  const { band } = data.detections;

  return (
    <div className="app">
      <section className="viewer" aria-label="3D globe">
        <Suspense fallback={null}>
          <Globe obliquity={obliquity} iceCase={iceCase} points={data.detections.points} band={band} layers={layers} spinning={spinning} />
        </Suspense>
        <p className="sun">Sun →</p>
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
              <button key={o} role="radio" aria-checked={o === obliquity} className={o === obliquity ? "on" : ""} onClick={() => setObliquity(o)}>
                {Math.round(o)}°
              </button>
            ))}
          </div>
          <p className="hint">Today is 25°. Over the last 20 Myr it ranged roughly 15° to 45°.</p>
        </fieldset>

        <fieldset>
          <legend>Season of closest approach to the Sun</legend>
          <div className="segmented" role="radiogroup">
            {PERIHELIA.map((p) => (
              <button key={p.value} role="radio" aria-checked={p.value === perihelion} title={p.hint}
                className={p.value === perihelion ? "on" : ""} onClick={() => setPerihelion(p.value)}>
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

        <Profile rate={data.detections.rate} iceCase={iceCase} lat={data.ice.lat} band={band} />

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
          Schorghofer 2007 in <code>climate/VALIDATION.md</code>. Detections: Mars Brain Coral Network over HiRISE. Basemap:
          HRSC–MOLA blended DEM (USGS). Drag to orbit, scroll to zoom.
        </footer>
      </aside>
    </div>
  );
}
