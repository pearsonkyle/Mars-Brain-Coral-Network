import { useEffect, useState } from "react";
import { CONTROL_LABEL, type Control, type ContrastFile, type ContrastRow, fmtP, LOCAL_ROWS, separation } from "../apart/contrast";
import { CRATER_SITE, DEFICIT_FITS, HEAVE_PR, ROCK_PR } from "../story/content";

const BASE = import.meta.env.BASE_URL;
/** Wide: labels left of the axis. Narrow (phones): each label sits above its row. */
const WIDE = { W: 720, ROW: 30, M: { l: 250, r: 20, t: 26, b: 34 }, label: "left" as const };
const NARROW = { W: 360, ROW: 44, M: { l: 14, r: 14, t: 26, b: 44 }, label: "above" as const };
const CONTROLS: Control[] = ["band", "region", "rejected"];
const SOURCE_URL = { rocks: ROCK_PR, heave: HEAVE_PR, craters: CRATER_SITE };

function fmtValue(v: number, unit: string): string {
  const a = Math.abs(v);
  const s = a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : v.toFixed(2);
  return unit ? `${s} ${unit}` : s;
}

/** One dot per factor: the chance that a brain coral image scores higher than a matched control (0.5: none). */
function AucChart({ rows, nPerm, pick, on, narrow }: { rows: ContrastRow[]; nPerm: number; pick: (i: number) => void; on: number; narrow: boolean }) {
  const { W, ROW, M, label } = narrow ? NARROW : WIDE;
  const H = M.t + rows.length * ROW + M.b;
  const x = (a: number) => M.l + ((a - 0.2) / 0.6) * (W - M.l - M.r);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Separation of brain coral from its matched controls, factor by factor">
      {(narrow ? [0.2, 0.35, 0.5, 0.65, 0.8] : [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]).map((a) => (
        <g key={a}>
          <line x1={x(a)} x2={x(a)} y1={M.t - 6} y2={H - M.b} stroke={a === 0.5 ? "rgba(255,255,255,0.45)" : "rgba(255,255,255,0.08)"} />
          <text x={x(a)} y={H - M.b + 14} fontSize={10} fill="#98a2ae" textAnchor="middle">{a.toFixed(2).replace(/0$/, "")}</text>
        </g>
      ))}
      <text x={x(0.5) - 8} y={M.t - 10} fontSize={10} fill="#98a2ae" textAnchor="end">← lower at brain coral</text>
      <text x={x(0.5) + 8} y={M.t - 10} fontSize={10} fill="#98a2ae">higher →</text>
      <text x={(M.l + W - M.r) / 2} y={H - 4} fontSize={10} fill="#98a2ae" textAnchor="middle">
        {narrow ? "Chance brain coral scores above a control" : "Chance a brain coral image scores above a matched control (0.5: no difference)"}
      </text>
      {rows.map((r, i) => {
        const y = M.t + i * ROW + (label === "above" ? ROW - 12 : ROW / 2);
        return (
          <g key={r.factor} onClick={() => pick(i)} onPointerEnter={() => pick(i)} style={{ cursor: "pointer" }}>
            <rect x={0} y={M.t + i * ROW} width={W} height={ROW} fill={i === on ? "rgba(255,255,255,0.05)" : "transparent"} />
            {label === "left" ? (
              <text x={M.l - 12} y={y + 4} fontSize={12} fill="#eceae6" textAnchor="end">{r.label}</text>
            ) : (
              <text x={M.l} y={y - 12} fontSize={12} fill="#eceae6">{r.label}</text>
            )}
            <line x1={x(Math.min(r.auc, r.auc_fine))} x2={x(Math.max(r.auc, r.auc_fine))} y1={y} y2={y} stroke="#2ee6a8" strokeWidth={2} opacity={0.6} />
            <circle cx={x(r.auc)} cy={y} r={6} fill={r.distinguishes ? "#2ee6a8" : "#11151a"} stroke="#2ee6a8" strokeWidth={2}>
              <title>{`${r.label}: AUC ${r.auc.toFixed(2)} (1° bins ${r.auc_fine.toFixed(2)}), p ${fmtP(r.p_holm, nPerm)} after Holm`}</title>
            </circle>
          </g>
        );
      })}
    </svg>
  );
}

export function ApartPage() {
  const [f, setF] = useState<ContrastFile | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [control, setControl] = useState<Control>("band");
  const [on, setOn] = useState(0);
  const [narrow, setNarrow] = useState(() => window.matchMedia("(max-width: 600px)").matches);
  useEffect(() => {
    const q = window.matchMedia("(max-width: 600px)");
    const f = () => setNarrow(q.matches);
    q.addEventListener("change", f);
    return () => q.removeEventListener("change", f);
  }, []);
  useEffect(() => {
    fetch(`${BASE}data/contrast.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setF)
      .catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="message">Could not load the comparison ({error}).</div>;
  if (!f) return <div className="message">Loading…</div>;
  const rows = f.tests[control];
  const r = rows[Math.min(on, rows.length - 1)];
  return (
    <article className="about story estimate">
      <h1>What sets it apart</h1>
      <p className="lede">
        Each factor at confirmed brain coral against control ground chosen at the same latitude, so a factor that only follows
        latitude does not count. A factor sets brain coral apart only if it holds with 2.5° and with 1° latitude bins after
        correcting for the number of tests.
      </p>

      <h2>At the scale of its region</h2>
      <div className="seg" role="tablist" aria-label="Control ground">
        {CONTROLS.map((c) => (
          <button key={c} role="tab" aria-selected={c === control} className={c === control ? "button" : "button secondary"} onClick={() => { setControl(c); setOn(0); }}>
            {CONTROL_LABEL[c]}
          </button>
        ))}
      </div>
      <p className="muted">
        {f.controls[control]}. SWIM's ice consistency counts mapped landforms, brain coral among them, so its separation is partly
        circular.
      </p>
      <figure className="chart wide">
        <figcaption>Filled dots set brain coral apart; the bar shows the same test with 1° latitude bins. Tap a row for its numbers.</figcaption>
        <AucChart rows={rows} nPerm={f.n_perm} pick={setOn} on={on} narrow={narrow} />
      </figure>
      <dl className="stats">
        <div><dt>{r.label}: brain coral</dt><dd>{fmtValue(r.median_brain_coral, r.unit)}</dd></div>
        <div><dt>Matched controls</dt><dd>{fmtValue(r.median_control, r.unit)}</dd></div>
        <div><dt>Separation</dt><dd style={{ fontSize: 15 }}>{separation(r.auc)}, AUC {r.auc.toFixed(2)}</dd></div>
        <div><dt>p after Holm (2.5° / 1° bins)</dt><dd style={{ fontSize: 15 }}>{fmtP(r.p_holm, f.n_perm)} / {fmtP(r.p_fine_holm, f.n_perm)}</dd></div>
      </dl>
      <p className="muted">
        Medians; {r.n_brain_coral} brain coral images against {r.n_control} controls in {r.n_strata} latitude bins. Source: {r.source}, at a
        scale of {r.scale}. {f.n_perm} label permutations within bins.
      </p>

      <h2>Inside its own images</h2>
      <p>
        Measured inside the brain coral outline against random patches of the same shape elsewhere in the same HiRISE scene, so
        latitude, region and lighting are the same. Each site counts once (two stereo pairs share a site, so ten scenes are eight
        sites): a factor sets brain coral apart when it falls on the same side of the random patches at nearly every site (sign
        test, corrected for the seven factors) and outside their range at most.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Factor</th><th>Brain coral ÷ random patches (median)</th><th>Sites below / above their range</th><th>p (corrected)</th><th>Sets it apart</th></tr>
          </thead>
          <tbody>
            {f.local.rows.map((l) => (
              <tr key={l.factor}>
                <td>{l.label}</td>
                <td>{l.median_ratio_to_random.toFixed(2)}</td>
                <td>{l.below} / {l.above} of {l.scenes}</td>
                <td>{fmtP(l.p_holm, 1e9)}</td>
                <td>{l.verdict}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        {f.local.control}. Source: {f.local.source} (<a href={HEAVE_PR}>PR 3</a>). Rock counts under 1.5 m are below the
        catalogue's completeness; "likely" means p {"<"} 0.05 before the correction; "troughs per ridge" counts rocks more than 0.9 m below and above the 100 m plane, not per area.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Also measured</th><th>Brain coral</th><th>Around it</th><th>Test</th><th>Sets it apart</th></tr>
          </thead>
          <tbody>
            {LOCAL_ROWS.map((l) => (
              <tr key={l.label}>
                <td>{l.label}</td>
                <td>{l.inside}</td>
                <td>{l.outside}</td>
                <td>{l.test} (<a href={SOURCE_URL[l.source]}>source</a>)</td>
                <td>{l.distinguishes === null ? "not measured" : l.distinguishes ? "yes (no random-patch test)" : "no"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Thermal inertia inside the image</h3>
      {(() => {
        const t = f.thermal_local;
        const c = t.confirmed;
        const j = t.rejected;
        return (
          <>
            <p>
              Under the classifier's brain coral tiles, THEMIS thermal inertia (100 m) is {Math.abs(c.median_inside_minus_around)} lower
              than the rest of the same image ({(100 * c.median_relative).toFixed(1)}%), lower in {Math.round(100 * c.share_lower)}% of{" "}
              {c.n} confirmed images (sign test p {fmtP(c.p_sign, 1e12)}); the same tiles moved at random in the image give{" "}
              {c.median_random_minus_around}
              {c.below_range !== undefined && (
                <>
                  , and brain coral falls below the range of 200 moved placements in {c.below_range} of {c.n} images, where chance
                  gives 2 or 3 (rejected: {j.below_range} of {j.n})
                </>
              )}
              . In images the scientists rejected, the classifier's tiles are{" "}
              {Math.abs(j.median_inside_minus_around)} lower ({Math.round(100 * j.share_lower)}% of {j.n}), so part of the drop may be
              what the classifier picks. Confirmed against rejected at matched latitude: AUC {t.confirmed_vs_rejected.auc.toFixed(2)},
              p {fmtP(t.confirmed_vs_rejected.p, 4000)} ({t.confirmed_vs_rejected.n[0]} against {t.confirmed_vs_rejected.n[1]} images).
            </p>
            <p className="muted">
              Reading, from the thermal thread's two-layer model: ice within 2 cm would raise inertia by 54–216, so it is not there; a
              finer surface, or ice 5–10 cm down (−10 to −24), fits the drop, and one map cannot tell them apart. Source: {t.source}.
            </p>
          </>
        );
      })()}

      <h3>What could make the rock deficit</h3>
      <p>
        Each process run on the survey's rock sizes in our frost heave model, against the inside-to-outside ratio in seven size
        bins (0.75–4 m). Lower misfit is better.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Process</th><th>Best fit</th><th>Misfit (rms)</th></tr>
          </thead>
          <tbody>
            {DEFICIT_FITS.map((d) => (
              <tr key={d.name}><td>{d.name}</td><td>{d.params || "—"}</td><td>{d.rms.toFixed(3)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        Sorting moves rocks but keeps their number; a cover would hide the smallest and halve their shadows, which the shadows rule
        out. The two best fits need fewer rocks to start with and a loss that grows with size; the 6% shrink could also be how sizes
        are measured (<a href={HEAVE_PR}>deficit runs</a>).
      </p>

      <h2>Reading</h2>
      <p>
        Brain coral sits in particular regions: higher, a little steeper, and with SWIM's ice signal nearer the surface than other
        ground at its latitude. Within its own region none of those sets it apart, and against the look-alikes the scientists
        rejected only SWIM's top-metre ice signal does, and SWIM partly counts brain coral itself. Thermal inertia and albedo do not set it apart at any control. What does is
        local: THEMIS inertia drops by about 4% under its tiles within the same image (less so in rejected images), its rocks lie
        on flatter ground at all eight sites, and it holds fewer rocks than random patches of the same scene at 7 of 8 (not yet
        significant with eight sites). Part of that shortfall is slope: matched for slope, brain coral keeps about 0.70 of the
        rocks of the ground around it (rock classifier thread, interim). More sites are being measured.
      </p>
      <p className="muted">
        Not validated: the "found nothing" images were chosen by HiRISE's targeting, not at random, and some may hold brain coral the
        classifier missed. The same test in Python: <code>brainterrain.contrast.matched_contrast</code>; the numbers are written by{" "}
        <code>story/make_contrast.py</code>.
      </p>
    </article>
  );
}
