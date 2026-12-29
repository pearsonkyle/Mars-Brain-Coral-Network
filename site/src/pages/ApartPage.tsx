import { useEffect, useState } from "react";
import { CONTROL_LABEL, type Control, type ContrastFile, type ContrastRow, fmtP, LOCAL_ROWS, type MatchedSize, separation } from "../apart/contrast";
import { ThermalChecksSection } from "../apart/ThermalChecks";
import { CRATER_SITE, CRISM_PR, FROST_PR, ICE_PR, ROCK_CORRECTED, DEFICIT_FITS, HEAVE_PR, ROCK_PR, SITES_PR } from "../story/content";

const BASE = import.meta.env.BASE_URL;
/** Wide: labels left of the axis. Narrow (phones): each label sits above its row. */
const WIDE = { W: 720, ROW: 30, M: { l: 250, r: 20, t: 26, b: 34 }, label: "left" as const };
const NARROW = { W: 360, ROW: 44, M: { l: 14, r: 14, t: 26, b: 44 }, label: "above" as const };
const CONTROLS: Control[] = ["band", "region", "rejected"];
const SOURCE_URL = { rocks: ROCK_PR, heave: HEAVE_PR, craters: CRATER_SITE, crism: CRISM_PR, ice: ICE_PR, frost: FROST_PR };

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

/** Each site's rock density inside over outside brain coral (matched for slope), log scale, with the null band. */
function SiteChart({ m, narrow }: { m: MatchedSize; narrow: boolean }) {
  const W = narrow ? 360 : 720;
  const L = narrow ? 14 : 200;
  const ROW = narrow ? 36 : 24;
  const T = 30;
  const R = 16;
  const sites = [...m.sites].sort((a, b) => a.ratio - b.ratio);
  const H = T + sites.length * ROW + 40;
  const lo = Math.log(0.35);
  const hi = Math.log(2);
  const x = (v: number) => L + ((Math.log(v) - lo) / (hi - lo)) * (W - L - R);
  const [n0, n1] = m.null_geo_mean_range;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Rock density inside brain coral over outside, matched for slope, per site, with the range chance gives">
      <rect x={x(n0)} width={x(n1) - x(n0)} y={T - 8} height={sites.length * ROW + 8} fill="rgba(255,255,255,0.07)">
        <title>{`Chance: the average of 11 fake sites on scenes without brain coral stays within ${n0}–${n1}`}</title>
      </rect>
      {[0.4, 0.5, 0.7, 1, 1.4, 2].map((v) => (
        <g key={v}>
          <line x1={x(v)} x2={x(v)} y1={T - 8} y2={H - 40} stroke={v === 1 ? "rgba(255,255,255,0.45)" : "rgba(255,255,255,0.08)"} />
          <text x={x(v)} y={H - 26} fontSize={10} fill="#98a2ae" textAnchor="middle">{v}</text>
        </g>
      ))}
      <line x1={x(m.geo_mean)} x2={x(m.geo_mean)} y1={T - 8} y2={H - 40} stroke="#e0703a" strokeDasharray="4 3" />
      <text x={x(m.geo_mean) - 4} y={T - 14} fontSize={10} fill="#e0703a" textAnchor="end">{`mean ${m.geo_mean}`}</text>
      <text x={x((n0 + n1) / 2)} y={T - 14} fontSize={10} fill="#98a2ae" textAnchor="middle" dx={narrow ? 22 : 18}>chance</text>
      {sites.map((st, i) => {
        const y = T + i * ROW + (narrow ? ROW - 10 : ROW / 2);
        const label = st.name ? `${st.scene.slice(0, 10)}, ${st.name}` : st.scene.slice(0, 10);
        return (
          <g key={st.site}>
            {narrow ? (
              <text x={L} y={y - 9} fontSize={11} fill="#eceae6">{label}</text>
            ) : (
              <text x={L - 10} y={y + 4} fontSize={11.5} fill="#eceae6" textAnchor="end">{label}</text>
            )}
            <line x1={x(st.ci[0])} x2={x(st.ci[1])} y1={y} y2={y} stroke="#2ee6a8" strokeWidth={2} />
            <circle cx={x(st.ratio)} cy={y} r={5} fill="#2ee6a8" stroke="#11151a" strokeWidth={2}>
              <title>{`${label}: ${st.ratio} (95% CI ${st.ci[0]}–${st.ci[1]})`}</title>
            </circle>
          </g>
        );
      })}
      <text x={(L + W - R) / 2} y={H - 6} fontSize={10} fill="#98a2ae" textAnchor="middle">
        {narrow ? "Rocks inside ÷ outside (log; 1: same)" : "Rocks per area inside ÷ outside, matched for slope (log scale; 1: no difference)"}
      </text>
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
      <h3>Rock density, matched for slope</h3>
      {(() => {
        const m = f.rocks_matched["ge_1.0m"];
        const m2 = f.rocks_matched["ge_2.0m"];
        const ridge = f.rocks_matched.ridge_over_trough;
        const ridgeMore = ridge.filter((r) => r.value > 1).length;
        return (
          <>
            <p>
              <strong>
                As detected, brain coral holds {ROCK_CORRECTED.raw} of the rocks of 1 m and more that ground of the same slopes
                holds ({ROCK_CORRECTED.rawCI}), a 26% deficit, but most or all of it can be explained by rocks being harder to see on
                its rough surface.
              </strong>{" "}
              Synthetic rocks planted inside and outside brain coral are found {ROCK_CORRECTED.recovery}× as often inside (1–1.5 m;
              95% {ROCK_CORRECTED.recoveryCI}), {ROCK_CORRECTED.recovery2m}× at 2 m and {ROCK_CORRECTED.recovery3m}× at 3 m. Corrected,
              brain coral holds {ROCK_CORRECTED.ratio}× the rocks (95% {ROCK_CORRECTED.ci}; t-test p {ROCK_CORRECTED.p}; lower at{" "}
              {ROCK_CORRECTED.below} of {ROCK_CORRECTED.sites} sites; {ROCK_CORRECTED.vettedRatio}× without the unvetted Amazonis
              site): a deficit beyond detection is not established, and the larger deficit of big rocks is mostly detection too (
              <a href={ROCK_CORRECTED.source}>detector {ROCK_CORRECTED.detector}, injection test</a>).
            </p>
            <p className="muted">
              As detected, before the correction: outside ground of the same slopes (100 m and local) stands in for brain coral's own: brain coral holds {m.geo_mean} of
              its rocks of 1 m and more (2 m and more: {m2.geo_mean}), lower at {m.below} of {m.below + m.above} sites (sign test p{" "}
              {m.p_sign.toFixed(3)}; sign flips of the log ratios p {m.p_flip.toFixed(3)}). On scenes without brain coral, the same
              measure averaged over as many fake sites stays within {m.null_geo_mean_range[0]}–{m.null_geo_mean_range[1]}.
              {f.rocks_matched["ge_1.0m_vetted_only"] && (() => {
                const v = f.rocks_matched["ge_1.0m_vetted_only"]!;
                return ` One site (Amazonis) was flagged but not vetted; without it, ${v.geo_mean} at ${v.below} of ${v.below + v.above} sites (sign test p ${v.p_sign.toFixed(3)}).`;
              })()}{" "}
            </p>
            <figure className="chart wide">
              <figcaption>As detected, before correcting for detection: each site with its 95% interval (1 km tiles resampled). Grey: the range chance gives for the mean.</figcaption>
              <SiteChart m={m} narrow={narrow} />
            </figure>
            <p className="muted">
              Where the rocks sit: relative to the same contrast outside, brain coral troughs hold 0.70× the rocks of its ridges
              (8 of 11 sites, p 0.03; detector v1.3), with no size selectivity; corrected for planted-rock recovery by position, 0.83×
              (0.64–1.07, 8 of 11 sites, p 0.14), not established. The detector sees boulders of about 1 m and up, so densities are lower limits
              and frost sorting, which moves centimetre stones, is not tested. Raw ridge ÷ trough by scene:
              more on ridges in {ridgeMore} of {ridge.length}. Source: {f.rocks_matched.source}.
            </p>
          </>
        );
      })()}
      <h3>More factors against random patches</h3>
      <p>
        Measured inside the brain coral outline against random patches of the same shape elsewhere in the same HiRISE scene, so
        latitude, region and lighting are the same. Each site counts once (two stereo pairs share a site, so thirteen scenes are eleven
        sites): a factor sets brain coral apart when it falls on the same side of the random patches at nearly every site (sign
        test, corrected for the seven factors) and outside their range at most.
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Factor</th><th>Brain coral ÷ random patches (median)</th><th>Sites below / above their range</th><th>Scenes without brain coral, same test</th><th>p (corrected)</th><th>Sets it apart</th></tr>
          </thead>
          <tbody>
            {f.local.rows.map((l) => (
              <tr key={l.factor}>
                <td>{l.label}</td>
                <td>{l.median_ratio_to_random.toFixed(2)}</td>
                <td>{l.below} / {l.above} of {l.scenes}</td>
                <td>
                  {(() => {
                    const n = f.local.null_rows?.find((x) => x.factor === l.factor);
                    return n ? `${n.below} / ${n.above} of ${n.scenes}` : "—";
                  })()}
                </td>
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
            <tr><th>Also measured, inside against around</th><th>Brain coral</th><th>Around it</th><th>Test</th><th>Sets it apart</th></tr>
          </thead>
          <tbody>
            {LOCAL_ROWS.map((l) => (
              <tr key={l.label}>
                <td>{l.label}</td>
                <td>{l.inside}</td>
                <td>{l.outside}</td>
                <td>{l.test} (<a href={SOURCE_URL[l.source]}>source</a>)</td>
                <td>{l.distinguishes === null ? "not measured" : l.distinguishes === "candidate" ? "candidate" : l.distinguishes ? (l.source === "heave" ? "yes (no random-patch test)" : "yes") : "no"}</td>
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
            <p>
              <strong>Further away.</strong> Searched HiRISE images with nothing found, 5–30 km from 63 confirmed sites (131 images),
              have the same inertia as brain coral (median 240; +1%, p 0.41), while the rest of the brain coral image is about 5% more
              inert (p 0.01). Brain coral is a less inert patch inside more inert immediate surroundings, not a regionally low-inertia
              unit. HiRISE targets features, so these neighbours are not random ground (<a href={SITES_PR}>thermal survey, audit</a>).
            </p>
            <p>
              <strong>North and south.</strong> Across 915 unvetted candidates at 25–60° latitude, the classifier's patches are less
              inert than the rest of their image in both hemispheres and at every detection strength: strong candidates −5.7% in the
              north (407 images) and −3.5% in the south (72), not different from each other (Mann–Whitney p 0.53), against −4.6% for
              confirmed and about −1% for rejected images. The southern surroundings are more inert (median 282 against 207). The south
              is unvetted, so this says the classifier's southern picks show the same low-inertia signature, not that they are brain
              coral (<a href={SITES_PR}>thermal survey, candidates</a>).
            </p>
          </>
        );
      })()}

      {f.thermal_night && (() => {
        const t = f.thermal_night;
        return (
          <>
            <h3>Night temperature inside the image</h3>
            <p>
              At night, THEMIS sees brain coral {Math.abs(t.confirmed.median_k)} K colder than the rest of its image (median over
              each site's images), colder at {Math.round(100 * t.confirmed.share_colder)}% of {t.confirmed.n} confirmed sites (sign
              test p {fmtP(t.confirmed.p_sign, 1e12)})
              {t.confirmed.median_random_k !== undefined && (
                <>
                  ; the same outline moved at random in the image reads {t.confirmed.median_random_k} K, and brain coral falls below
                  the moved outlines' range at {t.confirmed.below_range} of {t.confirmed.n_with_random} sites (rejected:{" "}
                  {t.rejected.below_range} of {t.rejected.n_with_random})
                </>
              )}
              . The classifier's tiles in rejected images are {Math.abs(t.rejected.median_k)} K
              colder too ({Math.round(100 * t.rejected.share_colder)}% of {t.rejected.n}), and at matched latitude the two groups do
              not differ (AUC {t.confirmed_vs_rejected.auc.toFixed(2)}, p {fmtP(t.confirmed_vs_rejected.p, 4000)}).
            </p>
            <p className="muted">
              Reading, from the thermal thread's model fitted across seasons and times of night: a finer surface fits (χ² 6 for 4
              degrees of freedom); ice 2–10 cm down under brain coral alone does not (χ² 99–164: after dusk at Ls 180–270 it would
              make brain coral 0.4–0.7 K warmer, and it is 0.5 K colder). A finer surface over ice 15 cm or deeper is not
              excluded. Emissivity is ruled out as the cause: fitting day and night contrasts together (1,273 confirmed images, 9
              groups by time of sol and season), lower inertia alone fits (χ² 13.7 for 8 dof, about 3% lower inertia) while
              emissivity or albedo alone do not (χ² 107, 120). Afternoons read −0.06 ± 0.06 K where 1% lower emissivity would
              give −0.52 K, so emissivity is at most 0.24% lower and albedo at most 0.002 higher (2σ). In rejected images the
              same fit gives a third of that inertia drop (0.22 ± 0.11 against 0.67 ± 0.06). Because rejected images show a similar drop, the cold goes with the textured, low-inertia ground the classifier
              responds to, brain coral or not; it is stronger and more consistent where brain coral was confirmed. Rejected images
              alone are too few to tell a finer surface from ice. Source: {t.source}.
            </p>
          </>
        );
      })()}

      <ThermalChecksSection />

      <h3>What could make the rock deficit</h3>
      <p>
        Each process run on the survey's rock sizes in our frost heave model, against the inside-to-outside ratio in seven size
        bins (0.75–4 m). Lower misfit is better. These fits use the ratios as detected; corrected for detection there may be no deficit to
        explain, so they show what each process would need, not what the ground did.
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
        rejected only SWIM's top-metre ice signal still does, and SWIM partly counts brain coral itself. Thermal inertia and albedo do not set it apart at any control. What does is
        local. The most consistent difference is the pattern itself: brain coral is rougher than the rest of its image at all 11
        DTM sites, most at 8 m. Fewer rocks are detected on it than on ground of the same slopes (0.74), but planted rocks are
        also harder to find there, and after correcting for that the deficit is not established (0.90, 95% 0.77–1.06). THEMIS inertia is
        about 4% lower under it within the same image, but the classifier's tiles in rejected images are lower too, so part of
        that is where the classifier looks. CRISM finds its surface the same material as the ground beside it: no extra
        hydration, no mineral difference, at the top millimetre that CRISM sees. Whether rocks favour ridges differs by region.
      </p>
      <p className="muted">
        Not validated: the "found nothing" images were chosen by HiRISE's targeting, not at random, and some may hold brain coral the
        classifier missed. The same test in Python: <code>brainterrain.contrast.matched_contrast</code>; the numbers are written by{" "}
        <code>story/make_contrast.py</code>.
      </p>
    </article>
  );
}
