import { useEffect, useState } from "react";
import type { IceDepthComparison, CandidateSeasons, ThermalChecks as Checks } from "../map/thermal";

const BASE = import.meta.env.BASE_URL;
const CLIMATE_PR = "https://github.com/pearsonkyle/mars-liquid-water-climatology/pull/9";

/** Log-scale position between lo and hi (clipped) over [a, b] pixels. */
export function logScale(v: number, lo: number, hi: number, a: number, b: number): number {
  const t = (Math.log(Math.min(hi, Math.max(lo, v))) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
  return a + t * (b - a);
}

/** Published inertia (x) against what the maps give at the same place (y), with a 1:1 line and ±20%. */
function LandingChart({ c }: { c: Checks }) {
  const rows = c.controls.published.filter((e) => e.kind === "landing site");
  const W = 360, H = 300, M = { l: 44, r: 12, t: 12, b: 36 };
  const lo = 100, hi = 700;
  const x = (v: number) => logScale(v, lo, hi, M.l, W - M.r);
  const y = (v: number) => logScale(v, lo, hi, H - M.b, M.t);
  const ticks = [100, 200, 300, 500, 700];
  const band = (f: number) => `M${x(lo)},${y(lo * f)} L${x(hi)},${y(hi * f)}`;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Published landing-site inertia against the THEMIS and TES maps">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={M.t} y2={H - M.b} stroke="rgba(255,255,255,0.07)" />
            <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke="rgba(255,255,255,0.07)" />
            <text x={x(t)} y={H - M.b + 13} className="tick" textAnchor="middle">{t}</text>
            <text x={M.l - 4} y={y(t) + 3} className="tick" textAnchor="end">{t}</text>
          </g>
        ))}
        <path d={band(1)} stroke="rgba(255,255,255,0.5)" />
        <path d={`${band(1.2)} L${x(hi)},${y(hi / 1.2)} L${x(lo)},${y(lo / 1.2)} Z`} fill="rgba(255,255,255,0.06)" />
        {rows.map((e) => (
          <g key={e.name}>
            {e.themis !== null && (
              <circle cx={x(e.published_ti)} cy={y(e.themis)} r={4.5} fill="#ffd166">
                <title>{`${e.name}: published ${e.published_ti} (${e.published_dataset}); THEMIS mosaic ${e.themis?.toFixed(0)}`}</title>
              </circle>
            )}
            {e.tes_night !== null && (
              <rect x={x(e.published_ti) - 4} y={y(e.tes_night) - 4} width={8} height={8} fill="#2ee6a8">
                <title>{`${e.name}: published ${e.published_ti}; TES night ${e.tes_night?.toFixed(0)}`}</title>
              </rect>
            )}
            <text x={x(e.published_ti) + 6} y={y(e.themis ?? e.tes_night ?? e.published_ti) - 6} className="tick">{e.name}</text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 6} className="tick" textAnchor="middle">Published inertia (J m⁻² K⁻¹ s⁻½)</text>
      </svg>
      <figcaption>
        Landing sites: published value against the THEMIS 100 m mosaic (yellow, median within 2.5 km) and the TES night map (green), as
        sampled for brain coral. Line 1:1, band ±20% (THEMIS's stated accuracy).
      </figcaption>
    </figure>
  );
}

/** The model's change in apparent night inertia for ice at each depth, against brain coral's measured contrast. */
function DepthChart({ c, measured }: { c: Checks; measured: { label: string; rel: number }[] }) {
  const s = c.ice_signature;
  const pts = s.depths.map((d) => ({ z: d.ice_depth_m, v: (100 * d.excess_median) / s.dry_ti, lo: (100 * (d.apparent_ti_5 - s.dry_ti)) / s.dry_ti, hi: (100 * (d.apparent_ti_95 - s.dry_ti)) / s.dry_ti }));
  const W = 360, H = 260, M = { l: 44, r: 12, t: 12, b: 36 };
  const x = (z: number) => logScale(z, 0.01, 1, M.l, W - M.r);
  const vmin = -20, vmax = 40;
  const y = (v: number) => M.t + ((vmax - Math.min(vmax, Math.max(vmin, v))) / (vmax - vmin)) * (H - M.t - M.b);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p.z)},${y(p.v)}`).join(" ");
  const area = `${pts.map((p, i) => `${i ? "L" : "M"}${x(p.z)},${y(p.hi)}`).join(" ")} ${[...pts].reverse().map((p) => `L${x(p.z)},${y(p.lo)}`).join(" ")} Z`;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Model: change in apparent inertia against ice depth, with brain coral's measured contrast">
        <rect x={x(0.25)} y={M.t} width={x(0.7) - x(0.25)} height={H - M.t - M.b} fill="rgba(46,230,168,0.10)" />
        <text x={(x(0.25) + x(0.7)) / 2} y={H - M.b - 6} className="tick" textAnchor="middle">new craters' ice</text>
        {[-20, -10, 0, 10, 20, 30, 40].map((v) => (
          <g key={v}>
            <line x1={M.l} x2={W - M.r} y1={y(v)} y2={y(v)} stroke={v === 0 ? "rgba(255,255,255,0.45)" : "rgba(255,255,255,0.07)"} />
            <text x={M.l - 4} y={y(v) + 3} className="tick" textAnchor="end">{`${v > 0 ? "+" : ""}${v}%`}</text>
          </g>
        ))}
        {[0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1].map((z) => (
          <text key={z} x={x(z)} y={H - M.b + 13} className="tick" textAnchor="middle">{z < 0.1 ? `${z * 100} cm` : `${z} m`}</text>
        ))}
        <path d={area} fill="rgba(255,209,102,0.18)" />
        <path d={line} fill="none" stroke="#ffd166" strokeWidth={2} />
        {measured.map((m, i) => (
          <g key={m.label}>
            <line x1={M.l} x2={W - M.r} y1={y(100 * m.rel)} y2={y(100 * m.rel)} stroke="#6aa8ff" strokeDasharray={i ? "4 3" : undefined} />
            <text x={i ? M.l + 4 : W - M.r - 2} y={y(100 * m.rel) + (i ? 11 : -4)} className="tick" textAnchor={i ? "start" : "end"}>{m.label}</text>
          </g>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 6} className="tick" textAnchor="middle">Depth of ice under brain coral alone</text>
      </svg>
      <figcaption>
        Yellow: the thermal model's change in night (4 AM) apparent inertia when ice lies at that depth under dry ground of inertia{" "}
        {s.dry_ti.toFixed(0)} at {s.lat}° (band: 5–95% over the year). Blue: brain coral against the rest of its image. Ice within about
        2 cm would show as a rise; 5–10 cm gives a small drop like the one measured, as does a finer surface; below about 20 cm nothing
        shows.
      </figcaption>
    </figure>
  );
}

/** Strong candidates through the year, north and south: measured night contrast against the model's templates. */
function CandidateSeasonsTable({ s }: { s: CandidateSeasons }) {
  const k = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(2)}`;
  const rows = Object.entries(s.hemispheres).flatMap(([hemi, g]) => (g["candidate strong"]?.groups ?? []).map((x) => ({ hemi, ...x })));
  const fits = Object.entries(s.hemispheres).map(([hemi, g]) => {
    const e = g["candidate strong"];
    const c = e?.group_chi2;
    if (!e || !c) return null;
    const ice = Object.entries(c).filter(([n]) => n.startsWith("ice")).map(([, v]) => v.chi2);
    const where = e.n_places !== undefined ? `${e.n_places} places` : `${e.n_sites} sites`;
    return `${hemi}: ${e.n_images.toLocaleString()} images at ${where}, median ${k(e.median_difference)} K; finer surface χ² ${c.fine.chi2.toFixed(1)}, ice under the patch ${Math.min(...ice).toFixed(1)}–${Math.max(...ice).toFixed(1)} (${c.fine.dof} dof)`;
  }).filter(Boolean);
  return (
    <>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Hemisphere</th><th>Night</th><th>Ls</th><th>{s.per_place ? "Images (places)" : "Images"}</th><th>Measured (K)</th><th>Finer surface</th><th>Ice 10 cm</th><th>Ice 30 cm</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.hemi}${r.time}${r.ls[0]}`}>
                <td>{r.hemi}</td><td>{r.time === "dawn" ? "before dawn" : "after dusk"}</td><td>{r.ls[0]}–{r.ls[1]}</td><td>{r.n_places !== undefined ? `${r.n} (${r.n_places})` : r.n}</td>
                <td>{k(r.median)}</td><td>{k(r.templates.fine)}</td><td>{k(r.templates["ice_0.1"])}</td><td>{k(r.templates["ice_0.3"])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">
        {s.per_place ? "Each place counts once (the median of its images in 0.1° cells). " : ""}One scale factor per template. {fits.join("; ")}.
      </p>
    </>
  );
}

export function ThermalChecksSection() {
  const [c, setC] = useState<Checks | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch(`${BASE}data/thermal_checks.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setC, (e: Error) => setError(e.message));
  }, []);
  if (error) return <p className="muted">Could not load the thermal checks ({error}).</p>;
  if (!c) return <p className="muted">Loading the thermal checks…</p>;
  const pub = c.controls.published;
  const ph = pub.find((e) => e.model_ice !== undefined);
  const polar = pub.filter((e) => e.kind === "polar ice");
  const g = (group: string, hemi: string) => c.contrast_groups.find((x) => x.group === group && x.hemisphere === hemi);
  const measured = [
    { label: `confirmed ${(100 * (g("confirmed", "north")?.median_rel ?? 0)).toFixed(1)}%`, rel: g("confirmed", "north")?.median_rel ?? 0 },
    { label: `strong candidates, south ${(100 * (g("candidate strong", "south")?.median_rel ?? 0)).toFixed(1)}%`, rel: g("candidate strong", "south")?.median_rel ?? 0 },
  ];
  const ex = c.controls.exposures["icy craters - ice-free craters"];
  const sig = c.controls.ice_depth_signal;
  const at = (z: number) => sig.find((d) => Math.abs(d.ice_depth_m - z) < 1e-6);
  return (
    <>
      <h3>Checking the thermal maps</h3>
      <p>
        The same THEMIS and TES maps, sampled the same way, at places whose inertia or ice is known. At the landing sites the TES night map
        is close to the published values; the THEMIS mosaic is close at four of seven and off by up to half at the others, because the mosaic
        joins single THEMIS images whose absolute levels differ (at Viking 1 the strip under the lander reads about 470 and its neighbours
        about 300). So absolute mosaic values are uncertain by tens of percent, while brain coral's contrast is measured inside one HiRISE
        footprint and is confirmed by single night images, which have no seams.
      </p>
      <div className="chart-grid">
        <LandingChart c={c} />
        <DepthChart c={c} measured={measured} />
      </div>
      {ph && (
        <p>
          <strong>Known ice.</strong> At Phoenix, where the lander dug to ice {Math.round(100 * (ph.ice_depth_m ?? 0) * 10) / 10} cm down,
          the model predicts that a uniform-ground fit reads {ph.model_ice?.toFixed(0)} at night and {ph.model_ice_day?.toFixed(0)} by
          day over soil of {ph.published_ti}; TES reads {ph.tes_night?.toFixed(0)} and {ph.tes_day?.toFixed(0)}. The night far below the
          day is the signature of shallow ice, and the map shows it. The polar layered deposits and residual cap read{" "}
          {polar.map((e) => e.tes_night?.toFixed(0)).join(" and ")} (published {polar.map((e) => e.published_ti).join(" and ")}): ice at
          the surface reads as ice. Brain coral's TES cells show the opposite of Phoenix, night above day.
        </p>
      )}
      <p>
        <strong>Ice a few decimetres down does not show.</strong> New craters that dug up ice and new craters that did not (Dundas et al.
        2021), compared at the same latitude, have the same inertia: THEMIS {fmtSigned(ex.themis_ti.difference)} (p{" "}
        {ex.themis_ti.p?.toFixed(2)}), TES night {fmtSigned(ex.tes_ti_night.difference)} (p {ex.tes_ti_night.p?.toFixed(2)}),{" "}
        {ex.tes_ti_night.n_a} icy against {ex.tes_ti_night.n_b} ice-free craters. The model says so too: ice 0.25 m down changes the
        night inertia by {fmtSigned(at(0.25)?.excess)}, 0.7 m by {fmtSigned(at(0.7)?.excess)}. Those are the depths the craters
        bracket in the brain coral band.
      </p>
      {c.candidate_seasons && (
        <>
          <p>
            <strong>Candidates through the year, north and south.</strong> THEMIS night images over the unvetted candidates at 25–60° (the
            south has far more of them than vetted sites), each place counted once. In the north the strong candidates are colder than the
            rest of their image in every season and time of night. In the south only one group is clearly colder (before dawn in southern
            winter); in the others the 68% interval crosses zero. Ice under the patches alone does not fit either: in the north, ice 5–10 cm
            down would make them warmer after dusk in northern autumn, where they are colder; in the south, ice even 30 cm down would make
            them about 3 K warmer before dawn in southern winter, where they are half a kelvin colder. A slightly finer, dry surface fits
            best (not perfectly in the north). Ice under the patch and its surroundings alike would cancel in this difference. No person has vetted a
            southern site yet, so these rest on the classifier's picks: <a href="#/analyze/label?set=south-thermal">label 30 of them</a>{" "}
            to check.
          </p>
          <CandidateSeasonsTable s={c.candidate_seasons} />
        </>
      )}
      {c.contrast_by_latitude && (() => {
        const row = (g: string, h: string) => c.contrast_by_latitude!.find((x) => x.group === g && x.hemisphere === h);
        const fmt = (r?: { bins: { lat0: number; n: number; median_rel: number }[]; n_locations: number; spearman: number; p: number }) =>
          r ? `${r.bins.map((b) => `${b.lat0}–${b.lat0 + 5}° ${(100 * b.median_rel).toFixed(1)}% (${b.n})`).join(", ")}; Spearman ${r.spearman.toFixed(2)}, p ${r.p.toFixed(3)}, ${r.n_locations} places` : "–";
        return (
          <p>
            <strong>By latitude.</strong> One value per place (repeat images of one place are joined: one monitored slope at 29.8°S has
            16 images), all candidates. North: {fmt(row("candidates (all)", "north"))}. South: {fmt(row("candidates (all)", "south"))}.
            In both hemispheres the contrast fades poleward of about 40–45°, toward the latitude where the climate model first holds
            ice stable today. It is a pattern to test, not a result: the classifier's picks may change with latitude too.
          </p>
        );
      })()}
      {c.contrast_vs_ice_depth && <IceDepthParagraph d={c.contrast_vs_ice_depth} />}
      <p className="muted">
        Reading: the maps would have shown ice within about 10 cm (as at Phoenix) and do not show it under brain coral; ice deeper than about
        20 cm, where the craters find it, is invisible to them. Brain coral being dry at the top and holding residual ice deeper is
        consistent with every thermal measurement here. Source: thermal survey, control sites (
        <a href={CLIMATE_PR}>climate repository</a>, climate commit {c.climate_commit}).
      </p>
    </>
  );
}

/** Contrast against the climate model's ice-table depth at each place, today and at obliquity 35°. */
function IceDepthParagraph({ d }: { d: IceDepthComparison }) {
  const find = (k: number, h: string) => d.cases[k]?.results.find((r) => r.group === "candidates (all)" && r.hemisphere === h);
  const dry = (h: string) => {
    const r = find(0, h);
    const n = r?.bins.find((b) => b.depth === "no stable ice")?.n ?? 0;
    return r ? `${n} of ${r.n_locations}` : "–";
  };
  const stat = (h: string) => {
    const r = find(1, h);
    if (!r || r.spearman === null) return "–";
    return `Spearman ${r.spearman.toFixed(2)} (p ${r.p?.toFixed(2)}; shuffling depth only within 2.5° latitude bands, p ${r.p_within_latitude?.toFixed(2)})`;
  };
  return (
    <p>
      <strong>Against the model's ice table.</strong> At each place, the depth of stable ice in the climate model (surface inertia{" "}
      {d.model_inertia.toFixed(0)}, albedo {d.model_albedo.toFixed(2)}) at its latitude and MOLA elevation. Today's orbit leaves no
      stable ice under {dry("north")} northern and {dry("south")} southern candidate places, so there is nothing to compare. At obliquity{" "}
      {d.cases[1]?.obliquity.toFixed(0)}° the model holds ice 0.25–2 m down nearly everywhere, and the contrast follows that depth no
      better than it follows latitude: north {stat("north")}, south {stat("south")}. Elevation adds nothing the latitude trend does not
      already carry.
    </p>
  );
}

function fmtSigned(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  return `${v > 0 ? "+" : ""}${v.toFixed(0)}`;
}
