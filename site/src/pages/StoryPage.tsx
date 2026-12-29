import { useEffect, useState } from "react";
import { FactorChart, LatitudeChart, TimelineChart } from "../story/charts";
import {
  CLIMATE_REPO,
  CLIMATE_SITE,
  CRATER_REPO,
  CRATER_SITE,
  HEAVE_PR,
  REF_SHORT,
  REFERENCES,
  REPO,
  ROCK_PR,
  ROCKS,
  SITES_PR,
  CLIMATE_VALIDATION,
  THERMAL,
  VALIDATION,
} from "../story/content";
import { bandLabel, ma, pct, type Story } from "../story/data";

/** An in-text citation that scrolls to its entry (hash links would change the page's route). */
function Cite({ k }: { k: string | string[] }) {
  const keys = Array.isArray(k) ? k : [k];
  return (
    <span className="cites">
      (
      {keys.map((key, i) => {
        if (!(key in REF_SHORT)) throw new Error(`unknown reference ${key}`);
        return (
          <span key={key}>
            {i > 0 && "; "}
            <a
              href="#/story"
              className="cite"
              onClick={(e) => {
                e.preventDefault();
                document.getElementById(`ref-${key}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
              }}
            >
              {REF_SHORT[key]}
            </a>
          </span>
        );
      })}
      )
    </span>
  );
}

type Verdict = "agrees" | "differs" | "untested";

function Verdict({ v }: { v: Verdict }) {
  return <span className={`verdict ${v}`}>{v}</span>;
}

export function StoryPage() {
  const [s, setS] = useState<Story | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/story.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`story.json: HTTP ${r.status}`))))
      .then(setS)
      .catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <div className="message">Could not load the story's numbers ({error}).</div>;
  if (!s) return <div className="message">Loading…</div>;

  const obs = s.latitude.observed_band;
  const me = s.latitude.model_edges;
  const fN = s.factors.N;
  const fS = s.factors.S;
  const ci15 = fN.ci_1_5.rows;
  const ci01 = fN.ci_0_1.rows;
  const slope = fN.slope_deg_2km.rows;
  const elev = fN.elev_m.rows;
  const endN = s.model_end_of_thaw_kyr.N;
  const young = s.morgan2025_fresh.filter((r) => r.fit === 1);
  const youngAges = young.map((r) => r.age_ma);
  const alb = s.thermal.tes_lambert_albedo;
  const nir = s.thermal.themis_night_dn_contrast;
  const chk = s.checks;
  const set = chk.setting;
  const lat40 = s.latitude.rows.find((r) => r.lo === 40);
  const st = s.counts.statuses;
  const prec = s.tier_precision;

  return (
    <article className="about story">
      <h1>How brain coral terrain formed, and why it is where it is</h1>
      <p className="lede">
        Brain coral terrain is a maze of ridges 10–20 m wide and about 2 m high on the surface of buried mid-latitude
        glaciers <Cite k="Levy2009" />. This page puts together what our search of {s.counts.searched.toLocaleString()}{" "}
        HiRISE images <Cite k={["McEwen2007", "Pearson2024"]} /> found, what published and our own models predict, and where the two agree. Every number below is
        made by <a href={`${REPO}/blob/main/story/make_story.py`}>story/make_story.py</a> from public data, and each
        model can be run in your browser.
      </p>

      <section className="answer">
        <h2>The short answer</h2>
        <ol>
          <li>
            <strong>It needs a buried glacier.</strong> It sits on ice-rich debris-covered glaciers (concentric crater
            fill, lobate debris aprons, lineated valley fill) laid down at higher obliquity <Cite k={["Head2003", "Madeleine2009", "Plaut2009"]} />. That is why it is common along the dichotomy at 0–60°E and in Arcadia, and rare on
            Acidalia's plains at the same latitude <Cite k="Levy2010" />.
          </li>
          <li>
            <strong>It lives where that ice is out of equilibrium.</strong> The band ({bandLabel(obs.N)},{" "}
            {bandLabel(obs.S)}) starts where our model's buried ice thawed during the last 20 Myr (
            {me.N.past_thaw_edge?.toFixed(1)}°N) and ends where a younger ice-rich mantle buries it{" "}
            <Cite k="Sejourne2018" />. In between, the model says no ice is stable at today's 25° tilt, yet SWIM and
            fresh impacts show ice a few metres down: the ice is relict and slowly subliming.
          </li>
          <li>
            <strong>It stopped forming about 3.5 Myr ago.</strong> In the model, the bands' ice stops thawing at{" "}
            {ma(endN)} when the mean obliquity drops from about 35° to 25°. Fresh craters on brain coral date the end
            of its resurfacing to {Math.min(...youngAges)}–{Math.max(...youngAges)} Ma <Cite k="Morgan2025" />.
          </li>
          <li>
            <strong>Fewer rocks are seen on it, but that may be the seeing.</strong> Matched against ground of the same slopes
            around it, 26% fewer rocks of 1 m and more are detected on brain coral (0.74, 95% 0.64–0.87, lower at 10 of 11
            sites). Planted synthetic rocks are found only 0.82× as often there (less for bigger rocks), and corrected for that
            brain coral holds 0.90× the rocks (95% 0.77–1.06): most or all of the deficit can be explained by rocks being harder
            to see on its rough surface, and a deficit beyond detection is not established. About a third of
            the raw shortfall (0.60) comes from its gentler slopes. Corrected for detection, the ratio does not change with size up to
            2 m, so "fewer large rocks" is not claimed (correction is least certain for 2–3 m rocks, recovery about 0.5). Troughs
            hold 0.70× the rocks of ridges, relative to the same contrast outside (8 of 11 sites, p 0.03), with no size
            selectivity; planted rocks are also found less often in troughs, and corrected for that the ratio is 0.83× (0.64–1.07,
            8 of 11 sites, p 0.14), so not established. HiRISE sees only boulders, about 1 m and up: absolute densities are lower limits, and
            frost sorting moves gravel and cobbles far below the pixel, so the rocks cannot test sorting either way. Its rocks are not half buried, so a
            cover burying them is not favoured. If it does hold fewer rocks, how it lost or never had them, wet by freeze–thaw <Cite k="NoeDobrea2007" /> or dry by
            sublimation along cracks <Cite k="Mangold2003" />, is still open.
          </li>
          <li>
            <strong>What sets it apart is local.</strong> Against other ground at its latitude it sits higher, a little
            steeper and where SWIM finds ice nearer the surface, but within its own region none of these sets it apart, and
            regional thermal inertia does not either. Its northern band (35.0–44.4°N for 90% of images) ends at the
            low-latitude edge of ice exposed by new impacts (35.1°N), and radar, neutrons and icy craters place it in icy
            ground, but no icier than the rest of its region. Within its own images it is rougher, 1.76 times at 8 m (the
            cells themselves), at all 11 DTM sites, the most consistent difference, and 1.4 times rougher than textured
            look-alike ground; fewer rocks are detected on it, but after correcting for detection a
            rock deficit is not established;
            THEMIS inertia is about 4% lower and nights about 0.6 K colder under it (across 129 images; at the 11 DTM
            sites, with slope and facing matched, colder at 8, p 0.05, so suggestive there; the model's ice-table depth predicts
            the contrast no better than latitude does). Part of the inertia drop is where the
            classifier looks, since its tiles in rejected images are lower too, and day images rule out an emissivity difference above
            0.24%. Repeat CTX images hint that it darkens more than the ground beside it in the cold season at 2 of 4
            sites, a candidate frost signal, not a detection; at 1 km MARCI sees no seasonal or colour difference across all 11. CRISM, OMEGA, Tianwen-1 and CaSSIS see the same material inside and out, only slightly brighter (0.3–1.4%),
            as a finer or dustier surface would be; CRISM and Tianwen-1 agree on it image by image (ρ 0.92), but rejected
            look-alikes brighten as well, so it marks what the classifier flags rather than brain coral alone (
            <a href="#/analyze/apart">what sets it apart</a>; click any image on the <a href="#/explore">map</a> for its
            layers).
          </li>
          <li>
            <strong>What sets the 20 m spacing is open.</strong> Published crack models give about 20 m cells over an
            ice table 10–20 cm deep <Cite k="Mellon2008" />, and our own stress model reproduces that rule in direction but not in amount. But our climate model, with
            published water vapour, never puts the equilibrium ice table at 40°N shallower than about 50 cm at any tilt, and with
            ice that deep the ground does not crack. Only ice out of equilibrium, such as buried glacier ice under a thin lag, could
            crack it, and that is not modelled. The troughs also do not join like a crack net (<a href={HEAVE_PR}>frost heave</a>).
            Buckling of a debris layer over ice is not modelled either. Frost sorting at that size
            would need a freezing layer 9–15 m deep; at 30–50° and any obliquity from 15° to 45° the yearly wave reaches 250 K
            no deeper than 1.3 m in dry ground or 4 m in ice-cemented ground even as an upper bound, and the full climate model
            keeps 9–15 m at 189–216 K at every tilt (ice at 0.8 m, typical of the bands), warming it to 273 K no deeper than 7 cm and 250 K no deeper than 22 cm, so sorting is ruled out as the origin of the cells
            (<a href={HEAVE_PR}>frost heave</a>). Sublimation polygons in Antarctica's Beacon Valley are the same size and relief
            (22 m, troughs 1.0–1.4 m, against 20 m and 1.36 m here), and sublimation of dirty ice under an uneven lag makes
            1.36 m of relief in 1–8 Myr with 6–15 m of lowering, but it does not set the spacing, and the brain coral edge shows
            no step down (−0.1 ± 0.2 m). The dry reading is favoured over sorting; the spacing itself is not explained.
          </li>
        </ol>
      </section>

      <section>
        <h2>1. Where it is</h2>
        <figure className="chart wide">
          <LatitudeChart s={s} />
          <figcaption>
            <span className="key north" /> north <span className="key south" /> south: share of searched images with
            brain coral per 2.5°, with ±1σ. <span className="key model" /> model: share of the last 20 Myr in which
            ice within 1 m warms past 250 K. Blue shading: ice stable today in the model.
          </figcaption>
        </figure>
        <ul>
          <li>
            Half-maximum band: <strong>{bandLabel(obs.N)}</strong> and <strong>{bandLabel(obs.S)}</strong>. At 30–50°
            the rate is {pct(fN.band_rate)} of images in the north and {pct(fS.band_rate)} in the south, so the bands
            mirror each other but differ by {(fN.band_rate / fS.band_rate).toFixed(0)}×
            {chk.south_band_rate_calibrated
              ? ` (${(fN.band_rate / chk.south_band_rate_calibrated).toFixed(0)}× with the southern check below)`
              : ""}
            .
          </li>
          <li>
            Rates count each vetted image as yes 1, maybe ½, no 0, and every unvetted image by the precision of its
            segmented-area tier among the {st.vetted_yes + st.vetted_maybe + st.vetted_no} vetted images: strong{" "}
            {pct(prec.strong.precision, 0)} (n = {prec.strong.n}), moderate {pct(prec.moderate.precision, 0)} (n ={" "}
            {prec.moderate.n}), weak {pct(prec.weak.precision, 0)} (n = {prec.weak.n}).
          </li>
          <li>
            <strong>Checks on those rates.</strong> In the north the tier precisions predict{" "}
            {chk.calibration.N.expected.toFixed(0)} brain coral images among {chk.calibration.N.n} vetted ones and people
            found {chk.calibration.N.observed.toFixed(0)}. In the south they predict{" "}
            {chk.calibration.S.expected.toFixed(1)} among {chk.calibration.S.n} and people found{" "}
            {chk.calibration.S.observed.toFixed(1)}; scaled by that, the southern rate is{" "}
            {chk.south_band_rate_calibrated === null ? "unknown" : pct(chk.south_band_rate_calibrated)} instead of{" "}
            {pct(fS.band_rate)}. With so few southern images vetted, both are estimates. The segmentation marked
            nothing in {chk.missed_by_segmentation.yes} of the {chk.missed_by_segmentation.vetted_yes} images people
            called brain coral (and {chk.missed_by_segmentation.maybe} maybes), so every rate here is a lower bound.
          </li>
          <li>
            HiRISE images 30–50°S as often as 30–50°N, so the asymmetry is not targeting. The south lacks a fretted
            terrain like Deuteronilus–Protonilus to host glaciers <Cite k="Head2006" />.
          </li>
        </ul>
      </section>

      <section>
        <h2>2. What controls it</h2>
        <p className="muted">
          Rate in each class divided by the hemisphere's 30–50° average (1× = average), north{" "}
          <span className="key north" /> and south <span className="key south" />. Classes with fewer than 30 images
          are left out.
        </p>
        <div className="chart-grid">
          <FactorChart s={s} factor="ci_1_5" classes={["< 0.1", "0.1–0.3", "0.3–0.5", "> 0.5"]} />
          <FactorChart s={s} factor="ci_0_1" classes={["< 0.1", "0.1–0.3", "0.3–0.5", "> 0.5"]} />
          <FactorChart s={s} factor="slope_deg_2km" classes={["< 0.5", "0.5–1", "1–2", "> 2"]} />
          <FactorChart s={s} factor="elev_m" classes={["< −4", "−4", "−3", "−2", "−1", "0–2", "> 2 km"]} />
        </div>
        <ul>
          <li>
            <strong>Ice 1–5 m down</strong> (SWIM <Cite k="Morgan2021" />): {pct(ci15[3].rate)} of northern images
            where its consistency is above 0.5, against {pct(ci15[0].rate)} below 0.1.
          </li>
          <li>
            <strong>But not ice at the surface:</strong> where ice in the top metre is strongest the rate falls to{" "}
            {pct(ci01[3].rate)}, from {pct(ci01[2].rate)}. That is the intact mantle covering the texture{" "}
            <Cite k={["Mustard2001", "Kreslavsky2002"]} />.
          </li>
          <li>
            <strong>Rugged ground</strong> (MOLA <Cite k="Smith2001" />): {pct(slope[3].rate)} on slopes over 2° against {pct(slope[0].rate)} on flat
            ground. In the north the peak is at −3 to −1 km ({pct(elev[2].rate)}), the dichotomy slope; in the south
            the rate rises with height, on crater fills and the Hellas rim. Elevation itself is not the control; the
            glacier-bearing relief is.
          </li>
          <li>
            <strong>Higher than the band around it.</strong> At this 2 km scale the {set.brain_coral.n} vetted brain coral
            images have a median elevation of {(set.brain_coral.elev_median_m / 1000).toFixed(1)} km and slope of{" "}
            {set.brain_coral.slope_median_deg.toFixed(1)}°, against {(set.searched_band.elev_median_m / 1000).toFixed(1)} km
            and {set.searched_band.slope_median_deg.toFixed(1)}° for the {set.searched_band.n} other searched images at
            35–46°N; {pct(set.brain_coral.share_slope_le_max, 0)} lie on slopes of 3° or less
            ({pct(set.searched_band.share_slope_le_max, 0)} of the others). Brain coral lies on valley and crater floors
            inside that relief, which MOLA cannot resolve; decametre slopes need HiRISE terrain models.
          </li>
        </ul>
      </section>

      <section>
        <h2>3. When it was active</h2>
        <figure className="chart wide">
          <TimelineChart s={s} />
          <figcaption>
            White: obliquity averaged over 250 kyr <Cite k="Laskar2004" />. <span className="key north" /> northern and{" "}
            <span className="key south" /> southern band: share of latitudes where buried ice thaws at least once a
            year (250 K). <span className="key model" /> Fresh-crater retention ages with 1σ{" "}
            <Cite k={["Morgan2025", "Hartmann2005", "Michael2013"]} />.
          </figcaption>
        </figure>
        <ul>
          <li>
            The model's ice at 40°N and −3 km is stable only above {s.ice_40N_min_obliquity}° obliquity. Thaw in both
            bands ends at {ma(endN)}, when the mean tilt falls from about 35° to 25°. That is the end of the last
            250 kyr step in which over 5% of the band thaws, averaged over 1 Myr; stricter or looser rules give 4.0–4.5 Ma
            (any latitude, or half the band, at 1 kyr steps). Every rule falls inside the crater ages.
          </li>
          <li>
            <strong>Caveat on these absolute numbers.</strong> Against THEMIS, the climate model reads about 10 K warm at night
            with the mapped thermal inertia. Calibrated to THEMIS (inertia × 0.63), shallow ice is stable over much more of the
            band: the 1 m ice edge reaches the band's equatorward edge at 28–30° obliquity instead of 34° or more, so the thaw
            shares and the date thaw ended may move. With Chamberlain and Boynton's (2007) water vapour at every tilt, the
            model's southern ice limit is within 0–3° of theirs and its northern limit 3–17° poleward (they map real albedo,
            inertia and elevation; this is one zonal surface). An earlier, wetter table had made ice stable everywhere at
            40–45° tilt, which no published model finds (<a href={CLIMATE_VALIDATION}>climate validation</a>). Contrasts
            within one image (inertia, night temperature) do not depend on this (<a href={SITES_PR}>thermal audit</a>).
          </li>
          <li>
            Fresh craters on brain coral record the end of resurfacing at{" "}
            {young.map((r) => `${r.age_ma} ± ${r.age_err_ma} Ma (${r.landform}, ${r.region})`).join("; ")}. Their older
            fits (22–33 Ma) mark when deflation of about 10 m began <Cite k="Morgan2025" />. Our own CTX count of 70–130 m
            craters on 102 km² of brain coral gives about 30 Ma (16–84%: 22–41), consistent with those older fits; it counts
            degraded craters too, so it is an upper limit, not a confirmation (<a href={CRATER_REPO}>crater counting</a>).
          </li>
          <li>
            The open-cell Arcadia apron (4.6 Ma) cannot be told apart from the closed-cell Ismenius surfaces (2.6–3.3 Ma)
            with six fresh craters: at the Ismenius LDA age, six or more would appear on its 794 km² by chance a
            quarter of the time (<a href={CRATER_REPO}>crater counting</a>; its ages reproduce all 22 of Morgan's
            within 4%). These are hand counts: our automatic detector is not yet reliable on HiRISE brain coral, whose cells
            look like small craters (<a href={CRATER_SITE}>crater site</a>).
          </li>
          <li>
            Before that, brain coral surfaces are 50–250 Myr old (all craters), the age of the glaciers themselves.
          </li>
        </ul>
      </section>

      <section>
        <h2>4. Why it looks like that</h2>
        <figure className="chart wide">
          <figcaption>
            Cell size and height. a, b: one dot per image (median of its windows, bar the middle half); c: every window's
            wavelength inside brain coral, on clear ground within 1 km, and on look-alikes rejected by eye; d: relief in
            HiRISE DTMs. Made by <code>cellsize/story_figure.py</code>; numbers beside it as CSV.
          </figcaption>
          <img
            src={`${import.meta.env.BASE_URL}data/cellsize/fig_cellsize_story.png`}
            alt="Four panels: cell wavelength against latitude (no trend) and against SWIM near-surface ice (finer where ice is mapped); window wavelengths inside brain coral peak at 20 m while nearby ground peaks near 10 m; relief in DTMs about 1.4 m, rising with wavelength"
            style={{ width: "100%", background: "#fff", borderRadius: 8 }}
            loading="lazy"
          />
        </figure>
        <ul>
          <li>
            <strong>Cells about 20 m apart.</strong> Ridge-to-ridge spacing from the 2D power spectrum of 933 windows in
            119 confirmed images has a median of 20 m (10th–90th percentile 16–25 m), with no trend in latitude. It is
            finer where the ground is lower and shallow ice more likely, and finer in Arcadia (16 m) than in the Mensae
            (21 m, compared at the same 0.25 m pixels) (<a href={`${REPO}/pull/5`}>cell size</a>). Measuring the same
            windows again at coarser pixels gives the same spacing, so the differences are in the ground. The ground
            within a kilometre of brain coral has a weaker ring at half the spacing (10 m), so 20 m is brain coral's own
            scale; ground that people judged not to be brain coral shares it, so the number describes the texture rather
            than proves the identification. In 11 HiRISE elevation models the cells stand 1.4 m from crest to trough
            (10th–90th percentile 0.8–2.1 m), 2.3 times the same band beside them, and wider cells are taller: height ÷
            spacing stays near 0.07 (<a href="#/analyze/cells">measure it yourself</a>).
          </li>
          <li>
            <strong>Cracks over a shallow ice table: published, not reproduced.</strong> In Mellon et al.'s finite-element
            model, thermal contraction cracks in ice-cemented ground space themselves by the depth of the ice table: 3–6 m polygons over ice 2–6 cm down, about 20 m over ice
            slightly deeper than 10 cm, and no cracking once the ice is deeper than about 20 cm <Cite k="Mellon2008" />. Our
            climate model, run with Chamberlain and Boynton's (2007) water vapour, never puts the equilibrium ice table at 40°N
            that shallow: it is stable from {s.ice_40N_min_obliquity}° tilt and lies{" "}
            {Math.round(100 * Math.min(...s.ice_40N_by_obliquity.flatMap((r) => (r.ice_table_m === null ? [] : [r.ice_table_m]))))}–
            {Math.round(100 * Math.max(...s.ice_40N_by_obliquity.flatMap((r) => (r.ice_table_m === null ? [] : [r.ice_table_m]))))} cm
            down at every tilt (never under 38 cm anywhere in the bands). An earlier, wetter vapour table put it at 5–30 cm at
            40–45° tilt, which no published model finds; ice seen within about 20 cm today is a relic out of equilibrium
            (Dundas et al. 2021), not the equilibrium table (<a href={CLIMATE_VALIDATION}>climate validation</a>). The model
            also puts ice 8 times too deep at the Phoenix site, so its absolute depths are uncertain. Our own stress model (Maxwell solid, Mellon et al.'s rheology, on
            our thermal model; then elastic finite elements for the stress at a polygon's centre, checked against exact cases
            and a handbook crack opening within 5%) reproduces their rule in direction: stress just above the 2–3 MPa strength
            of frozen soil makes large polygons (at 68°N, 2 m cracks give 6–7 m with ice at 2 cm and 10–20 m at 30 cm). It does
            not reproduce the amounts: its stress is higher, 5.0 MPa where theirs no longer cracks. At 40°N the ground does not
            crack today at any ice depth (0.7–1.3 MPa); 20 m cells would need ice within 15 cm, obliquity near 45° and cracks 2–4 m
            deep (assumed, not computed). With the ice at the climate model's equilibrium depth (0.5 m or deeper) the stress
            stays under the strength at every tilt (2.0 MPa at most even with ice at 0.2 m, 0.9 MPa with ice at 1 m;{" "}
            <a href={HEAVE_PR}>frost heave</a>). So in equilibrium the ground at 40°N does not crack; contraction needs relic
            shallow ice, which is not modelled, and is not an explanation. Nor do
            thin cracks hide below the elevation models: at 0.25 m, the Phoenix landing site's 3–6 m polygons show up in all 22
            windows, brain coral's in 6 of 198 (3%). Cells are wider where the climate model puts ice deeper (ρ 0.45, 106 places),
            but that vanishes within 500 m elevation bands (p ≥ 0.23), so the model's ice depth adds nothing beyond elevation
            (<a href="#/analyze/cells">cell size</a>). Sublimation polygons in Antarctica's Beacon
            Valley have the same size and relief, about 22 m across with troughs 1 m deep <Cite k="Levy2008" />, against our
            20 m and 1.4 m crest to trough. A
            sorting layer would have to be metres thick: 5 m for 20 m cells by Rayleigh convection in the active layer{" "}
            <Cite k="Ray1983" />, 9–15 m in our frost heave model (its cells, measured the same way, are 1.3–1.9 times its
            layer), where our climate model thaws only the top centimetres. The model also makes relief 0.16–0.22 of the spacing,
            against 0.07 measured. Its cells would be finer where an ice table caps the layer, but cracks give the same sign, and the link to modelled ice
            depth is elevation's, so that correlation does not choose between the two (<a href="#/analyze/cells">model
            against measurement</a>).
          </li>
          <li>
            <strong>Rocks favour ridges, at every size.</strong> Relative to the same contrast outside, brain coral troughs
            hold 0.70× the rocks of its ridges at 8 of 11 sites (p 0.03), with no size selectivity (large ÷ small 1.04), so this
            is not sorting; and {pct(ROCKS.aboveInside, 0)} of rocks sit above the local surface
            against {pct(ROCKS.aboveOutside, 0)} outside (<a href={ROCK_PR}>rock survey</a>, 9.3 M rocks ≥ 0.75 m).
          </li>
          <li>
            <strong>Frost sorting gets the position right.</strong> The sorting model{" "}
            <Cite k="Kessler2003" />, scaled to Mars, puts {pct(ROCKS.modelAboveEarly, 0)} of boulders on the higher
            half after 10 iterations, the same share. The rocks allow only the first few percent of a full sorting
            run (<a href={HEAVE_PR}>frost heave model</a>).
          </li>
          <li>
            <strong>It gets the number wrong.</strong> Brain coral holds {ROCKS.densityAll} of the rocks per area of the
            ground around it ({ROCKS.densityConfident} counting only detections the classifier scores 0.95 or more, so
            faint detections do not make the deficit); sorting keeps the count ({ROCKS.modelEdgeRatio}). By size the
            medians run from {ROCKS.densitySmall} for rocks 0.75–1 m across to {ROCKS.densityLarge} for 2–4 m (<a
            href={HEAVE_PR}>rock classifier</a>, medians of ten scenes), but the catalogue is complete only from about
            1.5 m, and above that the ratio falls with size in 5 scenes and is flat in 5. Burial would hide the smallest
            first, and rock shadows inside are as tall for their width as outside ({ROCKS.shadowAspectRatio} times), so
            the rocks are not half buried. These are counts as detected: planted rocks are found less often inside brain
            coral (0.82× at 1–1.5 m, 0.55× at 3 m), and corrected for that the deficit is 0.90 (0.77–1.06), not established, so
            what follows describes what the detected counts would need. Scene by scene, the deficit and the share of rocks on high ground are unrelated
            (ρ = {ROCKS.deficitVsHighGroundRho}): fewer rocks is a property of the ground, not of the sorting. Our frost heave model cannot make the
            deficit by sorting alone; the median scene fits with about a third fewer rocks to start with and a loss that
            grows with size, either frost cracking (46% of rocks split) or every rock 6% smaller, which could
            also be how sizes are measured, a third of a pixel (<a href={HEAVE_PR}>deficit runs</a>). Only{" "}
            {ROCKS.smallRockRecovery} of rocks 0.75–1 m across are found again in a second image of the same ground, so
            counts of small rocks are lower limits; the classifier's detection rate on brain coral texture against hand
            counts is not validated.
          </li>
          <li>
            <strong>Ridges follow contours.</strong> On ground steeper than 5°, {ROCKS.ridgesDownslope} of ridges run
            downslope against {ROCKS.ridgesDownslopeChance} by chance. The sorting model turns ridges downslope above
            about 4°, so here model and data disagree.
          </li>
        </ul>
      </section>

      <section>
        <h2>5. Measured against simulated</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Quantity</th>
                <th>Measured</th>
                <th>Simulated</th>
                <th>Verdict</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Equatorward edge of the band</td>
                <td>{Math.abs(obs.N[0]).toFixed(1)}°N, {Math.abs(obs.S[1]).toFixed(1)}°S (this search)</td>
                <td>
                  {me.N.past_thaw_edge?.toFixed(1)}°N, {me.S.past_thaw_edge?.toFixed(1)}°S: buried ice that thawed in
                  20 Myr (climate model)
                </td>
                <td>
                  <Verdict v="agrees" /> within 3°
                </td>
              </tr>
              <tr>
                <td>Poleward edge of the band</td>
                <td>
                  {Math.abs(obs.N[1]).toFixed(1)}°N, {Math.abs(obs.S[0]).toFixed(1)}°S; mapped burial by mantle above
                  45°N, complete above 48°N <Cite k="Sejourne2018" />
                </td>
                <td>
                  Ice stable today from {me.N.present_ice_edge}°N, {me.S.present_ice_edge}°S; the model has no mantle,
                  and its ice sits too deep at the Phoenix site (39 cm against about 5 cm)
                </td>
                <td>
                  <Verdict v="differs" /> mantle burial, not modelled
                </td>
              </tr>
              <tr>
                <td>Ground ice at 40°N today</td>
                <td>
                  SWIM 1–5 m consistency {lat40?.swim_ci_1_5} at 40–42.5°N; ice exposed by impacts at 39°N{" "}
                  <Cite k="Dundas2014" /> and 35°N <Cite k="Posiolova2022" />
                </td>
                <td>Not stable at any elevation at 25° tilt; stable above {s.ice_40N_min_obliquity}°</td>
                <td>
                  <Verdict v="differs" /> the ice is relict
                </td>
              </tr>
              <tr>
                <td>End of activity</td>
                <td>
                  {Math.min(...youngAges)}–{Math.max(...youngAges)} Ma, fresh craters <Cite k="Morgan2025" />
                </td>
                <td>{ma(endN)}, last thaw in the bands</td>
                <td>
                  <Verdict v="agrees" />
                </td>
              </tr>
              <tr>
                <td>Rocks above the local surface</td>
                <td>
                  {pct(ROCKS.aboveInside, 0)} inside, {pct(ROCKS.aboveOutside, 0)} outside
                </td>
                <td>{pct(ROCKS.modelAboveEarly, 0)} after 10 sorting iterations</td>
                <td>
                  <Verdict v="agrees" />
                </td>
              </tr>
              <tr>
                <td>Rocks inside ÷ outside</td>
                <td>
                  {ROCKS.densityEdgeMedian}–{ROCKS.densityPooled}
                </td>
                <td>{ROCKS.modelEdgeRatio} (sorting alone)</td>
                <td>
                  <Verdict v="differs" /> needs another process
                </td>
              </tr>
              <tr>
                <td>Ridges on slopes over 5° running downslope</td>
                <td>{ROCKS.ridgesDownslope}</td>
                <td>most, above about 4°</td>
                <td>
                  <Verdict v="differs" />
                </td>
              </tr>
              <tr>
                <td>Cell spacing</td>
                <td>20 m; finer with shallower modelled ice, but only through elevation; no 3–6 m crack net at 0.25 m</td>
                <td>
                  about 20 m cracks over a 10–20 cm ice table <Cite k="Mellon2008" />; equilibrium ice at 40°N is never shallower than
                  about 50 cm, and with ice that deep our stress model does not crack the ground; sorting needs 9–15 m of freezing, our model gives
                  at most 1.3–4 m
                </td>
                <td>
                  <Verdict v="untested" /> for cracking (one narrow corner); <Verdict v="differs" /> for sorting
                </td>
              </tr>
              <tr>
                <td>Rocks in troughs per rock on ridges, by size (0.75–3 m)</td>
                <td>{ROCKS.troughRidgeBySize} at every size ({ROCKS.troughRidgeOutside} outside)</td>
                <td>sorting moves the largest first; dust burial hides the smallest first</td>
                <td>
                  <Verdict v="differs" /> neither size trend is seen
                </td>
              </tr>
              <tr>
                <td>Rocks inside per rock outside, by size (0.75–4 m)</td>
                <td>
                  medians {ROCKS.densitySmall} for 0.75–1 m to {ROCKS.densityLarge} for 2–4 m; above 1.5 m (complete)
                  falling in 5 scenes, flat in 5; shadows as tall for their width as outside
                </td>
                <td>sorting keeps the count ({ROCKS.modelEdgeRatio}); burial hides the smallest first</td>
                <td>
                  <Verdict v="differs" /> neither, as detected; corrected for detection, no deficit is established
                </td>
              </tr>
              <tr>
                <td>Area on slopes of 3° or less, over 30 m and 100 m</td>
                <td>
                  {pct(ROCKS.flatShare30m, 0)} and {pct(ROCKS.flatShare100m, 0)} (outside {pct(ROCKS.flatShare30mOutside, 0)}{" "}
                  and {pct(ROCKS.flatShare100mOutside, 0)})
                </td>
                <td>sorted circles form on slopes under about 3°</td>
                <td>
                  <Verdict v="agrees" /> at 30 m and longer
                </td>
              </tr>
              <tr>
                <td>Ridge height above the surroundings' roughness</td>
                <td>
                  {ROCKS.ridgeExcessHeight} (HiRISE DTMs, 1 m posting); in the band of the cell wavelength 1.4 m crest to trough
                  (0.8–2.1 m, 11 DTMs), 2.3× the ground beside
                </td>
                <td>Earth: rings rise up to 0.5 m around 3–4 m circles</td>
                <td>
                  <Verdict v="differs" /> height ÷ spacing 0.07 (0.05–0.10) on Mars, about 0.15 on Earth
                </td>
              </tr>
              <tr>
                <td>Surface albedo</td>
                <td>
                  TES {alb.median_yes.toFixed(3)} at confirmed sites <Cite k="Christensen2004" />
                </td>
                <td>{s.model_albedo} (model's nominal surface)</td>
                <td>
                  <Verdict v="agrees" />
                </td>
              </tr>
              <tr>
                <td>Thermal inertia</td>
                <td>
                  median {THERMAL.medianTI} J m⁻² K⁻¹ s⁻½ at {THERMAL.sites} vetted images (TES <Cite k="Putzig2007" />,
                  THEMIS 100 m); brain coral and its neighbours alike at matched latitude (p = {THERMAL.themisMatchedP})
                </td>
                <td>
                  {s.model_inertia} assumed; with each site's own surface, ice comes nearer the surface at lower tilt and 2 cm
                  ice reaches 250 K from {THERMAL.crossingsFrom} obliquity instead of 40° (<a href={SITES_PR}>site runs</a>)
                </td>
                <td>
                  <Verdict v="agrees" /> in direction; does not pick out brain coral
                </td>
              </tr>
              <tr>
                <td>Deflation since ~25 Ma</td>
                <td>about 10 m <Cite k="Morgan2025" /></td>
                <td>6–15 m in a closed-form sublimation model that makes the 1.36 m relief in 1–8 Myr (<a href={HEAVE_PR}>frost heave</a>)</td>
                <td>
                  <Verdict v="agrees" /> in amount; no edge step seen
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section>
        <h2>6. Thermal and ice proxies</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Proxy</th>
                <th>What it senses</th>
                <th>At brain coral (30–50°N)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>SWIM ice consistency <Cite k="Morgan2021" /></td>
                <td>Radar, neutron, thermal and landform evidence for ice in the top 1 m, 1–5 m, below 5 m</td>
                <td>
                  Rate rises {(ci15[3].rate / ci15[0].rate).toFixed(0)}× from the lowest to the highest 1–5 m class; falls
                  where ice fills the top metre
                </td>
              </tr>
              <tr>
                <td>Fresh impacts exposing ice</td>
                <td>Clean ice within a metre or so</td>
                <td>
                  Seen at 39°N and 35°N <Cite k={["Dundas2014", "Posiolova2022"]} />: the band's equatorward edge. Inside
                  the band, 10 new craters show ice, 6 possibly, 52 none
                </td>
              </tr>
              <tr>
                <td>SHARAD radar</td>
                <td>Bulk ice in the host landforms</td>
                <td>
                  Lobate debris aprons are mostly ice under a thin debris cover <Cite k="Plaut2009" />
                </td>
              </tr>
              <tr>
                <td>TES albedo</td>
                <td>Bright dust against darker rock or lag</td>
                <td>
                  Lower at confirmed sites: {alb.median_yes.toFixed(3)} against {alb.median_no.toFixed(3)} at rejected
                  ones (n = {alb.n_yes}, {alb.n_no}; Mann–Whitney p = {alb.p})
                </td>
              </tr>
              <tr>
                <td>THEMIS night IR</td>
                <td>Night warmth, a stand-in for thermal inertia (rock, crust or ice-cemented ground)</td>
                <td>
                  Relative brightness only (the mosaic is stretched); local contrast does not separate confirmed from
                  rejected sites (p = {nir.p})
                </td>
              </tr>
              <tr>
                <td>Crater retention <Cite k="Morgan2025" /></td>
                <td>How recently the surface was reworked</td>
                <td>Resurfacing ended about 3 Ma after ~10 m of deflation</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p className="muted">
          Thermal inertia follows latitude, not brain coral: over 30–50° confirmed images sit on slightly higher TES night
          inertia ({THERMAL.tesNightBand}, p = {THERMAL.tesNightBandP}), but rejected images lie further south, and at
          matched latitude the difference is gone. A 100 m THEMIS pixel spans several ridges, so this does not rule out a
          contrast between ridge and trough. Within each image, though, inertia under the classifier's brain coral tiles is about
          4% lower than the rest of the image in 85% of confirmed images, more than in rejected ones (<a
          href="#/analyze/apart">what sets it apart</a>): a finer surface, not ice within 2 cm. Night temperatures through the year
          narrow it further: brain coral is about 0.6 K colder at night, which a finer surface fits and ice 2–10 cm down does
          not; ice 15 cm or deeper, the depth the crack spacing needs, is not excluded. Day and night together fit a surface about 3% less inert; day images exclude an
          emissivity difference above 0.24%, and rejected images show a third of the effect. Rejected images show a smaller drop of
          the same sign: the cold goes with the textured, low-inertia ground the classifier responds to, and is strongest where
          brain coral was confirmed. Missing:
          HiRISE-scale temperature from THEMIS daytime and night pairs.
        </p>
      </section>

      <section>
        <h2>7. What would change this story</h2>
        <p>Three gaps in our own work, largest first:</p>
        <ul>
          <li>
            <strong>Scale.</strong> Sorting needs a layer that freezes and thaws to 9–15 m for 20 m cells; our climate model
            warms the ground to 250 K no deeper than 22 cm in any orbit, and keeps 9–15 m at 189–216 K. Cracking over a 10–20 cm ice
            table gives the size in Mellon et al.'s model (section 4), but equilibrium ice at 40°N never lies that shallow, so our stress
            model does not crack the ground there; only relic ice out of equilibrium could, and sublimation makes the relief without setting the spacing. So nothing we have
            run sets the 20 m spacing: this is the largest open question, and the frost sorting runs we can match are only a
            few percent of a full run.
          </li>
          <li>
            <strong>Where the classifier learned.</strong> All 20 brain coral images it was trained on are at 37–42°N in the
            Mensae, and its precision was checked almost only at 30–50°N (197 of 212 checked, tiered images). Rates outside
            that band, south and near the equator included, rest on precision measured elsewhere. The{" "}
            <a href="#/analyze/label">labelling tool</a> draws a blind sample from every zone to measure it there, and also
            looks for brain coral the classifier missed. One check is already possible: among confirmed images, the
            segmentation marks as much of Arcadia's finer brain coral as of the Mensae's (median {s.checks.training_transfer.median_coverage.Arcadia.toFixed(0)}%
            against {s.checks.training_transfer.median_coverage.other.toFixed(0)}% of the image, p = {s.checks.training_transfer.mann_whitney_p.toFixed(2)}),
            so it has not learned only the Mensae's cell size.
          </li>
          <li>
            <strong>Cell size and image scale.</strong> Cells measure finer in images taken at finer pixels (ρ = 0.40). The
            same windows binned to coarser pixels keep their spacing, so this is where each kind of image was taken, not the
            measurement; Arcadia and the Mensae differ at the same pixel scale.
          </li>
        </ul>
        <p>And what new data would test:</p>
        <ul>
          <li>Vetting the southern candidates at full resolution: if few hold up, the southern band shrinks.</li>
          <li>
            Temperature at the scale of single ridges and troughs (THEMIS day and night pairs, or a future
            thermal imager): at 100 m to 3 km brain coral looks like its neighbours (section 6), so any ice-cemented or
            rocky contrast must lie inside a cell.
          </li>
          <li>
            Brain coral poleward of 48°N where the mantle has been stripped, in scarps or fresh craters, would confirm
            burial as the poleward cut-off.
          </li>
          <li>
            A sublimation model with a lag that varies along the ground (not only a closed form), to test whether it can
            choose a 20 m spacing and what step it predicts at the brain coral edge, which the elevation models do not show.
          </li>
          <li>
            Liquid water: our model's thaw is at 250 K (thin films or brines). Buried ice in the bands never reaches
            273 K in the last 20 Myr, in line with the rarity of a thawing active layer at these obliquities{" "}
            <Cite k="Kreslavsky2008" />. The bare surface at 40°N is another matter: it passes 273 K at a pressure above
            the triple point on 141 sols a year today and 256 with perihelion in northern summer, the transient-melting
            criterion of <Cite k="Richardson2005" /> (the climate model's comparison,{" "}
            <a href={`${CLIMATE_REPO}/blob/main/docs/VALIDATION.md`}>validation</a>). That is warm dry ground: ice 2 cm down peaks at
            228–258 K. A wet origin would need surface frost or snow to melt, brines, or an older, wetter climate.
          </li>
        </ul>
      </section>

      <section>
        <h2>8. Do it yourself</h2>
        <ul>
          <li>
            <a href="#/analyze/classify">Classify an image</a>: run the brain coral network on any HiRISE image in your
            browser. <a href="#/explore">The map</a> shows every image searched and every vetting note.
          </li>
          <li>
            <a href={`${CLIMATE_SITE}#/analyze`}>Ground temperature and ice</a>: the thermal and ice-table model
            <Cite k="Schorghofer2005" /> for any latitude, elevation, tilt, surface and dust.{" "}
            <a href={CLIMATE_SITE}>Explore</a> plays the last 20 Myr.
          </li>
          <li>
            <a href={HEAVE_PR}>Frost heave</a>: stone sorting <Cite k="Kessler2003" />, scaled to Mars (in
            review).
          </li>
          <li>
            Rebuild these numbers:{" "}
            <code>python story/make_story.py --climate ../Mars-Liquid-Water-Climatology</code> (inputs listed in the
            script; SWIM and MOLA sampling in <code>story/sample_env.py</code>).
          </li>
          <li>
            <a href={`${REPO}/tree/main/story/figures`}>Figures for a paper</a>: the map, latitude, factors and timeline
            figures as PNG and PDF, each with its numbers as CSV, rebuilt by <code>python story/make_figures.py</code>.
          </li>
          <li>
            Code: <a href={REPO}>brain coral</a>, <a href={CLIMATE_REPO}>climate model</a>,{" "}
            <a href={ROCK_PR}>rock detector</a>, <a href={CRATER_REPO}>crater counting</a>. Climate model commit used:{" "}
            <code>{s.climate_commit.slice(0, 7)}</code>.
          </li>
        </ul>
      </section>

      <section>
        <h2>9. Validation of each component</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Component</th>
                <th>Checked against</th>
                <th>Result</th>
                <th>Kind</th>
              </tr>
            </thead>
            <tbody>
              {VALIDATION.map((v) => (
                <tr key={v.component}>
                  <td>
                    <a href={v.where.url}>{v.component}</a>
                  </td>
                  <td>{v.check}</td>
                  <td>{v.result}</td>
                  <td>
                    <span className={`kind ${v.kind}`}>{v.kind}</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          Independent: compared with something outside this project (a published value, another code, an analytic
          limit). Internal: compared with itself (held-out data, a port, a repeat). None: not checked.
        </p>
      </section>

      <section id="how-made">
        <h2>How this page was made</h2>
        <p>
          The brain coral search, its training labels and the vetting of candidate images were done by the project's
          scientists <Cite k="Pearson2024" />. After the project's funding ended, the later analyses (the climate
          comparison, the frost heave model, the rock survey statistics and this page) were written with an AI
          assistant, Claude (Anthropic), directed and reviewed by the project's authors. The assistant wrote the code
          and the text; every number comes from scripts in the linked repositories, is regenerated by them, and is
          checked by the tests and comparisons in section 9. The figures are drawn by plotting code from those data,
          not by an image generator. The authors are responsible for the content; the assistant is not an author.
        </p>
      </section>

      <section>
        <h2>References</h2>
        <ol className="refs">
          {REFERENCES.map((r) => (
            <li key={r.key} id={`ref-${r.key}`}>
              {r.text} {r.url && <a href={r.url}>link</a>}
            </li>
          ))}
        </ol>
      </section>
    </article>
  );
}
