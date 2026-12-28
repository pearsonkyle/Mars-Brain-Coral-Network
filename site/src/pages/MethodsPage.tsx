// How every number on this site is made: each method names what it is used for, its code and how it was checked.
import type { ReactNode } from "react";
import { STEPS } from "../rebuild/steps";
import { hrefFor, type MethodTab } from "../router";
import { CLIMATE_REPO, CLIMATE_SITE, CRATER_REPO, CRATER_SITE, HEAVE_PR, REFERENCES, REPO, ROCK_PR, ROCK_REPO, VALIDATION } from "../story/content";

const Code = ({ repo = REPO, path }: { repo?: string; path: string }) => (
  <a href={`${repo}/blob/main/${encodeURI(path)}`} target="_blank" rel="noreferrer">
    <code>{path}</code>
  </a>
);

function Method({ id, title, used, code, check, children }: { id: string; title: string; used: string; code: ReactNode; check: ReactNode; children: ReactNode }) {
  return (
    <section className="method" id={id}>
      <h2>{title}</h2>
      <p className="meta">
        <b>Shown as:</b> {used}
      </p>
      {children}
      <p className="meta">
        <b>Code:</b> {code}
        <br />
        <b>Check:</b> {check}
      </p>
    </section>
  );
}

function MethodsTab() {
  return (
    <>
      <p className="lede">
        From 58,209 HiRISE images to the story: how each step is done, where its code is, and how it was checked. The{" "}
        <a href={hrefFor("methods", "validation")}>Validation</a> tab lists every check in one table.
      </p>
      <Method id="search" title="1. Search" used="the dots on the Explore map" code={<><Code path="pipeline.py" />, <Code path="eval_classifier.py" />, <Code path="eval_segmentation.py" /></>}
        check={<>held-out tiles (an upper bound, see <a href={hrefFor("methods", "training")}>Training</a>); people's vetting of 300 flagged images</>}>
        <p>
          Each RED image is read at about 1 m/px and cut into 128 × 128 tiles. A MobileNetV3 classifier flags brain coral
          tiles; flagged images are segmented at full resolution by a U-Net, and the share of the image it marks is the
          image's <em>segmented area</em>. Pearson et al. (2024) describe both networks.
        </p>
      </Method>
      <Method id="vetting" title="2. Vetting" used="the vetted images on the map; the precision of each tier" code={<Code path="Brain Coral Assessment - Revised_Table.csv" />}
        check="the vetting is the reference the rates are calibrated on; it has not been repeated by a second person">
        <p>
          People looked at 300 images and called each brain coral, maybe or not. Unvetted images are grouped by
          segmented area: strong over 2%, moderate 0.5–2%, weak 0.05–0.5%, none below. A tier's <em>precision</em> is the
          share of its vetted images that are brain coral, a maybe counting half.
        </p>
      </Method>
      <Method id="rates" title="3. Detection rate and its error" used="the latitude chart, the factor charts and the bands on the Story page"
        code={<><Code path="story/make_story.py" /> (<code>rate_by</code>, <code>weight_sigma</code>, <code>half_max_band</code>); <Code path="site/src/estimate/rates.ts" /></>}
        check="unit tests with hand-computed cases; the browser port reproduces every rate">
        <p>
          Each image counts as the chance that it holds brain coral: 1, ½ or 0 where people vetted it, else its tier's
          precision. A bin's rate is the mean of those weights. Its error adds two parts: the counting error of independent
          images, √Σw(1−w)/n, and each tier's precision error √(p(1−p)/n<sub>tier</sub>), which every unvetted image of
          that tier shares, so it adds linearly within a tier. The band is where the rate crosses half its peak, by linear
          interpolation between 2.5° bins.
        </p>
        <p>
          Limits. Precision is measured almost only at 30–50°N (197 of 212 tiered vetted images). In the south 11 vetted
          images give 0.58 of the predicted brain coral, so the Story page also gives the southern rate scaled by that.
          Outside the bands too few images were vetted to know the precision: the 0.5–1% there is the tier precision
          applied blindly, not a measurement. The segmentation missed 11 of the 137 confirmed images, so rates are lower
          bounds. <a href={hrefFor("analyze", "estimate")}>Your own estimate</a> lets you change each of these choices.
        </p>
      </Method>
      <Method id="environment" title="4. Ice, elevation and slope at each image" used="the factor charts" code={<Code path="story/sample_env.py" />}
        check="none independent yet: nearest-pixel reads of the published maps">
        <p>
          SWIM ice-consistency maps (0–1 m, 1–5 m, over 5 m; Morgan et al. 2021) and MOLA elevation and 2 km slope are read
          at each image's centre. A 6 km HiRISE strip spans several SWIM pixels, so these describe the setting, not the
          patch of brain coral.
        </p>
      </Method>
      <Method id="climate" title="5. Ground ice and freeze–thaw over 20 Myr" used="the model line on the latitude chart; the timeline"
        code={<a href={`${CLIMATE_REPO}`} target="_blank" rel="noreferrer">Mars-Liquid-Water-Climatology</a>}
        check={<>against Schorghofer's MSIM (0.3 K) and published ice margins; <a href={`${CLIMATE_SITE}#/methods`}>its Methods</a></>}>
        <p>
          A 1D thermal and vapour-diffusion model gives the ice table and how often ice within 1 m passes 250 K (thin films
          and brines) or 273 K, on a grid of tilt and perihelion, weighted along Laskar et al. (2004)'s orbits. The last
          thaw is the end of the last 250 kyr step in which over 5% of a band thaws (1 Myr mean); other rules give 3.5–4.5 Ma.
        </p>
      </Method>
      <Method id="rocks" title="6. Rocks on ridges" used="section 4 and the measured-against-simulated table" code={<a href={ROCK_PR} target="_blank" rel="noreferrer">Mars-Rock-Detector PR 2</a>}
        check="held-out labelled patches; seam-free tiling tests; synthetic ridge trains">
        <p>
          Gradient-boosted trees on 11 × 11 windows find rock shadows in HiRISE orthoimages; width across the sun is the
          diameter. Rocks are placed on HiRISE DTMs and their density is compared per km² of terrain at each height above a
          100 m plane, inside and outside the brain coral mask, so the terrain's own shape cancels.
        </p>
      </Method>
      <Method id="heave" title="7. Frost heave model" used={"the Frost heave tool; “frost sorting gets the position right”"} code={<a href={HEAVE_PR} target="_blank" rel="noreferrer">frost heave page</a>}
        check="Kessler & Werner (2003)'s own patterns reproduced; scaling tests">
        <p>
          Kessler & Werner's stone-sorting model, with lengths scaled by the active layer (lateral sorting radius = half
          its thickness) and time by the heave per cycle. Their 1 m active layer gives patterns about 2 m across; 20 m brain
          coral cells need a layer near 11 m, while the climate model thaws at most 6 cm of ground past 250 K at 40°N.
        </p>
      </Method>
      <Method id="cells" title="8. Cell spacing" used="section 4 of the Story" code={<Code path="cellsize/measure.py" />}
        check="synthetic patterns (2–8%); 24 windows counted by hand (0.93, 17% scatter)">
        <p>
          933 windows of 256 m in 119 confirmed images, read at full resolution. The spacing is the peak of the
          azimuth-averaged 2D power spectrum. Every 0.25 m window was read again and averaged into 0.5 and 1 m pixels
          (<Code path="cellsize/resolution.py" />): the spacing moves 0.2% and 1.2%, so it does not depend on the pixel scale.
        </p>
      </Method>
      <Method id="craters" title="9. Crater ages" used="the timeline; Arcadia against Ismenius" code={<a href={CRATER_REPO} target="_blank" rel="noreferrer">Mars-Crater-Classifier</a>}
        check="all 22 ages of Morgan et al. (2025) Table 1 within 4%; craterstats to 1e-9">
        <p>
          Poisson ages (Michael et al. 2016) with the Hartmann & Daubar (2016) production function and Michael (2013)
          chronology, from Morgan et al. (2025)'s hand counts. The ages in the story are those hand counts. The automatic
          detector (<a href={CRATER_SITE} target="_blank" rel="noreferrer">crater site</a>, with an age diagram tool for your own
          images) is usable on CTX after a completeness correction but not yet on HiRISE brain coral, where cells look like
          craters; it needs HiRISE labels first.
        </p>
      </Method>
    </>
  );
}

function TrainingTab() {
  return (
    <>
      <p className="lede">How each network and classifier was trained, on what, and how far its scores can be trusted.</p>
      <section className="method">
        <h2>Brain coral classifier and U-Net</h2>
        <p>
          Training images: 20 HiRISE images with brain coral and 129 without, each with a hand-drawn mask (
          <a href={`${REPO}/tree/main/training`} target="_blank" rel="noreferrer">training/</a>). <Code path="create_training_data.py" /> cuts
          up to 1,500 windows per brain coral image and enough background windows for a 2:1 balance. <Code path="train_classifier.py" /> and{" "}
          <Code path="train_unet.py" /> split the windows at random, 90/10 and 80/20.
        </p>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Model</th><th>Train / test windows</th><th>F1</th><th>Brain coral right</th><th>Background right</th><th>Speed (1k × 1k / s)</th></tr>
            </thead>
            <tbody>
              <tr><td>MobileNetV3, 128 px (used)</td><td>58,641 / 6,516</td><td>0.988</td><td>98.6%</td><td>99.0%</td><td>97.7</td></tr>
              <tr><td>U-Net, 512 px (used)</td><td>58,641 / 6,516</td><td>0.998</td><td>99.8%</td><td>99.7%</td><td>6.5</td></tr>
              <tr><td>CNN, 128 px, DCT input</td><td>58,641 / 6,516</td><td>0.912</td><td>90.4%</td><td>92.1%</td><td>134.2</td></tr>
            </tbody>
          </table>
        </div>
        <p>
          <strong>Why these scores are an upper bound.</strong> Windows from the same 20 images fall on both sides of the
          random split, so the test windows are neighbours of training windows. On new images the measure is people's
          vetting: 79% of strong, 63% of moderate and 45% of weak candidates are brain coral. All 20 brain coral training
          images lie in the northern Mensae band (about 37–42°N), so how well the network finds brain coral elsewhere, or
          at other pixel scales, has not been measured. One indirect check: among confirmed images the network marks as
          much of Arcadia's 16 m brain coral as of the Mensae's 21 m (median 8% against 10% of the image, p = 0.52).
        </p>
        <p>
          <strong>What would fix it.</strong> Split by image, not by window; add brain coral from Arcadia, Utopia and the
          south, and windows at 0.25, 0.5 and 1 m/px; and measure recall on images people label without seeing the
          network's answer. <a href={hrefFor("analyze", "label")}>Label images</a> collects those labels in the browser.
        </p>
      </section>
      <section className="method">
        <h2>Rock detector</h2>
        <p>
          Gradient-boosted trees on z-scored 11 × 11 windows and eight shadow features, trained on every labelled set in{" "}
          <code>training.zip</code> with held-out checks (<code>benchmarks/train_all.py</code>, seeded). Its labelling page
          samples candidates in three score bands so new labels go where the model is unsure (
          <a href={ROCK_REPO} target="_blank" rel="noreferrer">Mars-Rock-Detector</a>).
        </p>
      </section>
      <section className="method">
        <h2>Crater detector</h2>
        <p>
          Template correlation with rendered craters under each image's sun, then a gradient-boosted classifier trained on
          the public multi-annotator CTX catalogue of Francis et al. (2020) (
          <a href={CRATER_REPO} target="_blank" rel="noreferrer">Mars-Crater-Classifier</a>). Matching the hand counts of
          Morgan et al. (2025) on brain coral is the test it still has to pass. On four expert-marked CTX tiles it matches the
          expert as well as a typical one of six annotators on two tiles and worse on two; on a HiRISE brain coral crop
          its first stage marks about 200 cells as craters where Table 1 predicts 0–2.
        </p>
      </section>
    </>
  );
}

function DataTab() {
  const rows: [string, string, string][] = [
    ["HiRISE RED images (RDR)", "the search; cell spacing; rocks", "NASA/JPL/University of Arizona, PDS (public domain)"],
    ["HiRISE DTMs and orthoimages", "rocks; ridge heights; slopes", "University of Arizona, PDS"],
    ["Vetting table", "precision; confirmed images", "Brain Coral Assessment - Revised_Table.csv, this repository"],
    ["SWIM ice consistency", "ice factors", "Morgan et al. (2021), swim.psi.edu"],
    ["MOLA elevation and slope", "elevation and slope factors; map shading", "Smith et al. (2001), PDS"],
    ["TES albedo, THEMIS night IR", "thermal proxies", "Christensen et al. (2001, 2004), ASU"],
    ["Laskar et al. (2004) orbital solution", "the 20 Myr history", "IMCCE (vo.imcce.fr)"],
    ["Fresh-crater counts", "ages", "Morgan et al. (2025), Table 1 (transcribed: story/data/morgan2025_table1.csv)"],
    ["CTX crater catalogue", "crater detector training", "Francis et al. (2020), CC BY 4.0"],
    ["CTX images", "crater counts; seasonal frost", "Malin et al. (2007), PDS; USGS 2016 mosaics"],
    ["THEMIS IR (PBT, IRPBT inertia)", "night temperature, thermal inertia, day–night fit", "Christensen et al. (2004), ASU (themis-data.asu.edu)"],
    ["CRISM MTRDR and MRDR survey tiles", "water, ice and mineral band depths; brightness", "Murchie et al. (2007), PDS Geosciences Node"],
    ["OMEGA global maps", "regional albedo, ferric and pyroxene", "Bibring et al. (2004), ESA PSA / IAS"],
    ["Tianwen-1 MMS Level 2B", "visible brightness and colour", "CNSA, Lunar and Planetary Data Release System (moon.bao.ac.cn)"],
    ["CaSSIS calibrated images", "colour (in units of each image's scatter)", "Thomas et al. (2017), ESA PSA"],
    ["MARCI", "seasonal brightness", "Bell et al. (2009), PDS"],
    ["SHARAD, neutron hydrogen, exposed ice", "ground ice", "Seu et al. (2007); Feldman et al. (2004); Dundas et al. (2021)"],
    ["Rock and crater labels by people", "detector training and checks", "the project's scientists; in Mars-Rock-Detector and Mars-Crater-Classifier"],
  ];
  return (
    <>
      <p className="lede">Every input, what it is used for and where it comes from.</p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Data</th><th>Used for</th><th>Source</th></tr></thead>
          <tbody>{rows.map(([a, b, c]) => <tr key={a}><td>{a}</td><td>{b}</td><td>{c}</td></tr>)}</tbody>
        </table>
      </div>
    </>
  );
}

function ValidationTab() {
  return (
    <>
      <p className="lede">
        Independent: compared with something outside this project (a published value, another code, an analytic limit).
        Internal: compared with itself (held-out data, a port, a repeat). None: not checked yet.
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>Component</th><th>Check</th><th>Result</th><th>Where</th></tr></thead>
          <tbody>
            {VALIDATION.map((v) => (
              <tr key={v.component}>
                <td>{v.component}</td>
                <td>{v.check}</td>
                <td><span className={`kind ${v.kind}`}>{v.kind}</span> {v.result}</td>
                <td><a href={v.where.url} target="_blank" rel="noreferrer">{v.where.label}</a></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2 id="not-validated">Not validated</h2>
      <p>What could not be checked, collected from the table above. A claim on the Story that rests on one of these says so there.</p>
      <ul>
        {VALIDATION.filter((v) => v.kind === "none" || /Not validated/.test(v.result)).map((v) => (
          <li key={v.component}>
            <strong>{v.component}.</strong> {v.result.includes("Not validated") ? v.result.slice(v.result.indexOf("Not validated")) : v.result}
          </li>
        ))}
      </ul>
    </>
  );
}

function ReproduceTab() {
  const steps: [string, string][] = [
    ["Install the Python kit (no clone needed)", 'pip install "brainterrain[all] @ git+https://github.com/pearsonkyle/Mars-Brain-Coral-Network#subdirectory=python"\nbrainterrain estimate --maybe 0.3'],
    ["Search one image", "python eval_classifier.py --input images/PSP_001410_2210_RED.JP2\npython eval_segmentation.py --input images/PSP_001410_2210_RED.JP2 --fast"],
    ["Sample SWIM and MOLA at every image", "python story/sample_env.py"],
    ["Rebuild the Story's numbers (and env.json)", "python story/make_story.py --climate ../Mars-Liquid-Water-Climatology"],
    ["Rebuild the publication figures", "python story/make_figures.py"],
    ["Run every test", "pytest tests/ -v\ncd site && npm test"],
    ["Build this site", "cd site && npm install && npm run build"],
  ];
  return (
    <>
      <p className="lede">
        Commands that rebuild each result from its inputs, run from the repository's root. To go piece by piece, with each step in
        the browser and in Python, see <a href="#/analyze/rebuild">Analyze → Rebuild it</a>.
      </p>
      {steps.map(([what, cmd]) => (
        <section className="method" key={what}>
          <h2>{what}</h2>
          <pre><code>{cmd}</code></pre>
        </section>
      ))}
      <h2>Each analysis</h2>
      <p>The same commands as the steps of <a href="#/analyze/rebuild">Rebuild it</a>, with what each is checked against.</p>
      {STEPS.map((st) => (
        <section className="method" key={st.id}>
          <h3>{st.title}</h3>
          <pre><code>{st.reproduce}</code></pre>
          <p className="muted">Check: {st.check} Code: <a href={st.code.url}>{st.code.label}</a>.</p>
        </section>
      ))}
      <p>
        The climate model, rock detector and crater counter have their own instructions:{" "}
        <a href={CLIMATE_REPO}>Mars-Liquid-Water-Climatology</a>, <a href={ROCK_REPO}>Mars-Rock-Detector</a>,{" "}
        <a href={CRATER_REPO}>Mars-Crater-Classifier</a>.
      </p>
    </>
  );
}

function ReferencesTab() {
  return (
    <ol className="refs">
      {REFERENCES.map((r) => (
        <li key={r.key} id={`ref-${r.key}`}>
          {r.text} {r.url && <a href={r.url} target="_blank" rel="noreferrer">link</a>}
        </li>
      ))}
    </ol>
  );
}

function CiteTab() {
  return (
    <>
      <p className="lede">If you use the map, the classifier or these numbers, please cite the papers and the code.</p>
      <ul>
        <li>Pearson, K. A., Noe, E., Zhao, D., Altinok, A., & Morgan, A. M. (2024). Mapping “brain terrain” regions on Mars using deep learning. <em>Planetary Science Journal</em> 5, 167. <a href="https://doi.org/10.3847/PSJ/ad5673">doi:10.3847/PSJ/ad5673</a></li>
        <li>Morgan, A. M., Noe Dobrea, E. Z., Pearson, K. A., & Altinok, A. (2025). Crater retention timescales of brain coral terrain record past climatic change on Mars. <em>Planetary Science Journal</em> 6, 200. <a href="https://doi.org/10.3847/PSJ/adf1aa">doi:10.3847/PSJ/adf1aa</a></li>
        <li>Code: <a href={REPO}>{REPO.replace("https://", "")}</a> (use the commit or release you ran).</li>
      </ul>
      <h2>How this site was made</h2>
      <p>
        The search, its training labels and the vetting were done by the project's scientists. After the project's funding
        ended, the later analyses (the climate comparison, the frost heave model, the rock and crater statistics, cell
        spacing, this site and its figures) were written with an AI assistant, Claude (Anthropic), directed and reviewed by
        the authors. Every number comes from scripts in these repositories and is checked as listed under Validation. The
        authors are responsible for the content; the assistant is not an author.
      </p>
    </>
  );
}

export function MethodsPage({ tab }: { tab: MethodTab }) {
  return (
    <article className="about methods">
      {tab === "methods" && <MethodsTab />}
      {tab === "training" && <TrainingTab />}
      {tab === "data" && <DataTab />}
      {tab === "validation" && <ValidationTab />}
      {tab === "reproduce" && <ReproduceTab />}
      {tab === "references" && <ReferencesTab />}
      {tab === "cite" && <CiteTab />}
    </article>
  );
}
