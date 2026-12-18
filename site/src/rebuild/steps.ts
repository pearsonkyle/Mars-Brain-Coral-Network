/**
 * Rebuild the brain coral story piece by piece: one step per component, each with where to run it in the browser,
 * the same thing in Python (brainterrain), the full reproduction, and its check. Tested: every route exists and every
 * Python import names a real module.
 */
import { CLIMATE_REPO, CLIMATE_SITE, CRATER_REPO, CRATER_SITE, HEAVE_PR, REPO, ROCK_REPO } from "../story/content";

export interface Step {
  id: string;
  title: string;
  question: string;
  answer: string;
  browser?: { label: string; href: string };
  python?: string;
  reproduce: string;
  check: string;
  code: { label: string; url: string };
}

export const STEPS: Step[] = [
  {
    id: "find",
    title: "Find brain coral in HiRISE images",
    question: "Which of 58,209 HiRISE images hold brain coral?",
    answer: "A MobileNetV3 tile classifier flags images; a U-Net segments them; the segmented share sets each image's tier.",
    browser: { label: "Classify an image", href: "#/analyze/classify" },
    reproduce: "python pipeline.py  # the search (GPU, days)\npython eval_classifier.py && python eval_segmentation.py",
    check: "Held-out tiles F1 0.99 (an upper bound: neighbouring tiles on both sides of the split); people's vetting of 300 images.",
    code: { label: "pipeline.py", url: `${REPO}/blob/main/pipeline.py` },
  },
  {
    id: "vet",
    title: "Turn detections into brain coral per image",
    question: "How likely is a flagged image to be brain coral?",
    answer: "People checked 300 images. Each tier's precision is the share they called brain coral (maybe counts ½); unchecked images take it.",
    browser: { label: "Label images (blind)", href: "#/analyze/label" },
    python: "from brainterrain import data\nfrom brainterrain.rates import tier_precision\nprint(tier_precision(data.load_results()))",
    reproduce: "python story/make_story.py --climate ../Mars-Liquid-Water-Climatology",
    check: "Found ÷ predicted 1.02 in the north (201 images); 0.58 in the south (11 images): precision is calibrated almost only at 30–50°N.",
    code: { label: "brainterrain/rates.py", url: `${REPO}/blob/main/python/src/brainterrain/rates.py` },
  },
  {
    id: "where",
    title: "Where it is: the latitude bands",
    question: "Where on Mars is brain coral common?",
    answer: "36.5–45.3°N and 37.5–44.2°S at half maximum, about 8 times more common in the north.",
    browser: { label: "Your own estimate", href: "#/analyze/estimate" },
    python: "from brainterrain import data\nfrom brainterrain.estimate import Options, estimate\ne = estimate(data.load_results(), data.load_env(), Options(maybe_weight=0))\nprint(e.band)",
    reproduce: "brainterrain estimate --maybe 0.5 --unvetted tier",
    check: "The browser and Python estimates equal story.json (tests); the bands move by under 0.5° for any maybe weight.",
    code: { label: "brainterrain/estimate.py", url: `${REPO}/blob/main/python/src/brainterrain/estimate.py` },
  },
  {
    id: "controls",
    title: "What controls it: ice, slope, height",
    question: "Does brain coral follow buried ice and flat ground?",
    answer: "Inside the band it is more common where SWIM finds ice 1–5 m down, on gentle MOLA slopes and low ground.",
    browser: { label: "Your own estimate, filters", href: "#/analyze/estimate" },
    python: "from brainterrain.estimate import Options, estimate\nfrom brainterrain import data\nprint(estimate(data.load_results(), data.load_env(), Options(ci15_min=0.5)).band_rate)",
    reproduce: "python story/sample_env.py  # SWIM and MOLA at each image centre",
    check: "Rank tests in story.json; one value per image centre, footprints not checked (Not validated).",
    code: { label: "story/sample_env.py", url: `${REPO}/blob/main/story/sample_env.py` },
  },
  {
    id: "ice",
    title: "The ice: when it was stable and when it thawed",
    question: "Where and when could ice sit under the band, and did it thaw?",
    answer: "Buried ice thawed (250 K) at 40°N while the mean tilt was about 35°; that ended 3.5 Ma. Today no ice is stable at 40°N in the model.",
    browser: { label: "Ice and climate site", href: CLIMATE_SITE },
    reproduce: "cd Mars-Liquid-Water-Climatology && pip install -e \".[dev]\" && see docs/REPRODUCE.md",
    check: "Ice-table margin against published models; Phoenix depth 8× too deep (Not validated there); surface melting against Richardson & Mischna (2005).",
    code: { label: "Mars-Liquid-Water-Climatology", url: CLIMATE_REPO },
  },
  {
    id: "time",
    title: "Through time: tilt, ice depth and cracks",
    question: "When did the 40°N ice sit at the depth that cracks ground into 20 m cells?",
    answer: "At 38.5–40.8° tilt, last 4.1 Ma; if the model's ice is 8× too deep, at 32.5–33.8°, last 0.5 Ma.",
    browser: { label: "Through time", href: "#/analyze/time" },
    python: "from brainterrain.timeline import polygon_scale  # see python/examples/03_crack_scale_and_time.py",
    reproduce: "python python/examples/03_crack_scale_and_time.py",
    check: "Browser port equals make_story.py; crack sizes read from Mellon et al. (2008); our own stress model gives smaller cells at 40°N (frost heave PR 3).",
    code: { label: "brainterrain/timeline.py", url: `${REPO}/blob/main/python/src/brainterrain/timeline.py` },
  },
  {
    id: "cells",
    title: "The shape: cells about 20 m apart",
    question: "How far apart are the ridges, how tall are they, and does that change?",
    answer: "Median 20 m over 119 images, no trend in latitude, finer in Arcadia (16 m) and where ice is shallower; 1.4 m crest to trough in 11 DTMs (height ÷ spacing 0.067).",
    browser: { label: "Cell size", href: "#/analyze/cells" },
    python: "from brainterrain.cells import measure_wavelength  # see python/examples/02_cell_spacing.py",
    reproduce: "python cellsize/survey.py --workers 4\npython cellsize/resolution.py --workers 4\npython cellsize/dtm.py --dtm-dir <DTMs>\npython cellsize/analyze.py",
    check: "Synthetic patterns within 2–8%; hand counts; spacing moves 0.2% at 0.5 m and 1.2% at 1 m pixels; DTM wavelength 0.95× the image's at 1 m; browser port equals Python.",
    code: { label: "cellsize/", url: `${REPO}/tree/main/cellsize` },
  },
  {
    id: "rocks",
    title: "The boulders: on ridges, and too few",
    question: "Where are the rocks, and are they sorted by size?",
    answer: "26% fewer rocks detected than on ground of the same slopes (0.74 at 10 of 11 sites), but planted rocks are also harder to find there: corrected, 0.90× (95% 0.77–1.06), so a deficit beyond detection is not established; not half buried.",
    reproduce: "see Mars-Rock-Detector README (ten-scene survey)",
    check: "Re-imaged pairs find 36–49% of 0.75–1 m rocks again: small-rock counts are lower limits.",
    code: { label: "Mars-Rock-Detector", url: ROCK_REPO },
  },
  {
    id: "heave",
    title: "Frost sorting, as a model",
    question: "Can freeze–thaw sorting make this?",
    answer: "It puts boulders on ridges early, but not the boulder deficit, and needs 5–11 m of thaw for 20 m cells.",
    browser: { label: "Frost heave model", href: "#/analyze/heave" },
    reproduce: "the heave model runs in the browser; tests in site/src/heave",
    check: "Against Kessler & Werner (2003) behaviour; scaled to Mars (see the page's notes).",
    code: { label: "Frost heave PR", url: HEAVE_PR },
  },
  {
    id: "ages",
    title: "The ages: when it stopped",
    question: "How old are the brain coral surfaces?",
    answer: "Fresh craters give 2.6–4.6 Ma (Morgan et al. 2025 hand counts); all craters 50–250 Myr, the glaciers' age.",
    browser: { label: "Crater site: age diagrams", href: CRATER_SITE },
    python: "from brainterrain.ages import poisson_age\nprint(poisson_age(6, 100, 1000, 794))  # pip install \"brainterrain[craters]\"",
    reproduce: "python python/examples/04_crater_ages.py",
    check: "All 22 published ages within 4% (crater repository); the automatic counter is not yet reliable on HiRISE brain coral.",
    code: { label: "Mars-Crater-Classifier", url: CRATER_REPO },
  },
  {
    id: "apart",
    title: "Test what sets it apart against chance",
    question: "Which measured factors differ at brain coral from ground chosen at the same latitude?",
    answer: "Region-scale factors (higher, steeper, shallower SWIM ice) separate it from other ground at its latitude but not from its own region; locally, rocks sit on flatter ground and THEMIS inertia is about 4% lower under it; it is rougher at all 11 DTM sites (most at 8 m), and fewer rocks are detected on it, though a deficit beyond detection is not established.",
    browser: { label: "What sets it apart", href: "#/analyze/apart" },
    python: "from brainterrain import data\nfrom brainterrain.contrast import matched_contrast, strata\nimport pandas as pd\nd = pd.concat([data.load_results(), data.load_env()], axis=1)\nm = d.status.isin(['vetted_yes', 'searched'])\nprint(matched_contrast(d[m].elev_m, d[m].status == 'vetted_yes', strata(d[m], 2.5)))",
    reproduce: "python story/make_contrast.py",
    check: "Stratified AUC equals Mann–Whitney's with one bin (tests/test_contrast.py); latitude alone is not read as a difference; must hold with 2.5° and 1° bins after Holm.",
    code: { label: "brainterrain/contrast.py", url: `${REPO}/blob/main/python/src/brainterrain/contrast.py` },
  },
  {
    id: "story",
    title: "Put it together",
    question: "What made brain coral, where, and when?",
    answer: "Relict glacier ice in a 36–45° band, patterned by a process not yet pinned down (sorting ruled out, contraction marginal at 40°N), then degraded by ice loss; surfaces stopped renewing 2.6–4.6 Ma.",
    browser: { label: "Read the story", href: "#/story" },
    python: "from brainterrain import data\nstory = data.load_story()  # every number on the Story page",
    reproduce: "python story/make_story.py --climate ../Mars-Liquid-Water-Climatology\npython story/make_figures.py",
    check: "Every component's check is in Methods → Validation, with what was not validated.",
    code: { label: "story/", url: `${REPO}/tree/main/story` },
  },
];
