/**
 * Process the data: one guide per dataset the story uses. Each says where the data comes from, how it is read
 * and calibrated, the pitfalls we hit, the Python that does it, and what checks it. Tested like the rebuild steps:
 * every Python import names a real module and every example file exists.
 */
import { CLIMATE_REPO, CRATER_REPO, CRISM_PR, REPO, ROCK_PR, SITES_PR } from "../story/content";

export interface Dataset {
  id: string;
  title: string;
  /** Instrument, product and resolution. */
  what: string;
  source: { label: string; url: string };
  /** How it is read and calibrated, in order. */
  steps: string[];
  /** Mistakes we made or nearly made. */
  pitfalls: string[];
  python?: string;
  /** Example script under python/examples, if any. */
  example?: string;
  check: string;
  code: { label: string; url: string }[];
}

const KIT = `${REPO}/blob/main/python/src/brainterrain`;
const EX = `${REPO}/blob/main/python/examples`;

export const DATASETS: Dataset[] = [
  {
    id: "hirise",
    title: "HiRISE images",
    what: "MRO HiRISE RED RDR, 25 or 50 cm a pixel, JPEG 2000 with a PDS label (equirectangular).",
    source: { label: "hirise-pds.lpl.arizona.edu", url: "https://hirise-pds.lpl.arizona.edu/PDS/RDR/" },
    steps: [
      "Read the label: line and sample offsets, map scale, centre latitude and longitude place every pixel on the ground.",
      "Stream only the resolution you need: a reduced-resolution code stream (level 2 is 1/4 scale) costs a few MB instead of a GB.",
      "DN to I/F with the label's SCALING_FACTOR and OFFSET when brightness matters; the classifier takes raw DN.",
      "Sun azimuth in image coordinates is (SUB_SOLAR_AZIMUTH − NORTH_AZIMUTH) mod 360.",
    ],
    pitfalls: [
      "The RDR is zero outside the image: corners and edges are no-data, not dark ground. Keep tiles with image data over 95% of their pixels.",
      "The label's corner latitudes are given to about a pixel; do not test geometry tighter than that.",
    ],
    python:
      "from brainterrain.pds import HiriseGeometry, dn_to_if, sun_azimuth\n" +
      "label = open(\"ESP_016287_2205_RED.LBL\").read()\n" +
      "geo = HiriseGeometry.from_label(label)\n" +
      "print(geo.pixel_to_latlon(0, 0), sun_azimuth(label))",
    example: "05_hirise_classify.py",
    check: "Corners within 1.5 pixels of the label's bounds; equirectangular round trip (tests/test_radiance_pds.py).",
    code: [{ label: "brainterrain/pds.py", url: `${KIT}/pds.py` }],
  },
  {
    id: "classifier",
    title: "The brain coral classifier",
    what: "MobileNetV3 tile classifier (ONNX, 2 classes) on 128-pixel tiles at reduced level 2: one tile is 512 full-resolution pixels, about 128 m.",
    source: { label: "mobilenet_128_spatial_2.onnx", url: `${REPO}/blob/main/site/public/models/mobilenet_128_spatial_2.onnx` },
    steps: [
      "Cut the level-2 image into 128-pixel tiles, row by row.",
      "Score each tile; brain coral is class 0 (argmax).",
      "Drop tiles with no brain coral neighbour (isolated tiles are mostly false alarms).",
      "AND the mask with the valid tiles before comparing inside and outside.",
    ],
    pitfalls: [
      "Input is raw DN, not I/F and not normalised to 0–1.",
      "Images people rejected still get flagged tiles: those are the classifier's mistakes and are the control for any inside-vs-outside test.",
    ],
    python:
      "from brainterrain.classify import TileClassifier\n" +
      "from brainterrain import tiles\n" +
      "clf = TileClassifier(\"mobilenet_128_spatial_2.onnx\")  # pip install brainterrain[classify]\n" +
      "mask = clf.mask(image) & tiles.valid_tiles(image, clf.size)",
    example: "05_hirise_classify.py",
    check: "Held-out tiles F1 0.99 (an upper bound); people's vetting of 300 images; ESP_016287_2205 gives 69% brain coral of 5,309 valid tiles, the same mask as the search's.",
    code: [
      { label: "brainterrain/classify.py", url: `${KIT}/classify.py` },
      { label: "brainterrain/tiles.py", url: `${KIT}/tiles.py` },
    ],
  },
  {
    id: "themis",
    title: "THEMIS night temperature and thermal inertia",
    what: "Mars Odyssey THEMIS IR band 9 (12.57 µm), 100 m: projected brightness temperature (IRPBT) per image, and ASU's quantitative thermal inertia mosaic.",
    source: { label: "PDS ODE (IRPBT search)", url: "https://oderest.rsl.wustl.edu/" },
    steps: [
      "Find IRPBT images over the HiRISE footprint with ODE; night images have incidence above 95°.",
      "Read only the rows over the footprint (HTTP range); IRPBT is sinusoidal, so place each pixel with cos(latitude) of its own row.",
      "Assign each THEMIS pixel to a classifier tile; average over brain coral tiles and over the image's other valid tiles.",
      "Compare with the brain coral outline moved to random places in the same image (the null), and with rejected images (the control).",
      "Brightness temperature assumes emissivity 1; convert to radiance or kinetic temperature with brainterrain.radiance when emissivity matters.",
    ],
    pitfalls: [
      "Counting no-data tiles as \"rest\" flipped the sign at ESP_016287_2205 (+0.23 K instead of −0.32 K).",
      "Emissivity: 1% lower emissivity reads as 0.3 K colder at 180 K, half the night contrast. Night data alone cannot tell it from inertia; day images can (lower inertia warms afternoons, lower emissivity cools them). Fitted together, emissivity is at most 0.24% lower.",
      "The atmosphere is not removed from IRPBT. Inside and outside share it within one image, so the difference cancels it; values across images do not.",
      "100 m pixels against 128 m tiles: edges mix. Moving the outline measures what mixing alone does.",
    ],
    python:
      "from brainterrain.radiance import THEMIS_BAND9, band_radiance, brightness_temperature, kinetic_temperature\n" +
      "L = band_radiance(180.0, THEMIS_BAND9)          # W m-2 sr-1 um-1\n" +
      "print(brightness_temperature(L, THEMIS_BAND9))  # 180.0\n" +
      "print(kinetic_temperature(180.0, 0.98, THEMIS_BAND9))  # 180.57",
    example: "06_themis_night.py",
    check: "Planck against its Rayleigh–Jeans and Wien limits and Stefan–Boltzmann (tests/test_radiance_pds.py; ported from Exoplanet Science Lab). Example 06 equals the thermal survey's themis_seasons.csv within 0.04 K on five images.",
    code: [
      { label: "brainterrain/radiance.py", url: `${KIT}/radiance.py` },
      { label: "themis_seasons.py (survey)", url: `${SITES_PR}/files` },
    ],
  },
  {
    id: "crism",
    title: "CRISM composition",
    what: "MRO CRISM MTRDR (map-projected targeted observations, 18 or 36 m), summary parameters of Viviano-Beck et al. (2014).",
    source: { label: "PDS ODE (MTRDR)", url: "https://oderest.rsl.wustl.edu/" },
    steps: [
      "Find MTRDRs that meet the HiRISE footprint (ODE).",
      "Read one summary-parameter band at a time from the SR cube by HTTP range: BD1900 (hydration), D2300 (Fe/Mg clays), olivine and pyroxene indices.",
      "Average each over the 128 m classifier tiles (about 50 CRISM pixels each).",
      "Take out the 1.9 µm band's dependence on albedo across the image's tiles (dust carries adsorbed water).",
      "Inside against outside, against the moved outline, against rejected images: the same design as THEMIS.",
    ],
    pitfalls: [
      "CRISM sees the top millimetre: no difference there says nothing about ice a few centimetres down.",
      "Summary parameters are recomputed from I/F as a check; the archive's SR cube has noise remediation that I/F does not.",
    ],
    check: "BD1900 recomputed from the I/F cube; 9 places, no hydration or mineral difference, sensitive to 0.001–0.002 in band depth (Mars-Liquid-Water-Climatology).",
    code: [{ label: "terrain_crism.py", url: `${CRISM_PR}/files` }],
  },
  {
    id: "ctx",
    title: "CTX images and craters",
    what: "MRO CTX, 6 m a pixel (12.5 m in the iMars mosaic): crater counts over wider areas than HiRISE.",
    source: { label: "Francis et al. (2020) crater catalogue", url: "https://github.com/aliFrancis/mars-crater-catalogue" },
    steps: [
      "Stage 1: the template detector at a low threshold finds candidates; sun azimuth from the label (or fitted where the mosaic has none).",
      "Stage 2: a classifier on the candidates' features, trained and scored one tile left out at a time.",
      "Counts to ages with the Hartmann and Neukum chronologies (craterstats conventions; km in chronology).",
    ],
    pitfalls: [
      "The iMars mosaic has no illumination metadata: the azimuth is fitted and the incidence assumed (55°).",
      "Brain coral is too small for most CTX craters: the counts date the mantle around it, not the cells.",
    ],
    python: "from brainterrain.ages import poisson_age  # crater ages from your own count (example 04)",
    check: "Scored on tiles the model never saw against six annotators and an expert (Mars-Crater-Classifier docs/VALIDATION.md); five fresh-crater ages of Morgan et al. (2025) within 5%.",
    code: [{ label: "ctx_benchmark.py", url: `${CRATER_REPO}/blob/main/scripts/ctx_benchmark.py` }],
  },
  {
    id: "dtm",
    title: "HiRISE DTMs, slopes and rocks",
    what: "HiRISE stereo DTMs (1 or 2 m posts) and the rock detector's shadow-based counts on the 25 cm images.",
    source: { label: "HiRISE DTM archive", url: "https://hirise-pds.lpl.arizona.edu/PDS/DTM/" },
    steps: [
      "Slopes over 1, 3 and 10 m from the DTM, with gaps and edges masked before differencing.",
      "Rocks from their shadows (sun azimuth from the label), sizes from shadow length and incidence.",
      "Rock density inside against outside at matched slope; stereo pairs of one site count once.",
    ],
    pitfalls: [
      "Slopes next to DTM gaps are wrong unless the gap is masked first (Mars-Rock-Detector pull 3).",
      "Brain coral is flatter than its surroundings, and flat ground holds fewer rocks: compare at the same slope.",
    ],
    check: "Rocks ≥ 1 m at 0.74 of the surroundings, 10 of 11 sites, against 0.86–1.13 for random places (What sets it apart).",
    code: [{ label: "Rock survey", url: ROCK_PR }],
  },
  {
    id: "maps",
    title: "MOLA, SWIM and the climate model",
    what: "Elevation and slope (MOLA), subsurface ice consistency (SWIM), and the climate model's ice table and melt history.",
    source: { label: "SWIM", url: "https://swim.psi.edu/" },
    steps: [
      "Every searched image gets its elevation, slope and SWIM values at its centre (env.json).",
      "Brain coral images are compared with others at the same latitude, then with others in the same 10° region.",
      "The climate model runs at each site's latitude, elevation, albedo and thermal inertia.",
    ],
    pitfalls: [
      "SWIM partly maps brain coral itself, so brain coral against SWIM ice is partly circular.",
      "Region-level differences (higher, flatter, icier) vanish within the same region.",
    ],
    python: "from brainterrain import data\nenv = data.load_env()",
    check: "Climate model against Richardson & Mischna (2005) and MSIM (Mars-Liquid-Water-Climatology docs/VALIDATION.md).",
    code: [
      { label: "brainterrain/data.py", url: `${KIT}/data.py` },
      { label: "Climate model", url: CLIMATE_REPO },
    ],
  },
];

export const EXAMPLE_URL = EX;
