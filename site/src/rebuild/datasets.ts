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
  /** Figures under site/public (written by a script), shown below the steps. */
  figures?: { src: string; alt: string; caption: string }[];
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
      "Further out: compare with the ground 2–6 km beyond the image (the thermal survey's ring). It is not lower than the rest of the image, so the low inertia belongs to the patches themselves.",
      "North and south: the same measurement on 915 unvetted candidates at 25–60° gives −5.7% (north) and −3.5% (south) for strong candidates, not different (p 0.53).",
      "Day and night together: a template fit of inertia, emissivity and albedo (1,273 images) separates them; only lower inertia fits.",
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
    what: "MRO CRISM MTRDR (map-projected targeted observations, 18 m for FRT and HRS, 36 m for HRL; 0.4 to 3.9 µm), with the summary parameters of Viviano-Beck et al. (2014). It sees the top millimetre of the surface.",
    source: { label: "PDS Geosciences Node (MTRDR)", url: "https://pds-geosciences.wustl.edu/missions/mro/crism.htm" },
    steps: [
      "Coverage. PDS ODE lists the MTRDRs whose footprint meets the HiRISE footprint; the share of the HiRISE image under each is computed from the two polygons. A scene is used when it covers 10% or more: 28 of the 287 vetted images have one, and 18 of those have a classifier mask.",
      "What an observation is. Each MTRDR has an I/F cube (489 channels, about 1.5 GB), a wavelength table (WV), and two cubes of 60 summary parameters: SU from the I/F as it is, SR (\"refined\") after the team's noise remediation. All are band-sequential 32-bit floats, equirectangular, with 65535 for no data; the label's MAP_SCALE is in kilometres.",
      "Read only what is needed. One band of a cube is one contiguous block, so an HTTP range request fetches a parameter in about 3 MB. Seventeen parameters come from the SR cube: brightness (R770, R1330), water (BD1900R2, BD1900_2), ices (BD1500_2, BD1435), clays and sulfates (D2300, BD2290, BD2210_2, SINDEX2, BD2100_2), olivine and pyroxene (OLINDEX3, LCPINDEX2, HCPINDEX2), dust and grain size (RBR, BD530_2, ISLOPE1).",
      "Check the archive's numbers. The 1.9 µm band is computed again from 20 channels of the I/F cube: medians of 5 channels at 1850, 1930, 1985 and 2067 nm, band depth 1 − R/RC with RC the straight line between the two outer kernels.",
      "Register to HiRISE. The archive's scenes do not lie where HiRISE does: CRISM's 0.77 µm brightness is correlated with the HiRISE browse image at every displacement up to 800 m, and all 18 scenes come out about 300 m west and 70 m north of their label position (median 307 m and 67 m; correlation 0.2 to 0.6 at the peak against about 0 unmoved). That is two to three mask tiles, so every CRISM position is moved by the measured amount before anything is averaged.",
      "Onto the classifier's tiles. Every CRISM pixel centre goes through the CRISM label to latitude and longitude and through the HiRISE label to a 128 m tile (512 full-resolution pixels). A tile holds about 50 pixels at 18 m and 13 at 36 m; tiles with under 40% of that number, or without HiRISE data over 95% of their area, are dropped.",
      "Albedo. Dust carries adsorbed water, so BD1900R2 follows brightness. Its straight-line trend against R770 across the image's tiles is removed and the residual tested as well.",
      "The test. Median over brain coral tiles minus median over the image's other tiles; the null is the same outline moved to 200 other positions in the image (95% range); the control is the same test on images a person rejected. Repeat images of one place under one CRISM scene count once: 9 confirmed places, 5 rejected.",
      "Whole spectra against references. For five images the I/F cube is read from 1.0 to 2.65 µm; per channel, brain coral tiles are divided by the other tiles. That ratio spectrum is the same kind of quantity as the CRISM team's 31 type spectra (a mineral's type location over bland ground nearby), so each reference's band pattern is fitted to it, with the same fit on the moved outline as the null.",
      "For the site. Eight parameters are resampled onto the tile grid split 4 × 4 (32 m) and written as 8-bit images with their value ranges in an index, for the overlays on each image.",
    ],
    pitfalls: [
      "The archive's band named BD1900_2 is not the published two-term formula. It equals the 1930 nm term alone, to 9e-6 on all 14 scenes; adding the 1985 nm term of the paper lowers it by about 0.005. We report both. BD1900R2 does not depend on this.",
      "Before registration the outline was read about 300 m off on every scene. Correcting it changed no conclusion (the median water-band difference went from −0.0002 to −0.0001), but any map overlay was visibly displaced.",
      "Differences do not follow the sun's incidence angle or the season (rank correlations within ±0.15 for the water and ice bands over 17 places). The water band's difference does follow the brightness difference (ρ = −0.66): brighter, dustier patches read slightly drier, which is why the albedo trend is removed.",
      "A fixed minimum of pixels per tile silently dropped every 36 m scene. The limit is now a share of the pixels a tile should hold.",
      "The moved outline's range is wide where the image has few tiles; a difference inside it is no detection, and one parameter in 20 falls outside by chance. Seventeen parameters are tested: correct for that (Holm) before believing one.",
      "CO2 or water frost changes every band: check BD1435 and BD1500_2 and the season (Ls) before reading a difference as mineral.",
      "CRISM sees the top millimetre. A uniform dust coat hides both the rock below and the grain size of what lies under it: no difference here says nothing about ice a few centimetres down.",
    ],
    python:
      "from brainterrain import crism\n" +
      "lab = crism.parse_mtrdr_label(open(\"frt00016c8d_07_sr167j_mtr3.lbl\").read())\n" +
      "band = lab[\"bands\"].index(\"BD1900R2\")\n" +
      "# fetch(start, stop) returns those bytes of the .img: a file slice or an HTTP range request\n" +
      "image = crism.clean(crism.read_band(fetch, band, lab[\"LINES\"], lab[\"LINE_SAMPLES\"]))\n" +
      "depth = crism.bd1930(wavelengths_nm, cube)   # the archive's BD1900_2; crism.bd1900_2 is the published one",
    example: "07_crism_composition.py",
    figures: [
      {
        src: "data/crism/fig_crism_summary.png",
        alt: "Per place, the water, clay and ice band depths on brain coral tiles against the same outline moved elsewhere in the image.",
        caption: "Water, clays and ice. Each dot is one place; the grey bar is where the same outline lands when moved elsewhere in the image. Dots stay inside their bars for confirmed and rejected images alike.",
      },
      {
        src: "data/crism/fig_crism_dust.png",
        alt: "Per place, brightness, red/blue ratio, the 0.53 µm band and the infrared slope on brain coral tiles against the moved outline.",
        caption: "Dust and grain size. Brain coral is 0.9% darker at 0.77 µm in the median (7 of 9 places, not significant) with no difference in colour or slope: CRISM neither shows nor rules out the finer grains that night temperatures suggest.",
      },
      {
        src: "data/crism/fig_crism_sites.png",
        alt: "The ten confirmed images: HiRISE with the brain coral outline, CRISM brightness and the 1.9 µm water band under the same outline.",
        caption: "The confirmed images after registration: HiRISE, CRISM brightness, and the 1.9 µm bound water band, with the classifier's outline. The outline shows in neither CRISM map.",
      },
      {
        src: "data/crism/fig_crism_spectra.png",
        alt: "Ratio spectra of brain coral over its surroundings for five images, and the fitted share of each of 31 reference spectra.",
        caption: "Brain coral over its surroundings from 1.0 to 2.65 µm, continuum removed, and each reference fitted to it. The spectra are flat to about 0.2%; the type locations have bands of 10 to 60%. One of 155 fits falls outside the moved outline's range, fewer than chance gives. Water ice is limited to about 1% of the polar type location's bands.",
      },
    ],
    check: "Our 1930 nm band depth from the I/F cube equals the archive's BD1900_2 to 9e-6 on 14 scenes (story/data/crism/inside_outside.csv, archive_check). Example 07 and story/make_crism.py reproduce the survey of Mars-Liquid-Water-Climatology: 9 confirmed places, median BD1900R2 difference −0.0002 against a sensitivity of 0.001 to 0.002; no parameter differs after correction. Registration recovers a planted displacement to 0.3 cells and reference fitting a planted 3% band (tests/test_crism.py).",
    code: [
      { label: "brainterrain/crism.py", url: `${KIT}/crism.py` },
      { label: "make_crism.py (all images)", url: `${REPO}/blob/main/story/make_crism.py` },
      { label: "make_crism_spectra.py (references)", url: `${REPO}/blob/main/story/make_crism_spectra.py` },
      { label: "terrain_crism.py (survey)", url: `${CRISM_PR}/files` },
    ],
  },
  {
    id: "crism-survey",
    title: "CRISM multispectral survey",
    what: "CRISM's survey of most of Mars in 72 channels, as map tiles (MRDR version 4, 2023): 5° bins at 181 m a pixel with the same 60 summary parameters as the targeted scenes. It reaches 200 vetted images where the targeted scenes reach 18.",
    source: { label: "PDS Geosciences Node (MRO-M-CRISM-5-RDR-MULTISPECTRAL-V1.0)", url: "https://pds-geosciences.wustl.edu/missions/mro/crism.htm" },
    steps: [
      "Find the tile whose bin holds the image: the tiles are named for their centre latitude and longitude, and the label gives the bin's limits.",
      "A tile's summary file is 500 MB (60 planes of 4-byte reals). Read only the rows that cross the image, one byte range per parameter: about 0.5 MB each.",
      "Give every 128 m classifier tile the survey pixel it lies in, and every survey pixel the share of its tiles that is brain coral. Pixels at half or more count as brain coral.",
      "Move the survey by the whole-pixel shift that best matches HiRISE brightness. The median shift is 2 samples and 1 line: the survey lies about 330 m from HiRISE, the same size as the targeted scenes.",
      "Compare the two medians, and the same outline moved elsewhere in the image (200 times). Then take the median over places, with images of the same ground counted once.",
      "Several band depths follow brightness whatever the mineral. A line through the places gives each parameter's difference where brain coral is as bright as the rest.",
    ],
    pitfalls: [
      "The tiles are mosaics of strips taken in different years and seasons; a seam across an image adds scatter. The moved outline crosses the same seams, so it is the fair null.",
      "At 181 m a pixel mixes brain coral with its neighbours, which shrinks any difference.",
      "81 images are crossed by too few strips or lie at a tile's edge, and 6 show no match with HiRISE and are left out of the summary. 22 of the 200 use a mask made with the kit's classifier (example 05), which agrees with the search's own masks on 94% of tiles where an image has both (overlap over union 0.69).",
      "With 14 parameters, a difference at p 0.01 in one of them is expected by chance about once in seven such tables.",
    ],
    python:
      "from brainterrain import crism, mms\n" +
      "lab = crism.parse_mtrdr_label(open(\"t1605_mrrsu_45n053_0327_4.lbl\").read())\n" +
      "assert crism.tile_covers(lab, 44.77, 54.18)\n" +
      "rows = crism.read_rows(fetch, lab[\"bands\"].index(\"BD1900R2\"), lab[\"LINES\"], lab[\"LINE_SAMPLES\"], row0, row1)\n" +
      "px = mms.pixel_shares(line, sample, brain, valid, row0 + 1, row1 - row0, samples=lab[\"LINE_SAMPLES\"])",
    example: "09_crism_survey.py",
    figures: [
      {
        src: "data/crism/fig_crism_survey.png",
        alt: "Median difference between brain coral and the rest of each image for six CRISM survey parameters, for confirmed, maybe and rejected images.",
        caption: "108 confirmed places. No water, ice or clay band is stronger on brain coral; the 1.9 µm band is weaker by 0.02% band depth, far below what a hydrated mineral shows (1% or more). Brain coral is slightly brighter: 10 places lie above the moved outline's range and none below.",
      },
    ],
    check: "A real tile label and a planted cube for the row reader (tests/test_crism.py); the tables in tests/test_crism_story.py. Where an image has both, the survey and the targeted scene agree on the brightness difference (13 images, rank correlation 0.84). Confirmed (108 places): 1.9 µm band −0.0002 (95% −0.0004 to 0.0000; −0.0002 ± 0.0001 at equal brightness), 3 µm and 1.5 µm ice bands at zero, brightness +0.3% (p 0.05), 10 places above the moved outline's range and none below. Rejected images: nothing. Across the confirmed places the size of the difference follows neither latitude nor the ice the SWIM maps place at 0 to 1 m, 1 to 5 m or deeper (all |ρ| under 0.2; story/make_spectral_trends.py, 36 correlations, none significant after correction). Images where brain coral is colder at night tend to be those where it is brighter (ρ −0.15, p 0.11): the sign a dust coat predicts, not a detection. At the six scenes that also have a HiRISE terrain model, flagged ground is rougher at all six; once roughness is allowed for it is brighter at two, darker at three and level at one (four brighter and two darker before) (story/data/crism/survey_roughness.csv): shadows are not hiding a larger brightening. Not done: craters that dig below the surface layer. CRISM's 18 m pixels need craters of 100 m or more, and the 18 targeted scenes hold two clear ones on flagged ground; neither shows a water or ice band outside what same-size discs elsewhere give.",
    code: [
      { label: "brainterrain/crism.py", url: `${KIT}/crism.py` },
      { label: "make_crism_survey.py", url: `${REPO}/blob/main/story/make_crism_survey.py` },
    ],
  },
  {
    id: "omega",
    title: "OMEGA regional maps",
    what: "Mars Express OMEGA (ESA) global maps of Ody et al. (2012): albedo at 1.08 µm, the 0.53 µm ferric band, nanophase ferric oxide (dust) and the 2 µm pyroxene band, 40 pixels a degree (about 1.5 km).",
    source: { label: "PDS Geosciences Node (ESA's OMEGA global maps)", url: "https://pds-geosciences.wustl.edu/missions/mars_express/omega.htm" },
    steps: [
      "Each map is one 207 MB file of 16-bit integers; value = OFFSET + integer × SCALING_FACTOR from its label, −32768 is no data.",
      "At 1.5 km a pixel OMEGA cannot separate the inside of a HiRISE image from its outside, so the comparison is regional: the median within 15 km of each of the 287 vetted images minus the median of the ring 60 to 180 km around it.",
      "Controls: the same number for images a person rejected; for ten places at each image's latitude and random longitudes; and the maps' medians by latitude band, where the polar cap shows what ice does (albedo 0.45 against 0.35, ferric band 0.12 against 0.20).",
      "Hydrous minerals: distance from each image to the nearest of the 1,855 detections of Carter et al. (2013).",
    ],
    pitfalls: [
      "Brain coral latitudes are among the dustiest on the maps (ferric band 0.20, nanophase index above 1): the spectrometers see dust there, whatever lies below.",
      "Rejected images are slightly brighter and dustier than their region; confirmed ones are not. That is a selection effect of where the search found look-alikes, not a property of brain coral.",
      "Hydrous detections cluster in a few regions and were searched for unevenly; the nearest one is 280 km from the median confirmed image, so distance says little.",
    ],
    python:
      "from brainterrain.omega import MapGrid, disc_median, parse_map_label, ring_median, scale\n" +
      "lab = parse_map_label(open(\"ferric_bd530_equ_map.lbl\").read())\n" +
      "values = scale(raw.reshape(lab[\"LINES\"], lab[\"LINE_SAMPLES\"]), lab)   # raw: numpy.fromfile(..., \"<i2\")\n" +
      "grid = MapGrid(lab[\"LINES\"], lab[\"LINE_SAMPLES\"], lab[\"MAP_RESOLUTION\"])\n" +
      "print(disc_median(values, grid, 40.1, 182.4, 0.25) - ring_median(values, grid, 40.1, 182.4, 1.0, 3.0))",
    example: "08_omega_region.py",
    figures: [
      {
        src: "data/crism/fig_omega_regions.png",
        alt: "Median difference between each vetted image and its surrounding region in four OMEGA maps, by vetting group and for random places.",
        caption: "Each group's median difference from its own region, with the 95% range of the median. Confirmed brain coral images are indistinguishable from their regions in all four maps.",
      },
    ],
    check: "A planted patch across the date line is read from both sides and the ring excludes it; scaling and the label's limits against the archive's own label (tests/test_omega.py). 143 confirmed images: albedo +0.3% (95% range −0.1 to +0.5), ferric band 0.00%, pyroxene band −0.01%.",
    code: [
      { label: "brainterrain/omega.py", url: `${KIT}/omega.py` },
      { label: "make_omega.py", url: `${REPO}/blob/main/story/make_omega.py` },
    ],
  },
  {
    id: "mms",
    title: "Tianwen-1 MMS visible spectra",
    what: "The Mars Mineralogical Spectrometer on China's Tianwen-1 orbiter, Level 2B: radiance in 23 bands from 0.38 to 1.08 µm, 207 samples across the track, about 0.7 km a sample and 0.2 km a line.",
    source: { label: "Lunar and Planetary Data Release System (NAOC; a free account is needed)", url: "https://moon.bao.ac.cn/" },
    steps: [
      "Per orbit there are three files: SCI (the cube: time × 23 bands × 207 samples, 4-byte reals), GEO (longitude, latitude and angles at every line and every 16th sample) and AUX (a row per line, with its line number). Lines can be missing, so each cube row is placed by the AUX line number, not by its position.",
      "Each 128 m classifier tile is given its strip pixel by a plane fitted through the GEO grid points near the image (scatter 0.2 to 1.2 lines, 0.4 to 0.7 samples).",
      "The strip is then moved by the whole-pixel shift that best matches HiRISE brightness averaged to its pixels: typically 3 lines (0.6 km) and 1 sample (0.7 km), with a median correlation of 0.85. A pair without a clear match within 3 km of where the GEO file puts the image is not interpreted.",
      "A strip pixel holds some thirty tiles, so the comparison is a line through all pixels of an image: each band against the share of the pixel that is brain coral. Brightness is the mean over bands; colour is each spectrum divided by its own mean, which removes shading.",
      "Per image the null is the same outline moved elsewhere in the image (200 times). Across images it is the median with its bootstrap range, and the same number for images a person rejected, where the classifier's flags are false.",
    ],
    pitfalls: [
      "Only the visible detector is released. There is no band beyond 1.1 µm, so these files say nothing about water, ice or clays.",
      "The table of band wavelengths is named in the labels but not served by the archive. Bands are counted by index, and that band 1 is the blue end is read off the radiance spectrum, not off a document. Not validated.",
      "Radiance is not converted to reflectance. Ratios within one image at one time of day do not need it; nothing here compares one orbit with another.",
      "Smoother ground has fewer shadows, and shadows are blue (they are lit by the sky). Brighter and redder can therefore be texture as well as dust.",
      "An image the GEO file puts partly off the strip is not interpreted: the shift that brings it on is then chosen among shifts that also change how much of it is covered. Of 86 image and strip pairs, those well inside a strip and matched are interpreted.",
    ],
    python:
      "from brainterrain import mms\n" +
      "geo = mms.parse_geo(open(geo_file).read())\n" +
      "lines, modes = mms.aux_lines(open(aux_file).read())\n" +
      "fit = mms.fit_affine(hirise_line, hirise_sample, geo[\"line\"][near], geo[\"sample\"][near])\n" +
      "px = mms.pixel_shares(*map(np.rint, fit.apply(tile_y, tile_x)), brain, valid, first_line, n_lines)\n" +
      "print(mms.share_slope(px[\"share\"], spectra))   # brightness and colour, pure brain coral against none",
    example: "10_tianwen_mms.py",
    figures: [
      {
        src: "data/crism/fig_mms_sites.png",
        alt: "Left: brightness difference of flagged ground per image, for confirmed and rejected images. Right: median colour difference across 23 visible bands with its 95% range, for both groups.",
        caption: "33 confirmed images well inside a strip. Flagged ground is 1.4% brighter in the median (23 of 33 images; 95% range 0.2 to 2.4%), and no band's colour differs from zero. Rejected images, where the flags are false, read the same.",
      },
    ],
    check: "The readers against rows of a real GEO and AUX file and the label's sizes; a planted mapping, shift and 2% band difference are recovered (tests/test_mms.py). 33 confirmed images: brightness +1.4%, no band's colour different from zero, and 17 rejected images read +0.5% with the same flat colour. Brighter images are redder (ρ −0.70): images differ along one dust or shadow axis, in both directions.",
    code: [
      { label: "brainterrain/mms.py", url: `${KIT}/mms.py` },
      { label: "make_mms.py", url: `${REPO}/blob/main/story/make_mms.py` },
    ],
  },
  {
    id: "cassis",
    title: "CaSSIS colour images",
    what: "The Colour and Stereo Surface Imaging System on ESA's ExoMars Trace Gas Orbiter: four filters (blue 0.50, panchromatic 0.68, red 0.84, near-infrared 0.94 µm) at about 4.6 m a pixel. The calibrated product is one stitched image per filter.",
    source: { label: "ESA Planetary Science Archive, ExoMars 2016 CaSSIS (a free account is needed to download)", url: "https://archives.esac.esa.int/psa/" },
    steps: [
      "A calibrated image is the framelets of one pass stitched together in the camera's frame. It is not map projected: the label gives the position of the four corners of the first framelet only.",
      "The strip is laid on the HiRISE browse image from those corners, in each arrangement the label allows (which end the first framelet is at, which way the axes run), and moved by up to 5 km for the best match of brightness after removing everything smoother than 0.6 km. Every clear match has the same two arrangements, so only those are searched.",
      "A placement is used when two resolutions (37 m and 18 m) agree within 150 m and the correlation is at least 0.2 and 0.05 above anything else in the search. A second filter of the same pass is also used when its own best place agrees with such a filter tile by tile (correlation 0.8 or more).",
      "Each placed image is averaged over the classifier's tiles, and flagged tiles are compared with the image's other tiles. The null is the same outline moved about the image 200 times.",
      "Colour is the shortest filter's departure from a straight line in the longest one, tile by tile: positive is bluer than tiles of the same brightness.",
    ],
    pitfalls: [
      "The archive stretches every image to 1 to 255 on its own, clipping 0.1% at each end. Gain and offset are unknown and differ between filters, so reflectance, percent differences and filter ratios cannot be had from these files. Every number here is in units of the image's own scatter.",
      "Of 49 images over 19 sites, 22 could be placed (12 sites). The others overlap the HiRISE image too little or are lit too differently to match. A placement that fails the tests is not used, however plausible it looks.",
      "The filters end at 0.94 µm: nothing here bears on water, ice or clays. Colour at these wavelengths is ferric dust against darker, less dusty or shadowed ground.",
      "Shadows are blue and brain coral is rough. A colour difference could be texture as much as material, the same caution as for Tianwen-1.",
      "Three sites have a colour pair. That is a look, not a sample.",
    ],
    python:
      "from brainterrain import cassis\n" +
      "lab = cassis.parse_label(open(xml_file).read())\n" +
      "img = cassis.binned(np.memmap(dat_file, dtype=\"<u2\", mode=\"r\", shape=(lab.lines, lab.samples)), 4)\n" +
      "frame = cassis.Frame.of(hirise_geometry)\n" +
      "u, v = cassis.framelet_axes(lab.corners)\n" +
      "best = cassis.search(img, km, frame.km(*lab.corners[\"UL\"]), u / np.hypot(*u), v / np.hypot(*v),\n" +
      "                     frame.reference(browse, km), reach=270, smooth=32)[0]\n" +
      "tiles = cassis.tile_means(img, best, brain.shape, frame.tile_km(brain.shape))\n" +
      "print(cassis.standardised_difference(tiles, brain, ~brain))   # in image scatters",
    example: "11_cassis_colour.py",
    figures: [
      {
        src: "data/crism/fig_cassis_sites.png",
        alt: "Left: per image and filter, the brightness of flagged tiles minus the others in units of the image's scatter, each with the range the moved outline gives. Right: the same for colour at three images.",
        caption: "Seven confirmed images: flagged ground is brighter in five, by 0.6 of the image's scatter in the median, and one is above what its moved outline gives. Colour at the three images with two filters is inside the moved outline's range each time.",
      },
    ],
    check: "The label reader against a real label; all eight arrangements of a planted strip put back on the ground; a planted 0.2 km error of the corners and a shift with two thirds of the reference missing recovered; the comparisons unchanged by any gain and offset (tests/test_cassis.py). On the data: no colour difference outside its null at 3 of 3 images; brightness above its null at 1 of 7 confirmed images and below at none, the same weak sign as the CRISM survey and Tianwen-1.",
    code: [
      { label: "brainterrain/cassis.py", url: `${KIT}/cassis.py` },
      { label: "make_cassis.py", url: `${REPO}/blob/main/story/make_cassis.py` },
    ],
  },
  {
    id: "compare",
    title: "One instrument against another",
    what: "A table with one row per HiRISE image and one column per instrument: how the ground the classifier flags differs from the rest of that image in CRISM, CaSSIS, Tianwen-1, OMEGA and THEMIS. It answers whether the instruments agree with each other, not only whether each sees something.",
    source: { label: "story/data/compare/by_image.csv in this repository (built from the tables of the guides above)", url: `${REPO}/blob/main/story/data/compare/by_image.csv` },
    steps: [
      "Each instrument's per-image difference is taken from its own guide above: brain coral minus the rest of the same image. Brightness is relative to the image; CaSSIS is in units of the image's scatter; the night temperature is in kelvin.",
      "For a pair of instruments, only the images both measured count. Units, pixel sizes and seasons differ, so ranks are compared: Spearman's correlation, with its p value from shuffling one side 5,000 times, and the number of images where the two agree on the sign.",
      "Each pair is listed with what agreement would mean. Two cameras looking at brightness should agree. A dust coat is brighter and colder at night, so brightness against the THEMIS night temperature should run opposite.",
      "To add your own measurement, write a CSV with a HiRISE id and your number per image and pass it to the example with --mine: it is compared against every instrument.",
    ],
    pitfalls: [
      "Agreement between two instruments shows they see the same ground alike. It does not show that the difference is brain coral: rejected images, where the flags are false, agree just as well.",
      "CaSSIS shares 6 confirmed images with the CRISM survey and none with the targeted scenes. That is too few to say whether they agree.",
      "Eleven pairs are tested. One p value near 0.05 is expected by chance.",
      "OMEGA's column is the place against its region, not the inside of an image against the rest. It is in the table but in no pair.",
    ],
    python:
      "from brainterrain import agree\n" +
      "t = pd.read_csv(\"story/data/compare/by_image.csv\")\n" +
      "t = t[t.vetting == \"yes\"]\n" +
      "print(agree.agreement(t.crism_survey_bright, t.mms_bright))   # n, rho, p, same_sign\n" +
      "print(agree.agreement(t.themis_night, t.mms_bright))",
    example: "12_compare_instruments.py",
    figures: [
      {
        src: "data/crism/fig_instrument_comparison.png",
        alt: "Six scatter plots, a point per HiRISE image: CRISM survey brightness against CRISM targeted, CaSSIS and Tianwen-1 brightness; THEMIS night temperature against Tianwen-1 brightness, CRISM survey brightness and THEMIS thermal inertia.",
        caption: "CRISM and Tianwen-1 agree on brightness image by image (ρ +0.92 over 27 confirmed images). CRISM and CaSSIS share only 6 images. Brightness runs weakly opposite to the night temperature, the direction a dust coat predicts.",
      },
    ],
    check: "The rank correlation against scipy's with ties and gaps, and the limits (tests/test_agree.py). Confirmed images: CRISM survey and Tianwen-1 brightness ρ +0.92 (27 images, same sign in 25); CRISM survey and targeted ρ +0.64 (8 images, same sign in all 8); CRISM survey and CaSSIS ρ +0.20 (6 images, not significant). THEMIS night temperature against Tianwen-1 brightness ρ -0.14 (30 images, p 0.48) and against CRISM survey brightness ρ -0.16 (109 images, p 0.09); thermal inertia against CRISM survey brightness ρ -0.29 (84 images, p 0.006). THEMIS night temperature and thermal inertia agree with each other (ρ +0.59).",
    code: [
      { label: "brainterrain/agree.py", url: `${KIT}/agree.py` },
      { label: "make_instrument_comparison.py", url: `${REPO}/blob/main/story/make_instrument_comparison.py` },
    ],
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
    example: "04_crater_ages.py",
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
      "The detector finds fewer rocks in brain coral's textured ground: plant synthetic rocks inside and outside and correct by the recovery.",
    ],
    check: "Planted synthetic rocks (detector v1.3): 0.82× as many found inside brain coral (0.55× at 3 m), so the 0.74 detected at matched slope becomes 0.90 (0.77–1.06) after correction: no deficit beyond detection is established.",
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
