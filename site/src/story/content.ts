// Text and tables of the Story page that do not come from story.json: the references, the
// validation of each component, and results that live in the other repositories.

export const REPO = "https://github.com/pearsonkyle/Mars-Brain-Coral-Network";
export const CLIMATE_REPO = "https://github.com/pearsonkyle/Mars-Liquid-Water-Climatology";
export const CLIMATE_SITE = "https://pearsonkyle.github.io/Mars-Liquid-Water-Climatology/";
export const ROCK_REPO = "https://github.com/pearsonkyle/Mars-Rock-Detector";
export const CRATER_REPO = "https://github.com/pearsonkyle/Mars-Crater-Classifier";
export const HEAVE_PR = `${REPO}/pull/3`;
export const SITES_PR = `${CLIMATE_REPO}/pull/3`;
export const CRISM_PR = `${CLIMATE_REPO}/pull/8`;
export const ICE_PR = `${REPO}/pull/6`;
export const FROST_PR = `${REPO}/pull/9`;
export const CLIMATE_VALIDATION = `${CLIMATE_REPO}/pull/3`;
export const CRATER_SITE = "https://pearsonkyle.github.io/Mars-Crater-Classifier/";
export const ROCK_PR = `${ROCK_REPO}/pull/2`;

export interface Reference {
  key: string;
  /** In-text form, e.g. "Levy et al. 2009". */
  short: string;
  text: string;
  url?: string;
}

/** Every work the page cites, in the order of the list at the bottom. */
export const REFERENCES: Reference[] = [
  { key: "Pearson2024", short: "Pearson et al. 2024", text: "Pearson, K. A., Noe, E., Zhao, D., Altinok, A., & Morgan, A. M. (2024). Mapping “brain terrain” regions on Mars using deep learning. Planetary Science Journal, 5, 167.", url: "https://doi.org/10.3847/PSJ/ad5673" },
  { key: "Morgan2025", short: "Morgan et al. 2025", text: "Morgan, A. M., Noe Dobrea, E. Z., Pearson, K. A., & Altinok, A. (2025). Crater retention timescales of brain coral terrain record past climatic change on Mars. Planet. Sci. J. 6, 200.", url: "https://doi.org/10.3847/PSJ/adf1aa" },
  { key: "Levy2009", short: "Levy et al. 2009", text: "Levy, J. S., Head, J. W., & Marchant, D. R. (2009). Concentric crater fill in Utopia Planitia: history and interaction between glacial “brain terrain” and periglacial mantle processes. Icarus 202, 462–476.", url: "https://doi.org/10.1016/j.icarus.2009.02.018" },
  { key: "Levy2010", short: "Levy et al. 2010", text: "Levy, J. S., Head, J. W., & Marchant, D. R. (2010). Concentric crater fill in the northern mid-latitudes of Mars: formation processes and relationships to similar landforms of glacial origin. Icarus 209, 390–404.", url: "https://doi.org/10.1016/j.icarus.2010.03.036" },
  { key: "Sejourne2018", short: "Séjourné et al. 2019", text: "Séjourné, A., et al. (2019). Grid-mapping the northern plains of Mars: using morphotype and distribution of ice-related landforms to understand multiple ice-rich deposits in Utopia Planitia. J. Geophys. Res. Planets 124, 483–503.", url: "https://oro.open.ac.uk/56657/" },
  { key: "Mangold2003", short: "Mangold 2003", text: "Mangold, N. (2003). Geomorphic analysis of lobate debris aprons on Mars at Mars Orbiter Camera scale: evidence for ice sublimation initiated by fractures. J. Geophys. Res. 108(E4), 8021.", url: "https://doi.org/10.1029/2002JE001885" },
  { key: "NoeDobrea2007", short: "Noe Dobrea et al. 2007", text: "Noe Dobrea, E. Z., et al. (2007). Mid-latitude brain coral terrain on Mars: evidence for freeze–thaw? Seventh Int. Conf. on Mars, LPI Contrib. 1353, 3358." },
  { key: "Mellon2008", short: "Mellon et al. 2008", text: "Mellon, M. T., et al. (2008). Periglacial landforms at the Phoenix landing site and the northern plains of Mars. J. Geophys. Res. 113, E00A23.", url: "https://doi.org/10.1029/2007JE003039" },
  { key: "Ray1983", short: "Ray et al. 1983", text: "Ray, R. J., Krantz, W. B., Caine, T. N., & Gunn, R. D. (1983). A model for sorted patterned-ground regularity. J. Glaciol. 29(102), 317–337.", url: "https://doi.org/10.3189/S0022143000008376" },
  { key: "Levy2008", short: "Levy et al. 2008", text: "Levy, J. S., Head, J. W., & Marchant, D. R. (2008). Identification of sublimation-type thermal contraction crack polygons at the proposed NASA Phoenix landing site. Geophys. Res. Lett. 35, L04202.", url: "https://doi.org/10.1029/2007GL032813" },
  { key: "Kessler2003", short: "Kessler & Werner 2003", text: "Kessler, M. A., & Werner, B. T. (2003). Self-organization of sorted patterned ground. Science 299, 380–383.", url: "https://doi.org/10.1126/science.1077309" },
  { key: "Laskar2004", short: "Laskar et al. 2004", text: "Laskar, J., et al. (2004). Long term evolution and chaotic diffusion of the insolation quantities of Mars. Icarus 170, 343–364.", url: "https://doi.org/10.1016/j.icarus.2004.04.005" },
  { key: "Head2003", short: "Head et al. 2003", text: "Head, J. W., Mustard, J. F., Kreslavsky, M. A., Milliken, R. E., & Marchant, D. R. (2003). Recent ice ages on Mars. Nature 426, 797–802.", url: "https://doi.org/10.1038/nature02114" },
  { key: "Head2006", short: "Head et al. 2006", text: "Head, J. W., Marchant, D. R., Agnew, M. C., Fassett, C. I., & Kreslavsky, M. A. (2006). Extensive valley glacier deposits in the northern mid-latitudes of Mars. Earth Planet. Sci. Lett. 241, 663–671.", url: "https://doi.org/10.1016/j.epsl.2005.11.016" },
  { key: "Madeleine2009", short: "Madeleine et al. 2009", text: "Madeleine, J.-B., et al. (2009). Amazonian northern mid-latitude glaciation on Mars: a proposed climate scenario. Icarus 203, 390–405.", url: "https://doi.org/10.1016/j.icarus.2009.04.037" },
  { key: "Plaut2009", short: "Plaut et al. 2009", text: "Plaut, J. J., et al. (2009). Radar evidence for ice in lobate debris aprons in the mid-northern latitudes of Mars. Geophys. Res. Lett. 36, L02203.", url: "https://doi.org/10.1029/2008GL036379" },
  { key: "Mustard2001", short: "Mustard et al. 2001", text: "Mustard, J. F., Cooper, C. D., & Rifkin, M. K. (2001). Evidence for recent climate change on Mars from the identification of youthful near-surface ground ice. Nature 412, 411–414.", url: "https://doi.org/10.1038/35086515" },
  { key: "Kreslavsky2002", short: "Kreslavsky & Head 2002", text: "Kreslavsky, M. A., & Head, J. W. (2002). Mars: nature and evolution of young latitude-dependent water-ice-rich mantle. Geophys. Res. Lett. 29(15), 1719.", url: "https://doi.org/10.1029/2002GL015392" },
  { key: "Richardson2005", short: "Richardson & Mischna 2005", text: "Richardson, M. I., & Mischna, M. A. (2005). Long-term evolution of transient liquid water on Mars. J. Geophys. Res. 110, E03003.", url: "https://doi.org/10.1029/2004JE002367" },
  { key: "Kreslavsky2008", short: "Kreslavsky et al. 2008", text: "Kreslavsky, M. A., Head, J. W., & Marchant, D. R. (2008). Periods of active permafrost layer formation during the geological history of Mars: implications for circum-polar and mid-latitude surface processes. Planet. Space Sci. 56, 289–302.", url: "https://doi.org/10.1016/j.pss.2006.02.010" },
  { key: "Schorghofer2005", short: "Schorghofer & Aharonson 2005", text: "Schorghofer, N., & Aharonson, O. (2005). Stability and exchange of subsurface ice on Mars. J. Geophys. Res. 110, E05003.", url: "https://doi.org/10.1029/2004JE002350" },
  { key: "Dundas2014", short: "Dundas et al. 2014", text: "Dundas, C. M., et al. (2014). HiRISE observations of new impact craters exposing Martian ground ice. J. Geophys. Res. Planets 119, 109–127.", url: "https://doi.org/10.1002/2013JE004482" },
  { key: "Posiolova2022", short: "Posiolova et al. 2022", text: "Posiolova, L. V., et al. (2022). Largest recent impact craters on Mars: orbital imaging and surface seismic co-investigation. Science 378, 412–417.", url: "https://doi.org/10.1126/science.abq7704" },
  { key: "Morgan2021", short: "Morgan et al. 2021", text: "Morgan, G. A., et al. (2021). Availability of subsurface water-ice resources in the northern mid-latitudes of Mars. Nature Astronomy 5, 230–236 (SWIM ice consistency maps).", url: "https://doi.org/10.1038/s41550-020-01290-z" },
  { key: "Smith2001", short: "Smith et al. 2001", text: "Smith, D. E., et al. (2001). Mars Orbiter Laser Altimeter: experiment summary after the first year of global mapping of Mars. J. Geophys. Res. 106, 23689–23722.", url: "https://doi.org/10.1029/2000JE001364" },
  { key: "McEwen2007", short: "McEwen et al. 2007", text: "McEwen, A. S., et al. (2007). Mars Reconnaissance Orbiter's High Resolution Imaging Science Experiment (HiRISE). J. Geophys. Res. 112, E05S02.", url: "https://doi.org/10.1029/2005JE002605" },
  { key: "Christensen2004", short: "Christensen et al. 2004", text: "Christensen, P. R., et al. (2004). The Thermal Emission Imaging System (THEMIS) for the Mars 2001 Odyssey mission. Space Sci. Rev. 110, 85–130.", url: "https://doi.org/10.1023/B:SPAC.0000021008.16305.94" },
  { key: "Putzig2007", short: "Putzig & Mellon 2007", text: "Putzig, N. E., & Mellon, M. T. (2007). Apparent thermal inertia and the surface heterogeneity of Mars. Icarus 191, 68–94.", url: "https://doi.org/10.1016/j.icarus.2007.05.013" },
  { key: "Hartmann2005", short: "Hartmann 2005", text: "Hartmann, W. K. (2005). Martian cratering 8: isochron refinement and the chronology of Mars. Icarus 174, 294–320.", url: "https://doi.org/10.1016/j.icarus.2004.11.023" },
  { key: "Michael2013", short: "Michael 2013", text: "Michael, G. G. (2013). Planetary surface dating from crater size–frequency distribution measurements: multiple resurfacing episodes and differential isochron fitting. Icarus 226, 885–890.", url: "https://doi.org/10.1016/j.icarus.2013.07.004" },
];

export const REF_SHORT: Record<string, string> = Object.fromEntries(REFERENCES.map((r) => [r.key, r.short]));

export interface ValidationRow {
  component: string;
  check: string;
  result: string;
  kind: "independent" | "internal" | "none";
  where: { label: string; url: string };
}

/** One row per component the story rests on: what it was checked against, and how it came out. */
export const VALIDATION: ValidationRow[] = [
  {
    component: "Tile classifier (MobileNetV3, 128 px)",
    check: "Held-out tiles from the training set",
    result: "F1 0.988 (98.6% of brain coral and 99.0% of background tiles). Tiles from the same images can sit on both sides of the split, so this is an upper bound.",
    kind: "internal",
    where: { label: "README, model table", url: `${REPO}#searching-for-brain-coral` },
  },
  {
    component: "Classifier in the field",
    check: "People vetted 300 flagged images (yes, maybe, no)",
    result: "Precision by segmented area (section 1): the rates on this page use it, not the tile scores.",
    kind: "independent",
    where: { label: "story/make_story.py", url: `${REPO}/blob/main/story/make_story.py` },
  },
  {
    component: "Classifier in the browser",
    check: "ONNX model against the Keras model on ESP_016287_2205",
    result: "Same mask, tile for tile (3,663 brain coral tiles).",
    kind: "internal",
    where: { label: "site/README.md", url: `${REPO}/tree/main/site#the-in-browser-classifier` },
  },
  {
    component: "Ice and thermal model",
    check: "Surface temperatures against Schorghofer's MSIM; ice margin against published ranges",
    result: "Within 0.3 K of MSIM. With Chamberlain & Boynton (2007) water vapour, 5 of 7 published values in range. The ice edge at 15° tilt (69°) matches Aharonson et al. (2026) but not Vos et al. (2023, about 60°): published models disagree there. Miss: ice depth at the Phoenix site (39 cm vs ~5 cm), so absolute depths are uncertain.",
    kind: "independent",
    where: { label: "climate PR 3 (with PR 10), docs/VALIDATION.md", url: CLIMATE_VALIDATION },
  },
  {
    component: "Browser port of the model (Analyze tab)",
    check: "TypeScript against the Python model, four cases",
    result: "Equal to 1e-6 K, including ice-table depth and freeze–thaw counts.",
    kind: "internal",
    where: { label: "web/src/model/model.test.ts", url: `${CLIMATE_REPO}/blob/main/web/src/model/model.test.ts` },
  },
  {
    component: "Dust radiative transfer",
    check: "Analytic limits (clear sky, Beer–Lambert, conservative scattering)",
    result: "All pass; the dust's thermal glow is not validated.",
    kind: "independent",
    where: { label: "tests/test_dust.py", url: `${CLIMATE_REPO}/blob/main/tests/test_dust.py` },
  },
  {
    component: "Rock detector (shadow-based)",
    check: "Repeat images of the same sites; tiled against untiled runs",
    result: "Repeat images agree within 3–5%. Only boulders of about 1 m and up are seen (0.75–1.5 m planted rocks found 25–40% of the time), so densities are lower limits and smaller stones, the ones frost sorting moves, are not tested. No full-scene ground truth yet, so no precision or recall.",
    kind: "internal",
    where: { label: "Mars-Rock-Detector PR 2", url: ROCK_PR },
  },
  {
    component: "Frost heave model",
    check: "Mars scaling (Clapeyron, skin depth) and Kessler & Werner (2003) units; erosion against diffusion theory",
    result: "No errors found in the scaling. Heave per cycle on Mars is a free number.",
    kind: "independent",
    where: { label: "PR 3", url: HEAVE_PR },
  },
  {
    component: "Crater chronology",
    check: "Poisson ages against Morgan et al. (2025) Table 1; size–frequency against craterstats",
    result: "All 22 published ages within 4%. The automatic crater detector is still being scored.",
    kind: "independent",
    where: { label: "Mars-Crater-Classifier", url: CRATER_REPO },
  },
  {
    component: "SWIM and MOLA sampling",
    check: "None beyond reading the published rasters at each image centre",
    result: "Not validated: one value per image (centre pixel), no check against footprints.",
    kind: "none",
    where: { label: "story/sample_env.py", url: `${REPO}/blob/main/story/sample_env.py` },
  },
  {
    component: "Story numbers",
    check: "Unit tests of the weighting, binning, band edges and timeline decoding; the crater table against the paper",
    result: "12 Python tests (tests/test_story.py) and 7 page tests (site/src/story/story.test.ts).",
    kind: "internal",
    where: { label: "tests/test_story.py", url: `${REPO}/blob/main/tests/test_story.py` },
  },
  {
    component: "Training transfer to Arcadia",
    check: "Segmented share of confirmed images against their cell size, and Arcadia against everywhere else",
    result: "Arcadia's 16 m brain coral is segmented as fully as the Mensae's 21 m (median 8% against 10% of the image, rank-sum p = 0.52; ρ with cell size −0.17). Confirmed images only: recall on unconfirmed ground is not measured.",
    kind: "internal",
    where: { label: "story/make_story.py, training_transfer", url: `${REPO}/blob/main/story/make_story.py` },
  },
  {
    component: "Cell size from crack spacing",
    check: "Thermal contraction polygon size against ice-table depth, read from Mellon et al. (2008), Fig. 13a",
    result: "Our stress model (Maxwell solid, Mellon et al. 2008 rheology; finite elements checked on exact cases and a handbook crack opening within 5%) reproduces Mellon's rule in direction (larger polygons near the strength) but not in amount (its stress is higher). At 40°N, with the climate model's equilibrium ice (never shallower than about 50 cm), it does not crack at any tilt. Not validated: crack depth below the tensile zone, and relic ice out of equilibrium.",
    kind: "none",
    where: { label: "story/make_story.py, polygon_scale", url: `${REPO}/blob/main/story/make_story.py` },
  },
  {
    component: "Python kit and browser tools",
    check: "brainterrain's estimate, the site's estimate and the time view against story.json",
    result: "Equal to make_story.py at the defaults (rates to 1e-10, bands to 0.1°, crack windows to 0.01°); brainterrain.ages gives the 5 fresh-crater ages of Morgan et al. (2025) within 5%.",
    kind: "internal",
    where: { label: "tests/test_kit.py, site/src/estimate, site/src/time", url: `${REPO}/blob/main/tests/test_kit.py` },
  },
  {
    component: "Assistant",
    check: "Its harness and tools against a stand-in model server; its answers depend on the model you choose",
    result: "Not validated: the tools return the site's numbers and the panel shows every call, but what a model writes from them is not checked. Model text is sanitized (DOMPurify) before it is shown.",
    kind: "none",
    where: { label: "site/src/assistant", url: `${REPO}/tree/main/site/src/assistant` },
  },
  {
    component: "What sets it apart",
    check: "Each factor at confirmed images against latitude-matched controls (other ground, its own region, rejected look-alikes): stratified AUC with a permutation p, Holm-corrected, repeated with 1° bins",
    result: "Equals Mann–Whitney with one bin; latitude alone is not read as a difference (tests/test_contrast.py). Not validated: the controls were chosen by HiRISE targeting, not at random, and some may hold brain coral the classifier missed.",
    kind: "internal",
    where: { label: "story/make_contrast.py, tests/test_contrast.py", url: `${REPO}/blob/main/story/make_contrast.py` },
  },
  {
    component: "Thermal inertia at the sites",
    check: "TES and THEMIS thermal inertia at 287 vetted images, confirmed against rejected, then at matched latitude (36–44°)",
    result: "TES night 184 against 170 over 30–50° (p = 0.04), gone at matched latitude (THEMIS 214 against 234, p = 0.96). Against THEMIS the climate model reads about 10 K warm at night with the mapped inertia; calibrated to THEMIS (inertia × 0.63) the band edge moves from 34° or more to 28–30° obliquity (hub PR 8). Not validated: one homogeneous layer stands for a dust-over-ice surface.",
    kind: "none",
    where: { label: "climate PR 3, docs/SITES.md", url: SITES_PR },
  },
  {
    component: "Composition (CRISM)",
    check: "Summary parameters and our own 1.9 µm band under brain coral against the rest of the image and moved outlines, 9 independent places",
    result: "No hydration or mineral difference (1.9 µm band −0.0002, moved outlines ±0.0008; nothing survives correction for 14 parameters). CRISM sees the top millimetre only; it cannot test buried ice.",
    kind: "internal",
    where: { label: "climate PR 8, docs/SITES.md", url: CRISM_PR },
  },
  {
    component: "Rock detector",
    check: "Labelled rock windows, preprocessing and models compared on held-out label sets",
    result: "AUC 0.946 (average precision 0.84) for z-scored windows with 8 shadow features and boosted trees; scaling each window matters most (raw pixels 0.849). Planted rocks are found 0.82× as often inside brain coral, which the rock deficit is corrected for.",
    kind: "internal",
    where: { label: "Mars-Rock-Detector PR 2, README", url: ROCK_PR },
  },
  {
    component: "Rock deficit by size",
    check: "Rocks per area inside over outside brain coral, by diameter and classifier score, ten HiRISE scenes",
    result: "Medians 0.64 (0.75–1 m) to 0.44 (2–4 m); complete only from about 1.5 m, above which the ratio falls with size in 5 scenes and is flat in 5; 0.54 at scores of 0.95 and up; shadow height over width 1.03 times outside. Detector v1.3, checked by planting synthetic rocks: inside brain coral it finds 0.82× as many 1–1.5 m rocks as outside (0.63× at 2 m, 0.55× at 3 m), so the slope-matched 0.74 (≥ 1 m) and 0.62 (≥ 2 m) become 0.90 (95% 0.77–1.06) after correction: a deficit beyond detection is not established, and corrected the ratio does not change with size (large ÷ small 1.04, p 0.37) or latitude (ρ 0.13, p 0.67).",
    kind: "internal",
    where: { label: "Mars-Rock-Detector PR 2, injection_recovery.json", url: ROCK_PR },
  },
  {
    component: "Training positives",
    check: "Where the 20 brain coral training images lie",
    result: "All 20 are in the northern Mensae band (about 37–42°N). Recall elsewhere, and at other pixel scales, has not been measured; the Label images tool collects the labels to measure it.",
    kind: "none",
    where: { label: "training/brain_coral", url: `${REPO}/tree/main/training/brain_coral` },
  },
  {
    component: "Estimate tool in the browser",
    check: "TypeScript port against story/make_story.py",
    result: "Same tier precisions, latitude rates and 30–50° rates to 1e-10, same half-maximum bands to 0.1°.",
    kind: "internal",
    where: { label: "site/src/estimate/rates.test.ts", url: `${REPO}/blob/main/site/src/estimate/rates.test.ts` },
  },
  {
    component: "Cell spacing (2D Fourier)",
    check: "Synthetic patterns; 24 windows counted by hand; all 741 windows of the 0.25 m images re-read from the PDS and binned 2×2 and 4×4",
    result: "Synthetic within 2–8%. Spectral ÷ hand 0.93 with 17% scatter (hand count by the AI assistant, to be repeated by a geologist). Binned to 0.5 m (HiRISE's own bin-2 operation) the spacing moves 0.2%, to 1 m 1.2%: the rise of spacing with pixel scale across images (ρ = 0.40) is where the images were taken, not the measurement. In 11 HiRISE DTMs the wavelength is 0.95× the image's binned to 1 m (27% scatter); DTMs read cells under about 13 m long. The browser's estimator equals Python's to 1e-6 on three test windows.",
    kind: "internal",
    where: { label: "docs/CELLSIZE.md", url: `${REPO}/blob/main/docs/CELLSIZE.md` },
  },
  {
    component: "Crater model ages",
    check: "Poisson ages against Morgan et al. (2025) Table 1 and craterstats",
    result: "All 22 published ages within 4%; craterstats to 1e-9. Automatic counts are not yet compared with the hand counts.",
    kind: "independent",
    where: { label: "Mars-Crater-Classifier docs/VALIDATION.md", url: `${CRATER_REPO}/blob/main/docs/VALIDATION.md` },
  },
  {
    component: "Crater counts near the size limit",
    check: "Human ÷ classifier counts by pixels across on the Francis et al. (2020) CTX benchmark; the north–south split by size",
    result: "No extra loss of small craters on that benchmark (8–11 px: 1.6, 23–32 px: 2.0), but it is one mosaic under one sun. The fewer 50–105 m craters north of 41°N appear only at 50–70 m (10–14 px) and not at 70 m and up, so the split is a lead, not a result; labelling CTX_recheck (116 candidates) settles it and CTX_grade (104) gives the fresh age.",
    kind: "independent",
    where: { label: "Mars-Crater-Classifier VALIDATION 6f", url: `${CRATER_REPO}/blob/main/docs/VALIDATION.md` },
  },
  {
    component: "Ice limit by obliquity",
    check: "Equatorward edge of stable ice against Chamberlain & Boynton (2007) Table 2 and Aharonson et al. (2026); freezing depth against the analytic skin depth",
    result: "With C&B's own water vapour now used at every tilt, today's limit is 53°N / 47°S against their 47°N / 46°S and Aharonson et al.'s about 58°; at 15° the edge is at 69° (Aharonson ~70°, Vos et al. 2023 ~60°). In the bands, equilibrium ice is never shallower than 38 cm at any tilt. Annual wave decays as the 4.35 m skin depth to 10%; with ice at 0.8 m, 273 K reaches at most 6.2 cm and 250 K 21.7 cm, and 9–15 m stays at 189–216 K. Not validated: ice depths inside the bands (no published model gives them).",
    kind: "independent",
    where: { label: "climate PR 3 (with PR 10), docs/VALIDATION.md", url: CLIMATE_VALIDATION },
  },
  {
    component: "Crack test at 0.25 m",
    check: "Fine-ring spectrum on the Phoenix landing site's 3–6 m polygons (positive control) against brain coral and the ground beside it",
    result: "Phoenix 22 of 22 windows; brain coral 6 of 198 (3%); ground beside 24 of 88. The DTM junction count finds no closed crack net (0.62 junctions per cell against 1.8–2.0 for synthetic nets).",
    kind: "independent",
    where: { label: "hub PR 10, docs/CELLSIZE.md", url: `${REPO}/pull/10` },
  },
  {
    component: "Instruments against each other",
    check: "Per image, brightness differences of CRISM survey, CRISM targeted, Tianwen-1 MMS and CaSSIS; Spearman ρ with a shuffle p",
    result: "CRISM survey vs Tianwen-1 ρ 0.92 (27 confirmed images, same sign in 25), 0.86 with rejected images in (42); survey vs targeted 0.64 (8). The instruments agree on the brightening, which comes with what the classifier flags, not with brain coral alone. CaSSIS is too few (6).",
    kind: "independent",
    where: { label: "hub PR 7, story/data/compare/pairs.csv", url: `${REPO}/pull/7` },
  },
  {
    component: "Surface melting at 40°N",
    check: "Richardson & Mischna (2005) GCM trends",
    result: "Today's low latitudes pass 273 K, and perihelion in northern summer warms 40–50°N by over 10 K, as in the paper. Its maps were not digitized.",
    kind: "independent",
    where: { label: "docs/VALIDATION.md", url: `${CLIMATE_REPO}/blob/main/docs/VALIDATION.md` },
  },
];

/** Thermal inertia at the vetted sites: Mars-Liquid-Water-Climatology PR 3 (commit 77b4931), docs/SITES.md. */
export const THERMAL = {
  sites: 287,
  tesNightBand: "184 / 170", // confirmed / rejected, 30-50 deg
  tesNightBandP: 0.035,
  themisMatched: "214 / 234", // confirmed / rejected, 36-44 deg
  themisMatchedP: 0.96,
  medianTI: 198,
  crossingsFrom: "30°", // 250 K at 2 cm, with each site's own surface (40 deg with TI 250)
};

/** Shape and rock results measured in the other repositories (numbers are quoted, with their source). */
/** Detection-corrected rock deficit (Mars-Rock-Detector PR 2, benchmarks/results/injection_recovery.json): identical
 * synthetic rocks planted inside and outside brain coral in 13 scenes; detector v1.3 finds 0.82x as many 1-1.5 m rocks inside. */
export const ROCK_CORRECTED = {
  detector: "v1.3",
  raw: 0.74,
  rawCI: "0.64–0.87",
  recovery: 0.82,
  recoveryCI: "0.67–1.02",
  recovery2m: 0.63,
  recovery3m: 0.55,
  ratio: 0.9,
  ci: "0.77–1.06",
  p: 0.18,
  below: 6,
  sites: 11,
  vettedRatio: 0.9,
  vettedCI: "0.76–1.08",
  vettedP: 0.22,
  source: `${ROCK_REPO}/pull/2`,
};

export const ROCKS = {
  ridgeScenes: "8 of 10",
  densityPooled: 0.66,
  densityEdgeMedian: 0.54,
  aboveInside: 0.59,
  aboveOutside: 0.46,
  modelEdgeRatio: 0.91,
  modelAboveEarly: 0.59,
  ridgesDownslope: "17–24%",
  ridgesDownslopeChance: "33%",
  // Table 2 of the paper draft, from 10 scenes (8 DTMs): Mars-Rock-Detector PR 2, commits 6e28f16 and 41a11e1
  // (pooled densities for 0.75–1.25, 1.25–1.5 and 1.5–3 m rocks; 1.02–1.06 outside brain coral).
  troughRidgeBySize: "0.59–0.63",
  troughRidgeOutside: "1.02–1.06",
  // Re-imaged pairs: share of 0.75–1 m rocks found again, so small-rock counts are lower limits.
  smallRockRecovery: "36–49%",
  deficitScenes: "9 of 10",
  flatShare30m: 0.65,
  flatShare30mOutside: 0.43,
  flatShare100m: 0.88,
  flatShare100mOutside: 0.51,
  ridgeExcessHeight: "0.6–2.3 m",
  // Frost heave thread, PR 3 (commit 09ace0f): site/scripts/rock_classifier.py, public/data/heave/rock_classifier.json.
  // Medians of ten scenes, rocks more than a mask cell from the brain coral edge.
  densityAll: 0.51,
  densityConfident: 0.54, // classifier score >= 0.95
  densitySmall: 0.64, // 0.75-1 m
  densityLarge: 0.44, // 2-4 m
  shadowAspectRatio: 1.03, // shadow height over width, inside over outside
  aboveInsideSmall: 0.59,
  aboveInsideLarge: 0.56,
  aboveOutsideEvery: 0.48,
  modelAboveWholeLayer: "57–59%",
  deficitVsHighGroundRho: -0.03,
};

/**
 * Which process makes the deficit by size: frost heave PR 3, commit ce37cc2, site/public/data/heave/deficit_runs.json.
 * rms: root-mean-square misfit to the median scene's inside/outside ratio in 7 size bins (0.75-4 m).
 */
export const DEFICIT_FITS = [
  { name: "Sorting only", params: "", rms: 0.513 },
  { name: "A cover that hides low rocks", params: "best cover 0.7 m; shadows would halve", rms: 0.494 },
  { name: "Fewer rocks of every size", params: "49% kept", rms: 0.085 },
  { name: "Fewer rocks, and frost cracking", params: "66% kept, 46% split in two", rms: 0.021 },
  { name: "Fewer rocks, and every rock shrinks", params: "74% kept, diameters 6% smaller", rms: 0.018 },
] as const;
