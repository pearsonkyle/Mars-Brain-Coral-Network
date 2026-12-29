import { ROCKS } from "../story/content";

export type Control = "band" | "region" | "rejected";

export interface ContrastRow {
  factor: string;
  label: string;
  unit: string;
  source: string;
  scale: string;
  auc: number;
  p: number;
  p_fine: number;
  auc_fine: number;
  median_brain_coral: number;
  median_control: number;
  n_brain_coral: number;
  n_control: number;
  n_strata: number;
  p_holm: number;
  p_fine_holm: number;
  distinguishes: boolean;
}

export interface LocalTest {
  factor: string;
  label: string;
  unit: string;
  median_brain_coral: number;
  median_outside: number;
  median_random: number;
  median_ratio_to_random: number;
  scenes: number;
  below: number;
  above: number;
  higher: number;
  p_outside: number;
  p: number;
  p_holm: number;
  distinguishes: boolean;
  verdict: "yes" | "likely" | "no";
}

export interface ThermalGroup {
  n: number;
  median_inside_minus_around: number;
  median_random_minus_around: number;
  median_relative: number;
  share_lower: number;
  p_sign: number;
  below_range?: number;
  above_range?: number;
  p_outside?: number;
}

export interface MatchedSite {
  site: string;
  scene: string;
  name: string;
  ratio: number;
  ci: [number, number];
}

export interface MatchedSize {
  geo_mean: number;
  below: number;
  above: number;
  p_sign: number;
  p_flip: number;
  null_geo_mean_range: [number, number];
  null_single_range: [number, number];
  null_p: number;
  sites: MatchedSite[];
}

export interface NightGroup {
  n: number;
  median_k: number;
  share_colder: number;
  p_sign: number;
  median_random_k?: number;
  below_range?: number;
  n_with_random?: number;
}

export interface ContrastFile {
  generated_by: string;
  n_perm: number;
  alpha: number;
  controls: Record<Control, string>;
  tests: Record<Control, ContrastRow[]>;
  local: { control: string; source: string; rows: LocalTest[]; null_rows?: LocalTest[] };
  thermal_local: {
    source: string;
    inside: string;
    around: string;
    confirmed: ThermalGroup;
    rejected: ThermalGroup;
    confirmed_vs_rejected: { auc: number; p: number; n: [number, number] };
  };
  thermal_night?: {
    source: string;
    confirmed: NightGroup;
    rejected: NightGroup;
    confirmed_vs_rejected: { auc: number; p: number; n: [number, number] };
  } | null;
  rocks_matched: {
    source: string;
    "ge_1.0m": MatchedSize;
    "ge_2.0m": MatchedSize;
    "ge_1.0m_vetted_only"?: { geo_mean: number; below: number; above: number; p_sign: number; p_flip: number };
    ridge_over_trough: { scene: string; value: number }[];
  };
}

export const CONTROL_LABEL: Record<Control, string> = {
  band: "Other ground at its latitude",
  region: "Its own region",
  rejected: "Look-alikes the scientists rejected",
};

/** How far apart the two groups are, in words, from the AUC (0.5: no difference). */
export function separation(auc: number): string {
  const d = Math.abs(auc - 0.5);
  if (d < 0.05) return "no difference";
  if (d < 0.1) return "slight";
  if (d < 0.2) return "moderate";
  return "strong";
}

/** p-values as people read them: never 0, the permutation floor shown as an upper limit. */
export function fmtP(p: number, nPerm: number): string {
  const floor = 1 / (nPerm + 1);
  if (p <= floor * 1.5) return `< ${(2 * floor).toFixed(4).replace(/0+$/, "")}`;
  return p < 0.01 ? p.toFixed(3) : p.toFixed(2);
}

export interface LocalRow {
  label: string;
  inside: string;
  outside: string;
  test: string;
  distinguishes: boolean | null | "candidate";
  source: "rocks" | "heave" | "craters" | "crism" | "ice" | "frost";
}

/** Measured inside the brain coral mask against the rest of the same scene, without a random-patch test (quoted). */
export const LOCAL_ROWS: LocalRow[] = [
  {
    label: "Ground on slopes ≤ 3° over 30 m",
    inside: `${Math.round(ROCKS.flatShare30m * 100)}%`,
    outside: `${Math.round(ROCKS.flatShare30mOutside * 100)}%`,
    test: "HiRISE DTMs, share of area",
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Ground on slopes ≤ 3° over 100 m",
    inside: `${Math.round(ROCKS.flatShare100m * 100)}%`,
    outside: `${Math.round(ROCKS.flatShare100mOutside * 100)}%`,
    test: "HiRISE DTMs, share of area",
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Roughness at 8 m (RMS height, slope-matched)",
    inside: "1.76 × the rest of the image (geometric mean, slope and facing matched)",
    outside: "fake patches on 15 DTMs without brain coral: 0.87–1.14",
    test: "HiRISE DTMs, 11 vetted sites: rougher at all 11 (sign flips p 0.001; never reached in the null's 20,000 draws); peaks at 8 m, the cells themselves",
    distinguishes: true,
    source: "ice",
  },
  {
    label: "Roughness against look-alike ground (textured patches the classifier did not take)",
    inside: "1.42 × the look-alikes",
    outside: "look-alikes are 0.79 × as rough as their own scenes",
    test: "HiRISE DTMs: brain coral's roughness is not just any textured ground",
    distinguishes: true,
    source: "frost",
  },
  {
    label: "Season and colour at 1 km (MARCI)",
    inside: "autumn–winter over spring–summer brightness 1.009 across the 11 sites (6 higher, p 0.37); brighter at 6 of 11 (p 0.86), redder at 8 of 11 (p 0.55)",
    outside: "each site differs steadily from its 20–60 km ring, in either direction: regional albedo, not brain coral",
    test: "Mars year 33, 198 near-overhead swaths, placed on MOLA relief (1–2 km); no atmosphere removed; 1 km pixels mix brain coral with its surroundings",
    distinguishes: false,
    source: "frost",
  },
  {
    label: "Seasonal frost (repeat CTX brightness, brain coral against matched ground)",
    inside: "darker in the cold season at 2 of 4 sites (Protonilus 42.1°N, Deuteronilus 41.0°N); brighter in spring and summer at 5 of 7",
    outside: "matched ground in the same images",
    test: "a candidate, not a detection: low-sun extrapolation, shading by roughness, no mid-winter images",
    distinguishes: "candidate",
    source: "frost",
  },
  {
    label: "Radar and exposed ice (SHARAD, neutrons, icy new craters)",
    inside: "icy region: new craters within 300 km expose ice (median share 0.33)",
    outside: "same as other ground in its 10° region",
    test: "separates brain coral from its latitude band, not from its region or from rejected images; SHARAD over the image vs its 10–30 km ring: no difference",
    distinguishes: false,
    source: "ice",
  },
  {
    label: "CRISM 1.9 µm bound water (hydration)",
    inside: "−0.0002 band depth against the rest of the image",
    outside: "moved outlines vary ±0.0008",
    test: "9 places: none above the moved outlines' range; an excess of 0.001–0.002 would have shown",
    distinguishes: false,
    source: "crism",
  },
  {
    label: "CRISM minerals (Fe/Mg-OH, Al-OH, sulfates, olivine, pyroxenes; 14 parameters)",
    inside: "same as around",
    outside: "same",
    test: "nothing survives the correction for 14 parameters (CRISM registered to HiRISE); OMEGA at 143 places against the ground 60–180 km around: no ferric or pyroxene difference; the near-infrared sees only the dusty top millimetre",
    distinguishes: false,
    source: "crism",
  },
  {
    label: "Brightness and colour (CRISM survey, Tianwen-1, CaSSIS)",
    inside: "slightly brighter: +0.3% (CRISM survey, 108 places), +1.4% (Tianwen-1, 23 of 33), CaSSIS brighter at 5 of 7",
    outside: "CRISM survey and Tianwen-1 agree image by image (ρ 0.92, 27 images), but so do all vetted images with rejected ones in (ρ 0.86, 42): the brightening goes with what the classifier flags, not with brain coral alone; colour the same in every instrument",
    test: "each instrument registered to HiRISE, against moved outlines; a brighter, finer or dustier surface, no composition difference",
    distinguishes: "candidate",
    source: "crism",
  },
  {
    label: "Crater density and age",
    inside: "CTX, 70–130 m craters on 102 km² of brain coral: about 30 Ma (16–84%: 22–41), an upper limit (degraded craters included)",
    outside: "fewer 50–105 m craters north of 41°N, but only at 50–70 m, the detection limit (10–14 pixels), where sun and contrast change what is seen, and the two sides were labelled in different rounds: a lead, not a result",
    test: "Kyle's CTX labels; 70 m and larger craters show no north–south difference; latitude and place confounded; the fresh age (Morgan ~3 Ma) waits on crater grades",
    distinguishes: null,
    source: "craters",
  },
];
