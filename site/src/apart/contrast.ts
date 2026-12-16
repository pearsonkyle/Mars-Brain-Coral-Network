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

export interface ContrastFile {
  generated_by: string;
  n_perm: number;
  alpha: number;
  controls: Record<Control, string>;
  tests: Record<Control, ContrastRow[]>;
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
  distinguishes: boolean | null;
  source: "rocks" | "heave" | "craters";
}

/** Measured inside the brain coral mask against the rest of the same image (other threads' numbers, quoted). */
export const LOCAL_ROWS: LocalRow[] = [
  {
    label: "Rocks per area (≥ 0.75 m)",
    inside: `${ROCKS.densityAll} of outside`,
    outside: "1",
    test: `fewer in ${ROCKS.deficitScenes} scenes; ${ROCKS.densityConfident} counting only confident detections`,
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Large rocks (2–4 m) per area",
    inside: `${ROCKS.densityLarge} of outside`,
    outside: "1",
    test: `the shortfall grows with size, from ${ROCKS.densitySmall} at 0.75–1 m, in all ten scenes`,
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Rocks in troughs per rock on ridges",
    inside: ROCKS.troughRidgeBySize,
    outside: ROCKS.troughRidgeOutside,
    test: `ridges hold more rocks in ${ROCKS.ridgeScenes} scenes`,
    distinguishes: true,
    source: "rocks",
  },
  {
    label: "Rocks above the local surface",
    inside: `${Math.round(ROCKS.aboveInsideLarge * 100)}–${Math.round(ROCKS.aboveInsideSmall * 100)}%`,
    outside: `${Math.round(ROCKS.aboveOutsideEvery * 100)}%`,
    test: "every size class, ten scenes",
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Rock shadow height over width",
    inside: `${ROCKS.shadowAspectRatio} of outside`,
    outside: "1",
    test: "rocks inside are not half buried",
    distinguishes: false,
    source: "heave",
  },
  {
    label: "Area on slopes ≤ 3° over 30 m",
    inside: `${Math.round(ROCKS.flatShare30m * 100)}%`,
    outside: `${Math.round(ROCKS.flatShare30mOutside * 100)}%`,
    test: "HiRISE DTMs",
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Area on slopes ≤ 3° over 100 m",
    inside: `${Math.round(ROCKS.flatShare100m * 100)}%`,
    outside: `${Math.round(ROCKS.flatShare100mOutside * 100)}%`,
    test: "HiRISE DTMs",
    distinguishes: true,
    source: "heave",
  },
  {
    label: "Crater density and age",
    inside: "not measured",
    outside: "not measured",
    test: "the automatic counter mistakes brain coral cells for craters on HiRISE",
    distinguishes: null,
    source: "craters",
  },
];
