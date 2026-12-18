/**
 * From a body and a site to the model's units.
 *
 * The model runs in cells and iterations. Two site numbers turn those into
 * metres and freeze-thaw cycles on any body:
 *
 *  - the thickness of the layer that freezes and thaws (the active layer),
 *    which sets every length: D_ls = 0.5 × that thickness, as in Kessler &
 *    Werner's runs (D_ls 0.5 m for the 1.0 m active layer of their
 *    three-dimensional model);
 *  - the heave of one cycle h, which sets the rate: K_ls = h × D_ls
 *    (their 0.005 m² per cycle is 0.01 m × 0.5 m).
 *
 * The body enters through what limits those two numbers: the liquid that
 * freezes, gravity, and how deep a temperature wave of a given period reaches.
 */
import { KW2003, type HeaveParams } from "./model";

export interface Volatile {
  name: string;
  /** Melting point, K. */
  meltK: number;
  /** Latent heat of fusion, J/kg. */
  latent: number;
  /** Density of the solid, kg/m³. */
  solidDensity: number;
}

export interface Body {
  id: string;
  name: string;
  /** Surface gravity, m/s². */
  gravity: number;
  volatile: Volatile;
  /** Bulk density of the ground, kg/m³. */
  soilDensity: number;
  /** Length of the year (the seasonal cycle), s. */
  yearS: number;
  /** Length of the day, s. */
  dayS: number;
  /** Thermal diffusivity of frozen ground, m²/s. */
  diffusivity: number;
  /** Has the scaling been checked against data on this body? */
  status: "reference" | "in work" | "placeholder";
  note: string;
}

export const WATER: Volatile = { name: "water", meltK: 273.15, latent: 3.34e5, solidDensity: 917 };
/** Methane at its triple point (90.69 K; heat of fusion 0.94 kJ/mol). The solid density is approximate. */
export const METHANE: Volatile = { name: "methane", meltK: 90.69, latent: 5.86e4, solidDensity: 490 };

export const BODIES: Record<string, Body> = {
  earth: {
    id: "earth",
    name: "Earth",
    gravity: 9.81,
    volatile: WATER,
    soilDensity: 1800,
    yearS: 3.156e7,
    dayS: 86400,
    diffusivity: 1.0e-6,
    status: "reference",
    note: "Kessler & Werner's own case: sorted ground of western Spitsbergen, a 1 m active layer and about 1 cm of heave per yearly cycle.",
  },
  mars: {
    id: "mars",
    name: "Mars",
    gravity: 3.71,
    volatile: WATER,
    soilDensity: 1500,
    yearS: 5.935e7,
    dayS: 88775,
    diffusivity: 1.0e-6,
    status: "in work",
    note: "Thaw depth and cycle counts come from the Mars-Liquid-Water-Climatology runs; heave per cycle is unknown and is the slider.",
  },
  titan: {
    id: "titan",
    name: "Titan",
    gravity: 1.352,
    volatile: METHANE,
    soilDensity: 1000,
    yearS: 9.296e8,
    dayS: 1.378e6,
    diffusivity: 1.0e-7,
    status: "placeholder",
    note: "Placeholder: methane as the liquid that freezes in organic sand. No thaw depth or cycle count exists for Titan yet, and its surface varies by only a kelvin or two.",
  },
};

/** Share of the active layer taken as the lateral sorting radius (Kessler & Werner: 0.5 m of 1.0 m). */
export const DLS_PER_ACTIVE = 0.5;

function positive(v: number, name: string): void {
  if (!Number.isFinite(v) || v <= 0) throw new RangeError(`${name} must be a positive number, got ${v}`);
}

/** Pressure an ice lens can exert per kelvin below melting (generalised Clapeyron), Pa/K. */
export function clapeyronSlope(v: Volatile): number {
  return (v.solidDensity * v.latent) / v.meltK;
}

/** Deepest overburden a lens can lift when it is `dT` kelvin below melting, m. */
export function maxLensDepth(body: Body, dT: number): number {
  positive(dT, "dT");
  return (clapeyronSlope(body.volatile) * dT) / (body.soilDensity * body.gravity);
}

/** Depth at which a temperature wave of period `periodS` has fallen to 1/e, m. */
export function skinDepth(diffusivity: number, periodS: number): number {
  positive(diffusivity, "diffusivity");
  positive(periodS, "period");
  return Math.sqrt((diffusivity * periodS) / Math.PI);
}

export interface Site {
  /** Thickness of the layer that freezes and thaws, m. */
  activeLayerM: number;
  /** Heave of the ground in one freeze-thaw cycle, m. */
  heaveM: number;
}

export interface Scales {
  /** Lateral sorting radius, m. */
  dlsM: number;
  /** Width of one model cell, m. */
  cellM: number;
  /** Lateral sorting constant, m² per cycle. */
  klsM2: number;
  /** Real freeze-thaw cycles in one model iteration. */
  cyclesPerStep: number;
}

export function scales(site: Site, params: Pick<HeaveParams, "dls" | "kls"> = KW2003): Scales {
  positive(site.activeLayerM, "active layer thickness");
  positive(site.heaveM, "heave per cycle");
  const dlsM = DLS_PER_ACTIVE * site.activeLayerM;
  const cellM = dlsM / params.dls;
  const klsM2 = site.heaveM * dlsM;
  return { dlsM, cellM, klsM2, cyclesPerStep: (params.kls * cellM * cellM) / klsM2 };
}

/** Active layer thickness that gives a pattern `spacingM` wide when the model's pattern is `spacingCells` wide. */
export function activeLayerForSpacing(spacingM: number, spacingCells: number, params: Pick<HeaveParams, "dls"> = KW2003): number {
  positive(spacingM, "spacing");
  positive(spacingCells, "model spacing");
  return ((spacingM / spacingCells) * params.dls) / DLS_PER_ACTIVE;
}

/** Heave per cycle needed to finish `steps` model iterations within `cycles` real cycles, m. */
export function heaveNeeded(activeLayerM: number, steps: number, cycles: number, params: Pick<HeaveParams, "dls" | "kls"> = KW2003): number {
  positive(steps, "steps");
  positive(cycles, "cycles");
  const one = scales({ activeLayerM, heaveM: 1 }, params);
  return (one.cyclesPerStep * steps) / cycles;
}
