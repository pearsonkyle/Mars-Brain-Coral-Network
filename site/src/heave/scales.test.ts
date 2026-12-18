import { describe, expect, it } from "vitest";
import { KW2003 } from "./model";
import { BODIES, METHANE, WATER, activeLayerForSpacing, clapeyronSlope, heaveNeeded, maxLensDepth, scales, skinDepth } from "./scales";

describe("scales", () => {
  it("returns Kessler & Werner's constants for their own case", () => {
    // Figure 3: cell 0.1 m, D_ls 0.5 m, K_ls 0.005 m² per cycle, one iteration per cycle.
    const s = scales({ activeLayerM: 1.0, heaveM: 0.01 });
    expect(s.dlsM).toBeCloseTo(0.5, 12);
    expect(s.cellM).toBeCloseTo(0.1, 12);
    expect(s.klsM2).toBeCloseTo(0.005, 12);
    expect(s.cyclesPerStep).toBeCloseTo(1, 12);
  });

  it("scales lengths with the active layer and time with active layer over heave", () => {
    const a = scales({ activeLayerM: 1, heaveM: 0.01 });
    const b = scales({ activeLayerM: 4, heaveM: 0.001 });
    expect(b.cellM / a.cellM).toBeCloseTo(4, 12);
    expect(b.cyclesPerStep / a.cyclesPerStep).toBeCloseTo(40, 10);
    expect(activeLayerForSpacing(b.cellM * 25, 25)).toBeCloseTo(4, 12);
    expect(heaveNeeded(4, 500, b.cyclesPerStep * 500)).toBeCloseTo(0.001, 12);
  });

  it("matches the 1.12 MPa per kelvin of ice lenses in water (Dash et al. 2006)", () => {
    expect(clapeyronSlope(WATER) / 1e6).toBeCloseTo(1.12, 2);
    // Methane: 490 × 5.86e4 / 90.69 by hand.
    expect(clapeyronSlope(METHANE) / 1e6).toBeCloseTo(0.3166, 3);
  });

  it("lets a lens lift more ground where gravity is lower", () => {
    // 1 K below melting on Earth: 1.121 MPa / (1800 × 9.81) = 63.5 m.
    expect(maxLensDepth(BODIES.earth, 1)).toBeCloseTo(63.5, 0);
    expect(maxLensDepth(BODIES.mars, 1) / maxLensDepth(BODIES.earth, 1)).toBeCloseTo((1800 * 9.81) / (1500 * 3.71), 10);
  });

  it("has the textbook skin depth", () => {
    // sqrt(1e-6 × 3.156e7 / π) = 3.17 m for a yearly wave in frozen ground on Earth.
    expect(skinDepth(1e-6, 3.156e7)).toBeCloseTo(3.17, 2);
    expect(skinDepth(1e-6, 4 * 3.156e7) / skinDepth(1e-6, 3.156e7)).toBeCloseTo(2, 12);
  });

  it("refuses sites that make no sense", () => {
    expect(() => scales({ activeLayerM: 0, heaveM: 0.01 })).toThrow(/active layer/);
    expect(() => scales({ activeLayerM: 1, heaveM: -1 })).toThrow(/heave/);
    expect(() => skinDepth(1e-6, 0)).toThrow(/period/);
    expect(KW2003.dls).toBe(5);
  });
});
