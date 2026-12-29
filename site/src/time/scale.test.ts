import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { crackSpacing, iceDepthAt, obliquityForIceDepth, polygonScale } from "./scale";

const story = JSON.parse(readFileSync(resolve(__dirname, "../../public/data/story.json"), "utf8"));
const rows = story.ice_40N_by_obliquity;
const fr = story.obliquity_frames;
const t = fr.obliquity.map((_: number, i: number) => fr.t0_kyr + i * fr.dt_kyr);

describe("crack scale through time (port of brainterrain.timeline)", () => {
  it("interpolates the obliquity for a depth in log depth", () => {
    const r = [{ obliquity: 35, ice_table_m: 0.4 }, { obliquity: 40, ice_table_m: 0.1 }];
    expect(obliquityForIceDepth(r, 0.2)).toBeCloseTo(37.5, 10);
    expect(obliquityForIceDepth(r, 0.05)).toBeNull();
    expect(iceDepthAt(r, 37.5)).toBeCloseTo(0.2, 10);
    expect(iceDepthAt(r, 30)).toBeNull();
  });
  it("gives make_story.py's windows for the model as is and 8 times too deep", () => {
    for (const [bias, want] of [[1, story.polygon_scale], [8, story.polygon_scale_phoenix_bias]] as const) {
      const p = polygonScale(rows, t, fr.obliquity, [0.1, 0.2], bias);
      if (want.obliquity_range === null) {
        expect(p).toEqual({ obliquityRange: null, lastKyr: null, share: null });
        continue;
      }
      expect(p.obliquityRange![0]).toBeCloseTo(want.obliquity_range[0], 2);
      expect(p.obliquityRange![1]).toBeCloseTo(want.obliquity_range[1], 2);
      expect(p.lastKyr).toBe(want.last_kyr);
      expect(p.share).toBeCloseTo(want.share_20myr!, 2);
    }
  });
  it("reads the crack spacing Mellon et al. (2008) give for an ice depth", () => {
    expect(crackSpacing(0.04)).toMatch(/3–6 m/);
    expect(crackSpacing(0.15)).toMatch(/20 m/);
    expect(crackSpacing(0.3)).toMatch(/no cracks/);
    expect(crackSpacing(null)).toMatch(/no stable ice/);
  });
});
