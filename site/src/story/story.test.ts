import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { REF_SHORT, REFERENCES, VALIDATION } from "./content";
import { bandLabel, latTip, ma, type Story, scale, youngFreshAges } from "./data";

const story = JSON.parse(readFileSync(resolve(__dirname, "../../public/data/story.json"), "utf8")) as Story;
const page = readFileSync(resolve(__dirname, "../pages/StoryPage.tsx"), "utf8");

describe("story helpers", () => {
  it("labels bands by hemisphere", () => {
    expect(bandLabel([36.5, 45.3])).toBe("36.5–45.3°N");
    expect(bandLabel([-44.2, -37.5])).toBe("37.5–44.2°S");
  });
  it("writes kyr ago as Ma", () => {
    expect(ma(-3500)).toBe("3.5 Ma");
    expect(ma(null)).toBe("never");
  });
  it("maps linearly", () => {
    expect(scale(0, 10, 100, 200)(5)).toBe(150);
  });
});

describe("latitude tooltip", () => {
  it("names the bin, the rate and the model", () => {
    const row = { lo: 40, hi: 42.5, n: 812, expected: 141.2, rate: 0.1739, err: 0.0101, swim_ci_1_5: 0.4, ice_table_today_m: null, thaw_share_20myr: 0.3156, thaw_share_5myr: 0.01 };
    expect(latTip(row)).toBe("40.0–42.5°N: 17.4% ± 1.0% of 812 images; model thaws 31.6% of the last 20 Myr; no stable ice in the top metre today");
    expect(latTip({ ...row, lo: -45, hi: -42.5, ice_table_today_m: 0.5 })).toContain("42.5–45.0°S");
    expect(latTip({ ...row, ice_table_today_m: 0.5 })).toContain("ice table at 0.50 m today");
  });
});

describe("story.json", () => {
  it("has the latitude profile, both bands and the timeline", () => {
    expect(story.counts.searched).toBe(58209);
    expect(story.latitude.rows.length).toBe(48);
    expect(story.latitude.observed_band.N[0]).toBeGreaterThan(30);
    expect(story.latitude.observed_band.S[1]).toBeLessThan(-30);
    expect(story.timeline.t_kyr.length).toBe(story.timeline.N.length);
    expect(story.timeline.t_kyr[0]).toBe(-20000);
  });
  it("carries the four young fresh-crater ages of Morgan et al. (2025)", () => {
    expect(youngFreshAges(story.morgan2025_fresh).map((r) => r.age_ma).sort()).toEqual([2.6, 2.9, 3.3, 4.6]);
  });
});

describe("references and validation", () => {
  it("cites only works in the list, and lists only cited works", () => {
    const cited = new Set(
      [...page.matchAll(/<Cite k=(\{\[[^\]]+\]\}|"[A-Za-z0-9]+")/g)].flatMap((m) => [...m[1].matchAll(/"([A-Za-z0-9]+)"/g)].map((q) => q[1])),
    );
    expect(cited.size).toBeGreaterThan(20);
    for (const k of cited) expect(REF_SHORT[k], k).toBeDefined();
    const unused = REFERENCES.filter((r) => !cited.has(r.key)).map((r) => r.key);
    expect(unused).toEqual([]);
  });
  it("gives every component a check, a result and a link", () => {
    for (const v of VALIDATION) {
      expect(v.check.length).toBeGreaterThan(5);
      expect(v.result.length).toBeGreaterThan(5);
      expect(v.where.url).toMatch(/^https:\/\//);
    }
  });
});
