import { describe, expect, it } from "vitest";
import type { Results } from "../map/data";
import { cleanLabeler, isSetName, type LabelSet, labelsToCsv, parseLabelsCsv, rng, setItems, stratifiedSample, summarise, wilson, zoneOf } from "./sample";

function fake(n: number): Results {
  const lat = new Float32Array(n);
  const coverage = new Float32Array(n);
  const status = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    lat[i] = -70 + (140 * i) / n;
    coverage[i] = [0, 0.1, 1, 3][i % 4];
    status[i] = i % 7 === 0 ? 4 : i % 4 === 0 ? 0 : 1;
  }
  const s = (f: (i: number) => string) => Array.from({ length: n }, (_, i) => f(i));
  return {
    count: n, id: s((i) => `ESP_${String(i).padStart(6, "0")}_2200`), lat, lon: new Float32Array(n), status,
    scale: s(() => "") as unknown as null[], tiles: new Int32Array(n), coverage, date: s(() => ""), title: s(() => ""),
    mask: new Uint8Array(n), comment: s(() => ""),
  };
}

describe("label sampling", () => {
  it("puts latitudes in zones", () => {
    expect(zoneOf(40)).toBe("N30-50");
    expect(zoneOf(-30)).toBe("S30-50");
    expect(zoneOf(29.9)).toBe("below30");
    expect(zoneOf(-55)).toBe("above50");
  });
  it("is reproducible from its seed", () => {
    const a = rng(7);
    const b = rng(7);
    expect([a(), a(), a()]).toEqual([b(), b(), b()]);
    expect(a()).toBeGreaterThanOrEqual(0);
  });
  it("draws unvetted images per zone and tier, and unflagged images in the band for recall", () => {
    const r = fake(4000);
    const s = stratifiedSample(r, 5, 1);
    expect(new Set(s.map((x) => x.i)).size).toBe(s.length);
    for (const x of s) {
      expect(r.status[x.i]).toBeLessThan(2);
      if (x.stratum === "recall") {
        expect(Math.abs(r.lat[x.i])).toBeGreaterThanOrEqual(30);
        expect(r.coverage[x.i]).toBeLessThan(0.05);
      } else expect(x.stratum).toMatch(/^(N30-50|S30-50|below30|above50)\/(strong|moderate|weak)$/);
    }
    const counts = new Map<string, number>();
    for (const x of s) counts.set(x.stratum, (counts.get(x.stratum) ?? 0) + 1);
    expect(Math.max(...counts.values())).toBeLessThanOrEqual(5);
    expect(counts.get("recall")).toBe(5);
    // Strata take turns, so stopping early still covers every one of them.
    expect(new Set(s.slice(0, counts.size).map((x) => x.stratum)).size).toBe(counts.size);
    expect(stratifiedSample(r, 5, 1)).toEqual(s);
  });
  it("writes and reads CSV, refusing bad rows", () => {
    const rows = [{ id: "ESP_016287_2205", label: "yes" as const, stratum: "N30-50/strong", labeler: "kp", date: "2026-12-16" }];
    const csv = labelsToCsv(rows);
    expect(csv.split("\n")[0]).toBe("id,label,stratum,labeler,date");
    expect(parseLabelsCsv(csv)).toEqual(rows);
    expect(() => parseLabelsCsv("id,label,stratum,labeler,date\nESP_016287_2205,perhaps,x,y,z")).toThrow(/label/);
    expect(() => parseLabelsCsv("id,label,stratum,labeler,date\n=cmd,yes,x,y,z")).toThrow(/id/);
  });
  it("cleans the labeller's name", () => {
    expect(cleanLabeler('  Kyle, "P" <b>')).toBe("Kyle P b");
    expect(cleanLabeler("x".repeat(80)).length).toBe(40);
  });
  it("gives the Wilson interval and precision per stratum", () => {
    // Textbook 95% Wilson interval for 8 of 10: 0.490 to 0.943.
    const [lo, hi] = wilson(8, 10, 1.96);
    expect(lo).toBeCloseTo(0.4902, 3);
    expect(hi).toBeCloseTo(0.9433, 3);
    const s = summarise([
      { id: "a", label: "yes", stratum: "N30-50/weak", labeler: "", date: "" },
      { id: "b", label: "maybe", stratum: "N30-50/weak", labeler: "", date: "" },
      { id: "c", label: "skip", stratum: "N30-50/weak", labeler: "", date: "" },
    ]);
    expect(s[0]).toMatchObject({ stratum: "N30-50/weak", n: 2, value: 0.75 });
  });
});

describe("setItems", () => {
  const r = { count: 3, id: ["ESP_000001_1300", "ESP_000002_1300", "ESP_000003_1300"] } as unknown as Results;
  it("keeps the set's order and strata and drops images the results lack", () => {
    const s: LabelSet = {
      name: "south-thermal", title: "t", description: "d",
      items: [{ id: "ESP_000003_1300", stratum: "a" }, { id: "ESP_999999_1300", stratum: "b" }, { id: "ESP_000001_1300", stratum: "c" }],
    };
    expect(setItems(r, s)).toEqual([{ i: 2, id: "ESP_000003_1300", stratum: "a" }, { i: 0, id: "ESP_000001_1300", stratum: "c" }]);
  });
  it("rejects a malformed set", () => {
    expect(() => setItems(r, { name: "x", title: "t", description: "d", items: [{ id: "<script>", stratum: "a" }] })).toThrow();
    expect(() => setItems(r, { name: "x" } as unknown as LabelSet)).toThrow();
  });
  it("accepts only plain set names", () => {
    expect(isSetName("south-thermal")).toBe(true);
    expect(isSetName("../results")).toBe(false);
    expect(isSetName("")).toBe(false);
  });
});
