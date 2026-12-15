import { describe, expect, it } from "vitest";
import { findImage, latitudeBins, parseResults, STATUS } from "./data";

const raw = {
  statuses: [...STATUS],
  count: 3,
  columns: {
    id: ["ESP_000001_1000", "ESP_000003_2000", "ESP_000002_2000"],
    lat: [1, 41, 40],
    lon: [10, 20, -160],
    status: [0, 1, 4],
    scale: [0.5, 0.25, 0.25],
    tiles: [0, 7, 12],
    coverage: [0, 0, 50],
    date: ["", "", "2016-01-24"],
    title: ["a", "c", "b"],
    mask: [0, 0, 1],
    comment: ["", "", "Yes"],
  },
};

describe("results", () => {
  it("parses the column table", () => {
    const r = parseResults(raw);
    expect(r.count).toBe(3);
    expect(Array.from(r.status)).toEqual([0, 1, 4]);
    expect(r.lon[2]).toBe(-160);
  });

  it("rejects ragged columns", () => {
    expect(() => parseResults({ ...raw, columns: { ...raw.columns, lat: [1, 2] } })).toThrow();
  });

  it("bins by latitude", () => {
    const bins = latitudeBins(parseResults(raw), 10);
    const b40 = bins.find((b) => b.lat0 === 40)!;
    expect(b40).toEqual({ lat0: 40, searched: 2, flagged: 2, confirmed: 1 });
    expect(bins.find((b) => b.lat0 === 0)!.searched).toBe(1);
  });

  it("finds images by id", () => {
    const r = parseResults(raw);
    expect(findImage(r, "esp_000002_2000")).toBe(2);
    expect(findImage(r, "ESP_000003")).toBe(1);
    expect(findImage(r, "<script>")).toBe(-1);
  });
});
