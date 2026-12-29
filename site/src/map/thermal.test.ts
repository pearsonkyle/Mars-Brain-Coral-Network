import { describe, expect, it } from "vitest";
import type { Results } from "./data";
import { contrastTint, CONTRAST_LIMIT } from "./thermal";
import { diverging } from "./layers";

const results = { id: ["ESP_1", "ESP_2", "ESP_3"] } as unknown as Results;
const c = { id: ["ESP_2", "ESP_9", "ESP_3", "ESP_1"], lat: [40, 40, -40, 40], lon: [0, 0, 0, 0], group: ["confirmed", "confirmed", "candidate strong", "rejected"], rel: [-0.05, -0.1, 0.2, Number.NaN], diff: [0, 0, 0, 0] };

describe("contrastTint", () => {
  it("maps ids to result rows, keeps shown groups, colours by contrast", () => {
    const t = contrastTint(results, c, (g) => g !== "rejected");
    expect(t.index).toEqual([1, 2]); // ESP_9 not in results; ESP_1 hidden (and NaN)
    expect(t.color[0]).toBe(`rgb(${diverging(-0.05, CONTRAST_LIMIT).join(",")})`);
    expect(t.color[1]).toBe(`rgb(${diverging(1, 1).join(",")})`); // saturated warm
  });
});

import { logScale } from "../apart/ThermalChecks";

describe("logScale", () => {
  it("places values on a log axis and clips", () => {
    expect(logScale(100, 100, 1000, 0, 30)).toBe(0);
    expect(logScale(1000, 100, 1000, 0, 30)).toBeCloseTo(30);
    expect(logScale(Math.sqrt(1e5), 100, 1000, 0, 30)).toBeCloseTo(15);
    expect(logScale(5, 100, 1000, 0, 30)).toBe(0);
  });
});
