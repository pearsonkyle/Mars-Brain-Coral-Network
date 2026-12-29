import { describe, expect, it } from "vitest";
import { boulderCount, formatCount, formatLength } from "./HeavePage";

describe("readouts", () => {
  it("picks a unit that keeps three figures", () => {
    expect(formatLength(12.3)).toBe("12.3 m");
    expect(formatLength(0.059)).toBe("5.90 cm");
    expect(formatLength(0.003)).toBe("3.00 mm");
    expect(formatLength(3.6e-7)).toBe("360 nm");
    expect(formatLength(2.4e-5)).toBe("24.0 µm");
    expect(formatLength(Infinity)).toBe("none");
  });
  it("writes large counts in words", () => {
    expect(formatCount(54777400)).toBe("54.8 million");
    expect(formatCount(524000)).toBe("524 thousand");
    expect(formatCount(950)).toBe("950");
  });
  it("shows boulders only where survey-sized rocks fit the view", () => {
    // 13,000 per km2 on a view of 192 cells of 0.66 m (127 m across) is 209 rocks.
    expect(boulderCount(0.66, 192)).toBe(209);
    // A 6 cm layer makes cells of 6 mm: one rock would be wider than the view.
    expect(boulderCount(0.006, 192)).toBe(0);
    expect(boulderCount(5, 192)).toBe(600);
  });
});
