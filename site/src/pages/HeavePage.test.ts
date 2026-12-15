import { describe, expect, it } from "vitest";
import { formatCount, formatLength } from "./HeavePage";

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
});
