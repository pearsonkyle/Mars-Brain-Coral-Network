import { describe, expect, it } from "vitest";
import { latLabel, lonLabel } from "./labels";

describe("graticule labels", () => {
  it("writes latitude with a hemisphere", () => {
    expect(latLabel(30)).toBe("30°N");
    expect(latLabel(-60)).toBe("60°S");
    expect(latLabel(0)).toBe("0°");
  });
  it("writes longitude as 0–360°E, the HiRISE convention", () => {
    expect(lonLabel(-60)).toBe("300°E");
    expect(lonLabel(30)).toBe("30°E");
    expect(lonLabel(-180)).toBe("180°E");
  });
});
