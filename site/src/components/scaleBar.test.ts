import { describe, expect, it } from "vitest";
import { chooseScaleBar } from "./scaleBar";

describe("chooseScaleBar", () => {
  it("shows 100 m when zoomed in", () => {
    expect(chooseScaleBar(1)).toEqual({ metres: 100, px: 100, label: "100 m" });
  });
  it("steps up when 100 m would be too short", () => {
    expect(chooseScaleBar(4)?.label).toBe("200 m");
    expect(chooseScaleBar(16)?.label).toBe("1 km");
  });
  it("returns null without a valid scale", () => {
    expect(chooseScaleBar(0)).toBeNull();
    expect(chooseScaleBar(NaN)).toBeNull();
    expect(chooseScaleBar(1e6)).toBeNull();
  });
});
