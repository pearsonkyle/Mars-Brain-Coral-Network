import { describe, expect, it } from "vitest";
import { hrefFor, parseHash } from "./router";

describe("parseHash", () => {
  it("opens on Explore", () => {
    expect(parseHash("").page).toBe("explore");
    expect(parseHash("#/nope").page).toBe("explore");
  });
  it("reads the page, its tab and the image id", () => {
    const r = parseHash("#/analyze/classify?id=ESP_016287_2205");
    expect([r.page, r.tab]).toEqual(["analyze", "classify"]);
    expect(r.params.get("id")).toBe("ESP_016287_2205");
    expect(parseHash("#/methods/validation").tab).toBe("validation");
    expect(parseHash("#/methods/nope").tab).toBe("methods");
    expect(parseHash("#/analyze/estimate").tab).toBe("estimate");
    expect(parseHash("#/story").page).toBe("story");
  });
  it("keeps the old links working", () => {
    expect(parseHash("#/map?id=ESP_1").page).toBe("explore");
    expect(parseHash("#/map?id=ESP_1").params.get("id")).toBe("ESP_1");
    expect([parseHash("#/classify").page, parseHash("#/classify").tab]).toEqual(["analyze", "classify"]);
    expect(parseHash("#/heave").tab).toBe("heave");
    expect([parseHash("#/about").page, parseHash("#/about").tab]).toEqual(["methods", "methods"]);
  });
  it("writes links that it reads back", () => {
    expect(hrefFor("analyze", "label")).toBe("#/analyze/label");
    expect(parseHash(hrefFor("methods", "cite")).tab).toBe("cite");
    expect(hrefFor("explore", "", "id=ESP_1")).toBe("#/explore?id=ESP_1");
  });
  it("opens Analyze on the walkthrough, and knows the new tabs", () => {
    expect(parseHash("#/analyze").tab).toBe("rebuild");
    expect(parseHash("#/analyze/time").tab).toBe("time");
    expect(parseHash("#/analyze/nope").tab).toBe("rebuild");
  });
});
