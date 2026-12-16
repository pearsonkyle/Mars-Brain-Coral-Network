import { describe, expect, it } from "vitest";
import { parseHash } from "./router";

describe("parseHash", () => {
  it("defaults to the map", () => {
    expect(parseHash("").page).toBe("map");
    expect(parseHash("#/nope").page).toBe("map");
  });
  it("reads the page and its id", () => {
    const r = parseHash("#/classify?id=ESP_016287_2205");
    expect(r.page).toBe("classify");
    expect(r.params.get("id")).toBe("ESP_016287_2205");
    expect(parseHash("#/about").page).toBe("about");
    expect(parseHash("#/story").page).toBe("story");
    expect(parseHash("#/heave").page).toBe("heave");
  });
});
