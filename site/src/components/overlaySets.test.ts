import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { OVERLAY_SETS, overlayParam } from "./SiteLayers";

const DATA = resolve(__dirname, "../../public/data");

describe("overlay sets of the image panel", () => {
  for (const [key, set] of Object.entries(OVERLAY_SETS)) {
    it(`${key}: an index whose files exist and whose first parameter is offered`, () => {
      const idx = JSON.parse(readFileSync(`${DATA}/${set.dir}/index.json`, "utf8"));
      expect(idx.sub).toBeGreaterThanOrEqual(1);
      expect(idx.params[set.first]).toBeDefined();
      const ids = Object.keys(idx.images);
      expect(ids.length).toBeGreaterThan(10);
      for (const id of ids) {
        expect(id).toMatch(/^(ESP|PSP)_\d{6}_\d{4}$/);
        // every image shows something, also when it lacks the set's first parameter (CaSSIS filters differ per image)
        expect(idx.params[overlayParam(idx.images[id].files, set.first)]).toBeDefined();
        for (const f of Object.values(idx.images[id].files as Record<string, string>)) expect(existsSync(`${DATA}/${set.dir}/${f}`), f).toBe(true);
      }
    });
  }

  it("falls back to a parameter the image has", () => {
    expect(overlayParam({ PAN: "a.png" }, "COLOUR")).toBe("PAN");
    expect(overlayParam({ BLU: "b.png", COLOUR: "c.png" }, "COLOUR")).toBe("COLOUR");
    expect(overlayParam({}, "COLOUR")).toBe("COLOUR");
  });
});
