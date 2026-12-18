import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { OVERLAY_SETS } from "./SiteLayers";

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
        for (const f of Object.values(idx.images[id].files as Record<string, string>)) expect(existsSync(`${DATA}/${set.dir}/${f}`), f).toBe(true);
      }
    });
  }
});
