import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseHash } from "../router";
import { STEPS } from "./steps";

const PY = resolve(__dirname, "../../../python/src");
const ROOT = resolve(__dirname, "../../..");

describe("rebuild walkthrough", () => {
  it("has unique steps, each with a check and its code", () => {
    expect(new Set(STEPS.map((s) => s.id)).size).toBe(STEPS.length);
    for (const s of STEPS) {
      expect(s.check.length).toBeGreaterThan(20);
      expect(s.code.url).toMatch(/^https:\/\/github\.com\//);
    }
  });
  it("links only to pages the site has", () => {
    for (const s of STEPS) {
      if (!s.browser?.href.startsWith("#")) continue;
      const r = parseHash(s.browser.href);
      expect(`#/${r.page}${r.tab ? `/${r.tab}` : ""}`).toBe(s.browser.href);
    }
  });
  it("imports only modules the Python kit has", () => {
    for (const s of STEPS) {
      for (const m of (s.python ?? "").matchAll(/from (brainterrain(?:\.\w+)*) import (\w+)/g)) {
        const path = m[1].replace(/\./g, "/");
        expect(existsSync(`${PY}/${path}.py`) || existsSync(`${PY}/${path}/__init__.py`) || existsSync(`${PY}/${path}/${m[2]}.py`), m[0]).toBe(true);
        const file = `${PY}/${path}.py`;
        if (existsSync(file)) expect(readFileSync(file, "utf8"), m[0]).toMatch(new RegExp(`^(def|class) ${m[2]}\\b|^${m[2]} =`, "m"));
      }
    }
  });
  it("names only scripts this repository has, for steps run here", () => {
    for (const s of STEPS) {
      if (!s.code.url.startsWith("https://github.com/pearsonkyle/Mars-Brain-Coral-Network")) continue;
      for (const m of s.reproduce.matchAll(/python (?:-m pytest )?((?:story|cellsize|site\/scripts|python\/examples|tests)\/[\w./]+\.py)/g)) {
        expect(existsSync(`${ROOT}/${m[1]}`), m[1]).toBe(true);
      }
    }
  });
  it("covers every analysis the story builds on", () => {
    const ids = STEPS.map((s) => s.id);
    for (const id of ["thermal", "composition", "cracks", "rocks", "heave", "ages", "apart"]) expect(ids).toContain(id);
  });
});
