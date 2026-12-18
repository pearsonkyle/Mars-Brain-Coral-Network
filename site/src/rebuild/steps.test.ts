import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseHash } from "../router";
import { STEPS } from "./steps";

const PY = resolve(__dirname, "../../../python/src");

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
      }
    }
  });
});
