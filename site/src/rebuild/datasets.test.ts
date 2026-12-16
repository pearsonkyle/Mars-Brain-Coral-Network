import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { DATASETS } from "./datasets";

const PY = resolve(__dirname, "../../../python");

describe("dataset guides", () => {
  it("have unique ids, a source, steps, pitfalls and a check", () => {
    expect(new Set(DATASETS.map((d) => d.id)).size).toBe(DATASETS.length);
    for (const d of DATASETS) {
      expect(d.source.url).toMatch(/^https:\/\//);
      expect(d.steps.length).toBeGreaterThan(1);
      expect(d.pitfalls.length).toBeGreaterThan(0);
      expect(d.check.length).toBeGreaterThan(20);
      for (const c of d.code) expect(c.url).toMatch(/^https:\/\/github\.com\//);
    }
  });
  it("import only names the Python kit has", async () => {
    const { readFileSync } = await import("node:fs");
    for (const d of DATASETS) {
      for (const m of (d.python ?? "").matchAll(/from (brainterrain(?:\.\w+)*) import ([\w, ]+)/g)) {
        const base = `${PY}/src/${m[1].replace(/\./g, "/")}`;
        for (const name of m[2].split(",").map((s) => s.trim())) {
          if (existsSync(`${base}/${name}.py`)) continue; // a submodule
          const file = existsSync(`${base}.py`) ? `${base}.py` : `${base}/__init__.py`;
          expect(existsSync(file), m[0]).toBe(true);
          const src = readFileSync(file, "utf8");
          expect(new RegExp(`^(def|class) ${name}\\b|^${name} =`, "m").test(src), `${m[1]}.${name}`).toBe(true);
        }
      }
    }
  });
  it("show figures that exist under site/public", () => {
    for (const d of DATASETS) for (const f of d.figures ?? []) {
      expect(existsSync(resolve(__dirname, "../../public", f.src)), f.src).toBe(true);
      expect(f.alt.length).toBeGreaterThan(20);
    }
  });
  it("name example scripts that exist", () => {
    for (const d of DATASETS) if (d.example) expect(existsSync(`${PY}/examples/${d.example}`), d.example).toBe(true);
  });
});
