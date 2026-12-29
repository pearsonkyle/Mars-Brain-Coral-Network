import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { type ContrastFile, fmtP, LOCAL_ROWS, separation } from "./contrast";

const file = JSON.parse(readFileSync(new URL("../../public/data/contrast.json", import.meta.url), "utf8")) as ContrastFile;

describe("contrast", () => {
  it("reads the published tests with the rule the script applies", () => {
    for (const rows of Object.values(file.tests)) {
      expect(rows.length).toBeGreaterThan(0);
      for (const r of rows) expect(r.distinguishes).toBe(r.p_holm < file.alpha && r.p_fine_holm < file.alpha);
    }
  });
  it("reads the local tests: a factor sets brain coral apart only if consistent across scenes", () => {
    expect(file.local.rows.length).toBeGreaterThan(0);
    for (const r of file.local.rows) {
      expect(r.below + r.above).toBeLessThanOrEqual(r.scenes);
      expect(r.distinguishes).toBe(r.verdict === "yes");
      if (r.verdict === "yes") expect(r.p_holm).toBeLessThan(file.alpha);
    }
  });
  it("runs the same local test on scenes without brain coral", () => {
    const nul = file.local.null_rows ?? [];
    expect(nul.length).toBe(file.local.rows.length);
  });
  it("words the separation from the AUC symmetrically", () => {
    expect(separation(0.5)).toBe("no difference");
    expect(separation(0.62)).toBe("moderate");
    expect(separation(0.38)).toBe("moderate");
    expect(separation(0.75)).toBe("strong");
  });
  it("never prints a p-value of zero", () => {
    expect(fmtP(1 / 4001, 4000)).toBe("< 0.0005");
    expect(fmtP(0.0312, 4000)).toBe("0.03");
  });
  it("marks unmeasured local factors as open", () => {
    expect(LOCAL_ROWS.find((r) => r.source === "craters")?.distinguishes).toBeNull();
  });
});
