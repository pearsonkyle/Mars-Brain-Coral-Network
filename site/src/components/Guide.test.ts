import { describe, expect, it } from "vitest";
import { GUIDES } from "./Guide";

describe("guides", () => {
  it("has short steps for both pages", () => {
    for (const steps of Object.values(GUIDES)) {
      expect(steps.length).toBeGreaterThanOrEqual(2);
      for (const s of steps) {
        expect(s.title.length).toBeGreaterThan(0);
        expect(s.body.length).toBeLessThan(240);
      }
    }
  });
});
