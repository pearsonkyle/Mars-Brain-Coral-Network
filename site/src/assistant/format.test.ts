// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import { toSafeHtml } from "./format";

describe("assistant answers as HTML", () => {
  it("keeps simple formatting", () => {
    const h = toSafeHtml("**Band** 36.5–45.3°N, see [Story](#/story).\n\n- one\n- two");
    expect(h).toContain("<strong>Band</strong>");
    expect(h).toContain('<a href="#/story"');
    expect(h).toContain("<li>one</li>");
  });
  it("removes scripts, handlers and javascript: links", () => {
    const h = toSafeHtml('<img src=x onerror="alert(1)"><script>alert(2)</script>[x](javascript:alert(3))');
    const d = document.createElement("div");
    d.innerHTML = h;
    expect(d.querySelectorAll("img, script").length).toBe(0);
    for (const el of d.querySelectorAll("*")) for (const at of el.attributes) expect(at.name.startsWith("on")).toBe(false);
    expect([...d.querySelectorAll("a")].some((a) => /javascript/i.test(a.getAttribute("href") ?? ""))).toBe(false);
    // Raw HTML from the model shows as text, never as markup.
    expect(d.textContent).toContain("<script>");
  });
});
