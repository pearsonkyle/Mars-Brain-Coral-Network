import { describe, expect, it } from "vitest";
import { parseLabel, parseObservationId, redJp2Path, reduceForScale, resolveImageUrl } from "./hirise";

describe("hirise", () => {
  it("parses observation ids", () => {
    expect(parseObservationId("esp_016287_2205")).toBe("ESP_016287_2205");
    expect(parseObservationId("https://www.uahirise.org/ESP_016287_2205")).toBe("ESP_016287_2205");
    expect(parseObservationId("PSP_001410_2210_RED")).toBe("PSP_001410_2210");
    expect(parseObservationId("ESP_16287_2205")).toBeNull();
    expect(parseObservationId("<img src=x>")).toBeNull();
  });

  it("builds PDS paths", () => {
    expect(redJp2Path("ESP_016287_2205")).toBe(
      "/PDS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.JP2",
    );
    expect(redJp2Path("PSP_001410_2210")).toBe(
      "/PDS/RDR/PSP/ORB_001400_001499/PSP_001410_2210/PSP_001410_2210_RED.JP2",
    );
  });

  it("routes HiRISE URLs through the proxy", () => {
    const pds = "https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.JP2";
    expect(resolveImageUrl(pds)).toBe(`/hirise-pds${new URL(pds).pathname}`);
    expect(resolveImageUrl("ESP_016287_2205", "/p")).toBe(`/p${redJp2Path("ESP_016287_2205")}`);
    expect(resolveImageUrl("https://www.uahirise.org/ESP_016287_2205")).toContain("ESP_016287_2205_RED.JP2");
    expect(resolveImageUrl("https://example.com/a.jp2")).toBe("https://example.com/a.jp2");
    expect(resolveImageUrl("javascript:alert(1)")).toBeNull();
    expect(resolveImageUrl("https://example.com/page.html")).toBeNull();
  });

  it("reads label fields", () => {
    const lbl = `
    RATIONALE_DESC = "Brain terrain in
      Protonilus Mensae"
    MAXIMUM_LATITUDE = 40.2 <DEG>
    MINIMUM_LATITUDE = 40.0 <DEG>
    EASTERNMOST_LONGITUDE = 50.5 <DEG>
    WESTERNMOST_LONGITUDE = 50.1 <DEG>
    MAP_SCALE = 0.25 <METERS/PIXEL>`;
    const info = parseLabel(lbl);
    expect(info.mapScale).toBe(0.25);
    expect(info.latitude).toBeCloseTo(40.1);
    expect(info.longitude).toBeCloseTo(50.3);
    expect(info.title).toBe("Brain terrain in Protonilus Mensae");
  });

  it("picks the reduction for ~1 m/px", () => {
    expect(reduceForScale(0.25)).toBe(2);
    expect(reduceForScale(0.5)).toBe(1);
    expect(reduceForScale(1)).toBe(0);
    expect(() => reduceForScale(0)).toThrow();
  });
});

describe("pdsPaths", () => {
  it("links the JP2, label and browse products", async () => {
    const { pdsPaths } = await import("./hirise");
    const p = pdsPaths("ESP_016287_2205");
    expect(p.jp2).toBe("https://hirise-pds.lpl.arizona.edu/PDS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.JP2");
    expect(p.lbl).toMatch(/_RED\.LBL$/);
    expect(p.thumb).toBe("https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.thumb.jpg");
    expect(p.page).toBe("https://www.uahirise.org/ESP_016287_2205");
    expect(p.nomap).toBe("https://hirise-pds.lpl.arizona.edu/PDS/EXTRAS/RDR/ESP/ORB_016200_016299/ESP_016287_2205/ESP_016287_2205_RED.NOMAP.browse.jpg");
  });
});
