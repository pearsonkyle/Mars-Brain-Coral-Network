import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { readGeoJp2Scale } from "./geojp2";

const fixture = (name: string) => new Uint8Array(readFileSync(new URL(`./fixtures/${name}`, import.meta.url)));

describe("readGeoJp2Scale", () => {
  it("reads 0.25 m from a HiRISE RDR header (ESP_016287_2205)", () => {
    expect(readGeoJp2Scale(fixture("hirise_boxes.bin"))).toBe(0.25);
  });

  it("returns null when there is no GeoJP2 box", () => {
    expect(readGeoJp2Scale(fixture("pcrl.jp2"))).toBeNull();
    expect(readGeoJp2Scale(new Uint8Array([0xff, 0x4f, 0xff, 0x51]))).toBeNull();
  });

  it("returns null for a truncated header", () => {
    expect(readGeoJp2Scale(fixture("hirise_boxes.bin").subarray(0, 200))).toBeNull();
  });
});
