import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  assembleReduced, NeedMoreData, packetOrder, parseHeader, planRanges, reducedSize, UnsupportedCodestream,
  type ByteRange,
} from "./codestream";
import { decodeJ2k } from "./decode";

const fixture = (name: string) => new Uint8Array(readFileSync(new URL(`./fixtures/${name}`, import.meta.url)));
const CASES = ["pcrl", "rpcl", "cprl", "lrcp_layers", "pcrl_offset_layers"];

function reduced(buf: Uint8Array, reduce: number, maxGap: number): Uint8Array {
  const layout = parseHeader(buf);
  const packets = packetOrder(layout);
  const ranges = planRanges(packets, layout.levels - reduce, maxGap);
  return assembleReduced(layout, packets, reduce, ranges, ranges.map(([a, b]) => buf.subarray(a, b)));
}

describe("reduced codestream", () => {
  for (const name of CASES) {
    for (const reduce of [1, 2]) {
      it(`${name} r${reduce} is byte-identical to jp2_stream.py`, () => {
        const got = reduced(fixture(`${name}.jp2`), reduce, 64);
        expect(Buffer.from(got).equals(Buffer.from(fixture(`${name}.r${reduce}.j2k`)))).toBe(true);
      });
    }
  }

  it("decodes to the same pixels as the whole file (OpenJPEG WASM)", async () => {
    for (const name of ["pcrl", "pcrl_offset_layers", "rpcl"]) {
      const full = fixture(`${name}.jp2`);
      const layout = parseHeader(full);
      const a = await decodeJ2k(full, 2);
      const b = await decodeJ2k(reduced(full, 2, 0), 2);
      expect([b.width, b.height]).toEqual([a.width, a.height]);
      expect(Buffer.from(b.pixels.buffer).equals(Buffer.from(a.pixels.buffer))).toBe(true);
      if (!layout.x0 && !layout.y0) expect([a.width, a.height]).toEqual(reducedSize(layout, 2));
    }
  });

  it("keeps far fewer bytes than the whole tile", () => {
    const layout = parseHeader(fixture("pcrl.jp2"));
    const packets = packetOrder(layout);
    const full = packets.reduce((a, p) => a + p.length, 0);
    const kept = planRanges(packets, layout.levels - 2).reduce((a, [s, e]) => a + e - s, 0);
    expect(kept).toBeLessThan(full / 4);
  });

  it("merges ranges closer than maxGap", () => {
    const packets = [
      { component: 0, resolution: 0, precinct: 0, layer: 0, offset: 100, length: 10 },
      { component: 0, resolution: 3, precinct: 0, layer: 0, offset: 110, length: 5 },
      { component: 0, resolution: 1, precinct: 0, layer: 0, offset: 115, length: 10 },
      { component: 0, resolution: 1, precinct: 1, layer: 0, offset: 200, length: 10 },
    ];
    expect(planRanges(packets, 1)).toEqual<ByteRange[]>([[100, 110], [115, 125], [200, 210]]);
    expect(planRanges(packets, 1, 5)).toEqual<ByteRange[]>([[100, 125], [200, 210]]);
  });

  it("asks for more header bytes when the buffer is short", () => {
    expect(() => parseHeader(fixture("pcrl.jp2").subarray(0, 120))).toThrow(NeedMoreData);
  });

  it("rejects a codestream without PLT markers", () => {
    const buf = fixture("pcrl.jp2");
    const copy = buf.slice();
    // Turn the PLT marker into an unknown marker segment of the same length.
    const at = Buffer.from(copy).indexOf(Buffer.from([0xff, 0x58]));
    copy[at + 1] = 0x6f;
    expect(() => parseHeader(copy)).toThrow(UnsupportedCodestream);
  });
});
