/**
 * Stream only the low-resolution part of a JPEG 2000 image.
 *
 * TypeScript port of ../../../jp2_stream.py; keep the two in step.
 *
 * HiRISE RDR images are single-tile JPEG 2000 files (often over 1 GB) in PCRL
 * order with PLT markers, which list every packet's length. From the header we
 * know where each packet sits, so we fetch only the packets of the resolutions
 * we decode and write a new codestream in which every other packet is empty.
 * Decoding it at the same reduction gives the same pixels as the whole file.
 */

export const PROGRESSIONS = ["LRCP", "RLCP", "RPCL", "PCRL", "CPRL"] as const;
export type Progression = (typeof PROGRESSIONS)[number];

/** [start, end) in file offsets. */
export type ByteRange = [number, number];
export type Fetcher = (ranges: ByteRange[]) => Promise<Uint8Array[]>;

const SOC = 0xff4f;
const SIZ = 0xff51;
const COD = 0xff52;
const COC = 0xff53;
const TLM = 0xff55;
const PLM = 0xff57;
const PLT = 0xff58;
const RGN = 0xff5e;
const POC = 0xff5f;
const PPM = 0xff60;
const PPT = 0xff61;
const SOT = 0xff90;
const SOD = 0xff93;
const EOC = 0xffd9;

const UNSUPPORTED: Record<number, string> = { [COC]: "COC", [POC]: "POC", [PPM]: "PPM", [PPT]: "PPT", [RGN]: "RGN" };

export class NeedMoreData extends Error {
  constructor(public readonly needed: number) {
    super(`need at least ${needed} bytes of header`);
  }
}

export class UnsupportedCodestream extends Error {}

export interface Packet {
  component: number;
  resolution: number;
  precinct: number;
  layer: number;
  offset: number;
  length: number;
}

export interface CodestreamLayout {
  codestreamOffset: number;
  width: number;
  height: number;
  x0: number;
  y0: number;
  components: number;
  subsampling: [number, number][];
  precision: number[];
  signed: boolean[];
  progression: Progression;
  layers: number;
  levels: number;
  /** (PPx, PPy) per resolution, coarsest first. */
  precincts: [number, number][];
  /** SIZ through the last main-header segment, with TLM and PLM removed. */
  mainHeader: Uint8Array;
  tileDataOffset: number;
  packetLengths: number[];
}

const ceilDiv = (a: number, b: number) => Math.ceil(a / b);

export function reducedSize(layout: CodestreamLayout, reduce: number): [number, number] {
  const s = 2 ** reduce;
  return [ceilDiv(layout.width, s) - ceilDiv(layout.x0, s), ceilDiv(layout.height, s) - ceilDiv(layout.y0, s)];
}

const u16 = (b: Uint8Array, i: number) => (b[i] << 8) | b[i + 1];
const u32 = (b: Uint8Array, i: number) => ((b[i] << 24) >>> 0) + (b[i + 1] << 16) + (b[i + 2] << 8) + b[i + 3];
const fourcc = (b: Uint8Array, i: number) => String.fromCharCode(b[i], b[i + 1], b[i + 2], b[i + 3]);

/** Offset of SOC in a JP2 file or raw codestream. */
export function findCodestream(buf: Uint8Array): number {
  if (buf[0] === 0xff && buf[1] === 0x4f) return 0;
  let pos = 0;
  while (pos + 8 <= buf.length) {
    let length = u32(buf, pos);
    let header = 8;
    if (length === 1) {
      if (pos + 16 > buf.length) break;
      length = u32(buf, pos + 8) * 2 ** 32 + u32(buf, pos + 12);
      header = 16;
    }
    if (fourcc(buf, pos + 4) === "jp2c") return pos + header;
    if (length === 0) break;
    pos += length;
  }
  if (pos + 8 > buf.length) throw new NeedMoreData(pos + 4096);
  throw new Error("no jp2c box");
}

function decodePlt(seg: Uint8Array): number[] {
  const out: number[] = [];
  let value = 0;
  for (let i = 1; i < seg.length; i++) {
    const b = seg[i];
    value = value * 128 + (b & 0x7f);
    if (!(b & 0x80)) {
      out.push(value);
      value = 0;
    }
  }
  if (value) throw new UnsupportedCodestream("PLT packet length continues into another marker");
  return out;
}

/**
 * Parse the main header and the first tile-part header. ``buf`` must start at
 * the start of the file and reach past the first SOD marker.
 */
export function parseHeader(buf: Uint8Array): CodestreamLayout {
  const cs = findCodestream(buf);
  if (u16(buf, cs) !== SOC) throw new Error("SOC marker not found");
  let pos = cs + 2;
  const main: Uint8Array[] = [];
  let siz: Uint8Array | null = null;
  let cod: Uint8Array | null = null;
  let sotSeen = false;
  let sotPos = 0;
  let psot = 0;
  const plt: [number, number[]][] = [];
  let tileData: number;
  for (;;) {
    if (pos + 4 > buf.length) throw new NeedMoreData(Math.max(buf.length * 2, pos + 65536));
    const marker = u16(buf, pos);
    if (marker === SOD) {
      tileData = pos + 2;
      break;
    }
    const end = pos + 2 + u16(buf, pos + 2);
    if (end > buf.length) throw new NeedMoreData(Math.max(buf.length * 2, end + 4096));
    const seg = buf.subarray(pos + 4, end);
    if (marker === SIZ) siz = seg;
    else if (marker === COD) cod = seg;
    else if (marker in UNSUPPORTED) throw new UnsupportedCodestream(`${UNSUPPORTED[marker]} marker is not supported`);
    else if (marker === SOT) {
      if (sotSeen) throw new UnsupportedCodestream("more than one tile-part header");
      sotSeen = true;
      sotPos = pos;
      psot = u32(seg, 2);
      if (u16(seg, 0) !== 0 || seg[7] > 1) throw new UnsupportedCodestream("only single tile, single tile-part images");
    } else if (marker === PLT) plt.push([seg[0], decodePlt(seg)]);
    if (!sotSeen && marker !== TLM && marker !== PLM) main.push(buf.subarray(pos, end));
    pos = end;
  }
  if (!siz || !cod) throw new Error("SIZ or COD marker missing");
  const width = u32(siz, 2);
  const height = u32(siz, 6);
  const x0 = u32(siz, 10);
  const y0 = u32(siz, 14);
  const tw = u32(siz, 18);
  const th = u32(siz, 22);
  const tx0 = u32(siz, 26);
  const ty0 = u32(siz, 30);
  const components = u16(siz, 34);
  if (tw < width - tx0 || th < height - ty0) throw new UnsupportedCodestream("image has more than one tile");
  const scod = cod[0];
  if (scod & 0x06) throw new UnsupportedCodestream("SOP/EPH markers are not supported");
  const levels = cod[5];
  const precincts: [number, number][] = [];
  for (let r = 0; r <= levels; r++) precincts.push(scod & 1 ? [cod[10 + r] & 0x0f, cod[10 + r] >> 4] : [15, 15]);
  if (!plt.length) throw new UnsupportedCodestream("no PLT markers: packet offsets are unknown");
  plt.sort((a, b) => a[0] - b[0]);
  const packetLengths = plt.flatMap(([, l]) => l);
  const total = packetLengths.reduce((a, b) => a + b, 0);
  if (psot && tileData - sotPos + total !== psot) throw new UnsupportedCodestream("PLT lengths do not add up to the tile length");

  const subsampling: [number, number][] = [];
  const precision: number[] = [];
  const signed: boolean[] = [];
  for (let c = 0; c < components; c++) {
    const ssiz = siz[36 + 3 * c];
    precision.push((ssiz & 0x7f) + 1);
    signed.push(Boolean(ssiz & 0x80));
    subsampling.push([siz[37 + 3 * c], siz[38 + 3 * c]]);
  }
  const headerLength = main.reduce((a, m) => a + m.length, 0);
  const mainHeader = new Uint8Array(headerLength);
  let o = 0;
  for (const m of main) {
    mainHeader.set(m, o);
    o += m.length;
  }
  return {
    codestreamOffset: cs,
    width, height, x0, y0, components, subsampling, precision, signed,
    progression: PROGRESSIONS[cod[1]],
    layers: u16(cod, 2),
    levels, precincts, mainHeader,
    tileDataOffset: tileData,
    packetLengths,
  };
}

interface Res { trx0: number; try0: number; trx1: number; try1: number; ppx: number; ppy: number; pw: number; ph: number }

function resolutions(layout: CodestreamLayout, comp: number): Res[] {
  const [dxr, dyr] = layout.subsampling[comp];
  const tcx0 = ceilDiv(layout.x0, dxr), tcy0 = ceilDiv(layout.y0, dyr);
  const tcx1 = ceilDiv(layout.width, dxr), tcy1 = ceilDiv(layout.height, dyr);
  const out: Res[] = [];
  for (let r = 0; r <= layout.levels; r++) {
    const s = 2 ** (layout.levels - r);
    const trx0 = ceilDiv(tcx0, s), try0 = ceilDiv(tcy0, s), trx1 = ceilDiv(tcx1, s), try1 = ceilDiv(tcy1, s);
    const [ppx, ppy] = layout.precincts[r];
    const pw = trx1 > trx0 ? ceilDiv(trx1, 2 ** ppx) - Math.floor(trx0 / 2 ** ppx) : 0;
    const ph = try1 > try0 ? ceilDiv(try1, 2 ** ppy) - Math.floor(try0 / 2 ** ppy) : 0;
    out.push({ trx0, try0, trx1, try1, ppx, ppy, pw, ph });
  }
  return out;
}

type Key = [number, number, number, number]; // component, resolution, precinct, layer

/** RPCL, PCRL and CPRL walk, as in T.800 B.12.1.3-5 and OpenJPEG's pi.c. */
function* positionPackets(layout: CodestreamLayout): Generator<Key> {
  const nl = layout.levels;
  const nc = layout.components;
  const res = Array.from({ length: nc }, (_, c) => resolutions(layout, c));
  let dx = Infinity, dy = Infinity;
  for (let c = 0; c < nc; c++) {
    for (let r = 0; r <= nl; r++) {
      dx = Math.min(dx, layout.subsampling[c][0] * 2 ** (res[c][r].ppx + nl - r));
      dy = Math.min(dy, layout.subsampling[c][1] * 2 ** (res[c][r].ppy + nl - r));
    }
  }
  const { x0, y0, width: x1, height: y1 } = layout;
  const steps = function* (start: number, stop: number, step: number) {
    for (let v = start; v < stop; v += step - (v % step)) yield v;
  };
  const precinctAt = (c: number, r: number, x: number, y: number): number | null => {
    const rr = res[c][r];
    if (!rr.pw || !rr.ph) return null;
    const level = nl - r;
    const [dxr, dyr] = layout.subsampling[c];
    const rpx = rr.ppx + level, rpy = rr.ppy + level;
    if (!(y % (dyr * 2 ** rpy) === 0 || (y === y0 && (rr.try0 * 2 ** level) % 2 ** rpy))) return null;
    if (!(x % (dxr * 2 ** rpx) === 0 || (x === x0 && (rr.trx0 * 2 ** level) % 2 ** rpx))) return null;
    const prci = Math.floor(ceilDiv(x, dxr * 2 ** level) / 2 ** rr.ppx) - Math.floor(rr.trx0 / 2 ** rr.ppx);
    const prcj = Math.floor(ceilDiv(y, dyr * 2 ** level) / 2 ** rr.ppy) - Math.floor(rr.try0 / 2 ** rr.ppy);
    return prci + prcj * rr.pw;
  };
  const emit = function* (c: number, r: number, x: number, y: number): Generator<Key> {
    const p = precinctAt(c, r, x, y);
    if (p !== null) for (let l = 0; l < layout.layers; l++) yield [c, r, p, l];
  };
  switch (layout.progression) {
    case "RPCL":
      for (let r = 0; r <= nl; r++)
        for (const y of steps(y0, y1, dy))
          for (const x of steps(x0, x1, dx))
            for (let c = 0; c < nc; c++) yield* emit(c, r, x, y);
      break;
    case "PCRL":
      for (const y of steps(y0, y1, dy))
        for (const x of steps(x0, x1, dx))
          for (let c = 0; c < nc; c++)
            for (let r = 0; r <= nl; r++) yield* emit(c, r, x, y);
      break;
    case "CPRL":
      for (let c = 0; c < nc; c++)
        for (const y of steps(y0, y1, dy))
          for (const x of steps(x0, x1, dx))
            for (let r = 0; r <= nl; r++) yield* emit(c, r, x, y);
      break;
    default:
      throw new Error(layout.progression);
  }
}

function* rasterPackets(layout: CodestreamLayout): Generator<Key> {
  const nl = layout.levels;
  const res = Array.from({ length: layout.components }, (_, c) => resolutions(layout, c));
  const lrcp = layout.progression === "LRCP";
  const outer = lrcp ? layout.layers : nl + 1;
  const inner = lrcp ? nl + 1 : layout.layers;
  for (let a = 0; a < outer; a++)
    for (let b = 0; b < inner; b++) {
      const [layer, r] = lrcp ? [a, b] : [b, a];
      for (let c = 0; c < layout.components; c++)
        for (let p = 0; p < res[c][r].pw * res[c][r].ph; p++) yield [c, r, p, layer];
    }
}

/** Every packet of the tile in codestream order, with its file offset. */
export function packetOrder(layout: CodestreamLayout): Packet[] {
  const keys = layout.progression === "LRCP" || layout.progression === "RLCP" ? rasterPackets(layout) : positionPackets(layout);
  const lengths = layout.packetLengths;
  const packets: Packet[] = [];
  let offset = layout.tileDataOffset;
  for (const [component, resolution, precinct, layer] of keys) {
    const i = packets.length;
    if (i >= lengths.length) throw new UnsupportedCodestream("more packets than PLT lengths");
    packets.push({ component, resolution, precinct, layer, offset, length: lengths[i] });
    offset += lengths[i];
  }
  if (packets.length !== lengths.length)
    throw new UnsupportedCodestream(`${packets.length} packets expected, PLT lists ${lengths.length}`);
  return packets;
}

/** Byte ranges covering every packet at or below ``maxResolution``; ranges closer than ``maxGap`` merge. */
export function planRanges(packets: Packet[], maxResolution: number, maxGap = 0): ByteRange[] {
  const ranges: ByteRange[] = [];
  for (const p of packets) {
    if (p.resolution > maxResolution || p.length === 0) continue;
    const last = ranges[ranges.length - 1];
    if (last && p.offset - last[1] <= maxGap) last[1] = p.offset + p.length;
    else ranges.push([p.offset, p.offset + p.length]);
  }
  return ranges;
}

/**
 * Assemble a J2K codestream from the fetched ``chunks`` (one per range of
 * ``planRanges(packets, levels - reduce, maxGap)``). Decode it with the same
 * (or a larger) reduction.
 */
export function assembleReduced(
  layout: CodestreamLayout,
  packets: Packet[],
  reduce: number,
  ranges: ByteRange[],
  chunks: Uint8Array[],
): Uint8Array {
  if (chunks.length !== ranges.length) throw new Error("wrong number of chunks");
  ranges.forEach(([a, b], i) => {
    if (chunks[i].length !== b - a) throw new Error(`range ${a}-${b} returned ${chunks[i].length} bytes`);
  });
  const keep = layout.levels - reduce;
  let bodyLength = 0;
  for (const p of packets) if (p.length) bodyLength += p.resolution > keep ? 1 : p.length;
  const tileLength = 12 + 2 + bodyLength; // SOT segment + SOD + body
  const out = new Uint8Array(2 + layout.mainHeader.length + tileLength + 2);
  const view = new DataView(out.buffer);
  let o = 0;
  view.setUint16(o, SOC); o += 2;
  out.set(layout.mainHeader, o); o += layout.mainHeader.length;
  view.setUint16(o, SOT); view.setUint16(o + 2, 10); view.setUint16(o + 4, 0);
  view.setUint32(o + 6, tileLength); out[o + 10] = 0; out[o + 11] = 1; o += 12;
  view.setUint16(o, SOD); o += 2;
  let ri = 0;
  for (const p of packets) {
    if (!p.length) continue;
    if (p.resolution > keep) {
      out[o++] = 0; // empty packet header
      continue;
    }
    while (ranges[ri][1] <= p.offset) ri++;
    const start = p.offset - ranges[ri][0];
    out.set(chunks[ri].subarray(start, start + p.length), o);
    o += p.length;
  }
  view.setUint16(o, EOC);
  return out;
}

export interface ReducedPlan {
  layout: CodestreamLayout;
  packets: Packet[];
  ranges: ByteRange[];
  bytes: number;
}

export function planReduced(layout: CodestreamLayout, reduce: number, maxGap = 16384): ReducedPlan {
  if (reduce < 0 || reduce > layout.levels) throw new Error(`reduce must be between 0 and ${layout.levels}`);
  const packets = packetOrder(layout);
  const ranges = planRanges(packets, layout.levels - reduce, maxGap);
  return { layout, packets, ranges, bytes: ranges.reduce((a, [s, e]) => a + e - s, 0) };
}

export async function buildReducedCodestream(
  layout: CodestreamLayout,
  reduce: number,
  fetch: Fetcher,
  maxGap = 0,
): Promise<Uint8Array> {
  const plan = planReduced(layout, reduce, maxGap);
  const chunks = await fetch(plan.ranges);
  return assembleReduced(layout, plan.packets, reduce, plan.ranges, chunks);
}
