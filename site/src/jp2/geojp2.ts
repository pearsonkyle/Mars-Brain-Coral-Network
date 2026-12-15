/**
 * Read the map scale (metres per pixel) from a JP2 file's GeoJP2 box.
 *
 * GeoJP2 stores a tiny GeoTIFF in a uuid box; its ModelPixelScaleTag (33550)
 * holds the pixel size in map units, which for HiRISE RDRs is metres.
 */

const GEOJP2_UUID = "b14bf8bd083d4b43a5ae8cd7d5a6ce03";
const MODEL_PIXEL_SCALE = 33550;

const hex = (b: Uint8Array) => Array.from(b, (v) => v.toString(16).padStart(2, "0")).join("");

/** Pixel scale (x) from the first GeoJP2 box in ``buf``, or null if there isn't one. */
export function readGeoJp2Scale(buf: Uint8Array): number | null {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 0;
  while (pos + 8 <= buf.length) {
    let length = view.getUint32(pos);
    let header = 8;
    if (length === 1) {
      if (pos + 16 > buf.length) return null;
      length = Number(view.getBigUint64(pos + 8));
      header = 16;
    }
    const type = String.fromCharCode(...buf.subarray(pos + 4, pos + 8));
    if (type === "jp2c" || length === 0) return null;
    if (type === "uuid" && pos + length <= buf.length && hex(buf.subarray(pos + header, pos + header + 16)) === GEOJP2_UUID) {
      return tiffPixelScale(buf.subarray(pos + header + 16, pos + length));
    }
    pos += length;
  }
  return null;
}

function tiffPixelScale(tiff: Uint8Array): number | null {
  if (tiff.length < 8) return null;
  const view = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  const little = tiff[0] === 0x49 && tiff[1] === 0x49;
  if (!little && !(tiff[0] === 0x4d && tiff[1] === 0x4d)) return null;
  const ifd = view.getUint32(4, little);
  if (ifd + 2 > tiff.length) return null;
  const n = view.getUint16(ifd, little);
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + 12 * i;
    if (e + 12 > tiff.length) return null;
    if (view.getUint16(e, little) !== MODEL_PIXEL_SCALE) continue;
    const type = view.getUint16(e + 2, little);
    const count = view.getUint32(e + 4, little);
    const offset = view.getUint32(e + 8, little);
    if (type !== 12 || count < 1 || offset + 8 > tiff.length) return null; // 12 = DOUBLE
    const scale = view.getFloat64(offset, little);
    return Number.isFinite(scale) && scale > 0 ? scale : null;
  }
  return null;
}
