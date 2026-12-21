// Minimal uncompressed DNG writer for a 2x2 Bayer mosaic (16-bit), like csm.output.write_dng.
// meta: { make, model, black, white, cfa: [4 colour indices 0=R 1=G 2=B, raster order],
//         camXyz: 3x3 (XYZ -> camera, LibRaw color.cam_xyz), camMul: [r, g, b, g2],
//         orientation (TIFF 1..8), exif: { exposure, iso, fnumber, focal } optional }

const TYPES = { BYTE: 1, ASCII: 2, SHORT: 3, LONG: 4, RATIONAL: 5, SRATIONAL: 10 };
const SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 10: 8 };

function rat(v, den = 10000) { return [Math.round(v * den), den]; }

export function writeDNG(mosaic, W, H, meta) {
  const entries = [];
  const add = (tag, type, values) => entries.push({ tag, type, values });
  const ascii = (s) => Array.from(new TextEncoder().encode(s + '\0'));
  const wb = meta.camMul;
  const neutral = [wb[1] / wb[0], 1, wb[1] / wb[2]];
  add(254, TYPES.LONG, [0]);
  add(256, TYPES.LONG, [W]);
  add(257, TYPES.LONG, [H]);
  add(258, TYPES.SHORT, [16]);
  add(259, TYPES.SHORT, [1]);
  add(262, TYPES.SHORT, [32803]);
  add(271, TYPES.ASCII, ascii(meta.make || 'Unknown'));
  add(272, TYPES.ASCII, ascii(meta.model || 'Unknown'));
  add(273, TYPES.LONG, [0]);                       // StripOffsets (patched)
  add(274, TYPES.SHORT, [meta.orientation || 1]);
  add(277, TYPES.SHORT, [1]);
  add(278, TYPES.LONG, [H]);
  add(279, TYPES.LONG, [W * H * 2]);
  add(284, TYPES.SHORT, [1]);
  add(305, TYPES.ASCII, ascii('CSM web (mains-locked flicker removal)'));
  add(33421, TYPES.SHORT, [2, 2]);
  add(33422, TYPES.BYTE, meta.cfa);
  add(50706, TYPES.BYTE, [1, 4, 0, 0]);
  add(50707, TYPES.BYTE, [1, 1, 0, 0]);
  add(50708, TYPES.ASCII, ascii(`${meta.make || ''} ${meta.model || ''}`.trim()));
  add(50714, TYPES.LONG, [Math.round(meta.black)]);
  add(50717, TYPES.LONG, [Math.round(meta.white)]);
  const cm = [];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cm.push(...rat(meta.camXyz[i][j]));
  add(50721, TYPES.SRATIONAL, cm);
  add(50728, TYPES.RATIONAL, neutral.flatMap((v) => rat(v, 1000000)));
  add(50778, TYPES.SHORT, [21]);                   // CalibrationIlluminant1 = D65
  entries.sort((a, b) => a.tag - b.tag);

  const count = (e) => (e.type === TYPES.RATIONAL || e.type === TYPES.SRATIONAL) ? e.values.length / 2 : e.values.length;
  const bytes = (e) => count(e) * SIZE[e.type];
  const ifdSize = 2 + entries.length * 12 + 4;
  let extra = 8 + ifdSize;
  const extraOff = new Map();
  for (const e of entries) if (bytes(e) > 4) { extraOff.set(e, extra); extra += bytes(e) + (bytes(e) % 2); }
  const dataOff = extra + (extra % 2);
  const total = dataOff + W * H * 2;
  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  dv.setUint8(0, 0x49); dv.setUint8(1, 0x49); dv.setUint16(2, 42, true); dv.setUint32(4, 8, true);
  entries.find((e) => e.tag === 273).values = [dataOff];
  const writeVals = (off, e) => {
    let o = off;
    for (let i = 0; i < e.values.length; i++) {
      const v = e.values[i];
      switch (e.type) {
        case TYPES.BYTE: case TYPES.ASCII: dv.setUint8(o, v); o += 1; break;
        case TYPES.SHORT: dv.setUint16(o, v, true); o += 2; break;
        case TYPES.LONG: case TYPES.RATIONAL: dv.setUint32(o, v >>> 0, true); o += 4; break;
        case TYPES.SRATIONAL: dv.setInt32(o, v, true); o += 4; break;
      }
    }
  };
  let p = 8;
  dv.setUint16(p, entries.length, true); p += 2;
  for (const e of entries) {
    dv.setUint16(p, e.tag, true); dv.setUint16(p + 2, e.type, true); dv.setUint32(p + 4, count(e), true);
    if (bytes(e) <= 4) writeVals(p + 8, e); else { dv.setUint32(p + 8, extraOff.get(e), true); writeVals(extraOff.get(e), e); }
    p += 12;
  }
  dv.setUint32(p, 0, true);
  const px = new Uint16Array(buf, dataOff, W * H);
  px.set(mosaic);
  return new Uint8Array(buf);
}
