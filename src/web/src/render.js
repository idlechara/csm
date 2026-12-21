// Half-resolution preview rendering of a black-subtracted 2x2 Bayer mosaic:
// one RGB pixel per 2x2 cell, camera WB, camera -> sRGB matrix (LibRaw rgb_cam), auto exposure, sRGB gamma.

export function exposureScale(cfa, W, H, cfaIdx, wbMul, white) {
  // 99.5th percentile of the green channel over a sample -> 0.85 (gig frames are dark)
  const vals = [];
  for (let y = 0; y + 1 < H; y += 2 * 5) for (let x = 0; x + 1 < W; x += 2 * 5) {
    let g = 0, n = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) if (cfaIdx[dy * 2 + dx] === 1) { g += cfa[(y + dy) * W + x + dx]; n++; }
    vals.push(g / n / white);
  }
  vals.sort((a, b) => a - b);
  const p = vals[Math.floor(vals.length * 0.995)] || 1e-3;
  return Math.min(Math.max(0.85 / p, 1), 64);
}

function srgb(v) { return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055; }

export function renderHalf(cfa, W, H, cfaIdx, wbMul, rgbCam, white, scale) {
  const w = W >> 1, h = H >> 1;
  const out = new Uint8ClampedArray(w * h * 4);
  const lut = new Uint8ClampedArray(4097);
  for (let i = 0; i <= 4096; i++) lut[i] = Math.round(255 * srgb(i / 4096));
  const m = rgbCam;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0, ng = 0;
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const v = cfa[(2 * y + dy) * W + 2 * x + dx];
        const c = cfaIdx[dy * 2 + dx];
        if (c === 0) r = v; else if (c === 2) b = v; else { g += v; ng++; }
      }
      g /= ng;
      r = r * wbMul[0] / white * scale; g = g * wbMul[1] / white * scale; b = b * wbMul[2] / white * scale;
      const R = m[0][0] * r + m[0][1] * g + m[0][2] * b;
      const G = m[1][0] * r + m[1][1] * g + m[1][2] * b;
      const B = m[2][0] * r + m[2][1] * g + m[2][2] * b;
      const o = (y * w + x) * 4;
      out[o] = lut[Math.min(Math.max(Math.round(R * 4096), 0), 4096)];
      out[o + 1] = lut[Math.min(Math.max(Math.round(G * 4096), 0), 4096)];
      out[o + 2] = lut[Math.min(Math.max(Math.round(B * 4096), 0), 4096)];
      out[o + 3] = 255;
    }
  }
  return { data: out, width: w, height: h };
}

// correction map: dim grey image + |applied correction| in green (full scale = 0.25 stops), half res
export function renderMap(preview, gainMax, W, H) {
  const w = W >> 1, h = H >> 1;
  const out = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    const grey = 0.35 * (preview.data[o] + preview.data[o + 1] + preview.data[o + 2]) / 3;
    const heat = Math.min(gainMax[i] / (0.25 * Math.LN2), 1) * 255;
    out[o] = grey; out[o + 1] = Math.min(grey + heat, 255); out[o + 2] = grey; out[o + 3] = 255;
  }
  return { data: out, width: w, height: h };
}
