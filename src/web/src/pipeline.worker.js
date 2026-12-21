// Pipeline worker: decoded mosaic -> mains stage (worker pool) -> corrected mosaic, previews, DNG.
import { mainsPass, correctPlane, noiseFloorRaw } from './mains.js';
import { GramPool } from './pool.js';
import { renderHalf, renderMap, exposureScale } from './render.js';
import { writeDNG } from './dng.js';

let pool = null;

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.type !== 'run') return;
  const post = (stage, frac) => self.postMessage({ type: 'progress', stage, frac });
  try {
    const t0 = performance.now();
    const { raw, rawW, top, left, W, H, black, white, cfaIdx, wbMul, rgbCam, camXyz, camMul, make, model, orientation, cfg, nWorkers } = m;
    if (!pool) pool = new GramPool(nWorkers);
    post('preparing mosaic', 0.02);
    const whiteBs = white - black;
    const cfa = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      const ro = (y + top) * rawW + left;
      for (let x = 0; x < W; x++) { const v = raw[ro + x] - black; cfa[y * W + x] = v > 0 ? v : 0; }
    }
    const nf = noiseFloorRaw(cfa, H, W);
    const pw = W >> 1, ph = H >> 1;
    const planes = [];
    for (const [i, j] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
      const d = new Float32Array(pw * ph);
      for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) d[y * pw + x] = cfa[(2 * y + i) * W + 2 * x + j];
      planes.push({ data: d, H: ph, W: pw });
    }
    const { info, gains } = await mainsPass(planes, whiteBs, nf, cfg || {}, pool.normalFn(), (s, f) => post(s, 0.05 + 0.85 * f));
    info.noise_floor = nf;
    // corrected mosaic
    post('correcting', 0.92);
    const corr = new Float32Array(W * H);
    corr.set(cfa);
    const gainMax = new Float32Array(pw * ph);
    if (gains) {
      [[0, 0], [0, 1], [1, 0], [1, 1]].forEach(([i, j], c) => {
        const out = correctPlane(planes[c].data, gains[c], pw, ph, whiteBs);
        for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) {
          corr[(2 * y + i) * W + 2 * x + j] = out[y * pw + x];
          const a = Math.abs(gains[c][y * pw + x]); if (a > gainMax[y * pw + x]) gainMax[y * pw + x] = a;
        }
      });
    }
    post('rendering previews', 0.95);
    const scale = exposureScale(cfa, W, H, cfaIdx, wbMul, whiteBs);
    const before = renderHalf(cfa, W, H, cfaIdx, wbMul, rgbCam, whiteBs, scale);
    const after = renderHalf(corr, W, H, cfaIdx, wbMul, rgbCam, whiteBs, scale);
    const map = renderMap(before, gainMax, W, H);
    post('writing DNG', 0.97);
    const mos = new Uint16Array(W * H);
    for (let i = 0; i < W * H; i++) mos[i] = Math.min(Math.round(corr[i] + black), white);
    const dng = writeDNG(mos, W, H, { make, model, black, white, cfa: cfaIdx, camXyz, camMul, orientation });
    info.seconds = (performance.now() - t0) / 1000;
    self.postMessage({ type: 'done', info, before, after, map, dng }, [before.data.buffer, after.data.buffer, map.data.buffer, dng.buffer]);
  } catch (e) {
    self.postMessage({ type: 'error', error: String(e && e.stack || e) });
  }
};
