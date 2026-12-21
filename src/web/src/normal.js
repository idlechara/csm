// Normal equations of the comb model for a set of strip items (port of csm.mains.Strips.normal).
// Self-contained so it can run inside a worker pool.
//
// items: array of { off, W: {lag: Float64Array(n-lag)}, D: {lag: Float64Array(n-lag)} }
// A: { 0: Float64Array(n*q), 1: Float64Array(n*q) } basis [T | G] per row offset, q = nt + p
// Returns for each item { M: Float64Array(p*p), b: Float64Array(p) } (trend eliminated).

import { invert } from './numerics.js';

export function normalItems(items, A, n, nt, q, lags, win) {
  const p = q - nt;
  const out = [];
  const MM = new Float64Array(q * q);
  const bb = new Float64Array(q);
  const a = new Float64Array(q);
  for (const it of items) {
    MM.fill(0); bb.fill(0);
    const Ab = A[it.off];
    for (const k of lags) {
      const W = it.W[k], D = it.D[k];
      const m = n - k;
      for (let r = 0; r < m; r++) {
        let w = W[r];
        if (w === 0) continue;
        if (win) w *= win[r];
        if (w === 0) continue;
        const o1 = (r + k) * q, o0 = r * q;
        for (let i = 0; i < q; i++) a[i] = Ab[o1 + i] - Ab[o0 + i];
        const wd = w * D[r];
        for (let i = 0; i < q; i++) {
          const wai = w * a[i];
          bb[i] += wd * a[i];
          const row = i * q;
          for (let j = i; j < q; j++) MM[row + j] += wai * a[j];
        }
      }
    }
    for (let i = 0; i < q; i++) for (let j = 0; j < i; j++) MM[i * q + j] = MM[j * q + i];
    // Schur complement: eliminate the trend block
    const Mtt = new Float64Array(nt * nt);
    for (let i = 0; i < nt; i++) for (let j = 0; j < nt; j++) Mtt[i * nt + j] = MM[i * q + j] + (i === j ? 1e-9 : 0);
    const Ti = invert(Mtt, nt);
    // S = Ti @ [Mtx | bt]  (nt x (p+1))
    const S = new Float64Array(nt * (p + 1));
    for (let i = 0; i < nt; i++) for (let j = 0; j <= p; j++) {
      let s = 0;
      for (let l = 0; l < nt; l++) s += Ti[i * nt + l] * (j < p ? MM[l * q + nt + j] : bb[l]);
      S[i * (p + 1) + j] = s;
    }
    const M = new Float64Array(p * p), b = new Float64Array(p);
    for (let i = 0; i < p; i++) {
      for (let j = 0; j < p; j++) {
        let s = 0; for (let l = 0; l < nt; l++) s += MM[l * q + nt + i] * S[l * (p + 1) + j];
        M[i * p + j] = MM[(nt + i) * q + nt + j] - s;
      }
      let s = 0; for (let l = 0; l < nt; l++) s += MM[l * q + nt + i] * S[l * (p + 1) + p];
      b[i] = bb[nt + i] - s;
    }
    out.push({ M, b });
  }
  return out;
}
