// Port of src/engine/mains.py (stage 0, mains-locked comb) to JavaScript, float64.
// Faithful to the Python defaults (see docs/method.md); options that are off there
// (scaled parent, guided scale, consensus weights, ...) are not ported.
//
// Entry point: mainsPass(planes, white, noiseFloor, cfg, normalFn, progress)
//   planes: 4 Bayer planes in raster order [(0,0),(0,1),(1,0),(1,1)] = R,G1,G2,B for RGGB,
//           each { data: Float32Array(H*W), H, W }, black-subtracted
//   normalFn(items, A, n, nt, q, lags, win) -> Promise<[{M,b}]>  (worker pool or direct)
// Returns { info, gains } where gains are Float32Array(H*W) per plane (natural-log gain) or null.

import {
  linspace, arange, gaussAxis0, gaussAxis1, gauss1d, uniformAxis0, median, trendBasis, harmBasis, invert,
} from './numerics.js';
import { normalItems } from './normal.js';

export const DEFAULTS = {
  mains_period: 645.0,
  mains_min_period: 628.0,
  mains_max_period: 665.0,
  mains_min_cycles: 5.0,
  mains_strips: 24,
  mains_block: 8,
  mains_search_harmonics: 8,
  mains_min_harm_period: 36.0,
  mains_max_harmonics: 16,
  mains_trend: 3.0,
  mains_lags: [1, 3, 9, 27, 81],
  mains_var_win: 161,
  mains_var_floor: 4e-4,
  mains_pool: 1.0,
  mains_floor_pool: 2.0,
  mains_kappa: 1.5,
  mains_irls: 2,
  mains_tile_rows: 1.5,
  mains_tile_kappa: 1.5,
  mains_check: true,
  mains_check_rows: 1.0,
  mains_check_kappa: 1.0,
  mains_check_max: 1.3,
  mains_null_stretch: 1.37,
  mains_min_frame: 30.0,
  mains_min_local: 45.0,
  mains_min_tile: 14.0,
  mains_min_single: 70.0,
  mains_win: 5,
  mains_max_help: 1.002,
  mains_max_gain_stops: 2.5,
};

const COLOUR = [0, 1, 1, 2];          // plane -> colour group (R, G1+G2, B)
const ROWOFF = [0, 0, 1, 1];          // plane -> sensor row offset

// ------------------------------------------------------------------ strips
export class Strips {
  constructor(planes, white, noiseFloor, cfg, trendPeriod) {
    this.cfg = cfg;
    this.lags = cfg.mains_lags.slice();
    const H = planes[0].H, W = planes[0].W;
    this.n = H;
    const tb = trendBasis(H, cfg.mains_trend * trendPeriod / 2);
    this.T = tb.B; this.nt = tb.nb;
    this.S = cfg.mains_strips;
    const block = cfg.mains_block;
    const nb = Math.floor(W / block);
    this.nb = nb;
    const e = linspace(0, nb, this.S + 1);
    this.bedges = Array.from(e, (v) => Math.trunc(v));
    this.centers = new Float64Array(this.S);
    for (let s = 0; s < this.S; s++) this.centers[s] = (this.bedges[s] + this.bedges[s + 1]) / 2 * block;
    this.sidx = new Int32Array(nb);
    for (let s = 0; s < this.S; s++) for (let b = this.bedges[s]; b < this.bedges[s + 1]; b++) this.sidx[b] = s;
    this.rows = [0, 1, 2, 3].map((c) => { const r = new Float64Array(H); for (let i = 0; i < H; i++) r[i] = 2 * i + ROWOFF[c]; return r; });
    this.blocks = planes.map((pl) => {
      const lm = new Float64Array(H * nb), ok = new Uint8Array(H * nb);
      const d = pl.data, Wp = pl.W, wl = white * 0.97;
      for (let r = 0; r < H; r++) {
        for (let b = 0; b < nb; b++) {
          let s = 0, mx = -Infinity;
          const o = r * Wp + b * block;
          for (let j = 0; j < block; j++) { const v = d[o + j]; s += v; if (v > mx) mx = v; }
          const m = s / block;
          ok[r * nb + b] = (mx < wl && m > noiseFloor) ? 1 : 0;
          lm[r * nb + b] = Math.log(Math.max(m, 1e-3));
        }
      }
      return { lm, ok };
    });
    this._G = new Map();
    this.aggregate(null);
  }

  // model: null or (plane, strip) -> Float64Array(n) level band
  aggregate(model) {
    const { n, nb, S, lags, cfg } = this;
    const win = cfg.mains_var_win, vfloor = cfg.mains_var_floor;
    const items = [];
    for (let c = 0; c < 4; c++) {
      const { lm, ok } = this.blocks[c];
      let Bm = null;
      if (model) {
        const bands = []; for (let s = 0; s < S; s++) bands.push(model(c, s));
        Bm = bands;
      }
      const perW = {}, perD = {};
      for (const k of lags) {
        const m = n - k;
        const Dd = new Float64Array(m * nb), Ok = new Float64Array(m * nb), R = new Float64Array(m * nb), R2 = new Float64Array(m * nb);
        for (let r = 0; r < m; r++) {
          for (let b = 0; b < nb; b++) {
            const i = r * nb + b;
            const d = lm[(r + k) * nb + b] - lm[r * nb + b];
            Dd[i] = d;
            const o = ok[(r + k) * nb + b] && ok[r * nb + b] ? 1 : 0;
            Ok[i] = o;
            let res = d;
            if (Bm) { const band = Bm[this.sidx[b]]; res = d - (band[r + k] - band[r]); }
            res = o ? res : 0;
            R[i] = res; R2[i] = res * res;
          }
        }
        const cnt = uniformAxis0(Ok, m, nb, win);
        const mu = uniformAxis0(R, m, nb, win);
        const s2 = uniformAxis0(R2, m, nb, win);
        const Ws = new Float64Array(m * S), DWs = new Float64Array(m * S);
        for (let r = 0; r < m; r++) {
          for (let b = 0; b < nb; b++) {
            const i = r * nb + b;
            if (!Ok[i]) continue;
            const c1 = cnt[i] + 1e-9;
            const mm = mu[i] / c1;
            const v = Math.max(s2[i] / c1 - mm * mm, vfloor);
            const z = Math.abs(R[i] - mm) / Math.sqrt(v);
            const w = (1 / v) * (z <= 2.5 ? 1 : 2.5 / Math.max(z, 1e-9));
            const s = this.sidx[b];
            Ws[r * S + s] += w;
            DWs[r * S + s] += w * Dd[i];
          }
        }
        for (let i = 0; i < m * S; i++) DWs[i] = DWs[i] / Math.max(Ws[i], 1e-12);
        perW[k] = Ws; perD[k] = DWs;
      }
      const k0 = lags[0], m0 = n - k0;
      for (let s = 0; s < S; s++) {
        let tot = 0; for (let r = 0; r < m0; r++) tot += perW[k0][r * S + s];
        if (tot / m0 <= 0) continue;
        const it = { c, s, off: ROWOFF[c], W: {}, D: {} };
        for (const k of lags) {
          const m = n - k, W = new Float64Array(m), D = new Float64Array(m);
          for (let r = 0; r < m; r++) { W[r] = perW[k][r * S + s]; D[r] = perD[k][r * S + s]; }
          it.W[k] = W; it.D[k] = D;
        }
        items.push(it);
      }
    }
    this.items = items;
    this.K = items.length;
  }

  gbasis(off, period, mults) {
    const key = `${off}|${period}|${mults.join(',')}`;
    if (!this._G.has(key)) {
      if (this._G.size > 16) this._G.delete(this._G.keys().next().value);
      this._G.set(key, harmBasis(this.rows[off === 0 ? 0 : 2], period, mults));
    }
    return this._G.get(key);
  }

  // basis [T | G] per offset, q = nt + 2 len(mults)
  basis(period, mults) {
    const { n, nt } = this;
    const p = 2 * mults.length, q = nt + p;
    const A = {};
    for (const off of [0, 1]) {
      const G = this.gbasis(off, period, mults);
      const a = new Float64Array(n * q);
      for (let r = 0; r < n; r++) {
        for (let j = 0; j < nt; j++) a[r * q + j] = this.T[r * nt + j];
        for (let j = 0; j < p; j++) a[r * q + nt + j] = G[r * p + j];
      }
      A[off] = a;
    }
    return { A, q, p };
  }
}

async function normal(st, period, mults, win, normalFn) {
  const { A, q } = st.basis(period, mults);
  const fn = normalFn || (async (...a) => normalItems(...a));
  return fn(st.items, A, st.n, st.nt, q, st.lags, win || null);
}

// ------------------------------------------------------------------ small linear algebra
function solveSym(M, b, p) {
  const Mi = Float64Array.from(M);
  for (let i = 0; i < p; i++) Mi[i * p + i] += 1e-9;
  const inv = invert(Mi, p);
  const x = new Float64Array(p);
  for (let i = 0; i < p; i++) { let s = 0; for (let j = 0; j < p; j++) s += inv[i * p + j] * b[j]; x[i] = s; }
  return { x, inv };
}

// _floor(half, vt) for one row (H values each)
function floorRow(half, vt) {
  const H = half.length, fl = new Float64Array(H);
  const lh = half.map((v) => Math.log(Math.max(v, 1e-30)));
  for (let h = 1; h < H; h++) fl[h] = Math.exp(0.5 * (lh[h - 1] + lh[h]));
  if (H >= 2) {
    const slope = Math.min(Math.max((lh[0] - lh[1]) / Math.log(2.5 / 1.5), 0), 4);
    fl[0] = Math.exp(lh[0] + slope * Math.log(1.5));
  } else fl[0] = half[0];
  for (let h = 0; h < H; h++) fl[h] = Math.max(fl[h], vt[h]);
  return fl;
}

// coefficient vector (2*(2H)) for mults 1, 1.5, ..., H+0.5: split integer / half powers
function powers(coef, H) {
  const integer = new Float64Array(H), half = new Float64Array(H);
  for (let j = 0; j < 2 * H; j++) {
    const pw = 0.5 * (coef[2 * j] ** 2 + coef[2 * j + 1] ** 2);
    if (j % 2 === 0) integer[j / 2] = pw; else half[(j - 1) / 2] = pw;
  }
  return { integer, half };
}
function varPairs(inv, P, H) {   // 0.5 * (var cos + var sin) per line, integer lines only
  const vt = new Float64Array(H);
  for (let h = 0; h < H; h++) { const j = 2 * h; vt[h] = 0.5 * (inv[(2 * j) * P + 2 * j] + inv[(2 * j + 1) * P + 2 * j + 1]); }
  return vt;
}

function groupStrips(st, M, b, g, P) {
  // sum G1+G2 equations strip by strip; returns { sg, Mg[], bg[], members{strip: [k]} }
  const map = new Map();
  st.items.forEach((it, k) => {
    if (COLOUR[it.c] !== g) return;
    if (!map.has(it.s)) map.set(it.s, []);
    map.get(it.s).push(k);
  });
  const sg = Array.from(map.keys()).sort((x, y) => x - y);
  const Mg = [], bg = [];
  for (const s of sg) {
    const m = new Float64Array(P * P), v = new Float64Array(P);
    for (const k of map.get(s)) { for (let i = 0; i < P * P; i++) m[i] += M[k][i]; for (let i = 0; i < P; i++) v[i] += b[k][i]; }
    Mg.push(m); bg.push(v);
  }
  return { sg, Mg, bg, map };
}

function pool(Mg, bg, sg, sigma, P) {
  if (sigma <= 0) return { Mp: Mg, bp: bg };
  const Mp = [], bp = [];
  for (let i = 0; i < sg.length; i++) {
    const m = new Float64Array(P * P), v = new Float64Array(P);
    for (let j = 0; j < sg.length; j++) {
      const w = Math.exp(-0.5 * ((sg[j] - sg[i]) / sigma) ** 2);
      const Mj = Mg[j], bj = bg[j];
      for (let t = 0; t < P * P; t++) m[t] += w * Mj[t];
      for (let t = 0; t < P; t++) v[t] += w * bj[t];
    }
    Mp.push(m); bp.push(v);
  }
  return { Mp, bp };
}

// ------------------------------------------------------------------ estimate (hierarchical)
async function estimate(st, P0, H, cfg, normalFn) {
  const mults = []; for (let i = 2; i < 2 * H + 2; i++) mults.push(i / 2);   // 1, 1.5, ..., H + 0.5
  const P = 2 * mults.length;
  const res = await normal(st, P0, mults, null, normalFn);
  const M = res.map((r) => r.M), b = res.map((r) => r.b);
  const kap = cfg.mains_kappa;
  const Ci = st.items.map(() => new Float64Array(2 * H));          // integer comb (cos, sin) per item
  const Iall = [], Fall = [], IG = [], FG = [];
  for (let g = 0; g < 3; g++) {
    const { sg, Mg, bg, map } = groupStrips(st, M, b, g, P);
    if (!sg.length) continue;
    // frame waveform
    const MG = new Float64Array(P * P), bG = new Float64Array(P);
    for (let i = 0; i < sg.length; i++) { for (let t = 0; t < P * P; t++) MG[t] += Mg[i][t]; for (let t = 0; t < P; t++) bG[t] += bg[i][t]; }
    const fr = solveSym(MG, bG, P);
    const pG = powers(fr.x, H);
    const vG = varPairs(fr.inv, P, H);
    const fG = floorRow(pG.half, vG);
    const iG = pG.integer;
    const shG = iG.map((v, h) => Math.min(Math.max(1 - kap * fG[h] / Math.max(v, 1e-30), 0), 1));
    // strip estimates (pooled over neighbours)
    const { Mp, bp } = pool(Mg, bg, sg, cfg.mains_pool, P);
    const nS = sg.length;
    const Cl = [], vt = [], iD = [], fDraw = [], plI = [], Fl = [];
    for (let i = 0; i < nS; i++) {
      const s = solveSym(Mp[i], bp[i], P);
      Cl.push(s.x);
      const v = varPairs(s.inv, P, H); vt.push(v);
      const D = new Float64Array(2 * (2 * H));
      for (let t = 0; t < D.length; t++) D[t] = s.x[t] - fr.x[t];
      const pD = powers(D, H);
      iD.push(pD.integer);
      fDraw.push(floorRow(pD.half, v));
      const pl = powers(s.x, H);
      plI.push(pl.integer);
      Fl.push(floorRow(pl.half, v));
    }
    // smooth fD across strips (sorted order) sigma = floor_pool
    const fDflat = new Float64Array(nS * H);
    for (let i = 0; i < nS; i++) for (let h = 0; h < H; h++) fDflat[i * H + h] = fDraw[i][h];
    const fD = gaussAxis0(fDflat, nS, H, cfg.mains_floor_pool);
    for (let i = 0; i < nS; i++) {
      const cs = new Float64Array(2 * H);
      for (let h = 0; h < H; h++) {
        const shD = Math.min(Math.max(1 - kap * fD[i * H + h] / Math.max(iD[i][h], 1e-30), 0), 1);
        for (let q = 0; q < 2; q++) {
          const jf = 2 * (2 * h) + q;                 // integer line h in the joint vector
          const dev = Cl[i][jf] - fr.x[jf];
          cs[2 * h + q] = fr.x[jf] * shG[h] + dev * shD;
        }
      }
      for (const k of map.get(sg[i])) Ci[k] = cs;
    }
    Iall.push(plI); Fall.push(Fl); IG.push(iG); FG.push(fG);
  }
  // evidence statistics
  const nl = Math.min(4, H);
  let loc = 0, locLow = 0;
  for (let gi = 0; gi < Iall.length; gi++) {
    const Ig = Iall[gi], Fg = Fall[gi];
    const w = Math.min(cfg.mains_win, Ig.length);
    if (w < 1) continue;
    const r = Ig.map((v, i) => sum(v) / sum(Fg[i]));
    const rl = Ig.map((v, i) => sum(v.subarray(0, nl)) / sum(Fg[i].subarray(0, nl)));
    for (let i = 0; i + w <= r.length; i++) {
      let a = 0, c = 0; for (let j = 0; j < w; j++) { a += r[i + j]; c += rl[i + j]; }
      loc = Math.max(loc, a / w); locLow = Math.max(locLow, c / w);
    }
  }
  let It = 0, Ft = 0; const perH = new Float64Array(H), perHF = new Float64Array(H);
  let sumI = new Float64Array(H), sumF = new Float64Array(H);
  for (let gi = 0; gi < Iall.length; gi++) for (let i = 0; i < Iall[gi].length; i++) for (let h = 0; h < H; h++) {
    sumI[h] += Iall[gi][i][h]; sumF[h] += Fall[gi][i][h];
  }
  for (let h = 0; h < H; h++) { It += sumI[h]; Ft += sumF[h]; perH[h] = sumI[h] / sumF[h]; }
  let IGt = 0, FGt = 0, IGl = 0, FGl = 0;
  for (let h = 0; h < H; h++) {
    let a = 0, c = 0; for (let gi = 0; gi < IG.length; gi++) { a += IG[gi][h]; c += FG[gi][h]; }
    perHF[h] = a / c; IGt += a; FGt += c; if (h < nl) { IGl += a; FGl += c; }
  }
  const key = new Map(); st.items.forEach((it, k) => key.set(`${it.c},${it.s}`, k));
  return { Ci, ratio: It / Ft, ratio_frame: IGt / FGt, ratio_local: loc, ratio_local_low: locLow,
    ratio_frame_low: IGl / FGl, per_h: perH, per_h_frame: perHF, key };
}

function sum(a) { let s = 0; for (const v of a) s += v; return s; }

function modelFn(st, P0, H, est) {
  const hm = []; for (let h = 1; h <= H; h++) hm.push(h);
  return (c, s) => {
    const k = est.key.get(`${c},${s}`);
    const out = new Float64Array(st.n);
    if (k === undefined) return out;
    const G = st.gbasis(ROWOFF[c], P0, hm), p = 2 * H, C = est.Ci[k];
    for (let r = 0; r < st.n; r++) { let v = 0; for (let j = 0; j < p; j++) v += G[r * p + j] * C[j]; out[r] = v; }
    return out;
  };
}

// ------------------------------------------------------------------ tiles
async function tileRefine(st, P0, H, Ci, cfg, normalFn) {
  const n = st.n, sig = cfg.mains_tile_rows * P0 / 2;
  const centres = Array.from(arange(sig * 0.5, n, sig));
  const wins = centres.map((cy) => { const w = new Float64Array(n); for (let y = 0; y < n; y++) w[y] = Math.exp(-0.5 * ((y - cy) / sig) ** 2); return w; });
  const mults = []; for (let i = 2; i < 2 * H + 2; i++) mults.push(i / 2);
  const P = 2 * mults.length;
  const out = centres.map(() => st.items.map(() => new Float64Array(2 * H)));
  let best = 0;
  const nl = Math.min(4, H);
  for (let t = 0; t < wins.length; t++) {
    const res = await normal(st, P0, mults, wins[t], normalFn);
    const M = res.map((r) => r.M), b = res.map((r) => r.b);
    for (let g = 0; g < 3; g++) {
      const { sg, Mg, bg, map } = groupStrips(st, M, b, g, P);
      if (!sg.length) continue;
      const { Mp, bp } = pool(Mg, bg, sg, cfg.mains_pool, P);
      const nS = sg.length;
      const flRaw = new Float64Array(nS * H);
      const sols = [];
      for (let i = 0; i < nS; i++) {
        const s = solveSym(Mp[i], bp[i], P); sols.push(s);
        const v = varPairs(s.inv, P, H);
        const f = floorRow(powers(s.x, H).half, v);
        for (let h = 0; h < H; h++) flRaw[i * H + h] = f[h];
      }
      const fl = gaussAxis0(flRaw, nS, H, cfg.mains_floor_pool);
      const Ir = new Float64Array(nS), Fr = new Float64Array(nS);
      for (let i = 0; i < nS; i++) {
        const pI = powers(sols[i].x, H).integer;
        for (let h = 0; h < nl; h++) { Ir[i] += pI[h]; Fr[i] += fl[i * H + h]; }
      }
      const wdw = Math.min(cfg.mains_win, nS);
      for (let i = 0; i + wdw <= nS; i++) {
        let a = 0, c = 0; for (let j = 0; j < wdw; j++) { a += Ir[i + j]; c += Fr[i + j]; }
        best = Math.max(best, a / c);
      }
      for (let i = 0; i < nS; i++) {
        const k0 = map.get(sg[i])[0];
        const Cs = Ci[k0];
        const Ct = new Float64Array(2 * H);
        for (let h = 0; h < H; h++) {
          const jf = 4 * h;
          const d0 = sols[i].x[jf] - Cs[2 * h], d1 = sols[i].x[jf + 1] - Cs[2 * h + 1];
          const dp = 0.5 * (d0 * d0 + d1 * d1);
          const sh = Math.min(Math.max(1 - cfg.mains_tile_kappa * fl[i * H + h] / Math.max(dp, 1e-30), 0), 1);
          Ct[2 * h] = Cs[2 * h] + d0 * sh; Ct[2 * h + 1] = Cs[2 * h + 1] + d1 * sh;
        }
        for (const k of map.get(sg[i])) out[t][k] = Ct;
      }
    }
  }
  return { centres, wins, Ct: out, best };
}

// ------------------------------------------------------------------ fit check
async function fitCheck(st, P0, H, coefAt, cfg, normalFn) {
  const n = st.n, half = cfg.mains_check_rows * P0 / 2;
  const centres = Array.from(arange(0, n + 1e-9, half));
  const wins = centres.map((cy) => { const w = new Float64Array(n); for (let y = 0; y < n; y++) { const d = Math.abs(y - cy) / half; w[y] = d < 1 ? Math.cos(0.5 * Math.PI * d) ** 2 : 0; } return w; });
  const hm = []; for (let h = 1; h <= H; h++) hm.push(h);
  const p = 2 * H;
  const keys = [];
  const keyOf = st.items.map((it) => `${COLOUR[it.c]},${it.s}`);
  for (const kk of keyOf) if (!keys.includes(kk)) keys.push(kk);
  keys.sort((a, b) => { const [ga, sa] = a.split(',').map(Number), [gb, sb] = b.split(',').map(Number); return ga - gb || sa - sb; });
  const nT = centres.length, nQ = keys.length;
  const L = new Float64Array(nT * nQ), L0 = new Float64Array(nT * nQ);
  for (let t = 0; t < nT; t++) {
    const C = st.items.map((_, k) => coefAt(k, centres[t]));
    for (let j = 0; j < 2; j++) {
      const per = j === 0 ? P0 : P0 * cfg.mains_null_stretch;
      const res = await normal(st, per, hm, wins[t], normalFn);
      const num = new Float64Array(nQ), den = new Float64Array(nQ);
      res.forEach((r, k) => {
        const c = C[k];
        let nn = 0, dd = 0;
        for (let a = 0; a < p; a++) { nn += c[a] * r.b[a]; let s = 0; for (let bq = 0; bq < p; bq++) s += r.M[a * p + bq] * c[bq]; dd += c[a] * s; }
        const q = keys.indexOf(keyOf[k]);
        num[q] += nn; den[q] += dd;
      });
      for (let q = 0; q < nQ; q++) {
        if (j === 0) L[t * nQ + q] = den[q] > 0 ? num[q] / den[q] : 1.0;
        else L0[t * nQ + q] = den[q] > 0 ? num[q] / den[q] : 0.0;
      }
    }
  }
  const v = new Float64Array(nT * nQ);
  for (let g = 0; g < 3; g++) {
    const qs = keys.map((k, i) => [k, i]).filter(([k]) => Number(k.split(',')[0]) === g).map(([, i]) => i);
    if (!qs.length) continue;
    const sub = new Float64Array(nT * qs.length);
    for (let t = 0; t < nT; t++) qs.forEach((q, j) => { sub[t * qs.length + j] = L0[t * nQ + q] ** 2; });
    const sm = gaussAxis1(gaussAxis0(sub, nT, qs.length, 1.0), nT, qs.length, 2.0);
    for (let t = 0; t < nT; t++) qs.forEach((q, j) => { v[t * nQ + q] = sm[t * qs.length + j]; });
  }
  const lam = new Float64Array(nT * nQ);
  for (let i = 0; i < nT * nQ; i++) {
    let dev = L[i] - 1;
    dev *= Math.min(Math.max(1 - cfg.mains_check_kappa * v[i] / Math.max(dev * dev, 1e-12), 0), 1);
    lam[i] = Math.min(Math.max(1 + dev, 0), cfg.mains_check_max);
  }
  const lamItem = centres.map((_, t) => st.items.map((_, k) => lam[t * nQ + keys.indexOf(keyOf[k])]));
  return { centres, wins, lam: lamItem };
}

// ------------------------------------------------------------------ period search (single-harmonic path)
async function searchPeriod(st, cfg, normalFn) {
  const Hs = cfg.mains_search_harmonics;
  const scoreFrame = async (P, H) => {
    const mults = []; for (let i = 2; i < 2 * H + 2; i++) mults.push(i / 2);
    const Pp = 2 * mults.length;
    const res = await normal(st, P, mults, null, normalFn);
    let tot = 0;
    for (let g = 0; g < 3; g++) {
      const Ms = new Float64Array(Pp * Pp), bs = new Float64Array(Pp);
      let any = false;
      st.items.forEach((it, k) => { if (COLOUR[it.c] !== g) return; any = true; for (let i = 0; i < Pp * Pp; i++) Ms[i] += res[k].M[i]; for (let i = 0; i < Pp; i++) bs[i] += res[k].b[i]; });
      if (!any) continue;
      const s = solveSym(Ms, bs, Pp);
      const pw = powers(s.x, H), vv = varPairs(s.inv, Pp, H);
      const F = floorRow(pw.half, vv);
      for (let h = 0; h < H; h++) tot += Math.log1p(Math.max(pw.integer[h] / F[h] - 1, 0));
    }
    return tot;
  };
  const step = cfg.mains_search_step || 4.0;
  const grid = Array.from(arange(cfg.mains_min_period, cfg.mains_max_period + 1e-9, step));
  const argmax = async (ps, H) => { let bi = 0, bv = -Infinity; for (let i = 0; i < ps.length; i++) { const v = await scoreFrame(ps[i], H); if (v > bv) { bv = v; bi = i; } } return ps[bi]; };
  let P = await argmax(grid, Hs);
  P = await argmax(Array.from(arange(P - 4, P + 4.01, 1.0)), Hs);
  P = await argmax(Array.from(arange(P - 1, P + 1.01, 0.25)), Hs);
  return P;
}

// ------------------------------------------------------------------ help test (wide strips)
function rowLogGradient(plane, Wp, H, white, nf, c0, c1, gain, block = 16) {
  let w = c1 - c0, nb = Math.floor(w / block);
  if (nb < 4) { block = 1; nb = w; }
  const d = new Float64Array(H - 1), wgt = new Float64Array(H - 1);
  const lmPrev = new Float64Array(nb), lmCur = new Float64Array(nb);
  const vPrev = new Uint8Array(nb), vCur = new Uint8Array(nb);
  const vals = new Float64Array(nb);
  const blockRow = (r, lm, v) => {
    for (let b = 0; b < nb; b++) {
      let s = 0, bad = false;
      for (let j = 0; j < block; j++) {
        const x = c0 + b * block + j;
        let val = plane[r * Wp + x];
        if (gain) val = val * Math.exp(-gain[r * Wp + x]);
        val = Math.fround(val);
        if (val >= 0.97 * white) bad = true;
        s += val;
      }
      const m = Math.fround(s / block);
      v[b] = (m > nf && !bad) ? 1 : 0;
      lm[b] = Math.log(Math.max(m, 1e-3));
    }
  };
  blockRow(0, lmPrev, vPrev);
  const minBlocks = Math.max(4, Math.floor(0.1 * nb));
  const bad = new Uint8Array(H - 1);
  for (let r = 1; r < H; r++) {
    blockRow(r, lmCur, vCur);
    let cnt = 0;
    for (let b = 0; b < nb; b++) if (vCur[b] && vPrev[b]) vals[cnt++] = lmCur[b] - lmPrev[b];
    const med = cnt ? median(vals.subarray(0, cnt)) : NaN;
    d[r - 1] = med; wgt[r - 1] = cnt;
    if (cnt < minBlocks || !isFinite(med)) { bad[r - 1] = 1; wgt[r - 1] = 0; }
    lmPrev.set(lmCur); vPrev.set(vCur);
  }
  // interpolate bad rows
  const good = []; for (let i = 0; i < H - 1; i++) if (!bad[i]) good.push(i);
  if (!good.length) return { d: new Float64Array(H - 1), w: wgt };
  for (let i = 0; i < H - 1; i++) {
    if (!bad[i]) continue;
    let j = 0; while (j < good.length && good[j] < i) j++;
    if (j === 0) d[i] = d[good[0]];
    else if (j === good.length) d[i] = d[good[good.length - 1]];
    else { const a = good[j - 1], b2 = good[j]; d[i] = d[a] + (d[b2] - d[a]) * (i - a) / (b2 - a); }
  }
  return { d, w: wgt };
}

function wideHelp(planes, gains, white, nStrips = 8) {
  const W = planes[1].W, H = planes[1].H;
  const edges = Array.from(linspace(0, W, nStrips + 1), (v) => Math.trunc(v));
  const out = [];
  for (let s = 0; s < nStrips; s++) {
    let num = 0, den = 0;
    for (const c of [1, 2]) {
      const p = planes[c].data;
      const a = rowLogGradient(p, W, H, white, 8.0, edges[s], edges[s + 1], null);
      const bq = rowLogGradient(p, W, H, white * 4, 8.0, edges[s], edges[s + 1], gains[c]);
      const d0 = [], d1 = [];
      for (let i = 0; i < H - 1; i++) if (a.w[i] > 0 && bq.w[i] > 0) { d0.push(a.d[i]); d1.push(bq.d[i]); }
      if (d0.length < 50) continue;
      const m0 = median(d0), m1 = median(d1);
      den += median(d0.map((v) => Math.abs(v - m0)));
      num += median(d1.map((v) => Math.abs(v - m1)));
    }
    if (den > 0) out.push(num / den);
  }
  return out.length ? median(out) : 1.0;
}

// ------------------------------------------------------------------ main
export async function mainsPass(planes, white, noiseFloor, userCfg = {}, normalFn = null, progress = () => {}) {
  const cfg = { ...DEFAULTS, ...userCfg };
  const info = { period: 0, ratio: 0, accepted: false, harmonics: 0, help: 1, reason: '' };
  const H0 = planes[0].H;
  if (2 * (H0 - 1) < cfg.mains_min_cycles * cfg.mains_max_period) { info.reason = 'image too small for the flicker model (needs a full-resolution electronic-shutter frame, at least 5 flicker periods tall)'; return { info, gains: null }; }
  progress('blocks', 0.05);
  const st = new Strips(planes, white, noiseFloor, cfg, 0.5 * (cfg.mains_min_period + cfg.mains_max_period));
  if (st.K < 6) { info.reason = 'too few usable strips'; return { info, gains: null }; }
  let fixed = cfg.mains_period;
  let P0 = fixed ? fixed : await searchPeriod(st, cfg, normalFn);
  let H = Math.floor(Math.min(cfg.mains_max_harmonics, Math.floor(P0 / cfg.mains_min_harm_period)));
  progress('estimate', 0.15);
  let est = await estimate(st, P0, H, cfg, normalFn);
  for (let it = 0; it < cfg.mains_irls; it++) {
    progress(`reweight ${it + 1}`, 0.25 + 0.15 * it);
    st.aggregate(modelFn(st, P0, H, est));
    if (it === 0 && !fixed) { P0 = await searchPeriod(st, cfg, normalFn); H = Math.floor(Math.min(cfg.mains_max_harmonics, Math.floor(P0 / cfg.mains_min_harm_period))); }
    est = await estimate(st, P0, H, cfg, normalFn);
  }
  let Ci = est.Ci;
  Object.assign(info, { period: P0, ratio: est.ratio, harmonics: H, ratio_frame: est.ratio_frame, ratio_local: est.ratio_local,
    ratio_local_low: est.ratio_local_low, ratio_frame_low: est.ratio_frame_low, per_harmonic_ratio_frame: Array.from(est.per_h_frame) });
  const highArr = Array.from(est.per_h_frame).slice(4);
  info.max_frame_high = highArr.length ? Math.max(...highArr) : 0;
  progress('tiles', 0.55);
  let tiles = cfg.mains_tile_rows > 0 ? await tileRefine(st, P0, H, Ci, cfg, normalFn) : null;
  info.ratio_tile_low = tiles ? tiles.best : 0;
  if (!(est.ratio_frame_low >= cfg.mains_min_frame || est.ratio_local_low >= cfg.mains_min_local
      || info.max_frame_high >= cfg.mains_min_single || info.ratio_tile_low >= cfg.mains_min_tile)) {
    info.reason = 'comb not above the scene floor'; return { info, gains: null };
  }
  if (!fixed && Math.min(P0 - cfg.mains_min_period, cfg.mains_max_period - P0) < 3) {
    info.reason = 'period at the edge of the search range'; return { info, gains: null };
  }
  if (fixed && est.ratio_frame_low < cfg.mains_min_frame && est.ratio_local_low < cfg.mains_min_local && info.max_frame_high >= cfg.mains_min_single) {
    progress('refine period', 0.6);
    const sub = { ...cfg, mains_min_period: P0 * 0.993, mains_max_period: P0 * 1.007, mains_search_step: 0.5, mains_search_harmonics: H };
    P0 = await searchPeriod(st, sub, normalFn);
    est = await estimate(st, P0, H, cfg, normalFn);
    st.aggregate(modelFn(st, P0, H, est));
    est = await estimate(st, P0, H, cfg, normalFn);
    Ci = est.Ci;
    info.period = P0; info.refined = true;
    info.max_frame_high = Math.max(...Array.from(est.per_h_frame).slice(4));
    if (tiles) tiles = await tileRefine(st, P0, H, Ci, cfg, normalFn);
  }
  const hm = []; for (let h = 1; h <= H; h++) hm.push(h);
  let check = null;
  if (cfg.mains_check) {
    progress('fit check', 0.7);
    let coefAt;
    if (!tiles) coefAt = (k) => Ci[k];
    else {
      const { centres, wins, Ct } = tiles;
      const n = st.n;
      const wsum = new Float64Array(n); wins.forEach((w) => { for (let y = 0; y < n; y++) wsum[y] += w[y]; });
      coefAt = (k, yc) => {
        const y = Math.min(Math.max(Math.trunc(yc), 0), n - 1);
        const out = new Float64Array(2 * H);
        for (let t = 0; t < centres.length; t++) { const w = wins[t][y] / Math.max(wsum[y], 1e-12); for (let j = 0; j < 2 * H; j++) out[j] += w * Ct[t][k][j]; }
        return out;
      };
    }
    check = await fitCheck(st, P0, H, coefAt, cfg, normalFn);
  }
  progress('gain maps', 0.85);
  // gain maps
  const gains = [];
  const n = st.n;
  for (let c = 0; c < 4; c++) {
    const { W } = planes[c];
    const ks = []; st.items.forEach((it, k) => { if (it.c === c) ks.push(k); });
    if (!ks.length) { gains.push(new Float32Array(n * W)); continue; }
    const G = harmBasis(st.rows[c], P0, hm), p = 2 * H;
    const prof = new Float64Array(n * ks.length);
    let wn = null, wcn = null;
    if (tiles) {
      const wsum = new Float64Array(n); tiles.wins.forEach((w) => { for (let y = 0; y < n; y++) wsum[y] += w[y]; });
      wn = tiles.wins.map((w) => w.map((v, y) => v / Math.max(wsum[y], 1e-12)));
    }
    if (check) {
      const wsum = new Float64Array(n); check.wins.forEach((w) => { for (let y = 0; y < n; y++) wsum[y] += w[y]; });
      wcn = check.wins.map((w) => w.map((v, y) => v / Math.max(wsum[y], 1e-12)));
    }
    ks.forEach((k, j) => {
      for (let y = 0; y < n; y++) {
        let v = 0;
        if (!tiles) { for (let a = 0; a < p; a++) v += G[y * p + a] * Ci[k][a]; }
        else {
          for (let t = 0; t < tiles.centres.length; t++) {
            const w = wn[t][y]; if (w === 0) continue;
            let s = 0; const C = tiles.Ct[t][k]; for (let a = 0; a < p; a++) s += G[y * p + a] * C[a];
            v += w * s;
          }
        }
        if (check) { let l = 0; for (let t = 0; t < check.centres.length; t++) l += wcn[t][y] * check.lam[t][k]; v *= l; }
        prof[y * ks.length + j] = v;
      }
    });
    for (let j = 0; j < ks.length; j++) { let m = 0; for (let y = 0; y < n; y++) m += prof[y * ks.length + j]; m /= n; for (let y = 0; y < n; y++) prof[y * ks.length + j] -= m; }
    const cx = ks.map((k) => st.centers[st.items[k].s]);
    const g = new Float32Array(n * W);
    const J = new Int32Array(W), Tt = new Float32Array(W);
    for (let x = 0; x < W; x++) {
      let idx = 0; while (idx < cx.length && cx[idx] < x) idx++;            // searchsorted left
      let j = Math.min(Math.max(idx - 1, 0), Math.max(cx.length - 2, 0));
      J[x] = j;
      Tt[x] = cx.length === 1 ? 0 : Math.min(Math.max((x - cx[j]) / (cx[j + 1] - cx[j]), 0), 1);
    }
    const nk = ks.length;
    for (let y = 0; y < n; y++) {
      const row = y * nk;
      for (let x = 0; x < W; x++) {
        const j = J[x], t = Tt[x];
        g[y * W + x] = nk === 1 ? prof[row] : Math.fround(Math.fround(prof[row + j]) * Math.fround(1 - t) + Math.fround(prof[row + j + 1]) * Math.fround(t));
      }
    }
    gains.push(g);
  }
  let amp = 0;
  for (const g of gains) { let mn = Infinity, mx = -Infinity; for (const v of g) { if (v < mn) mn = v; if (v > mx) mx = v; } amp = Math.max(amp, mx - mn); }
  info.peak_amp_stops = amp / Math.LN2;
  progress('help test', 0.92);
  const help = wideHelp(planes, gains, white);
  info.help = help;
  info.accepted = help <= cfg.mains_max_help;
  if (!info.accepted) { info.reason = 'correction does not flatten the wide strips'; return { info, gains: null }; }
  info.reason = 'mains flicker';
  const lim = cfg.mains_max_gain_stops * Math.LN2 / 2;
  for (const g of gains) for (let i = 0; i < g.length; i++) g[i] = Math.min(Math.max(g[i], -lim), lim);
  progress('done', 1);
  return { info, gains };
}

// ------------------------------------------------------------------ correction (csm.pipeline.shoulder_gain + correct_raw)
export function correctPlane(p, g, W, H, white, knee = 0.6, win = 401) {
  // gmax = running max of g over `win` rows (mode nearest), >= 0
  const size = Math.min(win, H), h = Math.floor(size / 2), h2 = size - 1 - h;
  const out = new Float32Array(p.length);
  const gmax = new Float32Array(p.length);
  for (let x = 0; x < W; x++) {
    // sliding max via deque
    const dq = new Int32Array(H + size); let head = 0, tail = 0; let next = -h;
    const val = (r) => g[Math.min(Math.max(r, 0), H - 1) * W + x];
    for (let r = 0; r < H; r++) {
      while (next <= r + h2) { const v = val(next); while (tail > head && val(dq[tail - 1]) <= v) tail--; dq[tail++] = next; next++; }
      while (dq[head] < r - h) head++;
      gmax[r * W + x] = Math.max(val(dq[head]), 0);
    }
  }
  for (let i = 0; i < p.length; i++) {
    const w = Math.min(Math.max((p[i] - knee * white) / ((0.97 - knee) * white), 0), 1);
    const ge = g[i] - w * gmax[i];
    out[i] = Math.min(p[i] * Math.exp(-ge), white);
  }
  return out;
}

export function noiseFloorRaw(cfa, H, W) {
  const s = [];
  for (let r = 0; r < H; r += 7) for (let c = 0; c < W; c += 7) s.push(cfa[r * W + c]);
  const sorted = Float64Array.from(s).sort();
  const pos = (sorted.length - 1) * 0.05, lo = Math.floor(pos), hi = Math.ceil(pos);
  const p5 = sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  const low = s.filter((v) => v <= p5);
  const m = median(low);
  const sigma = 1.4826 * median(low.map((v) => Math.abs(v - m))) + 1.0;
  return Math.max(8.0, 6 * sigma);
}
