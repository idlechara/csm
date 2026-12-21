// Small numeric helpers replicating the numpy / scipy conventions used by src/engine/mains.py.
// All arrays are Float64Array unless stated; 2-D arrays are row-major { data, rows, cols }.

export function linspace(a, b, n) {
  const out = new Float64Array(n);
  if (n === 1) { out[0] = a; return out; }
  for (let i = 0; i < n; i++) out[i] = a + (b - a) * i / (n - 1);
  return out;
}

export function arange(a, b, step) {
  // numpy.arange(a, b, step) for positive step (b exclusive)
  const n = Math.max(0, Math.ceil((b - a) / step));
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = a + i * step;
  return out;
}

// scipy.ndimage Gaussian kernel: radius = int(truncate * sigma + 0.5), truncate = 4
export function gaussKernel(sigma) {
  const r = Math.floor(4.0 * sigma + 0.5);
  const k = new Float64Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i * i) / (sigma * sigma)); k[i + r] = v; s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  return { k, r };
}

// gaussian_filter1d(x, sigma, mode='nearest') on a strided 1-D view of `src` written to `dst`
export function gauss1dStrided(src, dst, n, offset, stride, sigma) {
  if (sigma <= 0) { for (let i = 0; i < n; i++) dst[offset + i * stride] = src[offset + i * stride]; return; }
  const { k, r } = gaussKernel(sigma);
  const tmp = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = -r; j <= r; j++) {
      let idx = i + j;
      if (idx < 0) idx = 0; else if (idx >= n) idx = n - 1;
      s += k[j + r] * src[offset + idx * stride];
    }
    tmp[i] = s;
  }
  for (let i = 0; i < n; i++) dst[offset + i * stride] = tmp[i];
}

export function gauss1d(x, sigma) {
  const out = new Float64Array(x.length);
  gauss1dStrided(x, out, x.length, 0, 1, sigma);
  return out;
}

// gaussian_filter1d along axis 0 (rows) of a rows x cols array, in place copy
export function gaussAxis0(a, rows, cols, sigma) {
  const out = new Float64Array(a.length);
  for (let c = 0; c < cols; c++) gauss1dStrided(a, out, rows, c, cols, sigma);
  return out;
}

export function gaussAxis1(a, rows, cols, sigma) {
  const out = new Float64Array(a.length);
  for (let r = 0; r < rows; r++) gauss1dStrided(a, out, cols, r * cols, 1, sigma);
  return out;
}

// uniform_filter1d(x, size, axis=0, mode='nearest') for a rows x cols array (size odd -> centred)
export function uniformAxis0(a, rows, cols, size) {
  const out = new Float64Array(a.length);
  const h = Math.floor(size / 2);          // scipy: origin 0, window [i - size//2, i + (size-1)//2]
  const h2 = size - 1 - h;
  const pref = new Float64Array(rows + 1);
  for (let c = 0; c < cols; c++) {
    pref[0] = 0;
    for (let r = 0; r < rows; r++) pref[r + 1] = pref[r] + a[r * cols + c];
    const first = a[c], last = a[(rows - 1) * cols + c];
    for (let r = 0; r < rows; r++) {
      const lo = r - h, hi = r + h2;      // inclusive
      let s = 0;
      const lo2 = Math.max(lo, 0), hi2 = Math.min(hi, rows - 1);
      s = pref[hi2 + 1] - pref[lo2];
      if (lo < 0) s += (-lo) * first;
      if (hi > rows - 1) s += (hi - rows + 1) * last;
      out[r * cols + c] = s / size;
    }
  }
  return out;
}

// maximum_filter1d(x, size, axis=0, mode='nearest')
export function maxAxis0(a, rows, cols, size) {
  const out = new Float32Array(a.length);
  const h = Math.floor(size / 2), h2 = size - 1 - h;
  // monotone deque per column
  const dq = new Int32Array(rows + size);
  for (let c = 0; c < cols; c++) {
    let head = 0, tail = 0;
    const val = (r) => a[Math.min(Math.max(r, 0), rows - 1) * cols + c];
    let next = -h;                           // next index to push
    for (let r = 0; r < rows; r++) {
      const hi = r + h2;
      while (next <= hi) {
        const v = val(next);
        while (tail > head && val(dq[tail - 1]) <= v) tail--;
        dq[tail++] = next; next++;
      }
      while (dq[head] < r - h) head++;
      out[r * cols + c] = val(dq[head]);
    }
  }
  return out;
}

// numpy.percentile(x, q) with linear interpolation
export function percentile(x, q) {
  const s = Float64Array.from(x).sort();
  const pos = (s.length - 1) * q / 100;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}

export function median(x) {
  const s = Float64Array.from(x).sort();
  const n = s.length;
  if (n === 0) return NaN;
  return n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

// clamped cubic B-spline design matrix, as scipy BSpline.design_matrix(y, t, 3) with
// t = [inner[0]]*3 + inner + [inner[-1]]*3 (inner = linspace(0, n-1, n_int+1))
export function trendBasis(n, spacing) {
  const k = 3;
  const nInt = Math.max(1, Math.ceil((n - 1) / spacing));
  const inner = linspace(0, n - 1, nInt + 1);
  const t = [];
  for (let i = 0; i < k; i++) t.push(inner[0]);
  for (const v of inner) t.push(v);
  for (let i = 0; i < k; i++) t.push(inner[inner.length - 1]);
  const nb = t.length - k - 1;
  const B = new Float64Array(n * nb);
  for (let yi = 0; yi < n; yi++) {
    const x = yi;
    // interval: t[i] <= x < t[i+1]; x == last knot -> last non-degenerate interval
    let i = k;
    while (i < t.length - k - 2 && x >= t[i + 1]) i++;
    // Cox-de Boor
    const N = new Float64Array(k + 1); N[0] = 1;
    const left = new Float64Array(k + 1), right = new Float64Array(k + 1);
    for (let j = 1; j <= k; j++) {
      left[j] = x - t[i + 1 - j]; right[j] = t[i + j] - x;
      let saved = 0;
      for (let r = 0; r < j; r++) {
        const den = right[r + 1] + left[j - r];
        const tmp = den !== 0 ? N[r] / den : 0;
        N[r] = saved + right[r + 1] * tmp;
        saved = left[j - r] * tmp;
      }
      N[j] = saved;
    }
    for (let r = 0; r <= k; r++) B[yi * nb + (i - k + r)] = N[r];
  }
  return { B, nb };
}

// harmonic basis at given (sensor) rows: columns cos/sin(2 pi m y / P) for m in mults (interleaved)
export function harmBasis(rows, period, mults) {
  const n = rows.length, p = 2 * mults.length;
  const G = new Float64Array(n * p);
  for (let r = 0; r < n; r++) {
    for (let j = 0; j < mults.length; j++) {
      const ph = rows[r] * 2 * Math.PI * mults[j] / period;
      G[r * p + 2 * j] = Math.cos(ph);
      G[r * p + 2 * j + 1] = Math.sin(ph);
    }
  }
  return G;
}

// in-place inverse of a symmetric (or general) p x p matrix via Gauss-Jordan with partial pivoting
export function invert(M, p) {
  const A = Float64Array.from(M);
  const I = new Float64Array(p * p);
  for (let i = 0; i < p; i++) I[i * p + i] = 1;
  for (let c = 0; c < p; c++) {
    let piv = c, best = Math.abs(A[c * p + c]);
    for (let r = c + 1; r < p; r++) { const v = Math.abs(A[r * p + c]); if (v > best) { best = v; piv = r; } }
    if (piv !== c) {
      for (let j = 0; j < p; j++) {
        let t = A[c * p + j]; A[c * p + j] = A[piv * p + j]; A[piv * p + j] = t;
        t = I[c * p + j]; I[c * p + j] = I[piv * p + j]; I[piv * p + j] = t;
      }
    }
    const d = A[c * p + c] || 1e-300;
    for (let j = 0; j < p; j++) { A[c * p + j] /= d; I[c * p + j] /= d; }
    for (let r = 0; r < p; r++) {
      if (r === c) continue;
      const f = A[r * p + c];
      if (f === 0) continue;
      for (let j = 0; j < p; j++) { A[r * p + j] -= f * A[c * p + j]; I[r * p + j] -= f * I[c * p + j]; }
    }
  }
  return I;
}

// solve A x = B for A (n x n), B (n x m) -> X (n x m)
export function solve(A, n, B, m) {
  const inv = invert(A, n);
  const X = new Float64Array(n * m);
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) {
    let s = 0; for (let k = 0; k < n; k++) s += inv[i * n + k] * B[k * m + j];
    X[i * m + j] = s;
  }
  return X;
}
