"""Stage 0: mains-locked flicker (100 Hz from 50 Hz mains), every venue light at once.

Why a stage of its own
----------------------
Every venue light on the A6700 frames flickers at twice the mains frequency. With the electronic
shutter (full readout ~65 ms) one 10 ms flicker period spans ~645 sensor rows. Dimmers (phase
cut), LED drivers (some lock their PWM to the mains: a 53.4-row line = harmonic 12) and the
exposure window make the waveform far from a sine, and each fixture has its own waveform. A comb
of harmonics locked to one fundamental can follow that.

Model (log gain, per Bayer colour R / G / B)

    g_c(x, y) = sum_h Re( C_ch(x) exp(2 pi i h y / P0) ),   h = 1..H   (H = 16: down to ~40 rows)

    P0       fundamental period in sensor rows: 645 by default (camera constant), or searched
    C_ch(x)  complex amplitude of harmonic h per column strip (24 strips), interpolated across columns

Estimation
  1. 8-px blocks per Bayer plane; block log levels l_b(y). Blocks with a clipped pixel or a mean
     below the read-noise floor are dropped (near black the log responds non-linearly).
  2. Differences over several lags k = 1, 3, 9, 27, 81 plane rows: D_kb = l_b(y+k) - l_b(y).
     Lag 1 alone sees a 645-row flicker with gain ~0.02 against white noise; long lags see it
     with gain ~2 sin(pi f k).
  3. Per strip and lag, a weighted mean across blocks with weights 1 / local residual variance
     (+ Huber): edges, texture and dark noisy blocks get ~no weight; smooth lit surfaces (where
     banding shows) dominate. Reweighted after a first fit (IRLS).
  4. Least squares per strip: comb + half-integer comb + cubic-spline trend (knots every 3
     periods). The half-integer lines carry no flicker: they measure the scene + noise floor at
     each harmonic.
  5. Hierarchical estimate per colour: frame waveform + strip deviations + row-window (tile)
     deviations, each harmonic shrunk against its own floor: x <- x * max(0, 1 - kappa floor / |x|^2).
  6. Fit check: per strip and row window, the waveform is scaled to what the local data support.
  7. Acceptance (tools/calib_mains.py): power over floor at h1..h4 frame-wide >= 30, or in the best
     window of 5 strips >= 45, or in the best tile >= 14, or one harmonic h >= 5 >= 70; and the
     correction must not roughen the row gradients of 8 wide strips (help <= 1.002).

All heavy arrays live on the GPU when CuPy is installed (backend.py).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d

from .backend import backend, to_np
from .profiles import row_log_gradient

MAINS_DEFAULTS = dict(
    mains=True,                 # run this stage (RAW path only)
    mains_min_cycles=5.0,       # the frame must hold this many periods (A6700 full-res: 4168 rows)
    # Fundamental in sensor rows. A6700 full-resolution electronic shutter at 100 Hz (50 Hz mains):
    # 645 (60 Hz mains: ~537; other cameras: 2 x mains frequency x readout time / rows). None = search
    # mains_min_period..mains_max_period. A single frame locates the peak only to ~+-1.5%, so the
    # fixed camera constant removes as much as a search and avoids false periods.
    mains_period=645.0,
    mains_min_period=628.0,
    mains_max_period=665.0,
    mains_search_step=4.0,      # coarse search grid (rows), refined to 0.25 rows
    mains_search_harmonics=8,
    mains_refine=True,          # final period refinement with every harmonic
    mains_strips=24,            # column strips per plane
    mains_block=8,              # block width (plane pixels)
    mains_min_harm_period=36.0,  # highest harmonic kept: P0 / h >= this (sensor rows)
    mains_max_harmonics=16,
    mains_trend=3.0,            # spline trend knot spacing in periods (1.5 couples with h1, biases the period)
    mains_lags=(1, 3, 9, 27, 81),   # plane-row lags of the block log differences
    mains_var_win=161,          # plane rows of the window for each block's residual variance
    mains_var_floor=4e-4,       # (0.02 ln)^2: no block window counts as cleaner than this
    mains_pool=1.0,             # Gaussian sigma (strips) pooling neighbouring strips
    mains_floor_pool=2.0,       # sigma (strips) smoothing the noise floor
    mains_kappa=1.5,            # shrinkage strength (floor multiples)
    mains_irls=2,               # reweighting passes
    mains_tile_rows=1.5,        # tile level: Gaussian row-window sigma in periods (0 = off)
    mains_tile_kappa=1.5,       # shrinkage of tile deviations
    mains_check=True,           # fit check: scale the waveform to what the local data support
    mains_check_rows=1.0,       # half-width of the Hann check windows, in periods
    mains_check_kappa=1.0,
    mains_check_max=1.3,
    mains_null_stretch=1.37,    # off-comb null template: the period stretched by this factor
    # acceptance (h1..h4 power over the half-integer floor; tools/calib_mains.py). 17 flicker-free
    # full-size scenes: frame max 16, 5-strip window max 21, tile max 9.5, single harmonic max 36.
    mains_min_frame=30.0,
    mains_min_local=45.0,
    mains_min_tile=14.0,
    mains_min_single=70.0,      # one harmonic h >= 5: an LED driver whose PWM is locked to the mains
    mains_win=5,                # strips in the localised-evidence window
    mains_max_help=1.002,       # wide-strip MAD ratio of green row gradients after / before
    mains_max_gain_stops=2.5,   # safety clip of the applied gain (peak to peak)
)

COLOUR = {0: 0, 1: 1, 2: 1, 3: 2}      # Bayer plane (R, G1, G2, B) -> colour group (R, G, B)


# ------------------------------------------------------------------ bases
def _trend_basis(n, spacing):
    """Cubic B-spline design matrix on rows 0..n-1, knots every `spacing` rows."""
    y = np.arange(n, dtype=np.float64)
    k = 3
    n_int = max(1, int(np.ceil((n - 1) / spacing)))
    inner = np.linspace(0, n - 1, n_int + 1)
    t = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
    return BSpline.design_matrix(y, t, k).toarray()


def _harm(rows, period, mults):
    """Columns cos / sin(2 pi m y / P) for m in mults (rows: sensor row of each plane row)."""
    w = 2 * np.pi * np.asarray(mults, float)[None, :] / period
    ph = rows[:, None] * w
    G = np.empty((rows.size, 2 * len(mults)))
    G[:, 0::2] = np.cos(ph)
    G[:, 1::2] = np.sin(ph)
    return G


# ------------------------------------------------------------------ data
class Strips:
    """Per Bayer plane and column strip: weighted means across 8-px blocks of log-level
    differences at several lags, and their normal equations.

    D_kb(y) = l_b(y + k) - l_b(y),  l_b = log mean of block b,  k in mains_lags (plane rows).

    Blocks are combined per row with weights 1 / (local variance of the block's own residual):
    a block window crossed by an edge, textured, or dark and noisy gets almost no weight.
    `aggregate(model)` recomputes the weights after subtracting a fitted band (IRLS).
    All lags share one level-domain model,

        D_k(y) = X(y + k) - X(y)  (comb)  +  T(y + k) - T(y)  (spline trend),

    so the normal equations are summed over lags; the trend is eliminated (Schur complement).
    """

    def __init__(self, planes, valids, rows_list, cfg, trend_period):
        self.cfg = cfg
        self.xp, self.nd = backend(cfg)
        xp = self.xp
        block, S = cfg["mains_block"], cfg["mains_strips"]
        self.rows_list = rows_list
        self.lags = tuple(int(k) for k in cfg["mains_lags"])
        self.n = n = planes[0].shape[0]
        self.T = _trend_basis(n, cfg["mains_trend"] * trend_period / 2)
        self.Tx = xp.asarray(self.T)
        self.S = S
        self._G = {}
        self.blocks = []                       # per plane: (block log levels, usable) on the backend
        for p, v in zip(planes, valids):
            H, W = p.shape
            nb = W // block
            pb = xp.asarray(p[:, : nb * block]).reshape(H, nb, block)
            m = pb.mean(2)
            # high end: no clipped pixel. Low end: the BLOCK MEAN well above the read noise (near
            # black the black-clipped noise floor responds less than proportionally to the light)
            if cfg.get("_white"):
                hi = pb.max(2) < cfg["_white"] * 0.97
            else:
                hi = xp.asarray(v[:, : nb * block]).reshape(H, nb, block).all(2)
            ok = hi & (m > cfg.get("_noise_floor", 0.0))
            self.blocks.append((xp.log(xp.maximum(m, 1e-3)).astype(xp.float64), ok))
            edges = np.linspace(0, nb, S + 1).astype(int)
            self.centers = (edges[:-1] + edges[1:]) / 2 * block      # strip centres (plane columns)
            self.bedges = edges
        self.sidx = np.repeat(np.arange(S), np.diff(self.bedges))    # strip of each block
        self.aggregate(None)

    def _segsum(self, A):
        """Sum over the blocks of each strip: (rows x blocks) -> (rows x strips)."""
        xp = self.xp
        cs = xp.concatenate([xp.zeros((A.shape[0], 1), A.dtype), xp.cumsum(A, 1)], 1)
        e = xp.asarray(self.bedges)
        return cs[:, e[1:]] - cs[:, e[:-1]]

    def aggregate(self, model):
        """(Re)build the weighted strip profiles. model: None or callable (plane, strip) -> level band (rows)."""
        xp, nd = self.xp, self.nd
        win = int(self.cfg["mains_var_win"])
        vfloor = self.cfg["mains_var_floor"]
        items, Wl, Dl = [], {k: [] for k in self.lags}, {k: [] for k in self.lags}
        for c, (lm, ok) in enumerate(self.blocks):
            if model is not None:
                B = xp.asarray(np.stack([model(c, s) for s in range(self.S)], 1))[:, xp.asarray(self.sidx)]
            per_w, per_d = {}, {}
            for k in self.lags:
                D = lm[k:] - lm[:-k]
                Ok = (ok[k:] & ok[:-k]).astype(xp.float64)
                R = D - (B[k:] - B[:-k]) if model is not None else D
                R = xp.where(Ok > 0, R, 0.0)
                cnt = nd.uniform_filter1d(Ok, win, axis=0, mode="nearest") + 1e-9
                mu = nd.uniform_filter1d(R, win, axis=0, mode="nearest") / cnt
                var = xp.maximum(nd.uniform_filter1d(R * R, win, axis=0, mode="nearest") / cnt - mu ** 2, vfloor)
                z = xp.abs(R - mu) / xp.sqrt(var)                       # Huber: one-row outliers (an edge)
                w = Ok / var * xp.where(z <= 2.5, 1.0, 2.5 / xp.maximum(z, 1e-9))
                ws = self._segsum(w)
                per_w[k] = ws
                per_d[k] = self._segsum(w * xp.where(Ok > 0, D, 0.0)) / xp.maximum(ws, 1e-12)
            good = np.where(to_np(per_w[self.lags[0]].mean(0)) > 0)[0]
            items += [(c, int(s), None) for s in good]
            for k in self.lags:
                Wl[k].append(per_w[k][:, xp.asarray(good)].T)
                Dl[k].append(per_d[k][:, xp.asarray(good)].T)
        self.items = items                                   # (plane, strip, None) per usable strip
        self.K = len(items)
        self.W = {k: xp.concatenate(Wl[k], 0) for k in self.lags}      # K x (n - k)
        self.D = {k: xp.concatenate(Dl[k], 0) for k in self.lags}
        self.off = np.array([int(self.rows_list[c][0]) % 2 for c, *_ in items])

    def _gbasis(self, c, period, mults):
        """Harmonic basis for plane c (cached: planes with the same row offset share it)."""
        key = (int(self.rows_list[c][0]) % 2, float(period), tuple(np.round(mults, 4)))
        if key not in self._G:
            self._G[key] = _harm(self.rows_list[c], period, mults)
            if len(self._G) > 16:
                self._G.pop(next(iter(self._G)))
        return self._G[key]

    def normal(self, period, mults, win=None):
        """Per strip M (p x p) and b (p) for the comb at `period` with multiples `mults`, trend
        eliminated, summed over lags. win: optional row weights (n,). Returns NumPy arrays."""
        xp = self.xp
        nt = self.T.shape[1]
        p = 2 * len(mults)
        MM = xp.zeros((self.K, nt + p, nt + p))
        bb = xp.zeros((self.K, nt + p))
        winx = xp.asarray(win) if win is not None else None
        for o in (0, 1):
            sel = np.where(self.off == o)[0]
            if sel.size == 0:
                continue
            c0 = self.items[sel[0]][0]
            A = xp.concatenate([self.Tx, xp.asarray(self._gbasis(c0, period, mults))], 1)
            selx = xp.asarray(sel)
            for k in self.lags:
                Ak = A[k:] - A[:-k]
                Wk = self.W[k][selx]
                if winx is not None:
                    Wk = Wk * winx[None, :-k]
                MM[selx] += xp.einsum("kn,np,nq->kpq", Wk, Ak, Ak, optimize=True)
                bb[selx] += (Wk * self.D[k][selx]) @ Ak
        Mtt = MM[:, :nt, :nt] + 1e-9 * xp.eye(nt)[None]
        Mtx = MM[:, :nt, nt:]
        S_ = xp.linalg.solve(Mtt, xp.concatenate([Mtx, bb[:, :nt, None]], 2))
        M = MM[:, nt:, nt:] - xp.einsum("kti,ktj->kij", Mtx, S_[:, :, :-1])
        b = bb[:, nt:] - xp.einsum("kti,kt->ki", Mtx, S_[:, :, -1])
        return to_np(M), to_np(b)

    def groups(self):
        """Colour group and strip index of every item."""
        colour = np.array([COLOUR[c] for c, *_ in self.items])
        strip = np.array([s for _, s, *_ in self.items], float)
        return colour, strip


# ------------------------------------------------------------------ small linear algebra
def _pool(M, b, strip_idx, sigma):
    """Gaussian pooling of normal equations over neighbouring strips (one colour group)."""
    if sigma <= 0:
        return M, b
    out_M = np.zeros_like(M)
    out_b = np.zeros_like(b)
    for k in range(len(strip_idx)):
        wk = np.exp(-0.5 * ((strip_idx - strip_idx[k]) / sigma) ** 2)
        out_M[k] = np.tensordot(wk, M, 1)
        out_b[k] = wk @ b
    return out_M, out_b


def _floor(half, vt):
    """Scene + noise floor at the integer harmonics from the half-integer powers (K x H each).
    Interior: geometric mean of the two neighbours. h1 is extrapolated along the local log-log
    slope from 1.5 and 2.5 (the scene spectrum falls steeply; 1.5 alone underestimates it).
    Never below the white-noise variance vt."""
    lh = np.log(np.maximum(half, 1e-30))
    fl = np.empty_like(half)
    fl[:, 1:] = np.exp(0.5 * (lh[:, :-1] + lh[:, 1:]))
    if half.shape[1] >= 2:
        slope = np.clip((lh[:, 0] - lh[:, 1]) / np.log(2.5 / 1.5), 0, 4)
        fl[:, 0] = np.exp(lh[:, 0] + slope * np.log(1.5))
    else:
        fl[:, 0] = half[:, 0]
    return np.maximum(fl, vt)


def _solve(M, b):
    """Coefficients and inverse of a (slightly regularised) normal system."""
    Minv = np.linalg.inv(M + 1e-9 * np.eye(M.shape[-1]))
    return np.einsum("...ij,...j->...i", Minv, b), Minv


def _strip_sums(M, b, sel, strip):
    """Normal equations of one colour group summed per strip: (M per strip, b per strip, strip ids)."""
    Mg, bg, sg = [], [], []
    for s_ in np.unique(strip[sel]):
        ks = sel[strip[sel] == s_]
        Mg.append(M[ks].sum(0)); bg.append(b[ks].sum(0)); sg.append(s_)
    return np.array(Mg), np.array(bg), np.array(sg)


def _powers(C):
    """0.5 |c|^2 per line from (.., lines, 2) cos / sin coefficients."""
    return 0.5 * (C ** 2).sum(-1)


def _variances(Minv, n_items, H):
    """White-noise variance per line from the inverse normal matrix (n_items x 2H x 2H)."""
    return 0.5 * np.einsum("kii->ki", Minv).reshape(n_items, 2 * H, 2).sum(-1)


# ------------------------------------------------------------------ period search
def search_period(st, cfg):
    """Fundamental (sensor rows) maximising the frame-wide comb power over its half-integer floor.

    Score: per colour, one waveform from the normal equations pooled over all strips (coherent);
    sum over harmonics of log(1 + excess power over the floor). (A linear excess follows the fragile
    h1 floor extrapolation and moved real frames to 590-620; true ~645.)
    Coarse grid (mains_search_step), then 1 and 0.25 rows; finally refined with every harmonic:
    a strong high harmonic (e.g. h12 of a PWM driver locked to the mains) pins the period far
    better than h1 (6.5 cycles per frame resolve only ~+-1.5%).
    Returns (period, coarse grid, coarse scores)."""
    Hs = cfg["mains_search_harmonics"]

    def score(P, Hs=Hs):
        mults = np.arange(2, 2 * Hs + 2) / 2.0
        M, b = st.normal(P, mults)
        colour, _ = st.groups()
        tot = 0.0
        for g in range(3):
            sel = colour == g
            if not sel.any():
                continue
            c_, Minv = _solve(M[sel].sum(0), b[sel].sum(0))
            pw = _powers(c_.reshape(2 * Hs, 2))
            v = 0.5 * np.diag(Minv).reshape(2 * Hs, 2).sum(-1)
            F = _floor(pw[None, 1::2], v[None, 0::2])[0]
            tot += float(np.log1p(np.clip(pw[0::2] / F - 1, 0, None)).sum())
        return tot

    grid = np.arange(cfg["mains_min_period"], cfg["mains_max_period"] + 1e-9, cfg.get("mains_search_step", 4.0))
    E = np.array([score(P) for P in grid])
    P = grid[int(np.argmax(E))]
    for half_width, step in ((4, 1.0), (1, 0.25)):
        fine = np.arange(P - half_width, P + half_width + 0.01, step)
        P = fine[int(np.argmax([score(q) for q in fine]))]
    P = float(P)
    Hr = int(min(cfg["mains_max_harmonics"], np.floor(P / cfg["mains_min_harm_period"])))
    if cfg.get("mains_refine", True) and Hr > Hs:
        fine = np.arange(max(P * 0.988, cfg["mains_min_period"]), min(P * 1.012, cfg["mains_max_period"]), 0.2)
        P = float(fine[int(np.argmax([score(q, Hr) for q in fine]))])
    return P, grid, E


# ------------------------------------------------------------------ estimate
def estimate(st, P0, H, cfg):
    """Hierarchical comb estimate per colour group (R, G1+G2, B):

        c_s = shrink(c_frame) + shrink(c_s,local - c_frame)

    c_frame: one waveform for the whole frame (most rigs light large areas); c_s,local: per strip,
    pooled over neighbouring strips. Each harmonic of each term is shrunk against its own
    half-integer floor: x <- x * max(0, 1 - kappa floor / |x|^2).

    Returns a dict: Ci (K x H x 2) = c_s per item, the detection ratios (ratio_frame_low: h1..h4
    frame-wide; ratio_local_low: best window of mains_win strips), per-harmonic ratios, and
    key: (plane, strip) -> item index."""
    mults = np.arange(2, 2 * H + 2) / 2.0            # 1, 1.5, ..., H + 0.5 (0.5 is collinear with the trend)
    M, b = st.normal(P0, mults)
    colour, strip = st.groups()
    kap = cfg["mains_kappa"]
    Ci = np.zeros((st.K, H, 2))
    I_all, F_all, IG, FG = [], [], [], []
    for g in range(3):
        sel = np.where(colour == g)[0]
        if sel.size == 0:
            continue
        Mg, bg, sg = _strip_sums(M, b, sel, strip)
        # frame-wide waveform
        cG, MinvG = _solve(Mg.sum(0), bg.sum(0))
        CG = cG.reshape(2 * H, 2)
        pG = _powers(CG)
        vG = 0.5 * np.diag(MinvG).reshape(2 * H, 2).sum(-1)
        fG = _floor(pG[None, 1::2], vG[None, 0::2])[0]
        iG = pG[0::2]
        shG = np.clip(1 - kap * fG / np.maximum(iG, 1e-30), 0, 1)
        # per strip (pooled over neighbours), as a deviation from the frame waveform
        Mp, bp = _pool(Mg, bg, sg, cfg["mains_pool"])
        cl, Minv = _solve(Mp, bp)
        Cl = cl.reshape(len(sg), 2 * H, 2)
        vt = _variances(Minv, len(sg), H)
        Dl = Cl - CG[None]
        pD = _powers(Dl)
        order = np.argsort(sg)
        fD = _floor(pD[:, 1::2], vt[:, 0::2])
        fD[order] = gaussian_filter1d(fD[order], cfg["mains_floor_pool"], axis=0, mode="nearest")
        shD = np.clip(1 - kap * fD / np.maximum(pD[:, 0::2], 1e-30), 0, 1)
        Cs = CG[0::2][None] * shG[None, :, None] + Dl[:, 0::2] * shD[..., None]
        for k in sel:
            Ci[k] = Cs[list(sg).index(strip[k])]
        pl = _powers(Cl)
        I_all.append(pl[order, 0::2])
        F_all.append(_floor(pl[:, 1::2], vt[:, 0::2])[order])
        IG.append(iG); FG.append(fG)
    # localised evidence: best window of mains_win neighbouring strips (per colour group)
    loc = loc_low = 0.0
    nl = min(4, H)                                   # low harmonics carry most mains power
    for Ig, Fg in zip(I_all, F_all):
        w = int(min(cfg["mains_win"], len(Ig)))
        if w < 1:
            continue
        r = Ig.sum(1) / Fg.sum(1)
        loc = max(loc, float(np.convolve(r, np.ones(w) / w, "valid").max()))
        r = Ig[:, :nl].sum(1) / Fg[:, :nl].sum(1)
        loc_low = max(loc_low, float(np.convolve(r, np.ones(w) / w, "valid").max()))
    I_all, F_all = np.concatenate(I_all), np.concatenate(F_all)
    IG, FG = np.array(IG), np.array(FG)
    return dict(Ci=Ci, ratio=float(I_all.sum() / F_all.sum()), ratio_frame=float(IG.sum() / FG.sum()),
                ratio_local=loc, ratio_local_low=loc_low,
                ratio_frame_low=float(IG[:, :nl].sum() / FG[:, :nl].sum()),
                per_h=I_all.sum(0) / F_all.sum(0), per_h_frame=IG.sum(0) / FG.sum(0),
                key={(c, s_): k for k, (c, s_, _) in enumerate(st.items)})


def band_model(st, P0, H, est):
    """Callable (plane, strip) -> fitted level band (rows), for Strips.aggregate (IRLS)."""
    hm = np.arange(1, H + 1)

    def f(c, s):
        k = est["key"].get((c, s))
        if k is None:
            return np.zeros(st.n)
        return st._gbasis(c, P0, hm) @ est["Ci"][k].ravel()
    return f


def tile_refine(st, P0, H, Ci, cfg):
    """Third level of the hierarchy: frame -> strip -> tile. A strip's waveform is averaged over its
    whole height; a rig that lights only the top (a curtain above dark people, a lamp) would be
    under-corrected there and over-corrected below. Per Gaussian row window (sigma = mains_tile_rows
    periods) and strip: windowed comb + half-integer fit (neighbouring strips pooled); the deviation
    from the strip waveform is shrunk against the window's own floor.
    Returns (centres (plane rows), windows (n_t x n), coefficients (n_t x K x H x 2), best detection ratio)."""
    n = st.n
    sig = cfg["mains_tile_rows"] * P0 / 2
    yy = np.arange(n, dtype=np.float64)
    centres = np.arange(sig * 0.5, n, sig)
    wins = np.exp(-0.5 * ((yy[None] - centres[:, None]) / sig) ** 2)
    mults = np.arange(2, 2 * H + 2) / 2.0
    colour, strip = st.groups()
    nl = min(4, H)
    out = np.zeros((len(centres), st.K, H, 2))
    best = 0.0
    for t, win in enumerate(wins):
        M, b = st.normal(P0, mults, win)
        for g in range(3):
            sel = np.where(colour == g)[0]
            if sel.size == 0:
                continue
            Mg, bg, sg = _strip_sums(M, b, sel, strip)
            Mp, bp = _pool(Mg, bg, sg, cfg["mains_pool"])
            cl, Minv = _solve(Mp, bp)
            Cl = cl.reshape(len(sg), 2 * H, 2)
            Cs = np.array([Ci[sel[strip[sel] == s_][0]] for s_ in sg])       # strip waveform
            D = Cl[:, 0::2] - Cs
            vt = _variances(Minv, len(sg), H)
            order = np.argsort(sg)
            fl = _floor(_powers(Cl[:, 1::2]), vt[:, 0::2])
            fl[order] = gaussian_filter1d(fl[order], cfg["mains_floor_pool"], axis=0, mode="nearest")
            # detection: best window of mains_win strips in this row window
            Ir, Fr = _powers(Cl[:, 0::2])[order, :nl].sum(1), fl[order, :nl].sum(1)
            wdw = int(min(cfg["mains_win"], len(Ir)))
            if wdw >= 1:
                r = np.convolve(Ir, np.ones(wdw), "valid") / np.convolve(Fr, np.ones(wdw), "valid")
                best = max(best, float(r.max()))
            sh = np.clip(1 - cfg["mains_tile_kappa"] * fl / np.maximum(_powers(D), 1e-30), 0, 1)
            Ct = Cs + D * sh[..., None]
            for k in sel:
                out[t, k] = Ct[list(sg).index(strip[k])]
    return centres, wins, out, best


def fit_check(st, P0, H, coef_at, cfg):
    """Per strip and Hann row window: the scale lambda of the waveform about to be applied that best
    explains the local data (least squares in the comb, trend eliminated). Where a strip / window
    carries less band than the hierarchy put there (a lamp's waveform bleeding into rows it does not
    light), lambda < 1. lambda - 1 is shrunk against the same regression on a time-stretched
    (off-comb) null template: the scale only changes where the data clearly say so.
    coef_at(k, y) -> coefficients (2H) of item k at plane row y.
    Returns (centres, windows, lambda per window x item)."""
    n = st.n
    half = cfg["mains_check_rows"] * P0 / 2
    yy = np.arange(n, dtype=np.float64)
    centres = np.arange(0, n + 1e-9, half)
    d = np.abs(yy[None] - centres[:, None]) / half
    wins = np.where(d < 1, np.cos(0.5 * np.pi * d) ** 2, 0.0)
    hm = np.arange(1, H + 1)
    colour, strip = st.groups()
    keys = sorted(set(zip(colour, strip)))
    L = np.zeros((len(centres), len(keys)))
    L0 = np.zeros_like(L)
    for t, win in enumerate(wins):
        C = np.array([coef_at(k, centres[t]) for k in range(st.K)])
        for null, P in ((False, P0), (True, P0 * cfg["mains_null_stretch"])):
            M, b = st.normal(P, hm, win)
            num = np.einsum("ki,ki->k", C, b)
            den = np.einsum("ki,kij,kj->k", C, M, C)
            for q, key in enumerate(keys):
                sel = (colour == key[0]) & (strip == key[1])
                nn, dd = num[sel].sum(), den[sel].sum()
                if null:
                    L0[t, q] = nn / dd if dd > 0 else 0.0
                else:
                    L[t, q] = nn / dd if dd > 0 else 1.0
    # noise of lambda: the null regression's spread, smoothed over windows and strips of a colour
    v = np.zeros_like(L)
    for g in range(3):
        qs = [q for q, key in enumerate(keys) if key[0] == g]
        if qs:
            v[:, qs] = gaussian_filter1d(gaussian_filter1d(L0[:, qs] ** 2, 1.0, axis=0, mode="nearest"),
                                         2.0, axis=1, mode="nearest")
    dev = L - 1
    dev = dev * np.clip(1 - cfg["mains_check_kappa"] * v / np.maximum(dev ** 2, 1e-12), 0, 1)
    lam = np.clip(1 + dev, 0, cfg["mains_check_max"])
    lam_item = np.array([[lam[t, keys.index((colour[k], strip[k]))] for k in range(st.K)]
                         for t in range(len(centres))])
    return centres, wins, lam_item


# ------------------------------------------------------------------ stage
def _n_harmonics(P0, cfg):
    return int(min(cfg["mains_max_harmonics"], np.floor(P0 / cfg["mains_min_harm_period"])))


def _accepted_by_evidence(est, tile_ratio, cfg):
    high = est["per_h_frame"][4:]
    single = float(high.max()) if high.size else 0.0
    return (est["ratio_frame_low"] >= cfg["mains_min_frame"] or est["ratio_local_low"] >= cfg["mains_min_local"]
            or single >= cfg["mains_min_single"] or tile_ratio >= cfg["mains_min_tile"])


def mains_pass(planes, valids, rows_list, cfg):
    """Stage 0 on the four Bayer planes. Returns (info dict, gain maps per plane or None)."""
    cfg = {**MAINS_DEFAULTS, **cfg}
    st = Strips(planes, valids, rows_list, cfg, trend_period=0.5 * (cfg["mains_min_period"] + cfg["mains_max_period"]))
    info = dict(period=0.0, ratio=0.0, accepted=False, harmonics=0, help=1.0, reason="")
    if rows_list[0][-1] < cfg["mains_min_cycles"] * cfg["mains_max_period"]:
        info["reason"] = "frame too short for the mains period range"
        return info, None
    if st.K < 6:
        info["reason"] = "too few usable strips"
        return info, None

    # estimate, reweight (IRLS), estimate again
    fixed = cfg.get("mains_period")
    P0 = float(fixed) if fixed else search_period(st, cfg)[0]
    H = _n_harmonics(P0, cfg)
    est = estimate(st, P0, H, cfg)
    for it in range(cfg["mains_irls"]):
        st.aggregate(band_model(st, P0, H, est))
        if it == 0 and not fixed:
            P0 = search_period(st, cfg)[0]
            H = _n_harmonics(P0, cfg)
        est = estimate(st, P0, H, cfg)
    Ci = est["Ci"]
    high = est["per_h_frame"][4:]
    info.update(period=round(P0, 2), ratio=round(est["ratio"], 3), harmonics=H,
                per_harmonic_ratio=[round(float(v), 2) for v in est["per_h"]],
                ratio_frame=round(est["ratio_frame"], 3), ratio_local=round(est["ratio_local"], 3),
                ratio_local_low=round(est["ratio_local_low"], 3), ratio_frame_low=round(est["ratio_frame_low"], 3),
                per_harmonic_ratio_frame=[round(float(v), 2) for v in est["per_h_frame"]],
                max_frame_high=round(float(high.max()), 2) if high.size else 0.0)
    tiles = tile_refine(st, P0, H, Ci, cfg) if cfg["mains_tile_rows"] > 0 else None
    info["ratio_tile_low"] = round(tiles[3], 2) if tiles is not None else 0.0

    # acceptance on the evidence
    if not (est["ratio_frame_low"] >= cfg["mains_min_frame"] or est["ratio_local_low"] >= cfg["mains_min_local"]
            or info["max_frame_high"] >= cfg["mains_min_single"] or info["ratio_tile_low"] >= cfg["mains_min_tile"]):
        info["reason"] = "comb not above the scene floor"
        return info, None
    if not fixed and min(P0 - cfg["mains_min_period"], cfg["mains_max_period"] - P0) < 3:
        info["reason"] = "best period at the edge of the search range (no real peak)"
        return info, None
    if fixed and est["ratio_frame_low"] < cfg["mains_min_frame"] and est["ratio_local_low"] < cfg["mains_min_local"] \
            and info["max_frame_high"] >= cfg["mains_min_single"]:
        # accepted on a single high harmonic only: a 0.3% period error already costs a quarter
        # cycle at h12 over the frame, and that harmonic itself pins the period: refine +-0.7%
        sub = {**cfg, "mains_min_period": P0 * 0.993, "mains_max_period": P0 * 1.007, "mains_search_step": 0.5,
               "mains_search_harmonics": H, "mains_refine": False}
        P0 = search_period(st, sub)[0]
        est = estimate(st, P0, H, cfg)
        st.aggregate(band_model(st, P0, H, est))
        est = estimate(st, P0, H, cfg)
        Ci = est["Ci"]
        info.update(_refined=True, period=round(P0, 2), max_frame_high=round(float(est["per_h_frame"][4:].max()), 2))
        if tiles is not None:
            tiles = tile_refine(st, P0, H, Ci, cfg)

    # fit check, then gain maps
    hm = np.arange(1, H + 1)
    if tiles is None:
        coef_at = lambda k, yc: Ci[k].ravel()                                     # noqa: E731
    else:
        cen_t, wins_t, Ct_t = tiles[:3]
        wn_t = wins_t / np.maximum(wins_t.sum(0, keepdims=True), 1e-12)
        coef_at = lambda k, yc: sum(wn_t[t, int(min(max(yc, 0), st.n - 1))] * Ct_t[t, k].ravel()  # noqa: E731
                                    for t in range(len(cen_t)))
    check = fit_check(st, P0, H, coef_at, cfg) if cfg["mains_check"] else None
    if check is not None:
        info["check_lambda_range"] = [round(float(check[2].min()), 2), round(float(check[2].max()), 2)]
    gains = [_gain_map(st, c, p, rows_list[c], P0, hm, Ci, tiles, check) for c, p in enumerate(planes)]
    info["peak_amp_stops"] = round(max(float(np.ptp(g)) for g in gains) / np.log(2), 3)

    help_ratio = wide_help(planes, gains, cfg)
    info["help"] = round(help_ratio, 4)
    info["accepted"] = bool(help_ratio <= cfg["mains_max_help"])
    if not info["accepted"]:
        info["reason"] = "correction does not flatten the wide strips"
        return info, None
    info["reason"] = "mains flicker"
    return info, gains


def _gain_map(st, c, plane, rows, P0, hm, Ci, tiles, check):
    """Log-gain map of one Bayer plane: per-strip (per-tile) waveforms, scaled by the fit check,
    zero mean per strip, interpolated linearly across columns between strip centres."""
    Hh, W = plane.shape
    ks = [k for k, it in enumerate(st.items) if it[0] == c]
    if not ks:
        return np.zeros((Hh, W), np.float32)
    G = _harm(rows, P0, hm)                                            # rows x 2H
    if tiles is None:
        prof = np.stack([G @ Ci[k].ravel() for k in ks], 1)            # rows x strips
    else:
        centres, wins, Ct = tiles[:3]
        wn = wins / np.maximum(wins.sum(0, keepdims=True), 1e-12)     # blend weights per row
        prof = np.stack([sum(wn[t] * (G @ Ct[t, k].ravel()) for t in range(len(centres))) for k in ks], 1)
    if check is not None:
        _, wc, lam = check
        wcn = wc / np.maximum(wc.sum(0, keepdims=True), 1e-12)
        prof = prof * np.stack([wcn.T @ lam[:, k] for k in ks], 1)
    prof -= prof.mean(0, keepdims=True)
    cx = st.centers[[st.items[k][1] for k in ks]]
    x = np.arange(W, dtype=np.float64)
    Mx = np.zeros((len(ks), W), np.float32)
    j = np.clip(np.searchsorted(cx, x) - 1, 0, max(len(ks) - 2, 0))
    if len(ks) == 1:
        Mx[0] = 1
    else:
        t = np.clip((x - cx[j]) / (cx[j + 1] - cx[j]), 0, 1)
        Mx[j, np.arange(W)] = 1 - t
        Mx[j + 1, np.arange(W)] += t
    return (prof.astype(np.float32) @ Mx).astype(np.float32)


def wide_help(planes, gains, cfg, n_strips=8):
    """Median over wide column strips of MAD(after) / MAD(before) of the green planes' row log
    gradient: a correct correction flattens it (< 1); a wrong one roughens it (> 1)."""
    white = cfg.get("_white", None)
    W = planes[1].shape[1]
    edges = np.linspace(0, W, n_strips + 1).astype(int)
    out = []
    for s in range(n_strips):
        sl = slice(edges[s], edges[s + 1])
        num = den = 0.0
        for c in (1, 2):
            p = planes[c]
            wl = float(white) if white else float(p.max()) / 0.97
            d0, w0 = row_log_gradient(p, wl, 8.0, sl)
            d1, w1 = row_log_gradient(p * np.exp(-gains[c]), wl * 4, 8.0, sl)
            m = (w0 > 0) & (w1 > 0)
            if m.sum() < 50:
                continue
            den += np.median(np.abs(d0[m] - np.median(d0[m])))
            num += np.median(np.abs(d1[m] - np.median(d1[m])))
        if den > 0:
            out.append(num / den)
    return float(np.median(out)) if out else 1.0
