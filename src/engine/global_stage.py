"""Stage 1: one light flickering over the whole frame (any period, e.g. slow PWM).

Every row gets one gain g(y), periodic with period P rows, the same in every column:

    I_observed(y, x) = g(y) * I_scene(y, x)

Per Bayer plane:
  1. row log gradient d(y) = median over column blocks of log m(y+1) - log m(y): the scene mostly
     cancels (edges are local), the banding derivative stays (profiles.row_log_gradient);
  2. period candidates from a whitened harmonic-sum spectrum of d (shared by all planes);
  3. robust least squares: cubic-spline trend (slow scene light) + K harmonics of the period;
     sub-harmonics resolved (energy only on every m-th harmonic -> period / m);
  4. checks: spectral prominence, F test of the harmonics, agreement of the banding fitted
     independently in column strips (flicker is identical in every strip; blinds are not), and
     the correction must flatten the strips' row gradients.

A period that passes every check except overall strip agreement, while most strips agree
(uneven light: a lamp on one side), is applied as s(x) * g(y): the frame waveform with a per-strip
scale ("global-scaled"). Prominent periods that fail are handed to the local stage as proposals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .profiles import row_log_gradient, strip_profiles

GLOBAL_DEFAULTS = dict(
    min_cycles=1.5,          # fewer cycles per frame cannot be told from scene light fall-off
    min_period_rows=8,       # plane rows (16 sensor rows); shorter = PWM too fast to matter
    knot_factor=1.5,         # spline trend knot spacing, in flicker periods
    max_harmonics=8,
    n_strips=4,              # column strips for the consistency check
    min_prominence=5.0,      # whitened harmonic-sum peak (background = 1)
    min_f_stat=3.0,          # F of harmonics vs trend only (the scene is not white noise: keep low)
    min_consistency=0.65,    # median pairwise correlation of the banding fitted in column strips
    min_amplitude=0.02,      # peak-to-peak stops worth correcting
    max_amplitude=3.0,       # beyond this the fit is broken, not the light
    n_global_candidates=3,   # spectral peaks tried in order; the first that passes every check wins
    max_help_ratio=0.98,     # the correction must flatten the strips' row gradients (median MAD ratio)
    agree_strips=8,          # strips for the uneven-light agreement test
    min_strip_agree=0.75,    # fraction of agreeing strips for the scaled correction
)


@dataclass
class PlaneFit:
    amplitude_stops: float                      # peak-to-peak of the fitted banding
    gain_log: np.ndarray = field(repr=False)    # natural-log gain per plane row (zero mean)


# ------------------------------------------------------------------ model
def gain_basis(n, period, harmonics, knot_spacing):
    """Gain-domain basis on rows 0..n-1: cubic B-spline trend + harmonics. Returns (G, n_trend)."""
    from scipy.interpolate import BSpline
    y = np.arange(n, dtype=np.float64)
    k = 3
    n_int = max(1, int(np.ceil((n - 1) / knot_spacing)))
    inner = np.linspace(0, n - 1, n_int + 1)
    t = np.r_[[inner[0]] * k, inner, [inner[-1]] * k]
    B = BSpline.design_matrix(y, t, k).toarray()
    cols = [B]
    for h in range(1, harmonics + 1):
        w = 2 * np.pi * h / period
        cols.append(np.stack([np.cos(w * y), np.sin(w * y)], axis=1))
    return np.concatenate(cols, axis=1), B.shape[1]


def robust_fit(X, d, w, iters=4, n_trend=None, ridge=1e-3):
    """Weighted least squares with Huber reweighting (scene edges make spikes). A small ridge on the
    harmonic columns keeps long periods from trading off against the spline trend.
    Returns (coefficients, weighted RSS, final weights)."""
    ww = np.maximum(w, 1e-9)
    p = X.shape[1]
    reg = np.zeros(p)
    if n_trend is not None and n_trend < p:
        scale = float(np.mean(np.sum(X[:, n_trend:] ** 2, axis=0)))
        reg[n_trend:] = np.sqrt(ridge * scale)
    R = np.diag(reg)
    for _ in range(iters):
        sw = np.sqrt(ww)
        beta, *_ = np.linalg.lstsq(np.vstack([X * sw[:, None], R]), np.r_[d * sw, np.zeros(p)], rcond=None)
        r = d - X @ beta
        s = 1.4826 * np.median(np.abs(r[w > 0])) + 1e-12
        u = np.abs(r) / (1.345 * s)
        ww = np.maximum(w, 1e-9) * np.where(u <= 1, 1.0, 1.0 / u)
    return beta, float(np.sum(ww * r ** 2)), ww


def fit_period(ds, ws, period, harmonics, cfg):
    """Fit trend + harmonics to every plane at one period. Returns (F statistic, RSS, [gain per plane])."""
    n = ds[0].size + 1
    G, nt = gain_basis(n, period, harmonics, cfg["knot_factor"] * period)
    X = G[1:] - G[:-1]                      # model for d(y) = g(y+1) - g(y)
    X0 = X[:, :nt]
    rss0 = rss1 = 0.0
    gains = []
    for d, w in zip(ds, ws):
        beta, r1, ww = robust_fit(X, d, w / max(w.mean(), 1e-9), n_trend=nt)
        sw = np.sqrt(ww)                    # trend-only fit with the same weights, for the F test
        b0, *_ = np.linalg.lstsq(X0 * sw[:, None], d * sw, rcond=None)
        rss0 += float(np.sum(ww * (d - X0 @ b0) ** 2))
        rss1 += r1
        g = G[:, nt:] @ beta[nt:]
        gains.append(g - g.mean())
    p_extra = 2 * harmonics * len(ds)
    dof = len(ds) * (n - 1) - len(ds) * X.shape[1]
    f_stat = ((rss0 - rss1) / p_extra) / (rss1 / max(dof, 1) + 1e-30)
    return float(f_stat), rss1, gains


def n_harmonics(period, cfg):
    return int(max(1, min(cfg["max_harmonics"], np.floor(period / 3))))


# ------------------------------------------------------------------ period
def period_candidates(ds, ws, cfg, n_cand=6):
    """Whitened harmonic-sum spectrum -> candidate fundamental periods (plane rows), strongest first.
    Returns ([(period, harmonic-sum score)], median score)."""
    n = ds[0].size
    pad = 4 * int(2 ** np.ceil(np.log2(n)))
    f = np.fft.rfftfreq(pad)
    Pg = np.zeros(f.size)
    V = np.polynomial.legendre.legvander(np.linspace(-1, 1, n), 3)
    for d, w in zip(ds, ws):
        sw = np.sqrt(np.maximum(w, 1e-9))
        b, *_ = np.linalg.lstsq(V * sw[:, None], d * sw, rcond=None)
        r = (d - V @ b) * (w > 0)
        Pd = np.abs(np.fft.rfft(r * np.hanning(n), pad)) ** 2
        Pg += Pd / np.maximum(4 * np.sin(np.pi * f) ** 2, 1e-12)       # derivative -> gain spectrum
    # whiten: local background over [f/2, 2f], excluding +-2 cycles/frame (the peak's own lobe)
    lp = np.log(Pg + 1e-30)
    cyc = f * n
    bg = np.full_like(lp, np.median(lp))
    excl = 2.0
    for i in range(1, f.size):
        c = cyc[i]
        lo = np.searchsorted(cyc, max(c / 2, 0.5))
        hi = np.searchsorted(cyc, 2 * c + 2 * excl)
        seg = np.r_[lp[lo:np.searchsorted(cyc, c - excl)], lp[np.searchsorted(cyc, c + excl):hi]]
        if seg.size >= 8:
            bg[i] = np.median(seg)
    Wp = np.exp(lp - bg)
    band = np.where((f >= cfg["min_cycles"] / n) & (f <= 1.0 / cfg["min_period_rows"]))[0]
    if band.size < 3:
        return [], 0.0
    hs = np.zeros(band.size)
    for j, i in enumerate(band):
        K = n_harmonics(1 / f[i], cfg)
        idx = [int(round(i * k)) for k in range(1, min(K, 4) + 1) if int(round(i * k)) < f.size]
        hs[j] = np.mean(Wp[idx])
    peaks = [j for j in range(1, hs.size - 1) if hs[j] >= hs[j - 1] and hs[j] >= hs[j + 1]]
    peaks.sort(key=lambda j: -hs[j])
    return [(1.0 / f[band[j]], float(hs[j])) for j in peaks[:n_cand]], float(np.median(hs))


def harmonic_energy(ds, ws, period, K, cfg):
    """Energy of each harmonic (summed over planes) in the gain domain."""
    n = ds[0].size + 1
    G, nt = gain_basis(n, period, K, cfg["knot_factor"] * period)
    X = G[1:] - G[:-1]
    e = np.zeros(K)
    for d, w in zip(ds, ws):
        beta, _, _ = robust_fit(X, d, w / max(w.mean(), 1e-9), n_trend=nt)
        e += (beta[nt:].reshape(K, 2) ** 2).sum(axis=1)
    return e


def refine_period(ds, ws, p0, K, cfg):
    """Minimum of the fit's RSS within +-3% of p0 (25-point grid, then 11 points around the best).
    A wider range finds worse minima at 3-4 cycles per frame (the trend spline biases the cost)."""
    def cost(p):
        return fit_period(ds, ws, p, K, cfg)[1]
    grid = np.linspace(p0 * 0.97, p0 * 1.03, 25)
    best = grid[int(np.argmin([cost(p) for p in grid]))]
    step = grid[1] - grid[0]
    grid = np.linspace(best - step, best + step, 11)
    return float(grid[int(np.argmin([cost(p) for p in grid]))])


def resolve_subharmonic(ds, ws, period, K, cfg):
    """If the model at `period` only uses every m-th harmonic, the true period is period / m."""
    for _ in range(3):
        e = harmonic_energy(ds, ws, period, K, cfg)
        changed = False
        for m in (2, 3):
            if K < m or period / m < cfg["min_period_rows"]:
                continue
            if e[m - 1::m].sum() / (e.sum() + 1e-30) > 0.75:
                period = refine_period(ds, ws, period / m, n_harmonics(period / m, cfg), cfg)
                K = n_harmonics(period, cfg)
                changed = True
                break
        if not changed:
            break
    return period, K


# ------------------------------------------------------------------ checks
def correction_help(greens, gains, white, noise_floor, cfg):
    """Median over column strips of MAD(d - dg) / MAD(d): ~0.9 for a correct fit, ~1 when the fit
    does not match the data (e.g. the period off by ~9% at 4 cycles drifts out of phase)."""
    edges = np.linspace(0, greens[0].shape[1], cfg["n_strips"] + 1).astype(int)
    out = []
    for s in range(cfg["n_strips"]):
        num = den = 0.0
        for p, g in zip(greens, gains):
            d, w = row_log_gradient(p, white, noise_floor, slice(edges[s], edges[s + 1]))
            m = w > 0
            if m.sum() < 20:
                continue
            r = d - (g[1:] - g[:-1])
            den += np.median(np.abs(d[m] - np.median(d[m])))
            num += np.median(np.abs(r[m] - np.median(r[m])))
        if den > 0:
            out.append(num / den)
    return float(np.median(out)) if out else 1.0


def strip_consistency(greens, white, noise_floor, period, K, cfg, return_per_strip=False):
    """Fit the banding independently in column strips; median pairwise correlation (>= 0).
    Flicker is the same in every strip; periodic scene texture lives in one region only.
    With return_per_strip: also each strip's median correlation with the others."""
    edges = np.linspace(0, greens[0].shape[1], cfg["n_strips"] + 1).astype(int)
    profiles = []
    for s in range(cfg["n_strips"]):
        sl = slice(edges[s], edges[s + 1])
        dd, ww = [], []
        for g in greens:
            d, w = row_log_gradient(g, white, noise_floor, sl)
            if w.sum() > 0:
                dd.append(d); ww.append(w)
        if dd:
            profiles.append(np.mean(fit_period(dd, ww, period, K, cfg)[2], axis=0))
    if len(profiles) < 2:
        return (0.0, []) if return_per_strip else 0.0
    cs = [np.corrcoef(profiles[i], profiles[j])[0, 1]
          for i in range(len(profiles)) for j in range(i + 1, len(profiles))]
    if return_per_strip:
        C = np.corrcoef(np.stack(profiles))
        per = [float(np.nanmedian(np.delete(C[i], i))) for i in range(len(profiles))]
        return float(max(0.0, np.nanmedian(cs))), per
    return float(max(0.0, np.nanmedian(cs)))


# ------------------------------------------------------------------ analysis
def analyze_planes(planes, white, noise_floor, cfg=None, green_idx=(1, 2), row_scale=2):
    """Global analysis of same-shaped linear planes whose rows are readout rows (row_scale sensor
    rows per plane row). Returns (info dict, [PlaneFit] or None)."""
    cfg = {**GLOBAL_DEFAULTS, **(cfg or {})}
    ds, ws = zip(*(row_log_gradient(p, white, noise_floor) for p in planes))
    ds, ws = list(ds), list(ws)
    n = ds[0].size + 1
    info = dict(cycles_per_frame=0.0, period_sensor_rows=0.0, amplitude_stops=0.0,
                prominence=0.0, f_stat=0.0, consistency=0.0, harmonics=0)
    if sum(w.sum() for w in ws) == 0:
        return dict(banded=False, reason="no usable pixels", **info), None
    cands, _ = period_candidates(ds, ws, cfg)
    if not cands:
        return dict(banded=False, reason="frame too short for period search", **info), None
    excl = cfg.get("exclude_periods") or ()            # handled by an earlier stage (plane rows)
    cands = [(p, h) for p, h in cands if not any(abs(p - e) / e < 0.03 for e in excl)]
    if not cands:
        return dict(banded=False, reason="only already-corrected periods", validated=[], candidates=[], **info), None
    # the strongest peaks in order; the first that passes every check wins. A sensor pattern
    # (A6700: exact 18 / 24 / 21.3-row lines) can be the strongest peak and fail strip consistency
    first, validated = None, []
    for p0, hs in cands[: cfg["n_global_candidates"]]:
        res = _evaluate_candidate(planes, ds, ws, n, p0, hs, white, noise_floor, cfg, green_idx, row_scale, info)
        first = first or res
        if res[0]["banded"]:
            break
        if res[0]["local_validated"]:
            validated.append((res[0]["period_sensor_rows"], res[0]["strip_agree"], [f.gain_log for f in res[1]]))
    else:
        res = first
    res[0]["validated"] = validated
    res[0]["candidates"] = [(round(row_scale * p, 2), round(h, 2)) for p, h in cands if h >= cfg["min_prominence"]]
    return res


def _evaluate_candidate(planes, ds, ws, n, p0, hs, white, noise_floor, cfg, green_idx, row_scale, info0):
    """Fit one candidate period (fundamental vs sub-harmonic settled here) and run every check."""
    info = dict(info0)
    K = n_harmonics(p0, cfg)
    period = refine_period(ds, ws, p0, K, cfg)
    period, K = resolve_subharmonic(ds, ws, period, K, cfg)
    f_stat, _, gains = fit_period(ds, ws, period, K, cfg)
    greens = [planes[i] for i in green_idx]
    amps = [float((g.max() - g.min()) / np.log(2)) for g in gains]
    info.update(prominence=round(hs, 2), cycles_per_frame=round(n / period, 3),
                period_sensor_rows=round(row_scale * period, 2), harmonics=K, f_stat=round(f_stat, 2),
                amplitude_stops=round(max(amps), 4))
    info["consistency"] = round(strip_consistency(greens, white, noise_floor, period, K, cfg), 3)
    per_strip = []
    if info["consistency"] < cfg["min_consistency"]:      # finer strips for the uneven-light test
        _, per_strip = strip_consistency(greens, white, noise_floor, period, K,
                                         {**cfg, "n_strips": cfg["agree_strips"]}, return_per_strip=True)
    info["strip_agree"] = round(float(np.mean([c >= cfg["min_consistency"] for c in per_strip])) if per_strip else 0.0, 3)
    info["help_ratio"] = round(correction_help(greens, [gains[i] for i in green_idx], white, noise_floor, cfg), 3)
    checks = [
        (info["cycles_per_frame"] >= cfg["min_cycles"], "too few cycles"),
        (hs >= cfg["min_prominence"], "no clear periodic peak"),
        (f_stat >= cfg["min_f_stat"], "periodic model not significant"),
        (info["consistency"] >= cfg["min_consistency"], "strips disagree (scene texture, not flicker)"),
        (info["amplitude_stops"] >= cfg["min_amplitude"], "banding too weak to matter"),
        (info["amplitude_stops"] <= cfg["max_amplitude"], "implausible fit"),
        (info["help_ratio"] <= cfg["max_help_ratio"], "correction does not reduce banding in the strips"),
    ]
    failed = [msg for ok, msg in checks if not ok]
    # everything passes except the overall consistency, and most strips agree: not safe as one gain
    # per row, but a validated period for the scaled correction (the help check is not applied to it)
    info["local_validated"] = bool([m for m in failed if m != checks[6][1]] == [checks[3][1]]
                                   and info["strip_agree"] >= cfg["min_strip_agree"])
    return (dict(banded=not failed, reason="; ".join(failed) or "flicker banding", **info),
            [PlaneFit(a, g) for a, g in zip(amps, gains)])


# ------------------------------------------------------------------ stage interface
class GlobalResult:
    """Lines found by the global stage, their gains, and periods proposed to the local stage."""

    def __init__(self, lines, gains, candidates=()):
        self.lines = lines
        self._g = gains                        # per plane: rows (uniform) or rows x cols (scaled)
        self.candidates = list(candidates)     # (readout-row period, prominence) not removed here

    def gain(self, c, width):
        """Log-gain map for plane c (rows x 1 broadcasts over columns), or 0."""
        if self._g is None:
            return np.zeros((1, 1), np.float32)
        g = self._g[c].astype(np.float32)
        return g if g.ndim == 2 else g[:, None]


def global_pass(planes, valids, white, noise_floor, min_period, row_scale, cfg, exclude=()):
    """Stage 1. cfg: the local-stage settings (strip layout for the scaled correction).
    exclude: sensor-row periods already removed by the mains stage."""
    from .pipeline import Line
    info, fits = analyze_planes(planes, white, noise_floor,
                                cfg=dict(min_period_rows=min_period, min_cycles=3.0,
                                         exclude_periods=[e / row_scale for e in exclude]),
                                green_idx=(1, 2) if len(planes) == 4 else (1, 1), row_scale=row_scale)
    line = Line(period_rows=round(info["period_sensor_rows"], 2), snr=round(info["prominence"], 1),
                coherence=round(info["consistency"], 3), accepted=bool(info["banded"]),
                z=round(info["f_stat"], 2), cycles=round(info["cycles_per_frame"], 1), kind="global")
    if info["banded"] and fits is not None:
        line.peak_amp_stops = round(info["amplitude_stops"], 3)
        line.coverage_pct = 100.0
        return GlobalResult([line], [f.gain_log for f in fits])
    lines = [line] if info["cycles_per_frame"] else []
    for per, agree, gains in info.get("validated", [])[:1]:
        maps, sc = scaled_waveform(planes, valids, gains, per / row_scale, cfg)
        if maps is None:
            continue
        lines.append(Line(period_rows=round(per, 2), snr=round(info["prominence"], 1), coherence=agree,
                          accepted=True, z=round(info["f_stat"], 2),
                          cycles=round(planes[0].shape[0] * row_scale / per, 1),
                          peak_amp_stops=round(float(max(np.ptp(m) for m in maps) / np.log(2)), 3),
                          coverage_pct=round(100 * float((sc > 0.1).mean()), 1), kind="global-scaled"))
        return GlobalResult(lines, maps, info.get("candidates", []))
    # rejected: the prominent periods go to the local stage as proposals
    return GlobalResult(lines, None, info.get("candidates", []))


def scaled_waveform(planes, valids, gains, period_plane, cfg):
    """Per-plane maps s_c(x) * g_c(y): s from a weighted regression of each strip's high-passed log
    profile onto the high-passed frame waveform, clipped to [0, 1.5] and smoothed across strips.
    Returns (maps, scales) or (None, None) when nothing is left."""
    n_strips = max(4, int(round(1 / cfg["strip_frac"])))
    maps, scales = [], []
    for p, v, g in zip(planes, valids, gains):
        prof, w, centers = strip_profiles(p, v, n_strips, cfg["block"], cfg["trim"])
        sig = 1.5 * period_plane
        ph = prof - gaussian_filter1d(prof, sig, axis=1, mode="nearest")
        gh = g - gaussian_filter1d(g, sig, mode="nearest")
        s = np.clip((w * ph * gh[None]).sum(1) / ((w * gh[None] ** 2).sum(1) + 1e-12), 0, 1.5)
        s = gaussian_filter1d(np.where(w.mean(1) > 0.2, s, 0.0), 1.0, mode="nearest")
        sx = np.interp(np.arange(p.shape[1]), centers, s).astype(np.float32)
        maps.append(g.astype(np.float32)[:, None] * sx[None, :])
        scales.append(s)
    scales = np.stack(scales)
    if not (scales > 0.1).any():
        return None, None
    return maps, scales
