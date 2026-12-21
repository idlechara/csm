"""Stage 2: fixture by fixture (PWM lights at their own frequency, lighting part of the frame).

Each fixture i writes its own row-periodic gain into the area it lights:

    I(y, x) = sum_i  L_i(y, x) * f_i(t(y))        t(y) = readout time of row y

f_i depends on the row only: at a given row every column sees the same flicker phase of fixture
i, while its strength varies across the frame with that fixture's share of the light.

Per colour plane and overlapping column strip:
  1. log-gain profile p(y) (profiles.strip_profiles);
  2. line detection: whitened power spectra of all strips summed incoherently (a fixture lighting
     10% of the frame still counts) or a strong peak in any single strip;
  3. for each line, complex demodulation of every strip profile: a(y) = A(y) exp(i phi(y));
  4. physics test: the phase must be the same in every strip and channel at a given row; lines
     whose phase is not coherent are scene texture and are rejected;
  5. amplitude per strip = projection on the local phase, shrunk where it is not above the noise
     measured just off the line; interpolated across columns. Harmonics 2..3 of an accepted line
     get the same test (PWM is not a sine).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .profiles import strip_profiles

LOCAL_DEFAULTS = dict(
    strip_frac=0.04,        # strip width as a fraction of the frame width (50% overlap)
    trim=None,              # None = median across blocks; 0.25 = 25% trimmed mean
    block=8,                # block-mean width inside a strip (plane pixels)
    min_period=6.0,         # plane rows; shorter is beyond what can be resolved
    max_period=400.0,
    detect_hp_sigma=60.0,   # high-pass (plane rows) before line detection
    max_candidates=6,       # spectral lines tested for phase coherence
    detect_snr_sum=2.0,     # whitened incoherent-sum peak to propose a line
    detect_snr_max=25.0,    # or: whitened peak in at least one strip (small fixtures)
    env_periods=3.0,        # envelope smoothing (sigma) in periods: how fast A(y) may change
    min_coherence=0.6,      # phase agreement across strips (0 = random, 1 = identical)
    min_z=4.0,              # coherence x sqrt(independent cells) (tools/calib_v2.py)
    sig_k=2.5,              # cells above k x noise count as significant
    shrink_k=1.5,           # amplitude shrinkage: a -> a (1 - (k noise / a)^2)+
    harmonics=3,            # also remove harmonics 2..n of an accepted line
    phase_strips=1.5,       # sigma (strips) of the local phase used by the correction
    max_gain_stops=1.5,     # never apply more than this
)


def whitened_log_spectra(P, f, fmin, fmax, n_grid=1500):
    """Power spectra (k x F) resampled on a log-frequency grid, each divided by its local
    background (median over x1.5 either side, excluding +-8%). Returns (grid, whitened)."""
    from scipy.ndimage import median_filter
    g = np.exp(np.linspace(np.log(fmin), np.log(fmax), n_grid))
    L = np.log(np.stack([np.interp(g, f, p) for p in P]) + 1e-30)
    step = np.log(g[1] / g[0])
    half = int(np.log(1.5) / step)
    hole = int(np.log(1.08) / step)
    fp = np.ones((1, 2 * half + 1), bool)
    fp[0, half - hole: half + hole + 1] = False
    return g, np.exp(L - median_filter(L, footprint=fp, mode="nearest"))


def detect_lines(profiles, weights, cfg, exclude_periods=(), exclude_tol=0.04):
    """Candidate line periods (plane rows) with their score, strongest first. Two statistics on
    whitened spectra: the incoherent sum over all strips (large fixtures) and the max over strips
    (small fixtures). These are only proposals; the phase-coherence test decides."""
    H = profiles[0].shape[1]
    pad = 2 * int(2 ** np.ceil(np.log2(H)))
    f = np.fft.rfftfreq(pad)
    win = np.hanning(H)
    specs, sws = [], []
    for prof, w in zip(profiles, weights):
        hp = (prof - gaussian_filter1d(prof, cfg["detect_hp_sigma"], axis=1)) * (w > 0)
        specs.append(np.abs(np.fft.rfft(hp * win, pad, axis=1)) ** 2)
        sws.append(w.mean(axis=1))
    P = np.concatenate(specs)
    sw = np.concatenate(sws)
    fmin, fmax = max(1 / cfg["max_period"], 3 / H), 1 / cfg["min_period"]
    g, Wsum = whitened_log_spectra((sw[:, None] * P).sum(0, keepdims=True), f, fmin, fmax)
    Ps = P[sw > 0.3]
    Wmax = whitened_log_spectra(Ps, f, fmin, fmax)[1].max(axis=0) if len(Ps) else np.zeros_like(g)
    score = np.maximum(Wsum[0] / cfg["detect_snr_sum"], Wmax / cfg["detect_snr_max"])
    peaks = [i for i in range(1, g.size - 1) if score[i] >= score[i - 1] and score[i] >= score[i + 1] and score[i] >= 1]
    out = []
    for i in sorted(peaks, key=lambda i: -score[i]):
        per = 1 / g[i]
        if any(abs(per - e) / e < exclude_tol for e in exclude_periods):
            continue
        if any(abs(per - q) / q < 0.06 for q, _ in out):
            continue
        out.append((per, float(score[i])))
        if len(out) >= cfg["max_candidates"]:
            break
    return out


def demodulate(prof, w, y, period, cfg, spacing=1.0):
    """Complex envelope a(y) of the component at `period` (readout rows) and its weight.
    prof: strips x plane rows; y: readout row of each plane row; spacing: readout rows per plane row."""
    f0 = 1.0 / period
    hp = prof - gaussian_filter1d(prof, 1.5 * period / spacing, axis=1)
    z = hp * np.exp(-2j * np.pi * f0 * y)[None, :]
    sig = cfg["env_periods"] * period / spacing
    num = gaussian_filter1d((z * w).real, sig, axis=1) + 1j * gaussian_filter1d((z * w).imag, sig, axis=1)
    den = gaussian_filter1d(w, sig, axis=1)
    return 2 * num / np.maximum(den, 1e-3), den


def local_pass(planes, valids, rows_coords, cfg, exclude_periods=(), exclude_tol=0.04, extra_periods=(),
               only_periods=None):
    """Stage 2 on linear planes (same width); rows_coords: readout row of each plane row.
    exclude_periods: readout-row periods already removed; extra_periods: (period, score) proposals
    from the global stage; only_periods: test these periods only (diagnostics).
    Returns (lines, correction) where correction(c) is the log-gain map of plane c or None."""
    from .pipeline import Line
    W = planes[0].shape[1]
    n_strips = max(4, int(round(1 / cfg["strip_frac"])))
    profs, wts, centers = [], [], None
    for p, v in zip(planes, valids):
        pr, w, centers = strip_profiles(p, v, n_strips, cfg["block"], cfg["trim"])
        profs.append(pr)
        wts.append(w)
    spacing = float(np.median(np.diff(rows_coords[0])))          # readout rows per plane row
    if only_periods is None:
        cands = detect_lines(profs, wts, cfg, exclude_periods=[e / spacing for e in exclude_periods],
                             exclude_tol=exclude_tol)
    else:
        cands = [(p / spacing, float("nan")) for p in only_periods]
    for per, prom in extra_periods:                               # proposals from the global stage
        pp = per / spacing
        if not (cfg["min_period"] <= pp <= cfg["max_period"]):
            continue
        if any(abs(pp - e / spacing) / (e / spacing) < exclude_tol for e in exclude_periods):
            continue
        if any(abs(pp - q) / q < 0.06 for q, _ in cands):
            continue
        cands.append((pp, float(prom)))

    def estimate(period):
        """Coherence, z, cycles, local phase and amplitude per plane x strip x row at `period`."""
        A, N, Wd = [], [], []
        for pr, w, y in zip(profs, wts, rows_coords):
            a, den = demodulate(pr, w, y, period, cfg, spacing)
            noise = [np.abs(demodulate(pr, w, y, period * k, cfg, spacing)[0]) for k in (0.8, 0.88, 1.12, 1.25)]
            A.append(a); N.append(np.median(np.stack(noise), axis=0) + 1e-6); Wd.append(den)
        A, N, Wd = np.stack(A), np.stack(N), np.stack(Wd)          # planes x strips x rows
        u = (Wd > 0.2) / N ** 2
        phase = np.angle((u * A).sum(axis=(0, 1)))
        sig = (np.abs(A) / N > cfg["sig_k"]) & (Wd > 0.2)
        proj = A * np.exp(-1j * phase)[None, None, :]
        coh = 0.0 if sig.sum() < 20 else \
            float(np.abs((proj * sig / N).sum()) / ((np.abs(A) * sig / N).sum() + 1e-12))
        corr_rows = 2.5 * cfg["env_periods"] * period / spacing   # envelope correlation length
        n_eff = float(sig.any(axis=0).sum()) / 2 / corr_rows       # strips overlap 50%
        z = coh * np.sqrt(max(n_eff, 1e-9))
        rows_sig = np.where(sig.any(axis=(0, 1)))[0]
        cycles = (np.ptp(rows_sig) * spacing / period) if rows_sig.size else 0.0
        # the correction uses a LOCAL phase (neighbouring strips, all channels): two fixtures with
        # nearly the same PWM frequency drift apart in phase across the frame
        S_loc = (u * A).sum(axis=0)
        S_loc = gaussian_filter1d(S_loc.real, cfg["phase_strips"], axis=0) + \
            1j * gaussian_filter1d(S_loc.imag, cfg["phase_strips"], axis=0)
        r = (A * np.exp(-1j * np.angle(S_loc))[None]).real
        shrink = np.clip(1 - (cfg["shrink_k"] * N / np.maximum(np.abs(r), 1e-9)) ** 2, 0, 1)
        amp = np.clip(r * shrink * (Wd > 0.2), 0, None)
        amp = gaussian_filter1d(amp, 1.0, axis=1)                  # smooth across strips
        return coh, z, cycles, np.angle(S_loc), amp

    lines, comps = [], []
    for per_plane_rows, snr in sorted(cands, key=lambda c: -c[0]):    # fundamentals before harmonics
        period = per_plane_rows * spacing
        if any(abs(period - p0) / p0 < 0.03 for p0, *_ in comps):
            continue                                                  # already removed as a harmonic
        coh, z, cycles, phase, amp = estimate(period)
        accepted = bool(coh >= cfg["min_coherence"] and z >= cfg["min_z"])
        line = Line(period_rows=round(period, 2), snr=round(snr, 1), coherence=round(coh, 3),
                    accepted=accepted, z=round(float(z), 2), cycles=round(float(cycles), 1))
        if accepted:
            comps.append((period, phase, amp))
            total = amp.copy()
            for h in range(2, cfg["harmonics"] + 1):                  # same test at the known harmonics
                ph_ = period / h
                if ph_ / spacing < cfg["min_period"]:
                    break
                hc, hz, _, hphase, hamp = estimate(ph_)
                if hc >= cfg["min_coherence"] and hz >= 0.5 * cfg["min_z"]:
                    comps.append((ph_, hphase, hamp))
                    total = total + hamp
            line.peak_amp_stops = round(float(2 * total.max() / np.log(2)), 3)
            line.coverage_pct = round(100 * float((amp > 0).mean()), 1)
        lines.append(line)

    def correction(c):
        if not comps:
            return None
        y = rows_coords[c]
        x = np.arange(W, dtype=np.float64)
        M = np.zeros((centers.size, W), np.float32)                 # strip centres -> columns (linear)
        k = np.clip(np.searchsorted(centers, x) - 1, 0, centers.size - 2)
        t = np.clip((x - centers[k]) / (centers[k + 1] - centers[k]), 0, 1)
        M[k, np.arange(W)] = 1 - t
        M[k + 1, np.arange(W)] += t
        out = np.zeros((y.size, W), np.float32)
        for period, phase, amp in comps:
            za = amp[c] * np.exp(1j * phase)                          # strips x rows
            zx = (za.real.T.astype(np.float32) @ M) + 1j * (za.imag.T.astype(np.float32) @ M)
            out += (zx * np.exp(2j * np.pi * y / period)[:, None]).real.astype(np.float32)
        lim = cfg["max_gain_stops"] * np.log(2) / 2
        return np.clip(out, -lim, lim)

    return lines, correction
