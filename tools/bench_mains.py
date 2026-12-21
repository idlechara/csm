#!/usr/bin/env python3
"""Ground-truth benchmark on REAL A6700 mosaics with simulated venue flicker.

Base frames: real clean ARWs (scene, noise, sensor fixed pattern are real). Banding is
simulated physically and applied to the black-subtracted mosaic, per Bayer plane:

    G_c(x, y) = 1 + sum_i m_i(x, y) * k_ic * (f_i(y) - 1)

  m_i   share of fixture i in the light at (x, y) (0..1): soft spot, half frame, sharp lamp
  k_ic  colour of fixture i in plane c
  f_i   the fixture's light waveform integrated over the exposure window of row y
        (electronic shutter: row y starts at y * t_row; t_row from the mains period P0)

Waveforms: 100 Hz mains through a leading-edge (triac) dimmer with phase cut alpha and a
driver low-pass tau, a sinusoidal ripple, or PWM. Truth = log G_c per plane.

Score per case (valid pixels only, banding scale only: residual high-passed along rows):
  truth_cst  rms of the true banding (stops x 100)
  resid_cst  rms of (truth - applied correction)
  removed    1 - resid/truth
For the clean case: applied_cst = rms of the applied correction (false-positive damage).

    python tools/bench_mains.py [--config cfg.json] [--cases a,b] [--bases DSC02220] [-j 8]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")      # many workers: keep BLAS from oversubscribing the cores
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out", "bench")
BASES = {   # file (or "synthetic"), simulated mains period (sensor rows): inside the stage prior 628-665
    "DSC02220": ("test_photos_raw/DSC02220.ARW", 652.0),
    "DSC01849": ("test_photos_raw/DSC01849.ARW", 638.0),
    "synth": ("synthetic", 645.0),       # flicker-free gig-like scene, A6700 size, shot + read noise
}
# The real bases are not flicker-free: the venue's own faint ~635-row mains flicker is in them.
# The score is therefore the response to the INJECTED banding: truth - (g(base + band) - g(base)).


def load_base(name):
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, f"{name}_cfa.npy")
    if BASES[name][0] == "synthetic":
        import synthetic as T
        white = float(T.WHITE14 - T.BLACK)
        if os.path.exists(cache):
            return np.load(cache), white
        import cv2
        sc = T.fallback_scene().transpose(1, 0, 2)                     # landscape
        sc = cv2.resize(sc, (6240, 4168), interpolation=cv2.INTER_LINEAR)
        sc = np.where(sc <= 0.04045, sc / 12.92, ((sc + 0.055) / 1.055) ** 2.4).astype(np.float32)
        T.rng = np.random.default_rng(11)
        cfa = np.maximum(T.make_raw(sc, None, photons_at_white=2000.0, read_noise=4.0), 0).astype(np.float32)
        np.save(cache, cfa)
        return cfa, white
    path = os.path.join(ROOT, BASES[name][0])
    clean = os.path.join(OUT, f"{name}_cleaned_cfa.npy")
    if os.path.exists(clean):                    # the base's own venue flicker removed (see below)
        import rawpy
        with rawpy.imread(path) as raw:
            black = np.array(raw.black_level_per_channel, dtype=np.float32)
            return np.load(clean), float(raw.white_level) - float(black.max())
    import rawpy
    with rawpy.imread(path) as raw:
        black = np.array(raw.black_level_per_channel, dtype=np.float32)
        white = float(raw.white_level) - float(black.max())
        if os.path.exists(cache):
            return np.load(cache), white
        blk = black[raw.raw_colors_visible]
        cfa = np.maximum(raw.raw_image_visible.astype(np.float32) - blk, 0)
    np.save(cache, cfa)
    # The real bases carry the venue's own faint ~645-row mains flicker. Injecting a synthetic band
    # at a nearby period would beat against it, so remove it once with the mains stage (cached).
    import csm as db
    planes, idx, lines, gains = db.analyze_mosaic(cfa, white, {**db.DEFAULTS, "global": False, "local": False})
    if gains is not None:
        for (i, j), p, g in zip(idx, planes, gains):
            cfa[i::2, j::2] = np.minimum(p * np.exp(-db.shoulder_gain(p, g, white)), white)
    np.save(clean, cfa)
    return cfa, white


# ------------------------------------------------------------------ light waveforms
def light_triac(t, alpha, tau):
    """100 Hz: rectified 50 Hz sine, leading-edge phase cut at alpha (rad, 0..pi), driver low-pass tau (s)."""
    ph = (t * 100.0) % 1.0 * np.pi                       # 0..pi within each half cycle
    v = np.where(ph >= alpha, np.sin(ph), 0.0)
    return _lowpass(t, v, tau)


def light_ripple(t, depth):
    return 1.0 + depth * np.cos(2 * np.pi * 100.0 * t)


def light_pwm(t, f, duty):
    return (((t * f) % 1.0) < duty).astype(np.float64)


def _lowpass(t, v, tau):
    if tau <= 0:
        return v
    from scipy.signal import lfilter           # t starts 20 ms early: the filter settles before row 0
    dt = t[1] - t[0]
    a = dt / (tau + dt)
    return lfilter([a], [1, a - 1], v)


def row_waveform(n_rows, P0, exposure_s, light, phase_s=0.0):
    """Mean light over each row's exposure window (normalised to mean 1). Row 0 starts at phase_s."""
    t_row = 0.01 / P0                                    # 100 Hz period spans P0 rows
    dt = 2e-6
    t_end = phase_s + n_rows * t_row + exposure_s
    t = np.arange(phase_s - 0.02, t_end + dt, dt)
    L = light(t)
    C = np.concatenate([[0.0], np.cumsum(L) * dt])
    t0 = phase_s + np.arange(n_rows) * t_row
    i0 = np.searchsorted(t, t0)
    i1 = np.searchsorted(t, t0 + exposure_s)
    f = (C[i1] - C[i0]) / exposure_s
    return f / f.mean()


# ------------------------------------------------------------------ share maps (sensor coords)
def soft_blob(H, W, cy, cx, ry, rx):
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    return np.exp(-0.5 * (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2))


def half(H, W, left=True, edge=0.5, soft=0.08):
    x = np.arange(W, dtype=np.float32) / W
    s = 1 / (1 + np.exp(-(x - edge) / soft))
    s = 1 - s if left else s
    return np.broadcast_to(s[None, :], (H, W)).astype(np.float32)


def sharp_ellipse(H, W, cy, cx, ry, rx, blur=6):
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    m = ((((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1).astype(np.float32)
    return gaussian_filter(m, blur)


# ------------------------------------------------------------------ cases
def make_case(name, H, W, P0, seed=0):
    """Returns list of (share map (H, W) sensor, colour (R, G, B), row waveform (H,))."""
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 0.01)
    # exposures scaled so that the exposure spans as many rows as on the real camera (t_row = 10 ms / 641)
    E120, E160, E1250 = (np.array([1 / 120, 1 / 160, 1 / 1250]) * 641 / P0).tolist()
    tri = lambda a, tau=3e-4: (lambda t: light_triac(t, a * np.pi, tau))
    fx = []
    if name == "mains_whole":            # like _DSC2708: one dimmed rig over the whole stage
        fx.append((np.full((H, W), 0.85, np.float32), (1.0, 0.9, 1.0), row_waveform(H, P0, E120, tri(0.45), ph)))
    elif name == "two_fixtures":         # like _DSC2696: two rigs on the same mains, different dimmer levels
        fx.append((half(H, W, True, 0.45, 0.07) * 0.9, (0.9, 0.5, 1.0), row_waveform(H, P0, E120, tri(0.3), ph)))
        fx.append((half(H, W, False, 0.45, 0.07) * 0.8, (1.0, 0.8, 0.5), row_waveform(H, P0, E120, tri(0.7), ph)))
    elif name == "lamp":                 # like DSC02280: the band cuts a visible lamp (deep notch), weak elsewhere
        fx.append((sharp_ellipse(H, W, 0.3 * H, 0.82 * W, 0.22 * H, 0.15 * W) * 0.7, (1.0, 0.85, 0.3),
                   row_waveform(H, P0, E120, tri(0.75, 1e-4), ph)))
        fx.append((np.full((H, W), 0.25, np.float32), (1.0, 1.0, 1.0), row_waveform(H, P0, E120, tri(0.2), ph)))
    elif name == "pwm_local":            # like _DSC1214 / _DSC2567: ~1.2 kHz PWM fixture, right side
        fx.append((soft_blob(H, W, 0.45 * H, 0.75 * W, 0.35 * H, 0.25 * W) * 0.9, (1.0, 0.3, 0.2),
                   row_waveform(H, P0, E160, lambda t: light_pwm(t, 1200.0 * 641 / P0, 0.3), ph)))
    elif name == "mains_plus_pwm":
        fx.append((np.full((H, W), 0.5, np.float32), (1.0, 1.0, 1.0), row_waveform(H, P0, E120, tri(0.45), ph)))
        fx.append((soft_blob(H, W, 0.45 * H, 0.75 * W, 0.35 * H, 0.25 * W) * 0.9, (1.0, 0.3, 0.2),
                   row_waveform(H, P0, E160, lambda t: light_pwm(t, 1200.0 * 641 / P0, 0.3), ph)))
    elif name == "faint_sharp":          # like the red star wall: 1/1250, faint, part of the frame
        fx.append((soft_blob(H, W, 0.5 * H, 0.65 * W, 0.4 * H, 0.3 * W) * 0.07, (1.0, 0.2, 0.2),
                   row_waveform(H, P0, E1250, tri(0.5, 2e-4), ph)))
    elif name == "ripple_whole":         # gentle LED driver ripple, whole frame
        fx.append((np.full((H, W), 1.0, np.float32), (1.0, 1.0, 1.0), row_waveform(H, P0, E160, lambda t: light_ripple(t, 0.35), ph)))
    elif name == "clean":
        pass
    else:
        raise KeyError(name)
    return fx


def prepare(case, cfa0, white, P0, seed=0):
    """(scene mosaic, fixtures). 'lamp_bright': a self-luminous lamp (like the DSC02280 globe) adds its
    own light E, flickering deeply; its share of the light at each pixel is E / (scene + E)."""
    H, W = cfa0.shape
    if case != "lamp_bright":
        return cfa0, make_case(case, H, W, P0, seed)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 0.01)
    shape = sharp_ellipse(H, W, 0.3 * H, 0.8 * W, 0.2 * H, 0.13 * W, blur=8)
    col = np.array([1.0, 0.85, 0.35])
    cidx = np.array([[0, 1], [1, 2]])
    E = np.zeros_like(cfa0)
    for i in (0, 1):
        for j in (0, 1):
            E[i::2, j::2] = 0.45 * white * col[cidx[i, j]] * shape[i::2, j::2]
    base = np.minimum(cfa0 + E, white)
    share = np.where(base > 0, E / np.maximum(base, 1e-6), 0).astype(np.float32)
    f = row_waveform(H, P0, 1 / 120 * 641 / P0, lambda t: light_triac(t, 0.55 * np.pi, 1e-4), ph)
    return base, [(share, (1.0, 1.0, 1.0), f)]


CASES = ["mains_whole", "two_fixtures", "lamp", "lamp_bright", "pwm_local", "mains_plus_pwm", "faint_sharp",
         "ripple_whole", "clean"]


def truth_planes(fx, H, W):
    """log G per Bayer plane (raster order (0,0) (0,1) (1,0) (1,1) = R G1 G2 B)."""
    cidx = [0, 1, 1, 2]
    out = []
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        G = np.ones((H // 2, W // 2), np.float32)
        for m, col, f in fx:
            G += m[i::2, j::2] * col[cidx[k]] * (f[i::2, None] - 1).astype(np.float32)
        out.append(np.log(np.maximum(G, 1e-3)))
    return out


def run_base(args):
    """Pipeline on the untouched base: its own correction (real bases carry real flicker)."""
    base, cfg, tag = args
    import csm as db
    cfa0, white = load_base(base)
    planes, idx, lines, gains = db.analyze_mosaic(cfa0, white, cfg)
    f = os.path.join(OUT, f"_gbase_{tag}_{base}.npz")
    if gains is None:
        np.savez(f, none=1)
    else:
        np.savez(f, *[g.astype(np.float32) for g in gains])
    return base, [f"{l.kind}:{l.period_rows:.0f}" for l in lines if l.accepted]


def _load_gbase(base, tag):
    z = np.load(os.path.join(OUT, f"_gbase_{tag}_{base}.npz"))
    return None if "none" in z.files else [z[f"arr_{i}"] for i in range(4)]


def run_case(args):
    base, case, cfg, seed, tag = args
    import csm as db
    cfa0, white = load_base(base)
    H, W = cfa0.shape
    P0 = BASES[base][1]
    cfa0, fx = prepare(case, cfa0, white, P0, seed)
    tg = truth_planes(fx, H, W)
    gb = _load_gbase(base, tag) if case != "lamp_bright" else None   # the base changed: no base response
    if case == "clean":
        gains, lines, dt = gb, [], 0.0
        idx = [(0, 0), (0, 1), (1, 0), (1, 1)]
    else:
        cfa = cfa0.copy()
        for (i, j), g in zip([(0, 0), (0, 1), (1, 0), (1, 1)], tg):
            cfa[i::2, j::2] = np.minimum(cfa0[i::2, j::2] * np.exp(g), white)
        t0 = time.time()
        planes, idx, lines, gains = db.analyze_mosaic(cfa, white, cfg)
        dt = time.time() - t0
    sig = P0 / 2                                         # plane rows: keeps the fundamental, drops scene-scale drift
    num = den = app = 0.0
    n = 0
    hp = lambda a: a - gaussian_filter1d(a, sig, axis=0, mode="nearest")
    for k, (i, j) in enumerate(idx):
        base_p = cfa0[i::2, j::2]
        ok = (base_p > 30) & (base_p * np.exp(tg[k]) < 0.95 * white)
        ge = gains[k] if gains is not None else np.zeros_like(tg[k])
        g0 = gb[k] if (gb is not None and case != "clean") else 0.0
        resp = ge - g0                                   # response to the injected banding
        e, t, a = hp(tg[k] - resp), hp(tg[k]), hp(ge)
        num += float((e[ok] ** 2).sum()); den += float((t[ok] ** 2).sum()); app += float((a[ok] ** 2).sum())
        n += int(ok.sum())
    LN2 = np.log(2)
    truth = np.sqrt(den / n) / LN2 * 100
    resid = np.sqrt(num / n) / LN2 * 100
    applied = np.sqrt(app / n) / LN2 * 100
    acc = [f"{l.kind}:{l.period_rows:.0f}" for l in lines if l.accepted]
    return dict(base=base, case=case, truth_cst=round(truth, 2), resid_cst=round(resid, 2),
                applied_cst=round(applied, 2),
                removed_pct=round(100 * (1 - resid / truth), 1) if truth > 0.05 else float("nan"),
                lines=" ".join(acc), secs=round(dt, 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--csv", default=os.path.join(OUT, "bench.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mains-only", action="store_true", help="skip the global and local stages (fast)")
    a = ap.parse_args(argv)
    import csm as db
    cfg = dict(db.DEFAULTS)
    if a.config:
        cfg.update(json.load(open(a.config)))
    if a.mains_only:
        cfg.update({"global": False, "local": False})
    for b in a.bases.split(","):
        load_base(b)                                     # build caches before forking
    tag = f"{os.getpid()}"
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for b, acc in ex.map(run_base, [(b, cfg, tag) for b in a.bases.split(",")]):
            print(f"base {b}: own correction {acc or 'none'}")
        jobs = [(b, c, cfg, a.seed, tag) for b in a.bases.split(",") for c in a.cases.split(",")]
        res = list(ex.map(run_case, jobs))
    for b in a.bases.split(","):
        os.remove(os.path.join(OUT, f"_gbase_{tag}_{b}.npz"))
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader(); w.writerows(res)
    print(f"{'base':9s} {'case':15s} truth  resid  removed  applied  secs  lines")
    for r in res:
        print(f"{r['base']:9s} {r['case']:15s} {r['truth_cst']:5.1f} {r['resid_cst']:6.1f} {r['removed_pct']:7.1f}% "
              f"{r['applied_cst']:7.1f} {r['secs']:5.0f}  {r['lines']}")
    banded = [r for r in res if r["case"] != "clean"]
    print(f"\nmean removed {np.nanmean([r['removed_pct'] for r in banded]):.1f}%   "
          f"mean resid {np.mean([r['resid_cst'] for r in banded]):.2f} cst   "
          f"clean applied {np.mean([r['applied_cst'] for r in res if r['case'] == 'clean']):.2f} cst")
    return 0


if __name__ == "__main__":
    sys.exit(main())
