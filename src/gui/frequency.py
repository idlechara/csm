"""Flicker-frequency detection for the GUI (Detect dialog). Qt-free.

Per file: the mains comb score over a range of periods (csm.mains.search_period), the best period
and the strength of each harmonic there. Candidates (peaks + presets) are checked with the mains
stage's own detection statistics in every file and ranked (rank_candidates). For batches, curves
are normalised (robust_z) and compared within groups of files that share shutter speed / night
(EXIF), where the flicker period should coincide (peak_agreement, common_peaks).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import csm
import csm.mains as mains
from .analysis import A6700_PERIOD

A6700_ROW_US = 10000.0 / A6700_PERIOD       # ~15.5 us per sensor row (A6700 full-res electronic shutter)
PRESET_PERIODS = {645.0: "50 Hz mains (100 Hz flicker), A6700 default", 537.5: "60 Hz mains (120 Hz flicker), A6700"}


def period_to_hz(period_rows: float, row_us: float = A6700_ROW_US) -> float:
    return 1e6 / (period_rows * row_us)


def strips_for(source, cfg: dict, pmin: float, pmax: float, trend_period: float | None = None):
    """csm.mains.Strips for a RAW path, or for (cfa, white) = an in-memory black-subtracted mosaic.
    Returns (strips, effective mains config)."""
    if isinstance(source, tuple):
        cfa, white = source
    else:
        cfa, _, white, _ = csm.read_mosaic(source)
    planes, valids, rows, _ = csm.bayer_planes(cfa, white)
    c = {**mains.MAINS_DEFAULTS, **cfg, "_white": white, "_noise_floor": csm.noise_floor_raw(cfa),
         "mains_min_period": pmin, "mains_max_period": pmax}
    return mains.Strips(planes, valids, rows, c, trend_period=trend_period or 0.5 * (pmin + pmax)), c


def n_harmonics(P, c):
    return int(min(c["mains_max_harmonics"], np.floor(P / c["mains_min_harm_period"])))


# ------------------------------------------------------------------ one file
@dataclass
class Scan:
    path: str
    grid: np.ndarray
    score: np.ndarray
    best: float
    per_h: np.ndarray            # frame-level comb power / floor per harmonic at `best`
    ratio_frame_low: float
    seconds: float


def scan_to_record(sc: Scan):
    return {"grid": sc.grid, "score": sc.score, "best": sc.best, "per_h": sc.per_h,
            "ratio_frame_low": sc.ratio_frame_low, "seconds": sc.seconds}


def scan_from_record(path, r):
    return Scan(path=path, grid=np.asarray(r["grid"]), score=np.asarray(r["score"]), best=float(r["best"]),
                per_h=np.asarray(r["per_h"]), ratio_frame_low=float(r["ratio_frame_low"]), seconds=float(r["seconds"]))


def evidence_at(path, periods, cfg, progress=None, cancelled=lambda: False) -> dict:
    """Detection statistics of the mains stage at given periods (same as screening, no reweighting):
    {period: {"frame", "strips", "single", "score"}}; score = max of each statistic over its threshold
    (>= 1: the full run would accept the period)."""
    periods = list(periods)
    st, c = strips_for(path, cfg, min(periods), max(periods), trend_period=float(np.median(periods)))
    out = {}
    for i, P in enumerate(periods):
        if cancelled():
            raise RuntimeError("cancelled")
        H = n_harmonics(P, c)
        est = mains.estimate(st, P, H, c)
        high = est["per_h_frame"][4:]
        e = dict(frame=float(est["ratio_frame_low"]), strips=float(est["ratio_local_low"]),
                 single=float(high.max()) if high.size else 0.0)
        e["score"] = max(e["frame"] / c["mains_min_frame"], e["strips"] / c["mains_min_local"],
                         e["single"] / c["mains_min_single"])
        out[float(P)] = e
        if progress:
            progress((i + 1) / len(periods))
    return out


def candidate_periods(grid, curve, extra=(), n=5, merge_tol=0.012):
    """Local maxima of a (normalised) score curve, strongest first, plus presets inside the range;
    candidates closer than merge_tol are merged (a preset wins: the cleaning stage is tuned there)."""
    from scipy.signal import find_peaks
    c = (curve - curve.min()) / max(np.ptp(curve), 1e-12)
    pk, props = find_peaks(c, prominence=0.08)
    order = np.argsort(-c[pk])[:n]
    cands = [(float(grid[pk[i]]), float(c[pk[i]]), "peak") for i in order]
    for P in extra:
        if grid[0] <= P <= grid[-1]:
            cands.append((float(P), float(np.interp(P, grid, c)), "preset"))
    out = []
    for P, h, kind in sorted(cands, key=lambda t: (t[2] != "preset", -t[1])):
        near = [o for o in out if abs(o["period"] - P) / P < merge_tol]
        if near:
            near[0]["peaks"].append(P)
            near[0]["height"] = max(near[0]["height"], h)
            continue
        out.append({"period": P, "height": h, "kind": kind, "peaks": [P] if kind == "peak" else []})
    return sorted(out, key=lambda o: -o["height"])   # presets are always kept: a weak / single-harmonic
                                                     # band (e.g. 2567, h12) has no fundamental peak


def rank_candidates(cands, evidences):
    """cands from candidate_periods; evidences: one evidence_at dict per file. Adds per-candidate
    scores, a verdict, notes, and marks the recommended one. Ranking: number of files where the full
    run would act (score >= 1), then median score. A preset within 5% of a stronger candidate that is
    itself accepted is preferred: a single frame only locates the peak to a few percent, and the
    cleaning stage is tuned at the preset."""
    out = []
    for c in cands:
        sc = [e[c["period"]]["score"] for e in evidences]
        c = dict(c, scores=sc, n_acc=int(sum(x >= 1 for x in sc)), median=float(np.median(sc)), max=float(max(sc)))
        n = len(sc)
        c["verdict"] = (f"the cleaner would act in {'all ' if c['n_acc'] == n and n > 1 else ''}{c['n_acc']}/{n} file(s)"
                        if c["n_acc"] else "weak" if c["max"] >= 0.5 else "no evidence (scene texture)")
        out.append(c)
    out.sort(key=lambda c: (-c["n_acc"], -c["median"]))
    for c in out:
        hz, notes = describe_candidate(c, out)
        c["hz"], c["notes"] = hz, notes
        stronger = [o for o in out if o is not c and (o["n_acc"], o["median"]) > (c["n_acc"], c["median"])
                    and abs(o["period"] - c["period"]) / c["period"] < 0.05]
        if stronger and c["kind"] != "preset":
            c["notes"].append(f"same band as {stronger[0]['period']:.1f}, {100 * abs(stronger[0]['period'] / c['period'] - 1):.1f}% off")
    # leakage: a strong band raises the score at unrelated periods too (wide comb lobes); flag a
    # candidate that is, in every file where it shows, at least 2x weaker than the top one
    top = out[0] if out else None
    for c in out:
        if c is top or not c["n_acc"] or top is None:
            continue
        files = [i for i, x in enumerate(c["scores"]) if x >= 1]
        if all(top["scores"][i] >= 2 * c["scores"][i] for i in files):
            c["notes"].append(f"probably leakage of the {top['period']:.1f} band (2x+ weaker wherever it shows)")
        # harmonic coincidence: a fine line (h >= 5) of the top band is also a harmonic of this period
        if not any("leakage" in n for n in c["notes"]):
            hits = [(hc, ht) for hc in range(2, 17) for ht in range(5, 17)
                    if abs(c["period"] / hc - top["period"] / ht) / (top["period"] / ht) < 0.006]
            if hits:
                hc, ht = hits[0]
                c["notes"].append(f"shares a line with {top['period']:.1f}: h{hc} = {c['period'] / hc:.1f} rows "
                                  f"~ h{ht} of {top['period']:.1f} ({top['period'] / ht:.1f} rows)")
    rec = out[0] if out else None
    if rec is not None and rec["n_acc"]:
        for c in out:
            if c["kind"] == "preset" and c is not rec and c["n_acc"] >= max(1, rec["n_acc"] - 0) \
                    and abs(c["period"] - rec["period"]) / c["period"] < 0.05:
                rec = c
                c["notes"].append(f"preferred over {out[0]['period']:.1f} (single-frame peaks are a few % off; cleaning is tuned here)")
                break
    for c in out:
        c["recommended"] = c is rec
    if rec is not None:
        out.remove(rec)
        out.insert(0, rec)
    return out


def describe_candidate(cand, all_cands, row_us=A6700_ROW_US):
    """Human labels: frequency, preset name, relation to other candidates."""
    P = cand["period"]
    hz = period_to_hz(P, row_us)
    notes = []
    for pp, name in PRESET_PERIODS.items():
        if abs(P - pp) / pp < 0.012:
            notes.append(name)
    for o in all_cands:
        Q = o["period"]
        if Q == P:
            continue
        for k in (2, 3, 4):
            if abs(P - k * Q) / P < 0.015:
                notes.append(f"{k}x {Q:.1f} (sub-harmonic)")
            if abs(P * k - Q) / Q < 0.015:
                notes.append(f"harmonic {k} of {Q:.1f}")
    return hz, notes


def scan_frequency(path: str, cfg: dict, pmin: float = 450.0, pmax: float = 900.0, step: float = 2.0,
                   progress=None, cancelled=lambda: False) -> Scan:
    """Comb score vs fundamental period (sensor rows) for one RAW, the refined best period, and the
    frame-level strength of each harmonic at that period (which lines carry the band)."""
    t0 = time.time()
    st, c = strips_for(path, cfg, pmin, pmax)
    c["mains_search_step"] = step
    n_grid = int(np.ceil((pmax - pmin) / step)) + 1
    expected = n_grid + 9 + 9 + 40
    calls = [0]
    orig = st.normal

    def counted(*a, **k):
        if cancelled():
            raise RuntimeError("cancelled")
        calls[0] += 1
        if progress:
            progress(min(calls[0] / expected, 0.98))
        return orig(*a, **k)
    st.normal = counted
    best, grid, score = mains.search_period(st, c)
    H = n_harmonics(best, c)
    est = mains.estimate(st, best, H, c)
    return Scan(path=path, grid=np.asarray(grid), score=np.asarray(score), best=float(best),
                per_h=np.asarray(est["per_h_frame"]), ratio_frame_low=float(est["ratio_frame_low"]),
                seconds=time.time() - t0)


def joint_best(scans: list[Scan]) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalised scores averaged over frames on a common grid (same camera + venue share the period)."""
    grid = scans[0].grid
    acc = np.zeros_like(grid, dtype=np.float64)
    for s in scans:
        e = np.interp(grid, s.grid, s.score)
        acc += (e - e.min()) / max(e.max() - e.min(), 1e-12)
    acc /= len(scans)
    return grid, acc, float(grid[int(np.argmax(acc))])



# ------------------------------------------------------------------ batches
exif_info = csm.camera.exif_info


GROUP_MODES = {"shutter speed": lambda e: e.get("shutter", "?"),
               "shutter + night": lambda e: f"{e.get('shutter', '?')}, {e.get('night') or '?'}",
               "night": lambda e: e.get("night") or "?",
               "none": lambda e: "all"}


def robust_z(score: np.ndarray) -> np.ndarray:
    """Curve in units of its own spread: (s - median) / (1.4826 MAD). Comparable across files whatever
    the absolute level of the comb score (scene, exposure, flicker strength)."""
    s = np.asarray(score, dtype=np.float64)
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med))
    return (s - med) / max(mad, 1e-9)


def file_peaks(grid, z, min_z=2.0, prominence=1.0, top=6):
    """Periods of the most prominent peaks of one normalised curve."""
    from scipy.signal import find_peaks
    pk, pr = find_peaks(z, height=min_z, prominence=prominence)
    order = np.argsort(-z[pk])[:top]
    return [float(grid[pk[i]]) for i in order]


def peak_agreement(grid, curves, tol=0.012, **kw):
    """Fraction of curves with a peak within +-tol (relative) of each grid period."""
    grid = np.asarray(grid)
    acc = np.zeros(len(grid))
    for z in curves:
        hit = np.zeros(len(grid), bool)
        for P in file_peaks(grid, z, **kw):
            hit |= np.abs(grid - P) <= tol * P
        acc += hit
    return acc / max(len(curves), 1)


def common_peaks(grid, agreement, zmed, min_frac=0.3, top=6):
    """Local maxima of the agreement curve (ties broken by the median z)."""
    from scipy.signal import find_peaks
    key = agreement + 1e-3 * np.clip(zmed, -10, 10) / 10
    pk, _ = find_peaks(np.r_[-1, key, -1])
    pk = pk - 1
    pk = [p for p in pk if agreement[p] >= min_frac]
    out = []
    for p in sorted(pk, key=lambda p: -key[p]):          # merge neighbours (same band, +-1.2%)
        if all(abs(grid[p] - q) > 0.012 * q for q, _, _ in out):
            out.append((float(grid[p]), float(agreement[p]), float(zmed[p])))
    return out[:top]
