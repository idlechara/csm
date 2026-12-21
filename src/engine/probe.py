"""csm-probe: measure the flicker of your own photos and produce a small, shareable report.

For each RAW: camera and shutter (EXIF), the mains-stage detection at the camera's profile period,
and a scan of the comb score over a wide period range (which period does this camera / venue
really have?). Several frames from the same camera and venue are combined; the result suggests a
cameras.json entry. The report holds numbers only: no image data.

    csm-probe IMG1.ARW IMG2.ARW ... -o probe.json            # 50 Hz mains
    csm-probe photos/ --mains 60 -o probe.json --anonymize   # drop file names and capture times
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np

from . import __version__, mains
from .camera import exif_info, mains_period
from .output import collect, is_raw
from .pipeline import DEFAULTS, bayer_planes, read_mosaic
from .profiles import noise_floor_raw


def probe_file(path, mains_hz=50.0, pmin=400.0, pmax=1000.0, step=2.0, gpu="auto"):
    """Numbers for one RAW (see module doc)."""
    t0 = time.time()
    ex = exif_info(path)
    period, prof = mains_period(ex["model"], mains_hz)
    cfa, _, white, _ = read_mosaic(path)
    planes, valids, rows, _ = bayer_planes(cfa, white)
    nf = noise_floor_raw(cfa)
    base = {**DEFAULTS, **mains.MAINS_DEFAULTS, "gpu": gpu, "_white": white, "_noise_floor": nf}
    # 1. the full mains stage at the profile period
    info, gains = mains.mains_pass(planes, valids, rows, {**base, "mains_period": period})
    check = {k: info.get(k) for k in ("accepted", "reason", "period", "ratio_frame_low", "ratio_local_low",
                                      "ratio_tile_low", "max_frame_high", "help", "peak_amp_stops")}
    # 2. comb score over a wide range of periods
    c = {**base, "mains_min_period": pmin, "mains_max_period": pmax, "mains_search_step": step}
    st = mains.Strips(planes, valids, rows, c, trend_period=0.5 * (pmin + pmax))
    best, grid, score = mains.search_period(st, c)
    H = int(min(c["mains_max_harmonics"], np.floor(best / c["mains_min_harm_period"])))
    est = mains.estimate(st, best, H, c)
    return {
        "file": os.path.basename(path), "camera": ex["model"], "known_camera": prof is not None,
        "shutter": ex["shutter"], "exposure_s": ex["exposure_s"], "iso": ex["iso"], "time": ex["time"],
        "sensor_rows": int(cfa.shape[0]), "sensor_cols": int(cfa.shape[1]),
        "profile_period": period, "mains_check": check,
        "scan": {"best_period": round(best, 2), "evidence_at_best": round(est["ratio_frame_low"], 2),
                 "per_harmonic_at_best": [round(float(v), 2) for v in est["per_h_frame"]],
                 "grid": [round(float(g), 2) for g in grid], "score": [round(float(e), 4) for e in score]},
        "seconds": round(time.time() - t0, 1),
    }


def combine(files):
    """Joint period per camera: the per-file score curves, min-max normalised and averaged."""
    out = {}
    for cam in sorted({f["camera"] for f in files}):
        fs = [f for f in files if f["camera"] == cam]
        grid = np.array(fs[0]["scan"]["grid"])
        acc = np.zeros(len(grid))
        for f in fs:
            e = np.interp(grid, f["scan"]["grid"], f["scan"]["score"])
            acc += (e - e.min()) / max(np.ptp(e), 1e-12)
        best = float(grid[int(np.argmax(acc))])
        out[cam or "?"] = {"files": len(fs), "joint_best_period": best,
                           "single_file_bests": [f["scan"]["best_period"] for f in fs],
                           "accepted_at_profile_period": sum(bool(f["mains_check"]["accepted"]) for f in fs)}
    return out


def main(argv=None):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(prog="csm-probe", description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="RAW files or folders (several banded frames from one camera / venue)")
    ap.add_argument("-o", "--out", default="csm_probe.json")
    ap.add_argument("--mains", type=float, choices=[50, 60], default=50, help="mains frequency where the photos were taken")
    ap.add_argument("--range", type=float, nargs=2, default=(400.0, 1000.0), metavar=("MIN", "MAX"),
                    help="period range to scan, sensor rows (default 400 1000)")
    ap.add_argument("--anonymize", action="store_true", help="drop file names and capture times")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)
    files = []
    for p in collect(a.paths):
        if not is_raw(p):
            continue
        try:
            f = probe_file(p, a.mains, *a.range, gpu=False if a.cpu else "auto")
        except Exception as ex:
            print(f"skip {os.path.basename(p)}: {ex}", file=sys.stderr)
            continue
        m = f["mains_check"]
        print(f"{f['file']:28s} {f['camera'] or '?':12s} {f['shutter']:9s} profile {f['profile_period']:.1f}: "
              f"{'banded' if m['accepted'] else 'clean '} (evidence {m['ratio_frame_low'] or 0:.0f}) | "
              f"scan best {f['scan']['best_period']:.1f} ({f['seconds']:.0f} s)", flush=True)
        if a.anonymize:
            f["file"], f["time"] = f"frame{len(files) + 1:03d}", ""
        files.append(f)
    if not files:
        print("no RAW files", file=sys.stderr)
        return 1
    joint = combine(files)
    for cam, j in joint.items():
        p50 = j["joint_best_period"] * a.mains / 50.0
        j["suggested_profile"] = {cam: {"name": "", "period_50hz": round(p50, 1),
                                        "readout": "", "evidence": f"csm-probe on {j['files']} frame(s)"}}
        print(f"\n{cam}: {j['files']} frame(s), joint best period {j['joint_best_period']:.1f} rows at "
              f"{a.mains:.0f} Hz mains -> period_50hz {p50:.1f}; single frames {j['single_file_bests']}")
    report = {"csm_version": __version__, "mains_hz": a.mains, "scan_range": list(a.range),
              "cameras": joint, "files": files}
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {a.out} (numbers only, no image data). Share it in an issue: see CONTRIBUTING.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
