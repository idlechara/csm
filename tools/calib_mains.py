#!/usr/bin/env python3
"""Calibrate the mains stage's acceptance: statistics of csm.mains.mains_pass (acceptance
disabled) on

  negatives  flicker-free full-size (A6700 4168 x 6240) mosaics: the 17 scenes of synthetic.clean_scenes
  positives  bench_mains.py cases on its bases (synthetic banding, known period)
  real       the ARWs in test_photos_raw/

    python tools/calib_mains.py [-j 16] [--only neg,pos,real]  ->  out/calib_mains.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse, csv, sys, glob, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
FIELDS = ["group", "name", "true_period", "period", "ratio", "ratio_frame", "ratio_local", "ratio_frame_low",
          "ratio_local_low", "max_frame_high", "ratio_tile_low", "help", "peak_amp_stops"]


def stats(cfa, white, cfg_over=None):
    import csm as db, csm.mains as dm
    planes = [np.ascontiguousarray(cfa[i::2, j::2]) for i in (0, 1) for j in (0, 1)]
    valids = [(p > 12) & (p < 0.97 * white) for p in planes]
    rows = [2 * np.arange(p.shape[0], dtype=np.float64) + i for p, i in zip(planes, (0, 0, 1, 1))]
    cfg = {**db.DEFAULTS, "mains_min_frame": 0.0, "mains_min_local": 0.0, "mains_min_single": 0.0, "mains_min_tile": 0.0, "mains_max_help": 9.0, "_white": white,
           "_noise_floor": db.noise_floor_raw(cfa), **(cfg_over or {})}
    info, _ = dm.mains_pass(planes, valids, rows, cfg)
    return {k: info.get(k, np.nan) for k in FIELDS if k in info}


def job(args):
    group, name, cfg_over = args
    import bench_mains as B
    if group == "neg":
        import synthetic as T, cv2
        H, W = 4168, 6240
        for n, lin in T.clean_scenes(1716, 2576):
            if n == name:
                break
        lin = cv2.resize(np.ascontiguousarray(lin.astype(np.float32)), (W, H), interpolation=cv2.INTER_LINEAR)
        T.rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
        cfa = np.maximum(T.make_raw(lin, None, photons_at_white=2000.0, read_noise=4.0), 0).astype(np.float32)
        r = stats(cfa, float(T.WHITE14 - T.BLACK), cfg_over)
        tp = np.nan
    elif group == "pos":
        base, case = name.split(":")
        cfa0, white = B.load_base(base)
        H, W = cfa0.shape
        P0 = B.BASES[base][1]
        tg = B.truth_planes(B.make_case(case, H, W, P0), H, W)
        cfa = cfa0.copy()
        for (i, j), g in zip([(0, 0), (0, 1), (1, 0), (1, 1)], tg):
            cfa[i::2, j::2] = np.minimum(cfa0[i::2, j::2] * np.exp(g), white)
        r = stats(cfa, white, cfg_over)
        tp = P0
    else:
        import rawpy
        with rawpy.imread(name) as raw:
            black = np.array(raw.black_level_per_channel, dtype=np.float32)
            white = float(raw.white_level) - float(black.max())
            cfa = np.maximum(raw.raw_image_visible.astype(np.float32) - black[raw.raw_colors_visible], 0)
        r = stats(cfa, white, cfg_over)
        tp = np.nan
    return dict(group=group, name=os.path.basename(name), true_period=tp, **r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", "--jobs", type=int, default=16)
    ap.add_argument("--only", default="neg,pos,real")
    ap.add_argument("--config", help="JSON overrides for the mains stage")
    ap.add_argument("--csv", default=os.path.join(OUT, "calib_mains.csv"))
    a = ap.parse_args(argv)
    cfg_over = json.load(open(a.config)) if a.config else None
    import bench_mains as B, synthetic as T
    jobs = []
    groups = a.only.split(",")
    if "neg" in groups:
        jobs += [("neg", n, cfg_over) for n, _ in T.clean_scenes(64, 96)]
    if "pos" in groups:
        for b in B.BASES:
            B.load_base(b)
        jobs += [("pos", f"{b}:{c}", cfg_over) for b in B.BASES for c in B.CASES if c != "clean"]
        jobs += [("pos0", f"{b}:clean", cfg_over) for b in B.BASES]
    if "real" in groups:
        jobs += [("real", p, cfg_over) for p in sorted(glob.glob(os.path.join(ROOT, "test_photos_raw", "*")))]
    jobs = [(g if g != "pos0" else "pos", n, c) for g, n, c in jobs]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(job, jobs))
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader(); w.writerows(res)
    print(f"{'group':5s} {'name':34s} {'trueP':>6s} {'P':>7s} {'ratio':>6s} {'frame':>7s} {'local':>6s} {'frameL':>7s} {'localL':>7s} {'maxHi':>7s} {'tile':>7s} {'help':>7s}")
    for r in res:
        f = lambda k, d=2: f"{r.get(k, np.nan):.{d}f}" if isinstance(r.get(k), (int, float)) else "  -"
        print(f"{r['group']:5s} {r['name'][:34]:34s} {f('true_period',0):>6s} {f('period',1):>7s} {f('ratio'):>6s} "
              f"{f('ratio_frame'):>7s} {f('ratio_local'):>6s} {f('ratio_frame_low'):>7s} {f('ratio_local_low'):>7s} {f('max_frame_high'):>7s} {f('ratio_tile_low'):>7s} {f('help',4):>7s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
