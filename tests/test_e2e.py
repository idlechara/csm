"""End-to-end: simulated banded DNGs -> the csm command (dry run, TIFF, DNG) -> tools/measure.py.

Writes everything under out/e2e/. Files:
  banded_pwm240.dng   whole-frame PWM 240 Hz, 30% duty
  banded_pwm600.dng   whole-frame PWM 600 Hz, 20% duty
  local_red.dng       red-weighted fixture (P=44 sensor rows, 0.4 st, r=0.25 H): should be found
  local_weak.dng      same fixture at 0.3 st, r=0.16 H (~5% of frame): known miss (z ~3 < 4)
  clean.dng           no flicker
  labels.csv          labels for measure.py (box = fixture area, control = dark corner)
  truth.npz           true per-row log gains (for tests/check_truth.py)

Baseline (frames are 1716 rows: the mains stage is skipped): pwm240 ~61% removed, pwm600 ~77%,
local_red ~40%, local_weak missed, clean untouched.

    python tests/test_e2e.py
"""
import csv
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import synthetic as T           # noqa: E402

OUT = os.path.join(ROOT, "out", "e2e")
os.makedirs(OUT, exist_ok=True)
sc = T.scene_from_jpeg("samples/DSC1214.jpg")
H, W = sc.shape[:2]
rng = np.random.default_rng(7)


def local_fixture(scene, period, amp_stops, centre, radius, chan_w=(1.0, 0.45, 0.1), duty=0.35):
    """Per-row PWM log-gain applied with a spatial share (Gaussian blob), red-weighted."""
    from scipy.ndimage import gaussian_filter1d
    y = np.arange(scene.shape[0]); ph = (y / period + rng.uniform()) % 1
    wave = np.where(ph < duty, 1 / duty, 0.0)
    wave = gaussian_filter1d(wave, period * 0.12, mode="wrap"); wave = np.log(wave / wave.mean() + 1e-3)
    wave = wave / (wave.max() - wave.min()) * amp_stops * np.log(2)
    yy, xx = np.mgrid[:scene.shape[0], :scene.shape[1]]
    share = np.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / (2 * radius ** 2))
    out = scene.copy()
    for c in range(3):
        out[:, :, c] = scene[:, :, c] * np.exp(share * chan_w[c] * wave[:, None])
    return out, share, wave


if __name__ == "__main__":
    truth = {}
    g = T.row_gain(H, 1/30, 1/200, 240, "pwm", 0.3, 1.0, phase=0.0013)
    T.save_dng(T.make_raw(sc, np.stack([g, g, g], 1)), os.path.join(OUT, "banded_pwm240.dng")); truth["banded_pwm240"] = np.log(g)
    g2 = T.row_gain(H, 1/30, 1/320, 600, "pwm", 0.2, 1.0, phase=0.0004)
    T.save_dng(T.make_raw(sc, np.stack([g2, g2, g2], 1)), os.path.join(OUT, "banded_pwm600.dng")); truth["banded_pwm600"] = np.log(g2)
    cen = (int(0.4 * H), int(0.3 * W))
    lit_w, share_w, _ = local_fixture(sc, 44.0, 0.3, cen, int(0.16 * H))
    T.save_dng(T.make_raw(lit_w, None), os.path.join(OUT, "local_weak.dng"))
    lit, share, wave = local_fixture(sc, 44.0, 0.4, cen, int(0.25 * H))
    T.save_dng(T.make_raw(lit, None), os.path.join(OUT, "local_red.dng")); truth["local_red_wave"] = wave
    T.save_dng(T.make_raw(sc, None), os.path.join(OUT, "clean.dng"))
    np.savez(os.path.join(OUT, "truth.npz"), **truth)

    # labels: box = where banding is (fixture: share > 0.5), control = darkest corner block
    def box(sh):
        m = sh > 0.5
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        return (xs.min(), ys.min(), xs.max(), ys.max())
    fx, fxw = box(share), box(share_w)
    lum = sc.mean(axis=2); b = 200
    corners = {(x, y): lum[y:y + b, x:x + b].mean() for x in (0, W - b) for y in (0, H - b)}
    cx, cy = min(corners, key=corners.get)
    ctrl = (cx, cy, cx + b, cy + b)
    with open(os.path.join(OUT, "labels.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "banded", "x0", "y0", "x1", "y1", "cx0", "cy0", "cx1", "cy1"])
        w.writerow(["banded_pwm240.dng", 1, "", "", "", "", *ctrl])
        w.writerow(["banded_pwm600.dng", 1, "", "", "", "", *ctrl])
        w.writerow(["local_red.dng", 1, *fx, *ctrl])
        w.writerow(["local_weak.dng", 1, *fxw, *ctrl])
        w.writerow(["clean.dng", 0, "", "", "", "", *ctrl])
    print("wrote", sorted(os.listdir(OUT)))

    # CLI: dry-run on all, TIFF and DNG output on one
    py = sys.executable
    run = lambda *a: subprocess.run([py, "-m", "csm.cli", *a], check=True)          # noqa: E731
    run(OUT, "--dry-run", "--report", os.path.join(OUT, "report_dry.json"))
    run(os.path.join(OUT, "banded_pwm240.dng"), "-o", os.path.join(OUT, "fixed"),
        "--report", os.path.join(OUT, "report_tiff.json"))
    run(os.path.join(OUT, "banded_pwm240.dng"), "-o", os.path.join(OUT, "fixed"), "-f", "dng",
        "--report", os.path.join(OUT, "report_dng.json"))
    import rawpy
    for f in ("banded_pwm240_csm.dng",):
        r = rawpy.imread(os.path.join(OUT, "fixed", f))
        print(f"re-read {f}: mosaic {r.raw_image_visible.shape}, pattern {r.raw_pattern.tolist()} OK")
    subprocess.run([py, os.path.join(ROOT, "tools", "measure.py"), "--labels", os.path.join(OUT, "labels.csv"),
                    "--csv", os.path.join(OUT, "measure.csv")], check=True)
