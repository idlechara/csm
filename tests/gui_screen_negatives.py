"""False-positive check of the fast screening on the 17 flicker-free full-size scenes used to
calibrate the mains stage (calib_mains.py negatives), plus the synthetic bench base.
usage: OMP_NUM_THREADS=8 .venv/bin/python tests/gui_screen_negatives.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np, cv2
from csm_gui import analysis, screening
import synthetic as T, bench_mains as B
cfg = analysis.make_cfg(645, True, True, True)
fp = 0; n = 0
for name, lin in T.clean_scenes(1716, 2576):
    lin = cv2.resize(np.ascontiguousarray(lin.astype(np.float32)), (6240, 4168), interpolation=cv2.INTER_LINEAR)
    T.rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
    cfa = np.maximum(T.make_raw(lin, None, photons_at_white=2000.0, read_noise=4.0), 0).astype(np.float32)
    s = screening.screen((cfa, float(T.WHITE14 - T.BLACK)), cfg)
    n += 1; fp += s.needs_fix
    print(f"{name:22s} {s.verdict():9s}", {k: round(v, 1) for k, v in s.stats.items() if isinstance(v, float)})
cfa, white = B.load_base("synth")
s = screening.screen((cfa, white), cfg); n += 1; fp += s.needs_fix
print(f"{'bench synth base':22s} {s.verdict():9s}", {k: round(v, 1) for k, v in s.stats.items() if isinstance(v, float)})
print(f"\nscreening false positives: {fp}/{n}")
