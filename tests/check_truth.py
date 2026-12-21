"""Error of the estimated whole-frame banding vs simulated ground truth (run tests/test_e2e.py first)."""
import os

import numpy as np

import csm as db

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "e2e")
truth = np.load(os.path.join(OUT, "truth.npz"))
for name in ("banded_pwm240", "banded_pwm600"):
    st = db.analyze_raw(os.path.join(OUT, name + ".dng"), dict(db.DEFAULTS))
    gl = [l for l in st.lines if l.kind == "global"]
    c = 1                                            # G1 plane (sensor rows 0, 2, 4, ...)
    tg = truth[name][0::2].copy(); tg -= tg.mean()
    est = st.gain_maps[c].mean(axis=1) if st.gain_maps is not None else np.zeros_like(tg)
    est = est - est.mean()
    true_rms = np.std(tg) / np.log(2)
    err = np.std(est - tg) / np.log(2)
    print(f"{name:16s} global accepted={bool(gl and gl[0].accepted)!s:5s} residual banding rms {err:.3f} st "
          f"(true {true_rms:.3f} st) -> {100 * (1 - err / true_rms):.0f}% removed")
