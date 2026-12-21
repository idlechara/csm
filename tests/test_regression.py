"""Regression on the real A6700 ARWs: the detected lines must match tests/regression_expected.json
(produced by the pre-restructure code, 2026-12-21), and when the reference corrected mosaics are
present (out/golden/<stem>.npy, made on the GPU, not in git) the corrected data must agree within
0.01 DN: identical on the GPU; GPU vs CPU (NumPy) rounding differs by < 0.001 DN.

    python tests/test_regression.py            # needs test_photos_raw/ (skips missing files)
    python tests/test_regression.py --update   # accept the current results as the new reference
"""
import json
import os
import sys
import time

import numpy as np

import csm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = os.path.join(ROOT, "tests", "regression_expected.json")
GOLDEN = os.path.join(ROOT, "out", "golden")
TOL_DN = 0.01


def run(stem):
    st = csm.analyze_raw(os.path.join(ROOT, "test_photos_raw", stem + ".ARW"))
    corr = csm.correct_raw(st) if st.banded else None
    lines = [dict(kind=l.kind, period=round(float(l.period_rows), 4), accepted=bool(l.accepted),
                  peak=round(float(l.peak_amp_stops), 5), snr=round(float(l.snr), 4)) for l in st.lines]
    return st.banded, lines, corr


def main(update=False):
    exp = json.load(open(EXPECTED))
    print(f"backend: {csm.gpu_name() or 'CPU (NumPy)'}")
    failed = 0
    for stem, e in exp.items():
        if not os.path.exists(os.path.join(ROOT, "test_photos_raw", stem + ".ARW")):
            print(f"skip {stem} (missing)")
            continue
        t = time.time()
        banded, lines, corr = run(stem)
        ok = banded == e["banded"] and lines == e["lines"]
        diff = "-"
        g = os.path.join(GOLDEN, stem + ".npy")
        if corr is not None and os.path.exists(g):
            d = float(np.abs(np.load(g).astype(np.float64) - corr).max())
            diff = f"{d:g}"
            ok &= d <= TOL_DN
        if update:
            e.update(banded=banded, lines=lines)
        failed += not ok
        acc = [(l["kind"], l["period"], l["peak"]) for l in lines if l["accepted"]]
        print(f"{'ok  ' if ok else 'FAIL'} {stem:10s} {acc}  max |diff| {diff}  ({time.time() - t:.0f} s)")
    if update:
        json.dump(exp, open(EXPECTED, "w"), indent=1)
        print("reference updated")
    print(f"\n{'all identical' if not failed else f'{failed} file(s) differ'}")
    return 1 if failed and not update else 0


if __name__ == "__main__":
    sys.exit(main("--update" in sys.argv))
