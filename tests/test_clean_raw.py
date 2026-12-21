"""False positives on the RAW path: flicker-free simulated mosaics -> DNG -> full pipeline.

17 scenes (tools/synthetic.clean_scenes), mosaicked with shot + read noise, written to
out/clean_raw/*.dng and analysed with every stage. Any accepted line is a false positive.
These frames are 1716 rows tall, so the mains stage (needs 5 periods of 645 rows) is skipped:
this checks the global and local stages. Baseline: 2/17 (coins: global; blinds: local).

    python tests/test_clean_raw.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import csm                      # noqa: E402
import synthetic as T           # noqa: E402

OUT = os.path.join(ROOT, "out", "clean_raw")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fp = n = 0
    for name, lin in T.clean_scenes(1716, 2576):
        fn = os.path.join(OUT, name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "and") + ".dng")
        T.save_dng(T.make_raw(lin.astype(np.float32), None), fn)
        st = csm.analyze_raw(fn)
        acc = [(l.kind, l.period_rows, l.peak_amp_stops) for l in st.lines if l.accepted]
        fp += bool(acc)
        n += 1
        print(f"{'FALSE POSITIVE' if acc else 'clean         '} {name:22s} {acc if acc else ''}")
    print(f"\nclean-RAW false positives: {fp}/{n}")
