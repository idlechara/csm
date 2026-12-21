"""Fast screening for culling: does a photo need fixing, and how badly? Qt-free.

The mains stage's detection only: one robust estimate + one reweighting pass + the tile statistic,
with the same four acceptance thresholds as the full run; no correction is built, and the help
test and the global / local stages are skipped. About 1 s per frame on the GPU.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import csm.mains as mains
from .analysis import A6700_PERIOD
from .frequency import n_harmonics, strips_for


@dataclass
class Screen:
    path: str
    needs_fix: bool
    severity: float              # strongest fitted band, peak-to-peak stops (0 if clean)
    stats: dict
    seconds: float
    error: str = ""

    def verdict(self) -> str:
        if self.error:
            return "error"
        return "needs fix" if self.needs_fix else "clean"


def screen(path, cfg: dict) -> Screen:
    """Screen one RAW (path) or (cfa, white) mosaic at cfg["mains_period"]. Severity: 95th percentile
    over strips of the fitted waveform's peak-to-peak, in stops."""
    t0 = time.time()
    try:
        P = float(cfg.get("mains_period") or A6700_PERIOD)
        st, c = strips_for(path, cfg, P, P, trend_period=P)
        if st.K < 6:
            return Screen(path, False, 0.0, {"reason": "too few usable strips"}, time.time() - t0)
        H = n_harmonics(P, c)
        est = mains.estimate(st, P, H, c)
        st.aggregate(mains.band_model(st, P, H, est))          # one reweighting pass (the full run does two)
        est = mains.estimate(st, P, H, c)
        tiles = mains.tile_refine(st, P, H, est["Ci"], c)
        high = est["per_h_frame"][4:]
        stats = dict(frame=float(est["ratio_frame_low"]), strips=float(est["ratio_local_low"]),
                     tiles=float(tiles[3]), single=float(high.max()) if high.size else 0.0)
        needs = (stats["frame"] >= c["mains_min_frame"] or stats["strips"] >= c["mains_min_local"]
                 or stats["single"] >= c["mains_min_single"] or stats["tiles"] >= c["mains_min_tile"])
        sev = 0.0
        if needs:
            hm = np.arange(1, H + 1)
            amps = []
            for k, (cc, s_, _) in enumerate(st.items):
                g = st._gbasis(cc, P, hm) @ est["Ci"][k].ravel()
                amps.append(float(np.ptp(g)))
            sev = float(np.percentile(amps, 95) / np.log(2))
        return Screen(path if isinstance(path, str) else "<array>", bool(needs), sev, stats, time.time() - t0)
    except Exception as ex:
        return Screen(path if isinstance(path, str) else "<array>", False, 0.0, {}, time.time() - t0, error=str(ex))


