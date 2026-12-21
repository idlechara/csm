"""Progress of a full analysis: the engine's stage functions are wrapped at runtime (the engine has
no progress callbacks), and stage events are mapped onto a time line learnt from previous runs, so
the bar moves roughly linearly. Only the worker thread is tracked; one job runs at a time."""
from __future__ import annotations

import json
import os
import threading
import time

import csm.mains as mains
import csm.pipeline as pipeline

# (event name, module, attribute, human text)
HOOKS = [
    ("mains", pipeline, "mains_stage", "mains stage"),
    ("strips", mains.Strips, "__init__", "mains: building strips / block profiles"),
    ("search", mains, "search_period", "mains: searching the period"),
    ("estimate", mains, "estimate", "mains: robust waveform estimate"),
    ("tiles", mains, "tile_refine", "mains: tile refinement"),
    ("fit", mains, "fit_check", "mains: fit check"),
    ("help", mains, "wide_help", "mains: help test"),
    ("global", pipeline, "global_pass", "global stage"),
    ("local", pipeline, "local_pass", "per-fixture stage"),
    ("correct", pipeline, "correct_raw", "building the correction"),
]
# default time line (seconds from start, RTX 4080 SUPER, _DSC2696); replaced by the last real run
DEFAULT_TIMELINE = {"decode": 0.0, "mains": 2.0, "strips": 2.5, "estimate": 6.0, "tiles": 20.0, "fit": 26.0,
                    "help": 30.0, "global": 33.0, "local": 36.0, "correct": 42.0, "previews": 44.0, "end": 48.0}
TL_FILE = os.path.join(os.path.expanduser("~"), ".cache", "csm", "timeline.json")
_lock = threading.Lock()


def load_timeline():
    try:
        with open(TL_FILE) as f:
            tl = json.load(f)
        if isinstance(tl, dict) and tl.get("end", 0) > 0:
            return tl
    except Exception:
        pass
    return dict(DEFAULT_TIMELINE)


def save_timeline(tl):
    try:
        os.makedirs(os.path.dirname(TL_FILE), exist_ok=True)
        with open(TL_FILE, "w") as f:
            json.dump(tl, f)
    except Exception:
        pass


class Tracker:
    """with Tracker(callback) as t: ... ; callback(fraction, text, elapsed, remaining)."""

    def __init__(self, callback, cancelled=lambda: False):
        self.cb, self.cancelled = callback, cancelled
        self.tl = load_timeline()
        self.seen = {}
        self.text = "starting"
        self.ticks = 0
        self._last_emit = 0.0
        self._orig = []

    # fraction from the learnt time line: piecewise linear between the stages already seen
    def fraction(self):
        """Position on the learnt time line: the current stage starts at its learnt start and moves
        with time towards the next stage's start; remaining = learnt time still ahead."""
        el = time.time() - self.t0
        end = max(self.tl.get("end", 1.0), 1e-3)
        order = sorted((v, k) for k, v in self.tl.items() if k != "end")
        cur = max(self.seen.items(), key=lambda kv: kv[1])[0] if self.seen else "decode"
        start_tl = self.tl.get(cur, 0.0)
        nxt = min([v for v, k in order if v > start_tl] + [end])
        dt = el - self.seen.get(cur, 0.0)                     # time spent in the current stage
        pos = min(start_tl + dt, nxt - 0.02 * (nxt - start_tl)) if nxt > start_tl else start_tl
        f = min(pos / end, 0.98)
        rem = None if dt > (nxt - start_tl) else max(end - pos, 0.0)      # None: longer than last time
        return f, el, rem

    def emit(self, force=False):
        now = time.time()
        if not force and now - self._last_emit < 0.15:
            return
        self._last_emit = now
        f, el, rem = self.fraction()
        self.cb(f, self.text, el, rem)

    def stage(self, name, text):
        if self.cancelled():
            raise RuntimeError("cancelled")
        if name not in self.seen:
            self.seen[name] = time.time() - self.t0
        self.text = text
        self.emit(force=True)

    def tick(self):
        if self.cancelled():
            raise RuntimeError("cancelled")
        self.ticks += 1
        self.emit()

    def __enter__(self):
        _lock.acquire()
        self.t0 = time.time()
        me = threading.get_ident()
        self.stage("decode", "decoding the RAW")
        for name, mod, attr, text in HOOKS:
            orig = getattr(mod, attr)
            self._orig.append((mod, attr, orig))

            def wrapped(*a, _o=orig, _n=name, _t=text, **k):
                if threading.get_ident() == me:      # other threads (Detect dialog) are not tracked
                    self.stage(_n, _t)
                return _o(*a, **k)
            setattr(mod, attr, wrapped)
        orig_normal = mains.Strips.normal
        self._orig.append((mains.Strips, "normal", orig_normal))

        def normal(st, *a, **k):
            if threading.get_ident() == me:
                self.tick()
            return orig_normal(st, *a, **k)
        mains.Strips.normal = normal
        # heartbeat: stages without hook points (e.g. the per-fixture stage) still move the bar
        self._beat_stop = threading.Event()

        def beat():
            while not self._beat_stop.wait(0.5):
                self.emit(force=True)
        self._beat = threading.Thread(target=beat, daemon=True)
        self._beat.start()
        return self

    def previews(self):
        self.stage("previews", "rendering previews")

    def __exit__(self, et, ev, tb):
        self._beat_stop.set()
        self._beat.join(1.0)
        for mod, attr, orig in reversed(self._orig):
            setattr(mod, attr, orig)
        self._orig.clear()
        _lock.release()
        if et is None and "mains" in self.seen:
            # learn the time line: running mean per stage (only stages seen in this run)
            total = time.time() - self.t0
            tl = dict(self.tl)
            for k, v in list(self.seen.items()) + [("end", total)]:
                tl[k] = v if k not in self.tl or self.tl.get("end", 0) <= 0 else 0.5 * self.tl[k] + 0.5 * v
            save_timeline(tl)
        return False
