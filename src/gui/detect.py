"""Detect frequency: scan the flicker period of one or more RAWs, suggest periods, pick one to clean with.

Phase 1, per file: mains comb score (csm.mains.search_period: coherent frame-level, log1p of the
harmonic power over its half-integer floor) over a period range. Curves are normalised and averaged
across files (same camera + venue share one period; one frame resolves it to a few percent).
Phase 2: candidate periods (peaks of the curve + presets) are checked with the mains stage's own
detection statistics in every file; score >= 1 means the full run would act at that period.
Scans and evidence are cached in the sidecars, so re-opening is instant."""
from __future__ import annotations

import os
import time

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QDoubleSpinBox, QPushButton, QLabel,
                               QProgressBar, QComboBox, QDialogButtonBox, QGroupBox, QPlainTextEdit, QTabWidget,
                               QListWidget, QListWidgetItem, QSplitter)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from . import frequency, sidecar

PRESETS = [("A6700, 50 Hz mains wide (450-900)", 450, 900, 2.0),
           ("A6700, 50 Hz mains narrow (600-700)", 600, 700, 1.0),
           ("A6700, 60 Hz mains (480-600)", 480, 600, 1.0),
           ("Anything (150-1500, slow)", 150, 1500, 4.0)]
SCAN_SHARE = 0.8          # of the progress bar: phase 1 (scans); the rest is phase 2 (evidence)


def name_of(p):
    return os.path.basename(p)


class DetectThread(QThread):
    progress = Signal(float, str)
    log = Signal(str)
    done = Signal(object)          # {"scans": [...], "cands": [...], "joint": (grid, curve, best)}
    failed = Signal(str)

    def __init__(self, paths, cfg, pmin, pmax, step, sidecar_mode):
        super().__init__()
        self.paths, self.cfg, self.pmin, self.pmax, self.step = paths, cfg, pmin, pmax, step
        self.mode = sidecar_mode
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._run()
        except Exception as ex:
            self.failed.emit("stopped" if "cancelled" in str(ex) else str(ex))

    def _run(self):
        n = len(self.paths)
        key = sidecar.scan_key(self.pmin, self.pmax, self.step)
        scans = []
        t0 = time.time()
        for i, p in enumerate(self.paths):
            base = SCAN_SHARE * i / n
            sc = sidecar.load(p, self.mode).get("scan", {}).get(key)
            if sc is not None:
                scans.append(frequency.scan_from_record(p, sc))
                self.log.emit(f"{name_of(p)}: scan loaded from sidecar (best {scans[-1].best:.2f} rows)")
                self.progress.emit(SCAN_SHARE * (i + 1) / n, f"phase 1/2: {name_of(p)} (cached)")
                continue
            self.log.emit(f"{name_of(p)}: scanning {self.pmin:.0f}-{self.pmax:.0f} rows, step {self.step}")
            s = frequency.scan_frequency(p, self.cfg, self.pmin, self.pmax, self.step,
                                    progress=lambda f, i=i, p=p, base=base: self.progress.emit(
                                        base + SCAN_SHARE * f / n, f"phase 1/2: scanning {name_of(p)} ({i + 1}/{n})"),
                                    cancelled=lambda: self._stop)
            scans.append(s)
            self.log.emit(f"{name_of(p)}: best {s.best:.2f} rows ({frequency.period_to_hz(s.best):.1f} Hz), "
                          f"low-harmonic evidence {s.ratio_frame_low:.1f}, {s.seconds:.1f} s")
            try:
                sidecar.update(p, self.mode, "scan", key, frequency.scan_to_record(s))
            except OSError as ex:
                self.log.emit(f"  (sidecar not written: {ex})")
        grid, curve, best = frequency.joint_best(scans) if n > 1 else (scans[0].grid, scans[0].score, scans[0].best)
        cands = frequency.candidate_periods(grid, curve, extra=frequency.PRESET_PERIODS)
        self.log.emit("candidates: " + ", ".join(f"{c['period']:.1f}" for c in cands))
        evidences = []
        for i, p in enumerate(self.paths):
            have = sidecar.load(p, self.mode).get("evidence", {})
            ev = {c["period"]: have[sidecar.evidence_key(c["period"])] for c in cands
                  if sidecar.evidence_key(c["period"]) in have}
            todo = [c["period"] for c in cands if c["period"] not in ev]
            if todo:
                self.progress.emit(SCAN_SHARE + (1 - SCAN_SHARE) * i / n,
                                   f"phase 2/2: checking {len(todo)} candidate(s) in {name_of(p)} ({i + 1}/{n})")
                new = frequency.evidence_at(p, todo, self.cfg, cancelled=lambda: self._stop,
                                       progress=lambda f, i=i, p=p: self.progress.emit(
                                           SCAN_SHARE + (1 - SCAN_SHARE) * (i + f) / n,
                                           f"phase 2/2: checking candidates in {name_of(p)} ({i + 1}/{n})"))
                ev.update(new)
                for P, e in new.items():
                    try:
                        sidecar.update(p, self.mode, "evidence", sidecar.evidence_key(P), e)
                    except OSError:
                        pass
            evidences.append(ev)
            self.log.emit(f"{name_of(p)}: scores " + ", ".join(f"{P:.1f}: {ev[P]['score']:.2f}" for P in sorted(ev)))
        ranked = frequency.rank_candidates(cands, evidences)
        exif = {p: frequency.exif_info(p) for p in self.paths}
        self.progress.emit(1.0, f"done in {time.time() - t0:.1f} s")
        self.done.emit({"scans": scans, "cands": ranked, "joint": (grid, curve, best), "exif": exif})


class DetectDialog(QDialog):
    """Emits periodChosen(float) when the user applies a period."""
    periodChosen = Signal(float)

    def __init__(self, paths, cfg, current_period, parent=None, sidecar_mode="folder", log_fn=None):
        super().__init__(parent)
        self.setWindowTitle("Detect flicker frequency")
        self.resize(1180, 800)
        self.paths, self.cfg, self.mode = paths, cfg, sidecar_mode
        self.ext_log = log_fn
        self.result, self.thread = None, None
        self.chosen = current_period
        self.applied = False

        lay = QVBoxLayout(self)
        top = QGroupBox(f"Scan {len(paths)} file(s)" + ("" if len(paths) < 2 else " - curves are averaged: same camera + venue share one period"))
        form = QFormLayout(top)
        self.preset = QComboBox()
        for label, *_ in PRESETS:
            self.preset.addItem(label)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.pmin = QDoubleSpinBox(); self.pmin.setRange(20, 5000); self.pmin.setDecimals(1)
        self.pmax = QDoubleSpinBox(); self.pmax.setRange(20, 5000); self.pmax.setDecimals(1)
        self.step = QDoubleSpinBox(); self.step.setRange(0.25, 20); self.step.setDecimals(2)
        self.rowus = QDoubleSpinBox(); self.rowus.setRange(1, 200); self.rowus.setDecimals(3); self.rowus.setValue(frequency.A6700_ROW_US)
        self.rowus.setSuffix(" us"); self.rowus.valueChanged.connect(self._redraw)
        rng = QHBoxLayout()
        for w, l in ((self.pmin, "from"), (self.pmax, "to"), (self.step, "step")):
            rng.addWidget(QLabel(l)); rng.addWidget(w)
        form.addRow("Preset", self.preset)
        form.addRow("Period range (sensor rows)", rng)
        form.addRow("Row readout time (for Hz)", self.rowus)
        self.groupby = QComboBox()
        for k in frequency.GROUP_MODES:
            self.groupby.addItem(k)
        self.groupby.setToolTip("Batch view (Normalized tab): frames with the same shutter speed under the same lights\n"
                                "should share peaks. 'night' = EXIF date, a gig past midnight stays on its night.")
        self.groupby.currentIndexChanged.connect(self._regroup)
        form.addRow("Group files by (Normalized tab)", self.groupby)
        lay.addWidget(top)
        self._apply_preset(0)

        btns = QHBoxLayout()
        self.run_btn = QPushButton("Scan"); self.run_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop"); self.stop_btn.clicked.connect(self.stop); self.stop_btn.setEnabled(False)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setTextVisible(True); self.bar.setFormat("idle")
        btns.addWidget(self.run_btn); btns.addWidget(self.stop_btn); btns.addWidget(self.bar, 1)
        lay.addLayout(btns)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.sugg_box = QGroupBox("Suggestions")
        sl = QVBoxLayout(self.sugg_box)
        self.sugg = QListWidget()
        self.sugg.currentItemChanged.connect(self._sugg_selected)
        self.sugg.itemDoubleClicked.connect(lambda it: (self._sugg_selected(it), self._accept()))
        sl.addWidget(self.sugg, 1)
        self.sugg_help = QLabel("x/n = files the cleaner would act on. Hover for details; double-click to use.")
        self.sugg_help.setWordWrap(True); self.sugg_help.setStyleSheet("color: gray")
        sl.addWidget(self.sugg_help)
        split.addWidget(self.sugg_box)
        self.tabs = QTabWidget()
        self.fig = Figure(figsize=(9, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.tabs.addTab(self.canvas, "Overview")
        self.nfig = Figure(figsize=(9, 7), tight_layout=True)
        self.ncanvas = FigureCanvasQTAgg(self.nfig)
        self.ncanvas.mpl_connect("button_press_event", self._on_click)
        self.tabs.addTab(self.ncanvas, "Normalized")
        self.text = QPlainTextEdit(); self.text.setReadOnly(True)
        self.text.setFont(QFont("monospace", 9)); self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.text, "Text")
        split.addWidget(self.tabs)
        split.setSizes([300, 880])
        lay.addWidget(split, 1)
        self.sugg_box.setVisible(False)

        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("Period to clean with:"))
        self.pick = QDoubleSpinBox(); self.pick.setRange(20, 5000); self.pick.setDecimals(2); self.pick.setValue(current_period)
        self.pick.setSuffix(" rows"); self.pick.valueChanged.connect(self._redraw)
        self.hz = QLabel("")
        bottom.addWidget(self.pick); bottom.addWidget(self.hz); bottom.addStretch(1)
        bb = QDialogButtonBox()
        self.apply_btn = bb.addButton("Use this period", QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton(QDialogButtonBox.StandardButton.Close)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        bottom.addWidget(bb)
        lay.addLayout(bottom)
        self._redraw()

    def _apply_preset(self, i):
        _, a, b, s = PRESETS[i]
        self.pmin.setValue(a); self.pmax.setValue(b); self.step.setValue(s)

    def log(self, msg):
        self.text.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {msg}")
        if self.ext_log:
            self.ext_log(f"detect: {msg}")

    # ------------------------------------------------------------------ scanning
    def start(self):
        if self.pmax.value() <= self.pmin.value():
            self.bar.setFormat("range: 'to' must be above 'from'")
            return
        self.run_btn.setEnabled(False); self.stop_btn.setEnabled(True)
        self.bar.setValue(0); self.bar.setFormat("starting...")
        self.thread = DetectThread(self.paths, self.cfg, self.pmin.value(), self.pmax.value(), self.step.value(), self.mode)
        self.thread.progress.connect(self._progress)
        self.thread.log.connect(self.log)
        self.thread.done.connect(self._done)
        self.thread.failed.connect(self._failed)
        self.log(f"scan {len(self.paths)} file(s), {self.pmin.value():.0f}-{self.pmax.value():.0f} rows, step {self.step.value()}")
        self.thread.start()

    def stop(self):
        if self.thread:
            self.thread.stop()

    def _progress(self, f, text):
        self.bar.setValue(int(1000 * f))
        self.bar.setFormat(f"{100 * f:.0f}%  {text}")

    def _failed(self, msg):
        self.run_btn.setEnabled(True); self.stop_btn.setEnabled(False)
        self.bar.setFormat(msg if msg == "stopped" else f"error: {msg}")
        self.log(msg)

    def _done(self, result):
        self.run_btn.setEnabled(True); self.stop_btn.setEnabled(False)
        self.result = result
        cands = result["cands"]
        self.sugg.blockSignals(True)
        self.sugg.clear()
        for c in cands:
            tag = next((n.split(" (")[0] for n in c["notes"] if "mains" in n), "")          # "50 Hz mains"
            if not tag:
                tag = ("same band" if any("same band" in n for n in c["notes"]) else
                       "leakage" if any("leakage" in n or "shares a line" in n for n in c["notes"]) else "")
            ok = f"{c['n_acc']}/{len(c['scores'])}"
            star = "\u2605" if c["recommended"] else "  "
            it = QListWidgetItem(f"{star} {c['period']:.1f}  ({c['hz']:.0f} Hz)  {ok}"
                                 + (f"  - {tag}" if tag else ""))
            it.setToolTip(f"{c['period']:.2f} rows = {c['hz']:.1f} Hz\n{c['verdict']}, median score {c['median']:.2f}\n"
                          f"per file: {', '.join(f'{x:.2f}' for x in c['scores'])}"
                          + ("".join(f"\n- {n}" for n in c["notes"])))
            it.setData(Qt.ItemDataRole.UserRole, c["period"])
            if c["recommended"]:
                f = it.font(); f.setBold(True); it.setFont(f)
            elif not c["n_acc"] or tag in ("same band", "leakage"):
                it.setForeground(Qt.GlobalColor.gray)
            self.sugg.addItem(it)
        self.sugg.blockSignals(False)
        self.sugg_box.setVisible(len(cands) > 1)
        rec = next((c for c in cands if c["recommended"]), None)
        if rec is not None:
            self.pick.setValue(round(rec["period"], 2))
            if len(cands) == 1:
                self.bar.setFormat(f"suggested: {rec['period']:.1f} rows ({rec['verdict']})")
        self._redraw()
        self._write_report()

    # ------------------------------------------------------------------ display
    def _sugg_selected(self, it, *_):
        if it is not None:
            self.pick.setValue(round(float(it.data(Qt.ItemDataRole.UserRole)), 2))

    def _on_click(self, ev):
        pickable = (self.fig.axes[:1] if self.fig.axes else []) + [a for a in self.nfig.axes if a.get_label() != "colorbar"]
        if ev.inaxes in pickable and ev.xdata:
            self.pick.setValue(round(float(ev.xdata), 2))

    def _regroup(self):
        self._redraw()
        if self.result:
            self.text.appendPlainText("\n".join(self._group_report()))

    def _redraw(self):
        self.fig.clear()
        ax = self.fig.add_subplot(2, 1, 1)
        ax2 = self.fig.add_subplot(2, 1, 2)
        P = self.pick.value()
        hz = frequency.period_to_hz(P, self.rowus.value())
        self.hz.setText(f"= {hz:.1f} Hz flicker (mains {hz / 2:.1f} Hz if 2x mains)")
        if not self.result:
            ax.text(0.5, 0.5, "Press Scan", ha="center", va="center", transform=ax.transAxes, color="0.5")
            ax2.set_axis_off()
            self.canvas.draw_idle()
            self.nfig.clear(); self.ncanvas.draw_idle()
            return
        scans = self.result["scans"]
        many = len(scans) > 8
        for s in scans:
            e = (s.score - s.score.min()) / max(np.ptp(s.score), 1e-12)
            ax.plot(s.grid, e, lw=0.5 if many else 0.9, alpha=0.35 if many else 0.8,
                    label=None if many else f"\u200b{name_of(s.path)} (best {s.best:.1f})")
        g, j, _ = self.result["joint"]
        jn = (j - j.min()) / max(np.ptp(j), 1e-12)
        if len(scans) > 1:
            ax.plot(g, jn, color="k", lw=2, label="joint")
        for c in self.result["cands"]:
            y = float(np.interp(c["period"], g, jn))
            col = "tab:green" if c["n_acc"] else ("tab:orange" if c["max"] >= 0.5 else "0.6")
            ax.plot([c["period"]], [y], marker="*" if c["recommended"] else "v", ms=15 if c["recommended"] else 8,
                    color=col, zorder=5)
            ax.annotate(f"{c['period']:.0f}", (c["period"], y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color=col)
        ax.axvline(P, color="tab:red", lw=1.2, ls="--")
        ax.set_xlabel("fundamental period (sensor rows) - click to pick;  markers: green = the cleaner would act, orange = weak")
        ax.set_ylabel("comb score (normalised)")
        ax.legend(fontsize=7, loc="upper right")
        sec = ax.secondary_xaxis("top", functions=(lambda p: 1e6 / (np.maximum(p, 1e-9) * self.rowus.value()),
                                                   lambda f: 1e6 / (np.maximum(f, 1e-9) * self.rowus.value())))
        sec.set_xlabel("flicker frequency (Hz)")
        if len(scans) <= 6:
            width = 0.8 / len(scans)
            for i, s in enumerate(scans):
                h = np.arange(1, len(s.per_h) + 1)
                ax2.bar(h + i * width - 0.4 + width / 2, np.log10(np.maximum(s.per_h, 1e-3)), width=width,
                        label="\u200b" + name_of(s.path))
        else:        # many files: median and inter-quartile range per harmonic
            L = min(len(s.per_h) for s in scans)
            M = np.log10(np.maximum(np.array([s.per_h[:L] for s in scans]), 1e-3))
            h = np.arange(1, L + 1)
            med = np.median(M, axis=0)
            ax2.bar(h, med, width=0.6, color="tab:blue")
            ax2.errorbar(h, med, yerr=[med - np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0) - med],
                         fmt="none", color="k", lw=0.8)
        ax2.axhline(np.log10(2), color="0.5", lw=0.8, ls=":")
        ax2.set_xlabel("harmonic of each file's best period (line at period / h rows)")
        ax2.set_ylabel("log10 power / floor")
        ax2.set_xticks(range(1, 17))
        self.canvas.draw_idle()
        self._draw_normalized()

    # ------------------------------------------------------------------ batch / normalized view
    def groups(self):
        """{group label: [scan, ...]} for the current group-by mode."""
        r = self.result
        fn = frequency.GROUP_MODES[self.groupby.currentText()]
        out = {}
        for s in r["scans"]:
            out.setdefault(fn(r["exif"].get(s.path, {})), []).append(s)
        return out

    def group_stats(self):
        """Per group: z curves on the common grid, median z, peak agreement, common peaks."""
        grid = self.result["joint"][0]
        stats = {}
        for g, ss in self.groups().items():
            Z = np.array([frequency.robust_z(np.interp(grid, s.grid, s.score)) for s in ss])
            ag = frequency.peak_agreement(grid, Z)
            zm = np.median(Z, axis=0)
            stats[g] = dict(scans=ss, Z=Z, agree=ag, zmed=zm,
                            peaks=frequency.common_peaks(grid, ag, zm, min_frac=0.5 if len(ss) <= 2 else 0.3))
        return grid, stats

    def _draw_normalized(self):
        f = self.nfig
        f.clear()
        if not self.result:
            self.ncanvas.draw_idle()
            return
        grid, stats = self.group_stats()
        P = self.pick.value()
        n = sum(len(v["scans"]) for v in stats.values())
        gs = f.add_gridspec(3, 1, height_ratios=[1.1, max(0.6, min(2.2, 0.09 * n)), 0.8])
        ax = f.add_subplot(gs[0])
        axh = f.add_subplot(gs[1], sharex=ax)
        axa = f.add_subplot(gs[2], sharex=ax)
        palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink",
                   "tab:olive", "tab:cyan", "0.4"]
        cols = {g: palette[i % len(palette)] for i, g in enumerate(stats)}
        rows, labels, seps = [], [], []
        for g, st in stats.items():
            for z in st["Z"]:
                ax.plot(grid, z, color=cols[g], lw=0.5, alpha=0.35)
            ax.plot(grid, st["zmed"], color=cols[g], lw=2, label=f"{g} (n={len(st['scans'])}), median")
            rows += list(st["Z"])
            labels += [name_of(s.path) for s in st["scans"]]
            seps.append(len(rows))
            if len(st["scans"]) < 2:
                continue                      # one file always "agrees" with itself
            axa.plot(grid, 100 * st["agree"], color=cols[g], lw=1.5, label=f"{g} (n={len(st['scans'])})")
            for Pk, a, zm in st["peaks"][:3]:
                axa.annotate(f"{Pk:.0f}", (Pk, 100 * a), textcoords="offset points", xytext=(0, 3), ha="center",
                             fontsize=7, color=cols[g])
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylabel("robust z (per file)")
        ax.set_title("normalised comb score: each file in units of its own spread (median 0); thick = group median",
                     fontsize=9)
        ax.legend(fontsize=6, loc="upper right", ncol=2, framealpha=0.6)
        im = axh.imshow(np.clip(np.array(rows), -2, 6), aspect="auto", cmap="magma", vmin=-2, vmax=6,
                        interpolation="nearest", extent=(grid[0], grid[-1], len(rows), 0))
        for y in seps[:-1]:
            axh.axhline(y, color="w", lw=1)
        if len(rows) <= 40:
            axh.set_yticks(np.arange(len(rows)) + 0.5)
            axh.set_yticklabels(labels, fontsize=6)
        else:
            axh.set_yticks([])
        axh.set_ylabel("files (by group)")
        cax = axh.inset_axes([1.005, 0, 0.012, 1])          # keeps the x axis aligned with the panels above
        cax.set_label("colorbar")
        cb = f.colorbar(im, cax=cax)
        cb.set_label("z", fontsize=7)
        axa.set_ylim(0, 110)
        axa.set_ylabel("% of the group's\nfiles peaking here")
        axa.set_xlabel("fundamental period (sensor rows) - click to pick")
        if axa.get_legend_handles_labels()[0]:
            axa.legend(fontsize=7, loc="upper right", ncol=3)
        else:
            axa.text(0.5, 0.5, "agreement needs groups of 2+ files", ha="center", va="center",
                     transform=axa.transAxes, color="0.5")
        for a in (ax, axh, axa):
            a.axvline(P, color="tab:red", lw=1, ls="--")
        self.ncanvas.draw_idle()

    def _group_report(self):
        grid, stats = self.group_stats()
        L = ["", f"GROUPS (by {self.groupby.currentText()}): common peaks of the normalised curves "
                 "(% of the group's files with a peak within +-1.2%, median z)"]
        for g, st in stats.items():
            pk = ", ".join(f"{Pk:.1f} ({frequency.period_to_hz(Pk, self.rowus.value()):.1f} Hz) {100 * a:.0f}% z {zm:.1f}"
                           for Pk, a, zm in st["peaks"]) or "no common peak"
            L.append(f"  {g:24s} n={len(st['scans']):<3d} {pk}")
            for s, z in zip(st["scans"], st["Z"]):
                L.append(f"      {name_of(s.path):34s} max z {z.max():5.1f}  peaks "
                         + ", ".join(f"{x:.0f}" for x in frequency.file_peaks(grid, z)))
        return L

    def _write_report(self):
        r, row_us = self.result, self.rowus.value()
        L = ["", "=" * 96, "DETECT FREQUENCY REPORT", "=" * 96,
             f"range {self.pmin.value():.0f}-{self.pmax.value():.0f} rows, step {self.step.value()}, row time {row_us:.3f} us", "",
             "SUGGESTIONS (score >= 1: the full run would act; ranked by files accepted, then median score; * = recommended)",
             f"{'':2s}{'period':>8s} {'Hz':>7s}  {'files':>5s} {'median':>7s}  per-file scores / verdict / notes"]
        for c in r["cands"]:
            hz_c = frequency.period_to_hz(c["period"], row_us)
            L.append(f"{'*' if c['recommended'] else ' ':2s}{c['period']:8.1f} {hz_c:7.1f}  {c['n_acc']:>2d}/{len(c['scores']):<2d} "
                     f"{c['median']:7.2f}  [{', '.join(f'{x:.2f}' for x in c['scores'])}] {c['verdict']}"
                     + (f"; {'; '.join(c['notes'])}" if c["notes"] else ""))
        L += ["", "PER FILE (comb scan)"]
        for s in r["scans"]:
            hz_s = frequency.period_to_hz(s.best, row_us)
            top = np.argsort(-s.per_h)[:4] + 1
            L.append(f"  {name_of(s.path)}: best {s.best:.2f} rows = {hz_s:.1f} Hz, low-harmonic evidence "
                     f"{s.ratio_frame_low:.1f} (flicker-free < ~17), scan {s.seconds:.1f} s")
            L.append("    strongest lines: " + ", ".join(f"h{h} {s.best / h:.1f} rows {hz_s * h:.0f} Hz {s.per_h[h - 1]:.0f}x" for h in top))
            L.append("    per harmonic   : " + " ".join(f"{x:.0f}" for x in s.per_h))
        L += self._group_report()
        self.text.appendPlainText("\n".join(L))
        if self.ext_log:
            self.ext_log("\n".join(L))

    def _accept(self):
        self.chosen = self.pick.value()
        self.applied = True
        self.log(f"using period {self.chosen:.2f} rows")
        self.periodChosen.emit(self.chosen)
        self.accept()

    def _halt(self):
        self.stop()
        if self.thread:
            self.thread.wait(3000)

    def closeEvent(self, e):
        self._halt()
        super().closeEvent(e)

    def reject(self):
        self._halt()
        super().reject()
