"""CSM desktop app (PySide6): cull a folder, compare before / after, detect the flicker frequency,
export corrected files. The work runs on a background job queue (GPU when CuPy is available); results
are cached in sidecars so a folder re-opens instantly. RAW files are never modified."""
from __future__ import annotations

import os
import sys
import time
import queue
import traceback
from collections import OrderedDict
from contextlib import contextmanager

from PySide6.QtCore import Qt, QThread, Signal, QSettings, QTimer
from PySide6.QtGui import QAction, QKeySequence, QColor, QFont
from PySide6.QtWidgets import (QApplication, QMainWindow, QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
                               QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QDoubleSpinBox, QCheckBox,
                               QPushButton, QProgressBar, QSplitter, QTextBrowser, QGroupBox, QFormLayout, QToolBar,
                               QAbstractItemView, QMessageBox, QLineEdit, QStyle, QTabWidget, QPlainTextEdit)

import csm

from . import analysis, frequency, screening, sidecar
from .viewer import CompareView, to_qimage
from .detect import DetectDialog

COLS = ["", "File", "Screen", "Severity", "Status", "Flicker", "Strength", "Time"]
C_FLAG, C_FILE, C_SCREEN, C_SEV, C_STATUS, C_FLICK, C_STRENGTH, C_TIME = range(len(COLS))
PATH_ROLE = Qt.ItemDataRole.UserRole + 1
KEEP_STATES = 2          # analysis states kept in memory for fast export (each ~300 MB)


class Worker(QThread):
    """Sequential job queue: ('analyze'|'screen', path, cfg) and ('export', path, cfg, out_dir, fmt).
    One job at a time: the GPU and memory are shared. Results go to the sidecars from this thread."""
    started_job = Signal(str, str)
    progress = Signal(str, str, float, str, float, float)     # kind, path, fraction, text, elapsed, remaining (-1: unknown)
    log = Signal(str)
    analyzed = Signal(object)
    reanalyzed = Signal(object)          # analysis run as part of an export (not a job of its own)
    screened = Signal(object)
    exported = Signal(str, list)
    failed = Signal(str, str)
    idle = Signal()

    def __init__(self, results):
        super().__init__()
        self.q = queue.Queue()
        self.results = results
        self.sidecar_mode = "folder"
        self._cancel = False

    def submit(self, job):
        self.q.put(job)

    def cancel(self):
        self._cancel = True
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def _analyze(self, kind, path, cfg):
        name = os.path.basename(path)
        last = [""]

        def prog(f, text, el, rem):
            self.progress.emit(kind, path, f, text, el, -1.0 if rem is None else rem)
            if text != last[0]:
                last[0] = text
                self.log.emit(f"  {name}: {text} ({el:.1f} s)")
        res = analysis.analyze(path, cfg, progress=prog, cancelled=lambda: self._cancel)
        if not res.error and self.sidecar_mode != "off":
            try:
                akey = sidecar.analysis_key(cfg)
                rec = res.to_record()
                rec["previews"] = sidecar.save_previews(path, self.sidecar_mode, akey,
                                                        {"before": res.before, "after": res.after if res.banded else None,
                                                         "map": res.cmap})
                sidecar.update(path, self.sidecar_mode, "analysis", akey, rec)
                self.log.emit(f"  {name}: sidecar saved ({sidecar.sidecar_dir(path, self.sidecar_mode)})")
            except Exception as ex:
                self.log.emit(f"  {name}: sidecar not written: {ex}")
        return res

    def run(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            self._cancel = False
            kind, path = job[0], job[1]
            self.started_job.emit(kind, path)
            try:
                if kind == "analyze":
                    self.analyzed.emit(self._analyze(kind, path, job[2]))
                elif kind == "screen":
                    self.progress.emit(kind, path, 0.0, "screening", 0.0, -1.0)
                    sc = screening.screen(path, job[2])
                    if not sc.error and self.sidecar_mode != "off":
                        try:
                            sidecar.update(path, self.sidecar_mode, "screen", sidecar.screen_key(job[2]["mains_period"]),
                                           {"needs_fix": sc.needs_fix, "severity": sc.severity, "stats": sc.stats,
                                            "seconds": sc.seconds})
                        except Exception as ex:
                            self.log.emit(f"  {os.path.basename(path)}: sidecar not written: {ex}")
                    self.screened.emit(sc)
                elif kind == "export":
                    cfg, out_dir, fmt = job[2], job[3], job[4]
                    res = self.results.get(path)
                    if res is None or res.state is None:
                        # not in memory (older or loaded from the sidecar): re-run the analysis first
                        res = self._analyze(kind, path, cfg)
                        if res.error:
                            raise RuntimeError(res.error)
                        self.reanalyzed.emit(res)
                    self.progress.emit(kind, path, 0.98, "writing files", 0.0, -1.0)
                    self.exported.emit(path, analysis.export(res, out_dir, fmt))
            except Exception as ex:
                self.failed.emit(path, "cancelled" if "cancelled" in str(ex) else f"{ex}\n{traceback.format_exc(limit=3)}")
            if self.q.empty():
                self.idle.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CSM - flicker banding removal")
        self.resize(1500, 950)
        self.settings = QSettings("csm", "csm-gui")
        self.paths: list[str] = []
        self.results: dict[str, analysis.Result] = {}
        self.state_lru: OrderedDict[str, None] = OrderedDict()
        self.pending = 0
        self.total_jobs = self.done_jobs = 0
        self.row_of: dict[str, int] = {}     # path -> table row (Qt's item.row() is a linear search)
        self._bulk_depth = 0
        self.gpu = csm.gpu_name()

        self.worker = Worker(self.results)
        self.worker.started_job.connect(self._job_started)
        self.worker.progress.connect(self._job_progress)
        self.worker.log.connect(self.log)
        self.worker.analyzed.connect(self._analyzed)
        self.worker.reanalyzed.connect(self._result_row)
        self.worker.screened.connect(self._screened)
        self.screens: dict[str, screening.Screen] = {}
        self.thumbs: OrderedDict[str, object] = OrderedDict()
        self.worker.exported.connect(self._exported)
        self.worker.failed.connect(self._failed)
        self.worker.idle.connect(self._idle)
        self.worker.start()

        self._build_actions()
        self._build_ui()
        self._load_settings()

    # ------------------------------------------------------------------ UI
    def _build_actions(self):
        st = self.style()
        tb = QToolBar("Main"); tb.setMovable(False)
        self.addToolBar(tb)
        def act(text, slot, icon=None, key=None, tip=""):
            a = QAction(text, self)
            if icon is not None:
                a.setIcon(st.standardIcon(icon))
            if key:
                a.setShortcut(QKeySequence(key))
            a.setToolTip(tip or text)
            a.triggered.connect(slot)
            tb.addAction(a)
            return a
        act("Open folder", self.open_folder, QStyle.StandardPixmap.SP_DirOpenIcon, "Ctrl+O", "Open a folder of RAW files")
        act("Open files", self.open_files, QStyle.StandardPixmap.SP_FileIcon, "Ctrl+Shift+O")
        tb.addSeparator()
        act("Screen all (fast)", self.screen_all, QStyle.StandardPixmap.SP_BrowserReload, "Ctrl+K",
            "Cull: fast check of every file (about 1 s per photo on the GPU); files that need fixing get ticked")
        act("Analyze selected", self.analyze_selected, QStyle.StandardPixmap.SP_MediaPlay, "Ctrl+R")
        act("Analyze all", self.analyze_all, QStyle.StandardPixmap.SP_MediaSeekForward)
        act("Stop", self.stop, QStyle.StandardPixmap.SP_MediaStop, "Esc")
        tb.addSeparator()
        act("Detect frequency...", self.detect_frequency, QStyle.StandardPixmap.SP_FileDialogContentsView, "Ctrl+F",
            "Scan the flicker period of several selected files (else the ticked ones, else all), compare them\n"
            "normalised and grouped by shutter speed, and choose the period to clean with")
        tb.addSeparator()
        act("Export selected", self.export_selected, QStyle.StandardPixmap.SP_DialogSaveButton, "Ctrl+E")
        act("Export all banded", self.export_all, QStyle.StandardPixmap.SP_DriveHDIcon)
        tb.addSeparator()
        act("Remediate ticked", self.remediate_ticked, QStyle.StandardPixmap.SP_DialogApplyButton, "Ctrl+Shift+E",
            "Full analysis + export of every ticked file")
        act("Copy ticked to...", self.copy_ticked, QStyle.StandardPixmap.SP_DialogOpenButton, "",
            "Copy the ticked RAW files into a folder (for your editor)")
        act("Save list...", self.save_list, QStyle.StandardPixmap.SP_FileDialogDetailedView, "",
            "Save the screening / analysis results as CSV")

    def _build_ui(self):
        split = QSplitter(Qt.Orientation.Horizontal)
        # left: files + settings
        left = QWidget(); ll = QVBoxLayout(left); ll.setContentsMargins(4, 4, 4, 4)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        # fixed widths (fitted once per batch): ResizeToContents re-measures every row on every cell change,
        # which makes large folders crawl
        for c in range(len(COLS)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
        for c, wd in zip(range(len(COLS)), (26, 170, 78, 66, 130, 92, 70, 50)):
            self.table.setColumnWidth(c, wd)
        hh.setResizeContentsPrecision(200)          # measure at most 200 rows when fitting
        self.table.itemSelectionChanged.connect(self._selection_changed)
        # sorting on header click only (not on every cell update): rows stay put while results arrive,
        # and the path -> row map only changes here
        self.table.setSortingEnabled(False)
        hh.setSectionsClickable(True)
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        hh.sortIndicatorChanged.connect(self.sort_by)
        hh.setSectionResizeMode(C_FILE, QHeaderView.ResizeMode.Stretch)
        frow = QHBoxLayout()
        frow.addWidget(QLabel("Show"))
        self.filter = QComboBox(); self.filter.addItems(["all", "needs fix", "clean", "not screened", "ticked"])
        self.filter.currentIndexChanged.connect(self._apply_filter)
        frow.addWidget(self.filter)
        self.counts = QLabel(""); frow.addWidget(self.counts, 1)
        for label, fn in (("Tick all shown", lambda: self._tick_shown(True)), ("Untick", lambda: self._tick_shown(False))):
            b = QPushButton(label); b.clicked.connect(fn); frow.addWidget(b)
        ll.addLayout(frow)
        self.table.cellDoubleClicked.connect(lambda r, c: self.analyze_selected())
        ll.addWidget(self.table, 1)

        box = QGroupBox("Settings"); form = QFormLayout(box)
        prow = QHBoxLayout()
        self.period = QDoubleSpinBox(); self.period.setRange(20, 5000); self.period.setDecimals(2)
        self.period.setSuffix(" rows"); self.period.setValue(analysis.A6700_PERIOD)
        self.period.setToolTip("Mains flicker period in sensor rows. A6700 full-res electronic shutter: 645 at 50 Hz mains, ~537 at 60 Hz.\nUse 'Detect frequency' to measure it.")
        self.period.valueChanged.connect(self._period_changed)
        self.hz = QLabel("")
        prow.addWidget(self.period); prow.addWidget(self.hz)
        form.addRow("Flicker period", prow)
        pre = QHBoxLayout()
        for label, v in (("50 Hz", 645.0), ("60 Hz", 537.5)):
            b = QPushButton(label); b.setToolTip(f"A6700 preset: {v} rows"); b.clicked.connect(lambda _, v=v: self.period.setValue(v))
            pre.addWidget(b)
        dbtn = QPushButton("Detect..."); dbtn.clicked.connect(self.detect_frequency); pre.addWidget(dbtn)
        form.addRow("", pre)
        self.use_gpu = QCheckBox(f"GPU ({self.gpu})" if self.gpu else "GPU (not available: CPU, slower)")
        self.use_gpu.setChecked(bool(self.gpu)); self.use_gpu.setEnabled(bool(self.gpu))
        form.addRow("Compute", self.use_gpu)
        self.use_global = QCheckBox("global stage (one light, whole frame)"); self.use_global.setChecked(True)
        self.use_local = QCheckBox("per-fixture stage (other PWM lines)"); self.use_local.setChecked(True)
        form.addRow("Extra stages", self.use_global)
        form.addRow("", self.use_local)
        self.fmt = QComboBox(); self.fmt.addItems(["TIFF 16-bit + JPEG", "DNG (experimental)"])
        form.addRow("Export format", self.fmt)
        orow = QHBoxLayout()
        self.outdir = QLineEdit(); self.outdir.setPlaceholderText(f"next to the RAW files ({analysis.OUTPUT_SUBFOLDER}/ subfolder)")
        ob = QPushButton("..."); ob.setMaximumWidth(32); ob.clicked.connect(self._choose_outdir)
        orow.addWidget(self.outdir); orow.addWidget(ob)
        form.addRow("Output folder", orow)
        self.sidecar_mode = QComboBox()
        for label, key in (("next to the photos (.csm/ folder)", "folder"), ("app cache (~/.cache/csm)", "cache"), ("off", "off")):
            self.sidecar_mode.addItem(label, key)
        self.sidecar_mode.setToolTip("Screening, analysis summaries + previews and frequency scans are cached per file so a folder\n"
                                     "re-opens instantly. RAW files are never modified; exports never overwrite (-1, -2, ... are added).")
        self.sidecar_mode.currentIndexChanged.connect(self._sidecar_mode_changed)
        form.addRow("Sidecars", self.sidecar_mode)
        self.echo = QCheckBox("also print the console log to the terminal"); self.echo.setChecked(True)
        form.addRow("Log", self.echo)
        ll.addWidget(box)
        split.addWidget(left)

        # right: viewer + info
        right = QWidget(); rl = QVBoxLayout(right); rl.setContentsMargins(4, 4, 4, 4)
        bar = QHBoxLayout()
        self.mode = QComboBox()
        for label, key in (("Before | after (drag the line)", "compare"), ("After", "after"), ("Before", "before"), ("Correction map", "map")):
            self.mode.addItem(label, key)
        self.mode.currentIndexChanged.connect(lambda: self.view.set_mode(self.mode.currentData()))
        bar.addWidget(QLabel("View")); bar.addWidget(self.mode)
        for label, sc in (("Fit", None), ("50%", 1.0), ("100%", 2.0), ("200%", 4.0)):
            b = QPushButton(label); b.clicked.connect(lambda _, sc=sc: self.view.set_zoom(sc)); bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(QLabel("wheel: zoom, drag: pan, double-click: 100%"))
        rl.addLayout(bar)
        vsplit = QSplitter(Qt.Orientation.Vertical)
        self.view = CompareView()
        vsplit.addWidget(self.view)
        self.info = QTextBrowser(); self.info.setOpenExternalLinks(True)
        self.console = QPlainTextEdit(); self.console.setReadOnly(True); self.console.setMaximumBlockCount(20000)
        self.console.setFont(QFont("monospace", 9)); self.console.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.addTab(self.info, "Info")
        self.bottom_tabs.addTab(self.console, "Console")
        vsplit.addWidget(self.bottom_tabs)
        vsplit.setSizes([740, 210])
        rl.addWidget(vsplit, 1)
        split.addWidget(right)
        split.setSizes([560, 940])
        self.setCentralWidget(split)

        self.status = QLabel("Open a folder of RAW files (Ctrl+O)")
        self.prog = QProgressBar(); self.prog.setMinimumWidth(320); self.prog.setRange(0, 1000)
        self.prog.setTextVisible(True); self.prog.setFormat("idle"); self.prog.setValue(0)
        self.statusBar().addWidget(self.status, 1)
        self.statusBar().addPermanentWidget(self.prog)
        self._period_changed()

    def _load_settings(self):
        p = self.settings.value("period")
        if p:
            self.period.setValue(float(p))
        self.outdir.setText(self.settings.value("outdir", "") or "")
        m = self.settings.value("sidecar_mode", "folder")
        self.sidecar_mode.setCurrentIndex(max(0, [self.sidecar_mode.itemData(i) for i in range(3)].index(m) if m in sidecar.MODES else 0))
        self.echo.setChecked(str(self.settings.value("echo", "true")).lower() == "true")
        self.worker.sidecar_mode = self.sidecar_mode.currentData()
        last = self.settings.value("last_folder")
        self.last_folder = last if last and os.path.isdir(last) else os.path.expanduser("~")

    def closeEvent(self, e):
        self.settings.setValue("period", self.period.value())
        self.settings.setValue("outdir", self.outdir.text())
        self.settings.setValue("last_folder", self.last_folder)
        self.settings.setValue("sidecar_mode", self.sidecar_mode.currentData())
        self.settings.setValue("echo", self.echo.isChecked())
        self.worker.cancel(); self.worker.submit(None); self.worker.wait(3000)
        super().closeEvent(e)

    # ------------------------------------------------------------------ helpers
    def cfg(self):
        return analysis.make_cfg(self.period.value(), self.use_gpu.isChecked(), self.use_global.isChecked(), self.use_local.isChecked())

    def _period_changed(self):
        if getattr(self, "screens", None) is not None and hasattr(self, "counts"):
            self.screens.clear()             # screening depends on the period
            with self.bulk():
                for p in self.paths:
                    self._set_cell(p, C_SCREEN, ""); self._set_cell(p, C_SEV, "")
                self._load_sidecars(results=False)
        hz = frequency.period_to_hz(self.period.value())
        self.hz.setText(f"~{hz:.1f} Hz (A6700 row time)")

    def _choose_outdir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.outdir.text() or self.last_folder)
        if d:
            self.outdir.setText(d)

    def _row(self, path):
        return self.row_of.get(path, -1)

    def sort_by(self, col, order=Qt.SortOrder.AscendingOrder):
        hh = self.table.horizontalHeader()
        if hh.sortIndicatorSection() != col or hh.sortIndicatorOrder() != order:
            hh.blockSignals(True); hh.setSortIndicator(col, order); hh.blockSignals(False)
        self.table.sortItems(col, order)
        self._rebuild_rows()

    def _fit_columns(self):
        for c in range(len(COLS)):
            if c != C_FILE:
                self.table.resizeColumnToContents(c)

    def _rebuild_rows(self):
        self.row_of = {}
        for r in range(self.table.rowCount()):
            it = self.table.item(r, C_FILE)
            if it is not None:
                self.row_of[it.data(PATH_ROLE)] = r

    @contextmanager
    def bulk(self):
        """Batch table updates: no re-sort / repaint / filter per cell; once at the end."""
        self._bulk_depth += 1
        if self._bulk_depth == 1:
            self.table.setUpdatesEnabled(False)
        try:
            yield
        finally:
            self._bulk_depth -= 1
            if self._bulk_depth == 0:
                self.table.setUpdatesEnabled(True)
                self._fit_columns()
                self._apply_filter()
                self._update_counts()

    def _path_at(self, r):
        it = self.table.item(r, C_FILE)
        return it.data(PATH_ROLE) if it is not None else None

    def _set_cell(self, path, col, text, color=None, sort_value=None):
        r = self._row(path)
        if r < 0:
            return
        it = QTableWidgetItem()
        if sort_value is not None:
            it.setData(Qt.ItemDataRole.DisplayRole, float(sort_value))
        else:
            it.setText(text)
        if color:
            it.setForeground(QColor(color))
        self.table.setItem(r, col, it)

    def selected_paths(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [p for p in (self._path_at(r) for r in rows) if p]

    def ticked_paths(self):
        out = []
        for r in range(self.table.rowCount()):
            it = self.table.item(r, C_FLAG)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                out.append(self._path_at(r))
        return [p for p in out if p]

    def _set_tick(self, path, on):
        r = self._row(path)
        if r >= 0 and self.table.item(r, C_FLAG) is not None:
            self.table.item(r, C_FLAG).setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _tick_shown(self, on):
        with self.bulk():
            for r in range(self.table.rowCount()):
                if not self.table.isRowHidden(r):
                    it = self.table.item(r, C_FLAG)
                    if it is not None:
                        it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    # ------------------------------------------------------------------ console / sidecars
    def log(self, msg):
        stamp = time.strftime("%H:%M:%S")
        for i, line in enumerate(str(msg).splitlines() or [""]):
            out = f"[{stamp}] {line}" if i == 0 else f"           {line}"
            self.console.appendPlainText(out)
            if self.echo.isChecked():
                print(out, flush=True)

    def _sidecar_mode_changed(self):
        self.worker.sidecar_mode = self.sidecar_mode.currentData()
        self.log(f"sidecars: {self.sidecar_mode.currentText()}")
        if self.paths:
            self._load_sidecars()
            self._update_counts()

    def _load_sidecars(self, results=True):
        """Fill screening / analysis results for the current settings from the sidecars."""
        mode = self.sidecar_mode.currentData()
        if mode == "off" or not self.paths:
            return
        with self.bulk():
            self._load_sidecars_inner(mode, results)

    def _load_sidecars_inner(self, mode, results):
        t0 = time.time()
        cfg = self.cfg()
        skey, akey = sidecar.screen_key(cfg["mains_period"]), sidecar.analysis_key(cfg)
        ns = na = 0
        for p in self.paths:
            d = sidecar.load(p, mode)
            if not d:
                continue
            rec = d.get("screen", {}).get(skey)
            if rec is not None and p not in self.screens:
                sc = screening.Screen(p, bool(rec["needs_fix"]), float(rec["severity"]), rec["stats"], float(rec["seconds"]))
                self._screened(sc, requeued=False)
                if sc.needs_fix:
                    self._set_tick(p, True)
                ns += 1
            rec = d.get("analysis", {}).get(akey)
            if results and rec is not None and p not in self.results:
                self._result_row(analysis.Result.from_record(p, rec, d["_dir"]))
                na += 1
        if ns or na:
            self.log(f"sidecars: loaded {ns} screening(s), {na} analysis result(s) in {1000 * (time.time() - t0):.0f} ms")

    # ------------------------------------------------------------------ files
    def open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder with RAW files", self.last_folder)
        if d:
            self.last_folder = d
            self.set_paths(analysis.list_raws(d))

    def open_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "RAW files", self.last_folder,
                                             "RAW files (*.ARW *.arw *.DNG *.dng *.NEF *.nef *.CR2 *.cr2 *.CR3 *.cr3 *.RAF *.raf *.RW2 *.rw2 *.ORF *.orf);;All files (*)")
        if fs:
            self.last_folder = os.path.dirname(fs[0])
            self.set_paths(fs)

    def set_paths(self, paths):
        self.paths = list(paths)
        self.row_of = {p: r for r, p in enumerate(self.paths)}
        self._bulk_depth += 1
        self.table.setUpdatesEnabled(False)
        hh = self.table.horizontalHeader()
        hh.blockSignals(True); hh.setSortIndicator(-1, Qt.SortOrder.AscendingOrder); hh.blockSignals(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.paths))
        for r, p in enumerate(self.paths):
            flag = QTableWidgetItem(); flag.setFlags(flag.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            flag.setCheckState(Qt.CheckState.Unchecked)
            self.table.setItem(r, C_FLAG, flag)
            it = QTableWidgetItem(os.path.basename(p)); it.setData(PATH_ROLE, p)
            self.table.setItem(r, C_FILE, it)
            res = self.results.get(p)
            self.table.setItem(r, C_STATUS, QTableWidgetItem(self._status_text(res) if res else "not analyzed"))
        try:
            for p in self.paths:
                if p in self.screens:
                    self._screened(self.screens[p], requeued=False)
            self._load_sidecars()
        finally:
            self._bulk_depth -= 1
            self.table.setUpdatesEnabled(True)
            self._fit_columns()
            self._apply_filter()
            self._update_counts()
        self.status.setText(f"{len(self.paths)} file(s). Cull: Screen all (Ctrl+K). Or select a file and Analyze (Ctrl+R).")
        if self.paths:
            self.table.selectRow(0)

    @staticmethod
    def _status_text(res):
        if res.error:
            return "error"
        return "banded - corrected" if res.banded else "clean"

    # ------------------------------------------------------------------ jobs
    def _queue(self, job):
        self.pending += 1
        self.total_jobs += 1
        self.prog.setFormat(f"{self.done_jobs}/{self.total_jobs} jobs")
        self.worker.submit(job)

    def analyze_selected(self):
        for p in self.selected_paths():
            self._set_cell(p, C_STATUS, "queued")
            self._queue(("analyze", p, self.cfg()))

    def analyze_all(self):
        cfg = self.cfg()
        with self.bulk():
            for p in self.paths:
                if p not in self.results:
                    self._set_cell(p, C_STATUS, "queued")
                    self._queue(("analyze", p, cfg))

    def stop(self):
        self.worker.cancel()
        self.total_jobs = self.done_jobs + (1 if self.pending else 0)
        self.pending = 0
        with self.bulk():
            for p in self.paths:
                r = self._row(p)
                for col, idle in ((C_STATUS, "not analyzed"), (C_SCREEN, "")):
                    it = self.table.item(r, col)
                    if it and it.text() in ("queued", "export queued"):
                        self._set_cell(p, col, idle)
        self.status.setText("Stopping the current file...")
        self.log("stop requested")

    # ------------------------------------------------------------------ culling
    def screen_all(self):
        todo = [p for p in self.paths if p not in self.screens]
        if not todo:
            self.status.setText("All files already screened (change the period to re-screen).")
            return
        cfg = self.cfg()
        with self.bulk():
            for p in todo:
                self._set_cell(p, C_SCREEN, "queued")
                self._queue(("screen", p, cfg))

    def _screened(self, sc, requeued=True):
        if requeued:
            self._done_one()
        self.screens[sc.path] = sc
        if sc.error:
            self._set_cell(sc.path, C_SCREEN, "error", "#c53030")
        elif sc.needs_fix:
            self._set_cell(sc.path, C_SCREEN, "needs fix", "#c05621")
            self._set_cell(sc.path, C_SEV, "", sort_value=round(sc.severity, 2))
            if requeued:
                self._set_tick(sc.path, True)
        else:
            self._set_cell(sc.path, C_SCREEN, "clean", "#2f855a")
            self._set_cell(sc.path, C_SEV, "", sort_value=0.0)
        if self._bulk_depth == 0:
            self._update_counts()
            self._apply_filter_row(sc.path)

    def _update_counts(self):
        sc = [self.screens[p] for p in self.paths if p in self.screens]
        nf = sum(s.needs_fix for s in sc)
        self.counts.setText(f"{len(self.paths)} files, {len(sc)} screened: {nf} need fixing, {len(sc) - nf} clean")

    def _show_row(self, p, mode, ticked):
        sc = self.screens.get(p)
        return (mode == "all" or (mode == "needs fix" and sc is not None and sc.needs_fix)
                or (mode == "clean" and sc is not None and not sc.needs_fix and not sc.error)
                or (mode == "not screened" and sc is None) or (mode == "ticked" and p in ticked))

    def _apply_filter(self):
        mode = self.filter.currentText()
        ticked = set(self.ticked_paths()) if mode == "ticked" else set()
        for r in range(self.table.rowCount()):
            p = self._path_at(r)
            self.table.setRowHidden(r, not self._show_row(p, mode, ticked))

    def _apply_filter_row(self, p):
        r = self._row(p)
        mode = self.filter.currentText()
        if r >= 0 and mode != "ticked":
            self.table.setRowHidden(r, not self._show_row(p, mode, set()))

    def remediate_ticked(self):
        paths = self.ticked_paths()
        if not paths:
            QMessageBox.information(self, "Remediate", "Tick the files to fix (Screen all ticks the ones that need it).")
            return
        fmt = "dng" if self.fmt.currentIndex() == 1 else "tiff"
        cfg = self.cfg()
        with self.bulk():
            for p in paths:
                self._set_cell(p, C_STATUS, "export queued")
                if p not in self.results:
                    self._queue(("analyze", p, cfg))
                self._queue(("export", p, cfg, self._out_dir(p), fmt))

    def copy_ticked(self):
        import shutil
        paths = self.ticked_paths()
        if not paths:
            QMessageBox.information(self, "Copy", "No ticked files.")
            return
        d = QFileDialog.getExistingDirectory(self, "Copy ticked RAW files to", self.last_folder)
        if not d:
            return
        n = 0
        for p in paths:
            dst = os.path.join(d, os.path.basename(p))
            if os.path.abspath(dst) == os.path.abspath(p) or os.path.exists(dst):
                continue                      # never overwrite
            shutil.copy2(p, dst); n += 1
        self.status.setText(f"Copied {n} file(s) to {d} (existing files were left untouched).")

    def save_list(self):
        import csv
        f, _ = QFileDialog.getSaveFileName(self, "Save list", os.path.join(self.last_folder, "csm_cull.csv"), "CSV (*.csv)")
        if not f:
            return
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "ticked", "screen", "severity_stops", "evidence_frame", "evidence_strips", "evidence_tiles",
                        "evidence_single", "analysis", "flicker_rows", "strength_stops"])
            ticked = set(self.ticked_paths())
            for p in self.paths:
                sc, res = self.screens.get(p), self.results.get(p)
                acc = [l for l in res.lines if l.accepted] if res else []
                w.writerow([p, int(p in ticked), sc.verdict() if sc else "", f"{sc.severity:.3f}" if sc else "",
                            *(f"{sc.stats.get(k, 0):.2f}" if sc else "" for k in ("frame", "strips", "tiles", "single")),
                            self._status_text(res) if res else "", f"{acc[0].period_rows:.2f}" if acc else "",
                            f"{max(l.peak_amp_stops for l in acc):.3f}" if acc else ""])
        self.status.setText(f"Saved {f}")

    def _thumb(self, path):
        """Camera preview as a QImage (cached), or an error string."""
        if path not in self.thumbs:
            from PySide6.QtGui import QImage
            try:
                kind, data = analysis.thumbnail(path)
                img = QImage.fromData(data) if kind == "jpeg" else to_qimage(data)
                if img is None or img.isNull():
                    raise ValueError("could not decode the embedded preview")
                if img.width() > 2400:
                    img = img.scaledToWidth(2400, Qt.TransformationMode.SmoothTransformation)
                self.thumbs[path] = img.convertToFormat(QImage.Format.Format_RGB888)
            except Exception as ex:
                self.thumbs[path] = f"{type(ex).__name__}: {ex}"
            while len(self.thumbs) > 30:
                self.thumbs.popitem(last=False)
        return self.thumbs[path]

    def detect_frequency(self):
        # batch: several selected files, else the ticked ones, else the whole folder
        sel = self.selected_paths()
        ticked = self.ticked_paths()
        paths = sel if len(sel) > 1 else (ticked or self.paths)
        if not paths:
            QMessageBox.information(self, "Detect frequency", "Open some RAW files first.")
            return
        self.log(f"detect frequency on {len(paths)} file(s) ({'selection' if len(sel) > 1 else 'ticked' if ticked else 'all'}); "
                 "about 6 s per file not yet in the sidecars")
        d = DetectDialog(paths, self.cfg(), self.period.value(), self, sidecar_mode=self.sidecar_mode.currentData(),
                         log_fn=self.log)
        d.exec()
        accepted, chosen = d.applied, d.chosen
        d.deleteLater()
        if accepted:
            # applied only after the dialog has closed: a question box raised while the modal dialog
            # was still open could end up hidden behind it and block both windows
            QTimer.singleShot(0, lambda: self._period_from_detect(chosen))

    def _period_from_detect(self, p):
        old = self.period.value()
        self.period.setValue(p)
        stale = [q for q, r in self.results.items() if r and not r.error and abs(p - old) > 1e-6]
        if stale and QMessageBox.question(self, "Period changed",
                                          f"Flicker period set to {p:.2f} rows.\nRe-analyze the {len(stale)} file(s) already analyzed with {old:.2f}?") \
                == QMessageBox.StandardButton.Yes:
            cfg = self.cfg()
            with self.bulk():
                for q in stale:
                    self._set_cell(q, C_STATUS, "queued")
                    self._queue(("analyze", q, cfg))

    def _out_dir(self, path):
        return self.outdir.text().strip() or os.path.join(os.path.dirname(path), analysis.OUTPUT_SUBFOLDER)

    def export_selected(self):
        self._export(self.selected_paths())

    def export_all(self):
        self._export([p for p in self.paths if (r := self.results.get(p)) is not None and r.banded])

    def _export(self, paths):
        if not paths:
            QMessageBox.information(self, "Export", "Nothing to export: select analyzed, banded files (or Analyze first).")
            return
        fmt = "dng" if self.fmt.currentIndex() == 1 else "tiff"
        cfg = self.cfg()
        with self.bulk():
            for p in paths:
                r = self.results.get(p)
                if r is not None and not r.banded and not r.error:
                    continue                      # clean frames: nothing to correct
                self._set_cell(p, C_STATUS, "export queued")
                self._queue(("export", p, cfg, self._out_dir(p), fmt))

    def _job_started(self, kind, path):
        if kind == "screen":
            self._set_cell(path, C_SCREEN, "screening...")
        else:
            self._set_cell(path, C_STATUS, "analyzing..." if kind == "analyze" else "exporting...")
        verb = {"analyze": "Analyzing", "export": "Exporting", "screen": "Screening"}[kind]
        self.status.setText(f"{verb} {os.path.basename(path)}")
        self.log(f"{verb.lower()} {os.path.basename(path)} (job {self.done_jobs + 1}/{self.total_jobs}"
                 f"{', ' + self.gpu if self.use_gpu.isChecked() and self.gpu else ', CPU'})")
        self._job_progress(kind, path, 0.0, "starting", 0.0, -1.0)

    def _job_progress(self, kind, path, f, text, el, rem):
        verb = {"analyze": "Analyzing", "export": "Exporting", "screen": "Screening"}[kind]
        tot = max(self.total_jobs, 1)
        overall = min((self.done_jobs + f) / tot, 1.0)
        self.prog.setValue(int(1000 * overall))
        self.prog.setFormat(f"{100 * overall:.0f}%  (job {min(self.done_jobs + 1, tot)}/{tot})")
        if kind != "screen":
            t = f"{verb} {os.path.basename(path)}: {text} - {100 * f:.0f}%, {el:.0f} s"
            t += f", ~{rem:.0f} s left" if rem >= 0 else ", taking longer than last time"
            self.status.setText(t)
            self._set_cell(path, C_STATUS, f"{verb.lower()} {100 * f:.0f}%")
        else:
            self.status.setText(f"Screening {os.path.basename(path)} ({self.done_jobs + 1}/{tot})")

    def _done_one(self):
        self.pending = max(0, self.pending - 1)
        self.done_jobs += 1
        tot = max(self.total_jobs, 1)
        self.prog.setValue(int(1000 * min(self.done_jobs / tot, 1.0)))

    def _analyzed(self, res):
        self._done_one()
        if res.error == "cancelled":
            self._set_cell(res.path, C_STATUS, "stopped" if res.path not in self.results else self._status_text(self.results[res.path]))
            self.log(f"{os.path.basename(res.path)}: stopped")
            return
        self.log(f"{os.path.basename(res.path)}: {res.summary()} ({res.seconds:.1f} s)")
        self._result_row(res)

    def _result_row(self, res):
        self.results[res.path] = res
        # keep the heavy analysis state only for the most recent files
        if res.state is not None:
            self.state_lru[res.path] = None
            self.state_lru.move_to_end(res.path)
            while len(self.state_lru) > KEEP_STATES:
                old, _ = self.state_lru.popitem(last=False)
                if old in self.results:
                    self.results[old].state = None
                    self.results[old].corrected = None
        acc = [l for l in res.lines if l.accepted]
        color = "#c53030" if res.error else ("#2f855a" if res.banded else "#718096")
        self._set_cell(res.path, C_STATUS, self._status_text(res), color)
        if acc:
            main = acc[0]
            self._set_cell(res.path, C_FLICK, f"{main.period_rows:.1f} rows" + (f" +{len(acc) - 1}" if len(acc) > 1 else ""))
            self._set_cell(res.path, C_STRENGTH, "", sort_value=round(max(l.peak_amp_stops for l in acc), 2))
        else:
            self._set_cell(res.path, C_FLICK, "-"); self._set_cell(res.path, C_STRENGTH, "-")
        self._set_cell(res.path, C_TIME, f"{res.seconds:.0f} s")
        if res.path in self.selected_paths():
            self._show(res.path)

    def _exported(self, path, outs):
        self._done_one()
        self._set_cell(path, C_STATUS, f"exported ({len(outs)} files)" if outs else "clean - nothing written", "#2b6cb0")
        self.log(f"{os.path.basename(path)}: " + (f"wrote {', '.join(outs)}" if outs else "clean, nothing written"))
        if outs:
            self.status.setText(f"Wrote {', '.join(os.path.basename(o) for o in outs)} to {os.path.dirname(outs[0])}")

    def _failed(self, path, msg):
        self._done_one()
        self._set_cell(path, C_STATUS, "stopped" if msg == "cancelled" else "error", "#c53030")
        self.log(f"{os.path.basename(path)}: {'stopped' if msg == 'cancelled' else 'ERROR ' + msg}")
        if msg != "cancelled":
            self.info.setPlainText(f"{os.path.basename(path)}:\n{msg}")

    def _idle(self):
        self.pending = 0
        if self.total_jobs:
            self.log(f"queue finished: {self.done_jobs} job(s)")
        self.prog.setValue(1000 if self.total_jobs else 0)
        self.prog.setFormat(f"done ({self.done_jobs} jobs)" if self.total_jobs else "idle")
        self.total_jobs = self.done_jobs = 0
        self.status.setText("Idle. " + (self.counts.text() if self.screens else ""))
        sel = self.selected_paths()
        if sel:
            self._show(sel[0])

    # ------------------------------------------------------------------ display
    def _selection_changed(self):
        sel = self.selected_paths()
        if sel:
            self._show(sel[0])

    def _show(self, path):
        res = self.results.get(path)
        if res is None:
            th = self._thumb(path)
            if not isinstance(th, str):
                self.view.set_images(th, None, None)
            else:
                self.view.clear(f"{os.path.basename(path)}\nno camera preview ({th})\n"
                                "not analyzed yet: press Analyze (Ctrl+R) or double-click it")
            sc = self.screens.get(path)
            extra = ""
            if sc is not None:
                extra = (f"<br>screening: <b>{sc.verdict()}</b>" + (f", severity {sc.severity:.2f} stops" if sc.needs_fix else "")
                         + f" - evidence frame {sc.stats.get('frame', 0):.1f} / strips {sc.stats.get('strips', 0):.1f} / "
                         f"tiles {sc.stats.get('tiles', 0):.1f} / single {sc.stats.get('single', 0):.1f} "
                         f"<span style='color:gray'>(thresholds 30 / 45 / 14 / 70)</span>")
            self.info.setHtml(f"<b>{os.path.basename(path)}</b> - camera preview (embedded JPEG), not analyzed yet. "
                              f"Analyze (Ctrl+R) for the before / after comparison.{extra}")
            return
        if res.error:
            self.view.clear(f"error: {res.error}")
        else:
            try:
                res.ensure_previews()
            except Exception as ex:
                self.log(f"{os.path.basename(path)}: sidecar previews not readable: {ex}")
            if res.before is None:
                th = self._thumb(path)
                self.view.set_images(None if isinstance(th, str) else th, None, None)
            else:
                self.view.set_images(res.before, res.after, res.cmap)
        rows = []
        for l in res.lines:
            hz = frequency.period_to_hz(l.period_rows) if l.period_rows else 0
            rows.append(f"<tr><td>{l.kind}</td><td>{l.period_rows:.1f}</td><td>{hz:.0f} Hz</td>"
                        f"<td>{'<b>yes</b>' if l.accepted else 'no'}</td><td>{l.peak_amp_stops:.2f}</td>"
                        f"<td>{l.snr:.1f}</td><td>{l.coherence:.3f}</td></tr>")
        head = ("banding found and corrected" if res.banded else "no flicker banding detected - left unchanged")
        src = " - loaded from sidecar" if res.cached else ""
        self.info.setHtml(
            f"<b>{os.path.basename(path)}</b> - {head} ({res.seconds:.0f} s{src})<br>"
            f"<table cellspacing=6><tr><th align=left>stage</th><th>period (rows)</th><th>~freq (A6700)</th><th>accepted</th>"
            f"<th>peak (stops)</th><th>evidence</th><th>help / coherence</th></tr>{''.join(rows[:8])}</table>"
            f"<span style='color:gray'>mains stage: evidence = comb power over floor (frame); help must be &le; 1.002. "
            f"Correction map: green = brightened, magenta = darkened, full colour = 0.75 stops.</span>")


def main(argv=None):
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("csm")
    w = MainWindow()
    w.show()
    args = (argv if argv is not None else sys.argv)[1:]
    if args:
        p = args[0]
        if os.path.isdir(p):
            w.last_folder = p
            w.set_paths(analysis.list_raws(p))
        else:
            w.set_paths([a for a in args if os.path.isfile(a)])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
