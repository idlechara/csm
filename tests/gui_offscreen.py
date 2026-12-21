"""Scripted offscreen run of the desktop app with screenshots (QT_QPA_PLATFORM=offscreen).
usage: QT_QPA_PLATFORM=offscreen ../.venv/bin/python tests/gui_offscreen.py OUTDIR FOLDER [n_analyze=2]
The RAWs are symlinked into OUTDIR/photos (the source folder stays untouched; sidecars go to
OUTDIR/photos/.csm). Session 1: screen all, analyze the n most severe (progress sampled), detect
frequency on 3 files, export one. Session 2: re-open -> everything comes back from the sidecars."""
import os, sys, time, shutil
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from csm_gui.app import MainWindow
from csm_gui.detect import DetectDialog
from csm_gui import analysis

out, src = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
n_an = int(sys.argv[3]) if len(sys.argv) > 3 else 2
photos = os.path.join(out, "photos")
shutil.rmtree(photos, ignore_errors=True); os.makedirs(photos)
for f in analysis.list_raws(src):
    os.symlink(f, os.path.join(photos, os.path.basename(f)))
allfiles = analysis.list_raws(photos)
app = QApplication(sys.argv)
# modal boxes would block forever offscreen: print instead
QMessageBox.information = staticmethod(lambda *a, **k: print("MESSAGE BOX:", a[1], "-", a[2], flush=True))
QMessageBox.question = staticmethod(lambda *a, **k: (print("QUESTION:", a[2], "-> No", flush=True), QMessageBox.StandardButton.No)[1])
import faulthandler
_stacks = open(os.path.join(out, "stacks.txt"), "w")
faulthandler.dump_traceback_later(int(os.environ.get("DEMO_STACKS_EVERY", "1200")), repeat=True, file=_stacks)


def wait(cond, timeout=900, every=None):
    t0 = time.time(); last = 0
    while not cond():
        app.processEvents(); time.sleep(0.03)
        if every and time.time() - last > 1.0:
            every(); last = time.time()
        if time.time() - t0 > timeout:
            raise TimeoutError
    for _ in range(20):
        app.processEvents()


def window():
    w = MainWindow(); w.resize(1500, 950); w.show()
    w.sidecar_mode.setCurrentIndex(0); w.echo.setChecked(False)
    w.period.setValue(645.0)          # the app remembers the last period: pin it for a reproducible run
    w.outdir.setText(os.path.join(out, "export"))
    return w


# ------------------------------------------------------------------ session 1
w = window()
w.set_paths(allfiles)
assert not w.screens, "sidecars should be empty at the start"
t0 = time.time(); w.screen_all()
wait(lambda: all(p in w.screens for p in allfiles))
print(f"S1 screened {len(allfiles)} in {time.time() - t0:.1f}s; ticked {len(w.ticked_paths())}")
w.sort_by(3, Qt.SortOrder.DescendingOrder)
files = [w._path_at(r) for r in range(n_an)]
w.table.clearSelection(); w.table.selectRow(0)
samples, shot = [], [False]
def sample():
    samples.append((round(time.time() - t0), w.prog.value() / 10, w.status.text()))
    if not shot[0] and w.status.text().startswith("Analyzing") and "per-fixture" in w.status.text():
        w.grab().save(os.path.join(out, "progress.png")); shot[0] = True
t0 = time.time()
for p in files:
    w._queue(("analyze", p, w.cfg()))
wait(lambda: all(p in w.results for p in files) and w.pending == 0, every=sample)
print(f"S1 analyzed {[os.path.basename(p) for p in files]} in {time.time() - t0:.0f}s")
for s in samples[::3]:
    print("   progress", s)
w.table.selectRow(0); wait(lambda: True)
w.grab().save(os.path.join(out, "main_compare.png"))
w.mode.setCurrentIndex(3); wait(lambda: True); w.grab().save(os.path.join(out, "main_map.png")); w.mode.setCurrentIndex(0)
w.bottom_tabs.setCurrentIndex(1); wait(lambda: True); w.grab().save(os.path.join(out, "console.png")); w.bottom_tabs.setCurrentIndex(0)
# detect on 3 files (2696, 2280, 2567)
dfiles = [p for p in allfiles if any(k in p for k in ("2696", "2280", "2567"))]
d = DetectDialog(dfiles, w.cfg(), w.period.value(), w, sidecar_mode="folder", log_fn=w.log)
d.show(); t1 = time.time(); d.start()
wait(lambda: d.result is not None or (d.run_btn.isEnabled() and time.time() - t1 > 2))
print(f"S1 detect {time.time() - t1:.1f}s, pick {d.pick.value()}, suggestions visible {d.sugg_box.isVisible()}:")
for i in range(d.sugg.count()):
    print("   ", d.sugg.item(i).text().replace("\n", " | "))
d.grab().save(os.path.join(out, "detect.png"))
d.tabs.setCurrentIndex(1); wait(lambda: True); d.grab().save(os.path.join(out, "detect_text.png"))
d.close()
print("S1 exporting", flush=True)
# export the most severe twice: never overwrites
w.table.clearSelection(); w.table.selectRow(w._row(files[0])); wait(lambda: True)
print("S1 selected for export:", [os.path.basename(p) for p in w.selected_paths()], "row", w._row(files[0]),
      "row0", os.path.basename(w._path_at(0)), flush=True)
for _ in range(2):
    w.export_selected(); wait(lambda: w.pending == 0 and w.prog.format().startswith(("done", "idle")), 900)
print("S1 export dir:", sorted(os.listdir(os.path.join(out, "export"))))
print("S1 sidecar dir:", sorted(os.listdir(os.path.join(photos, ".csm")))[:6], "...")
w.close(); del w

# ------------------------------------------------------------------ session 2: from sidecars
w = window()
t0 = time.time(); w.set_paths(allfiles); wait(lambda: True)
print(f"S2 reopened in {time.time() - t0:.2f}s: {len(w.screens)} screenings, {len(w.results)} analyses, ticked {len(w.ticked_paths())}")
w.sort_by(3, Qt.SortOrder.DescendingOrder); w.table.clearSelection(); w.table.selectRow(0); wait(lambda: True)
print("S2 viewer has before/after:", w.view.before is not None, w.view.after is not None)
w.grab().save(os.path.join(out, "reopen.png"))
d = DetectDialog(dfiles, w.cfg(), w.period.value(), w, sidecar_mode="folder")
d.show(); t1 = time.time(); d.start(); wait(lambda: d.result is not None)
print(f"S2 detect from sidecars {time.time() - t1:.2f}s, pick {d.pick.value()}")
d.close(); w.close()
