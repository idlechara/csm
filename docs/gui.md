# Desktop app (`csm-gui`)

A PySide6 (Qt 6) app for culling and fixing a folder of RAWs. It runs the same engine as the
command line, on the GPU when CuPy is installed.

```bash
csm-gui                      # or: csm-gui /path/to/gig/folder
```

![main window](images/gui-main.png)

## Workflow

```mermaid
flowchart LR
    open["Open folder"] --> screen["Screen all<br/>~1 s per photo"]
    screen --> ticked["Ticked: needs fixing,<br/>sorted by severity"]
    ticked --> remediate["Remediate ticked<br/>(analyse + export)"]
    ticked --> copy["Copy ticked RAWs"]
    ticked --> csv["Save list (CSV)"]
    ticked --> inspect["Analyze one file<br/>before / after, map"]
    inspect --> export["Export"]
```

1. Open a folder (Ctrl+O). Until a file is analysed, you see the camera's embedded preview.
2. Screen all (Ctrl+K). This quick check takes about 1 s per photo on the GPU. It ticks every file
   that needs fixing and gives it a severity in stops, peak to peak. Sort by Severity, filter with
   *Show*, and untick whatever you don't care about.
3. Do something with the ticked files: *Remediate ticked* analyses and exports them, *Copy ticked
   to...* copies the RAWs for your editor, and *Save list...* writes a CSV with every verdict and
   number.
4. To look at one file, Analyze it (Ctrl+R or double-click). Drag the before | after line, zoom
   with the wheel or the Fit / 50 / 100 / 200 % buttons, and drag to pan. In the correction map,
   green is brightened and magenta darkened, with full colour at 0.75 stops. The Info tab has the
   numbers from every stage.
5. Export (Ctrl+E) writes a 16-bit TIFF + JPEG (or a DNG) and the correction map to the output
   folder, which is `csm/` next to the photos unless you pick another.

![before / after](images/before-after-lamp.png)

The mains stage, which does the cleaning on venue photos, takes about 2 s per frame on the GPU.
The *global* and *per-fixture* stages in Settings run on the CPU and take 30–65 s. Untick them and
an analysis takes about 5 s.

## Detect frequency (Ctrl+F)

This measures the flicker period of the selected files. With several files selected it uses
those, otherwise the ticked ones, otherwise the whole folder. You only need it for another camera,
60 Hz mains, or flicker that doesn't come from the mains. On the A6700 at 50 Hz, keep 645.

![detect](images/gui-detect.png)

The scan runs in two phases, and both are cached in the sidecars:

```mermaid
flowchart LR
    files["Selected / ticked / all files"] --> p1["Phase 1: comb score<br/>over the period range, per file"]
    p1 --> curves["Per-file and joint curves"]
    curves --> cands["Candidates: peaks<br/>+ 50 / 60 Hz presets"]
    cands --> p2["Phase 2: mains detection test<br/>at each candidate, in every file"]
    p2 --> rank["Ranked suggestions"]
    curves --> norm["Normalized tab:<br/>groups by shutter / night"]
```

The *Overview* tab plots the comb score against the period, in sensor rows on the bottom axis and
Hz on the top, for each file and averaged. Below it is the strength of each harmonic. Click the
plot to pick a period.

The *Suggestions* list has candidate periods (the peaks plus the 50 and 60 Hz presets), each
checked with the mains stage's own detection test in every file. `3/3` means the cleaner would act
on 3 of 3 files. A tag says when a candidate matches *50 Hz mains*, is the *same band* as a better
candidate a few percent away, or is *leakage* from a stronger band. Hover for details, and
double-click to use one. A preset wins over a single file's nearby peak, because one frame only
locates the peak to within a few percent.

The *Normalized* tab puts each file's curve in units of its own spread (robust z) and groups the
files by EXIF shutter speed, by night, or both. Frames shot at the same shutter speed under the
same lights should peak in the same places. The bottom panel shows, for each group, the share of
files that peak at each period.

The *Text* tab has the log and the full report.

![normalized](images/gui-detect-normalized.png)

*Use this period* applies your pick and offers to re-analyse files that were done with another
period.

## Progress, console and sidecars

The status bar shows overall progress (job i of n) and, for the current file, the stage, the
percentage and the elapsed and remaining time. The time estimates are learnt from previous runs.
*Stop* interrupts the current file.

![progress](images/gui-progress.png)

The Console tab logs every job, stage, result and error with a timestamp. The log is also printed
to the terminal unless you untick that in Settings.

Results are cached per photo in sidecars, so a folder opens again instantly with its screenings,
analyses, previews and frequency scans. The sidecars go in a hidden `.csm/` folder next to the
photos, in `~/.cache/csm/sidecars/` (set in Settings, and used anyway for read-only folders), or
nowhere. If a photo changes, its entry is redone.

RAW files are only ever read, and exports never overwrite anything (`-1`, `-2`, ... is added to the
name).

## How screening decides

Screening runs only the detection part of the mains stage: the robust estimate with one
reweighting pass, plus the row-window statistic, using the same four thresholds as the full run
(see [method](method.md#acceptance)). It doesn't build a correction. On 17 flicker-free full-size
scenes plus a synthetic one, it flagged none.
