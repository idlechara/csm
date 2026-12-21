# Validation

Every number here was measured. The data are Sony A6700 ARWs from gigs, which aren't in the
repository.

## Real files (`tools/measure.py`, `tools/labels.csv`)

For each file, a box is labelled where the banding shows. The table gives the band power in that
box (stops, peak-to-peak equivalent, at the labelled period and its harmonics 2–3) before and
after, next to the box's own noise floor.

| file | before | after | noise floor | removed |
|---|---|---|---|---|
| _DSC2696 (curtain) | 0.70 | 0.10 | 0.13 | 86% (at the floor) |
| DSC02280 (box holds a lamp's edge) | 0.84 | 0.56 | 0.61 | 33% (at the floor) |
| _DSC2708 (curtain) | 0.69 | 0.23 | 0.35 | 66% |
| star wall | 0.26 | 0.07 | 0.08 | 73% |
| DSC01849 | 0.27 | 0.14 | 0.14 | 47% |
| _DSC1214 (53.4-row LED line) | 0.08 | 0.01 | 0.01 | 91% |
| _DSC2567 (53.6-row LED line) | 0.03 | 0.01 | 0.01 | 69% |

Folding the row profile over 645 rows in clean regions gives the same picture: the 2696 curtain
goes from 0.232 to 0.031 st, and the inside of the 2280 lamp globe from 0.264 to 0.066 st. None of
the 7 banded files was missed. DSC02220 was labelled clean but carries faint venue flicker
(evidence 62, against at most 17 on flicker-free frames), so it gets a mild correction of up to
0.1 st.

Looking at the results, I can still see the residual on 2696, but only if I know where to look.
2280 is much better; what's left there can't be fixed, because the band is cut by a sharp,
self-luminous lamp.

## Ground truth (`tools/bench_mains.py`)

Here simulated venue flicker (triac dimmers, ripple, PWM, integrated over each row's exposure
window) is injected into clean A6700 mosaics and a synthetic one, so the true band is known.
Removed = 1 − residual / truth.

| case | DSC02220 base | DSC01849 base | synthetic |
|---|---|---|---|
| one dimmed rig, whole stage | 80% | 83% | 79% |
| two rigs, different dimmers | 72% | 56% | 51% |
| sinusoidal ripple, whole frame | 78% | 82% | 75% |
| rig + local PWM fixture | 74% | 76% | 68% |
| dark patch, deep band ("lamp") | 29% | 22% | 13% |
| bright self-luminous lamp | −7% | 3% | −12% |
| faint, 1/1250 s | 12% | 23% | missed |

Nothing was applied to the untouched bases. The weak spot is a bright lamp with sharp edges,
where the correction bleeds around it.

## False positives

| suite | result |
|---|---|
| mains stage, 17 flicker-free full-size scenes (`tools/calib_mains.py`) | 0/17 (max 13 / 26 vs thresholds 30 / 45) |
| GUI screening, same 17 + synthetic base (`tests/gui_screen_negatives.py`) | 0/18 |
| RAW path, 1716-row frames, mains skipped (`tests/test_clean_raw.py`) | 2/17 (coins, blinds: genuinely row-periodic) |
| JPEG path (`tools/calib_jpeg.py`) | no clean scene accepted |

## Regression

`tests/test_regression.py` re-runs 7 real ARWs and compares the detected lines, and the corrected
mosaic too if the local reference arrays are present. After the restructure into `src/engine`, all
7 came out bit-identical on the GPU, including the period search and the single-harmonic
refinement. On the CPU (NumPy) the result differs from the GPU by less than 0.001 DN.

## Speed (RTX 4080 SUPER, CuPy)

| | per frame |
|---|---|
| mains stage | ~2–3 s |
| GUI screening | ~1 s |
| full pipeline (most of it in the global and local stages, on the CPU) | 35–70 s |
| browser, mains stage only (WebAssembly, 8 workers) | ~10 s |
