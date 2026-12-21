# How CSM works

## The problem

With an electronic shutter the sensor is read one row at a time. On the Sony A6700 at full
resolution that takes about 15.5 µs per row, or about 65 ms for the whole frame. Venue lights on
50 Hz mains flicker at 100 Hz, so each row sees a different part of the light's cycle and gets its
own gain. You end up with horizontal bands along the sensor rows, repeating every

    P = 1 / (100 Hz × 15.5 µs) ≈ 645 sensor rows        (60 Hz mains: ≈ 537)

Three things make them hard to remove:

- Dimmers (phase cut), LED drivers and the exposure window push the waveform far from a sine, so
  up to 16 harmonics matter. Some LED drivers lock their PWM to the mains, which puts a strong line
  at a high harmonic (53.4 rows is harmonic 12).
- Each fixture has its own waveform and lights only part of the frame, mostly in its own colour.
- The bands are 0.1–1.5 stops peak to peak, about the same size as the row structure of the scene
  itself.

What makes them removable is that the band depends only on the row, and every fixture on the mains
shares the same fundamental period. The method is built on those two facts.

Shutter speed also matters. At 1/100 s or 1/50 s each row integrates whole flicker cycles and the
banding disappears, whatever the waveform. When the shot allows it, that's the best fix.

The stages run one after the other on the Bayer mosaic. Each stage works on what the previous
one left, and all the gains are divided out together at the end:

```mermaid
flowchart LR
    raw["RAW file"] --> mosaic["Black-subtracted<br/>Bayer mosaic"]
    mosaic --> s0["Stage 0: mains comb<br/>(mains.py)"]
    s0 -- "comb periods<br/>to skip" --> s1["Stage 1: global<br/>(global_stage.py)"]
    s1 -- "rejected periods<br/>as proposals" --> s2["Stage 2: per fixture<br/>(local_stage.py)"]
    s0 & s1 & s2 --> gain["Sum of log gains"]
    gain --> hl["Highlight shoulder"]
    hl --> out["Corrected mosaic"]
```

## Model

For each Bayer colour c (R, G, B), the log gain is a comb of harmonics locked to one fundamental:

    g_c(x, y) = Σ_h Re( C_ch(x) · exp(2πi h y / P) ),    h = 1..16

`C_ch(x)` is a complex amplitude for each of 24 column strips, interpolated across columns. It can
also change further down the frame (the row windows described below). The corrected mosaic is
`I · exp(−g)`, computed on the RAW data before demosaicing.

## Estimation (stage 0, `src/engine/mains.py`)

```mermaid
flowchart TD
    blocks["8-px blocks per Bayer plane"] --> lags["Log differences<br/>at lags 1, 3, 9, 27, 81"]
    lags --> wmean["Weighted mean per strip<br/>(1 / residual variance)"]
    wmean --> ls["Least squares per strip:<br/>comb + half-integer comb + trend"]
    ls --> frame["Frame waveform"]
    frame --> strip["Strip deviations"]
    strip --> tile["Row-window deviations"]
    tile --> check["Fit check"]
    check --> gains["Gain map per plane"]
    ls -. "IRLS: reweight<br/>after a first fit" .-> wmean
```

1. Each Bayer plane is cut into 8-px blocks. Blocks with a clipped pixel, or with a mean below the
   read-noise floor, are dropped.
2. For each block, CSM takes log-level differences over lags of 1, 3, 9, 27 and 81 rows. Lag 1 on
   its own sees a 645-row flicker with a gain of about 0.02 against the noise; the long lags see
   it at almost full strength.
3. For each strip and lag, the blocks are averaged with weights of 1 / local residual variance,
   plus a Huber cap. Edges, texture and dark noisy blocks get almost no weight, so smooth lit
   surfaces such as curtains and walls dominate. Those are also where banding shows. The weights
   are recomputed after a first fit (IRLS).
4. Each strip gets a least-squares fit of the comb, a half-integer comb and a cubic-spline trend
   (knots every 3 periods, removed with a Schur complement). The half-integer lines (1.5, 2.5, ...)
   carry no flicker, so they measure the floor of scene and noise at each harmonic.
5. The estimate is built in levels: a frame waveform, then deviations per strip, then deviations
   per row window ("tile", a Gaussian with σ = 1.5 periods). Each harmonic at each level is shrunk
   against its own floor, `x ← x · max(0, 1 − κ · floor / |x|²)` with κ = 1.5, so weak evidence
   falls back to the coarser level.
6. A fit check scales the waveform in each strip and row window to what the local data support,
   compared against a time-stretched null. This keeps a lamp's waveform from bleeding into areas
   the lamp doesn't light.
7. Near clipping, the reference moves from the band's mean to its brightest phase. Bright rows stay
   as they are, dark rows are lifted, and clipped pixels stay clipped (`shoulder_gain`).

By default the fundamental is fixed at 645 rows. One frame only locates it to ±1.5%, so the camera
constant does better than a search. The exception is when a single high harmonic carries the
evidence: that harmonic pins the period precisely, and CSM refines it within ±0.7%.

## Acceptance

A frame is corrected only if the comb stands clearly above its own floor (power over floor,
harmonics 1–4), and the correction then passes the help test:

```mermaid
flowchart TD
    est["Estimate at the camera's period"] --> ev{"frame ≥ 30, or 5-strip window ≥ 45,<br/>or tile ≥ 14, or one harmonic (h ≥ 5) at ≥ 70?"}
    ev -- no --> clean["Clean: leave the frame alone"]
    ev -- yes --> single{"Only the single<br/>high harmonic passed?"}
    single -- yes --> refine["Refine the period ±0.7%"] --> build
    single -- no --> build["Build the correction"]
    build --> help{"Row gradients of 8 wide strips<br/>after / before ≤ 1.002?"}
    help -- no --> clean
    help -- yes --> fix["Correct"]
```

| statistic | threshold | flicker-free scenes (max) |
|---|---|---|
| frame-wide | ≥ 30 | 16 |
| best window of 5 strips | ≥ 45 | 21 |
| best tile (5 strips × one row window) | ≥ 14 | 9.5 |
| or one harmonic h ≥ 5, frame-wide | ≥ 70 | 36 |

The correction must also pass the help test: it can't roughen the row gradients of 8 wide strips
(ratio after/before ≤ 1.002). The thresholds come from `tools/calib_mains.py`.

## Stages 1 and 2

The mains comb removes everything that runs on the mains. Two older stages then look at what's
left, skipping the comb's periods.

The global stage (`global_stage.py`) looks for one light over the whole frame at any period, such
as slow PWM. It fits a spline trend plus harmonics per plane, checks for sub-harmonics, and checks
that the band fitted separately in each column strip agrees (flicker is the same everywhere, blinds
are not). Uneven light that most strips agree on gets a scale per strip.

The local stage (`local_stage.py`) handles each remaining fixture separately. It finds spectral
lines, demodulates each strip, and accepts a line only if its phase is coherent across strips and
channels.

On the A6700 venue frames stage 0 does the work. Stages 1 and 2 rarely accept anything and take
most of the run time, on the CPU. You can turn them off with `"global": false, "local": false`,
or in the GUI.

## Exported images

JPEG and TIFF exports only go through stages 1 and 2, after linearising the sRGB, because the mains
comb needs RAW precision. For portrait exports, where the bands run vertically, use
`--readout-axis`.
