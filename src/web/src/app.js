// UI: decode the RAW with LibRaw (WebAssembly), run the pipeline worker, show and export results.
import LibRaw from 'libraw-wasm';

const $ = (id) => document.getElementById(id);
const state = { before: null, after: null, map: null, dng: null, name: '', orientation: 1, split: 0.5 };

// cross-origin isolation (needed by LibRaw's WebAssembly threads); static hosts get it from coi-sw.js
if (!crossOriginIsolated && 'serviceWorker' in navigator) {
  navigator.serviceWorker.register(new URL('./coi-sw.js', document.baseURI)).then(() => {
    if (!sessionStorage.getItem('coi-reloaded')) { sessionStorage.setItem('coi-reloaded', '1'); location.reload(); }
  }).catch(() => {});
}

// ------------------------------------------------------------------ file input
const drop = $('drop');
$('pick').onclick = () => $('file').click();
$('file').onchange = (e) => e.target.files[0] && run(e.target.files[0]);
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files[0]) run(e.dataTransfer.files[0]); });
document.querySelectorAll('.presets button').forEach((b) => { b.onclick = () => { $('period').value = b.dataset.p; }; });

function setStage(stage, frac) {
  $('stage').textContent = stage;
  $('pct').textContent = `${Math.round(frac * 100)}%`;
  $('prog').value = frac;
}
function showError(msg) { $('error').hidden = false; $('error').textContent = msg; $('status').hidden = true; }

// LibRaw FC(): colour of (row, col) from the filters bitmask; cdesc maps index -> 'R'/'G'/'B'
function cfaIndices(filters, cdesc) {
  const out = [];
  for (const [r, c] of [[0, 0], [0, 1], [1, 0], [1, 1]]) {
    const idx = (filters >>> ((((r << 1) & 14) | (c & 1)) << 1)) & 3;
    out.push({ R: 0, G: 1, B: 2 }[cdesc[idx]] ?? 1);
  }
  return out;
}
const FLIP_TO_TIFF = { 0: 1, 3: 3, 5: 8, 6: 6 };

async function run(file) {
  $('error').hidden = true; $('result').hidden = true; $('status').hidden = false;
  state.name = file.name.replace(/\.[^.]+$/, '');
  setStage('reading file', 0);
  try {
    const buf = new Uint8Array(await file.arrayBuffer());
    setStage('decoding RAW (LibRaw)', 0.01);
    const lr = new LibRaw();
    await lr.open(buf, {});
    const meta = await lr.metadata(true);
    const raw = await lr.rawImageData();
    const cd = meta.color_data || {};
    if (!meta.filters || meta.colors !== 3) throw new Error('Only 2x2 Bayer RAW files are supported.');
    const cfaIdx = cfaIndices(meta.filters, meta.cdesc || 'RGBG');
    const pattern = cfaIdx.map((c) => 'RGB'[c]).join('');
    if (pattern !== 'RGGB' && pattern !== 'GRBG' && pattern !== 'GBRG' && pattern !== 'BGGR') throw new Error(`Unsupported CFA ${pattern}`);
    const camMul = cd.cam_mul && cd.cam_mul[1] ? cd.cam_mul : [2, 1, 1.5, 1];
    const wbMul = [camMul[0] / camMul[1], 1, camMul[2] / camMul[1]];
    const rgbCam = (cd.rgb_cam || [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).slice(0, 3).map((r) => r.slice(0, 3));
    const camXyz = (cd.cam_xyz || [[1, 0, 0], [0, 1, 0], [0, 0, 1]]).slice(0, 3).map((r) => r.slice(0, 3));
    state.orientation = FLIP_TO_TIFF[meta.flip] || 1;
    const model = `${meta.camera_make || ''} ${meta.camera_model || ''}`.trim();
    const shutter = meta.shutter ? (meta.shutter >= 1 ? `${meta.shutter.toFixed(1)} s` : `1/${Math.round(1 / meta.shutter)} s`) : '?';
    let warn = '';
    if (!/ILCE-6700/.test(meta.camera_model || '')) warn = ' - not an A6700: check the flicker period in Settings';
    if (meta.shutter && Math.abs(meta.shutter * 100 - Math.round(meta.shutter * 100)) < 0.02) warn += ' - shutter is a whole number of 1/100 s: 100 Hz flicker should already cancel';
    $('fileinfo').textContent = `${model}, ${raw.width} x ${raw.height}, ${shutter}, ISO ${meta.iso_speed}${warn}`;
    const cfg = { mains_period: parseFloat($('period').value) || 645 };
    const nWorkers = $('mt').checked ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) : 1;
    const worker = new Worker(new URL('./pipeline.worker.js', import.meta.url), { type: 'module' });
    const result = await new Promise((resolve, reject) => {
      worker.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'progress') setStage(m.stage, m.frac);
        else if (m.type === 'done') resolve(m);
        else if (m.type === 'error') reject(new Error(m.error));
      };
      worker.onerror = (e) => reject(new Error(e.message || 'worker error'));
      worker.postMessage({
        type: 'run', raw: raw.data, rawW: raw.raw_width, top: raw.top_margin, left: raw.left_margin, W: raw.width & ~1, H: raw.height & ~1,
        black: cd.black ?? 0, white: cd.maximum || 16383, cfaIdx, wbMul, rgbCam, camXyz, camMul,
        make: meta.camera_make, model: meta.camera_model, orientation: state.orientation, cfg, nWorkers,
      }, [raw.data.buffer]);
    });
    worker.terminate();
    showResult(result);
  } catch (e) {
    console.error(e);
    showError(`Could not process this file:\n${e.message || e}`);
  }
}

// ------------------------------------------------------------------ results
function toBitmap(img) { return createImageBitmap(new ImageData(img.data, img.width, img.height)); }

async function showResult(r) {
  setStage('done', 1);
  state.before = await toBitmap(r.before);
  state.after = await toBitmap(r.after);
  state.map = await toBitmap(r.map);
  state.dng = r.dng;
  const i = r.info;
  const acc = i.accepted;
  const badge = acc ? '<span class="badge ok">banding found and corrected</span>' : '<span class="badge none">no mains banding detected - image left unchanged</span>';
  const f = (v, d = 1) => (v === undefined || v === null || !isFinite(v)) ? '-' : Number(v).toFixed(d);
  $('summary').innerHTML = `${badge}
    <dl class="stats">
      <dt>decision</dt><dd>${i.reason}</dd>
      <dt>flicker period</dt><dd>${f(i.period, 1)} sensor rows${i.refined ? ' (refined on a high harmonic)' : ''}</dd>
      <dt>strongest correction</dt><dd>${acc ? f(i.peak_amp_stops, 2) + ' stops peak-to-peak' : '-'}</dd>
      <dt>evidence</dt><dd>frame ${f(i.ratio_frame_low)} / strips ${f(i.ratio_local_low)} / tiles ${f(i.ratio_tile_low)} / single harmonic ${f(i.max_frame_high)}
        <span class="hint">(thresholds 30 / 45 / 14 / 70; flicker-free scenes stay below 17 / 26 / 9.5 / 36)</span></dd>
      <dt>help test</dt><dd>${f(i.help, 4)} <span class="hint">(must be &le; 1.002)</span></dd>
      <dt>time</dt><dd>${f(i.seconds, 1)} s</dd>
    </dl>`;
  $('dl-dng').disabled = !acc;
  $('result').hidden = false;
  draw();
}

function oriented(w, h) { return (state.orientation === 6 || state.orientation === 8) ? [h, w] : [w, h]; }

function draw() {
  if (!state.before) return;
  const canvas = $('canvas'), ctx = canvas.getContext('2d');
  const bw = state.before.width, bh = state.before.height;
  const [cw, ch] = oriented(bw, bh);
  const zoom = $('zoom').value;
  const scale = zoom === 'fit' ? 1 : (zoom === '1' ? 1 : 2);
  canvas.width = cw * scale; canvas.height = ch * scale;
  $('viewer').classList.toggle('fit', zoom === 'fit');
  const view = $('view').value;
  const paint = (bmp, clip) => {
    ctx.save();
    if (clip) { ctx.beginPath(); ctx.rect(clip[0], 0, clip[1], canvas.height); ctx.clip(); }
    ctx.translate(canvas.width / 2, canvas.height / 2);
    const rot = { 1: 0, 3: Math.PI, 6: Math.PI / 2, 8: -Math.PI / 2 }[state.orientation] || 0;
    ctx.rotate(rot);
    ctx.scale(scale, scale);
    ctx.imageSmoothingEnabled = scale < 2;
    ctx.drawImage(bmp, -bw / 2, -bh / 2);
    ctx.restore();
  };
  if (view === 'compare') {
    const x = Math.round(canvas.width * state.split);
    paint(state.before, [0, x]);
    paint(state.after, [x, canvas.width - x]);
    ctx.fillStyle = '#fff'; ctx.fillRect(x - 1, 0, 2, canvas.height);
  } else paint(view === 'before' ? state.before : view === 'map' ? state.map : state.after);
}

$('view').onchange = draw;
$('zoom').onchange = draw;
const cv = $('canvas');
const setSplit = (e) => {
  const r = cv.getBoundingClientRect();
  state.split = Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1);
  if ($('view').value === 'compare') draw();
};
let dragging = false;
cv.addEventListener('pointerdown', (e) => { dragging = true; setSplit(e); });
window.addEventListener('pointerup', () => { dragging = false; });
cv.addEventListener('pointermove', (e) => { if (dragging) setSplit(e); });

function download(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
$('dl-dng').onclick = () => state.dng && download(new Blob([state.dng], { type: 'image/x-adobe-dng' }), `${state.name}_csm.dng`);
$('dl-jpg').onclick = async () => {
  const c = document.createElement('canvas');
  const bw = state.after.width, bh = state.after.height;
  const [cw, ch] = oriented(bw, bh);
  c.width = cw; c.height = ch;
  const ctx = c.getContext('2d');
  ctx.translate(cw / 2, ch / 2);
  ctx.rotate({ 1: 0, 3: Math.PI, 6: Math.PI / 2, 8: -Math.PI / 2 }[state.orientation] || 0);
  ctx.drawImage(state.after, -bw / 2, -bh / 2);
  c.toBlob((b) => download(b, `${state.name}_csm_preview.jpg`), 'image/jpeg', 0.92);
};
