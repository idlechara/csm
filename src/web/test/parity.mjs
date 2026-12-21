// node test/parity.mjs <stem>: run the JS mains stage on planes exported by export_planes.py, compare with Python.
import fs from 'node:fs';
import { mainsPass } from '../src/mains.js';
const stem = process.argv[2];
const base = new URL(`./data/${stem}`, import.meta.url).pathname;
const meta = JSON.parse(fs.readFileSync(`${base}.json`));
const { H, W, white, nf } = meta;
const rd = (f) => new Float32Array(fs.readFileSync(f).buffer.slice(0));
const planes = [0, 1, 2, 3].map((c) => ({ data: rd(`${base}_p${c}.f32`), H, W }));
const t0 = Date.now();
const { info, gains } = await mainsPass(planes, white, nf, {}, null, (s, f) => process.stderr.write(`  ${s} ${(f * 100).toFixed(0)}% ${((Date.now() - t0) / 1000).toFixed(1)}s\n`));
const secs = (Date.now() - t0) / 1000;
const py = meta.info;
console.log(`JS  ${secs.toFixed(1)}s accepted=${info.accepted} P=${info.period} frameL=${info.ratio_frame_low?.toFixed(2)} localL=${info.ratio_local_low?.toFixed(2)} tile=${info.ratio_tile_low?.toFixed(2)} maxHi=${info.max_frame_high?.toFixed(2)} help=${info.help?.toFixed(4)}`);
console.log(`PY        accepted=${py.accepted} P=${py.period} frameL=${py.ratio_frame_low?.toFixed?.(2)} localL=${py.ratio_local_low?.toFixed?.(2)} tile=${py.ratio_tile_low} maxHi=${py.max_frame_high} help=${py.help}`);
if (gains && fs.existsSync(`${base}_g0.f32`)) {
  for (let c = 0; c < 4; c++) {
    const g = gains[c], p = rd(`${base}_g${c}.f32`);
    let num = 0, den = 0, mx = 0, sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < g.length; i += 7) { const d = g[i] - p[i]; num += d * d; den += p[i] * p[i]; mx = Math.max(mx, Math.abs(d)); sab += g[i] * p[i]; saa += g[i] * g[i]; sbb += p[i] * p[i]; }
    console.log(`  plane ${c}: rel rms diff ${Math.sqrt(num / den).toExponential(2)}  max abs diff ${mx.toExponential(2)}  corr ${(sab / Math.sqrt(saa * sbb)).toFixed(6)}`);
  }
}
