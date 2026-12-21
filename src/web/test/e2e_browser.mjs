// node test/e2e_browser.mjs <ARW path> [outdir]: full browser run (vite dev server + headless Chromium)
import { chromium } from 'playwright';
import { createServer } from 'vite';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
const file = process.argv[2];
const outdir = process.argv[3] || '/tmp/csm-web-e2e';
fs.mkdirSync(outdir, { recursive: true });
const root = new URL('..', import.meta.url).pathname;
const URLBASE = process.env.URL_BASE;
const server = URLBASE ? null : await createServer({ configFile: path.join(root, 'vite.config.js'), root, server: { port: 5198 } });
if (server) await server.listen();
const exe = `${os.homedir()}/.cache/ms-playwright/chromium-1169/chrome-linux/chrome`;
const browser = await chromium.launch({ executablePath: exe, headless: true, args: ['--no-sandbox'] });
const ctx = await browser.newContext({ acceptDownloads: true, viewport: { width: 1300, height: 1100 } });
const page = await ctx.newPage();
page.on('pageerror', (e) => console.log('[pageerror]', e.message));
page.on('console', (m) => { if (m.type() === 'error') console.log('[console]', m.text()); });
await page.goto(URLBASE || 'http://localhost:5198/');
if (URLBASE) { await page.waitForTimeout(3000); console.log('crossOriginIsolated after SW:', await page.evaluate(() => crossOriginIsolated)); }
const t0 = Date.now();
await page.setInputFiles('#file', file);
let last = '';
const timer = setInterval(async () => { try { const s = await page.textContent('#stage'); if (s !== last) { last = s; console.log(`  [${((Date.now() - t0) / 1000).toFixed(1)}s] ${s}`); } } catch {} }, 500);
await page.waitForSelector('#result:not([hidden]), #error:not([hidden])', { timeout: 600000 });
clearInterval(timer);
const err = await page.$eval('#error', (e) => e.hidden ? '' : e.textContent);
if (err) { console.log('ERROR:', err); } else {
  console.log((await page.textContent('#summary')).replace(/\s+/g, ' ').trim());
  await page.screenshot({ path: path.join(outdir, 'page.png'), fullPage: true });
  if (!(await page.$eval('#dl-dng', (b) => b.disabled))) {
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#dl-dng')]);
    await dl.saveAs(path.join(outdir, 'out.dng'));
    console.log('saved', path.join(outdir, 'out.dng'), fs.statSync(path.join(outdir, 'out.dng')).size);
  }
}
console.log(`total ${((Date.now() - t0) / 1000).toFixed(1)}s`);
await browser.close();
if (server) await server.close();
