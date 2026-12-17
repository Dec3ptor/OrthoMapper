// End-to-end browser run: serve the app, load a folder of photos in headless Chromium, build the map,
// take screenshots and download exports.
//   node tools/e2e.mjs <photo dir> <out dir> [preset] [--exports]
import { createRequire } from 'module';
import { createServer } from 'http';
import { readFileSync, readdirSync, existsSync, mkdirSync, statSync } from 'fs';
import { join, extname, resolve } from 'path';

const { chromium } = createRequire(import.meta.url)('playwright');
const [photoDir, outDir, preset = 'high', ...flags] = process.argv.slice(2);
const root = resolve(new URL('..', import.meta.url).pathname);
mkdirSync(outDir, { recursive: true });
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.webmanifest': 'application/manifest+json' };
const server = createServer((req, res) => {
  const p = join(root, decodeURIComponent(req.url.split('?')[0]).replace(/\/$/, '/index.html'));
  if (!p.startsWith(root) || !existsSync(p) || statSync(p).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': types[extname(p)] || 'application/octet-stream' });
  res.end(readFileSync(p));
}).listen(0);
const port = server.address().port;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: process.env.MOBILE ? { width: 390, height: 844 } : { width: 1400, height: 900 }, acceptDownloads: true });
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => { if (m.type() === 'error' && !/ERR_FAILED/.test(m.text())) errors.push(m.text()); });
// no internet tiles in tests
await page.route(/arcgisonline|openstreetmap/, (r) => r.abort());
await page.goto(`http://localhost:${port}/index.html`);
await page.evaluate(() => localStorage.clear());
process.on('unhandledRejection', async (e) => { console.log('FAILED:', e.message.split('\n')[0]); if (errors.length) console.log('PAGE ERRORS:\n  ' + errors.join('\n  ')); try { console.log('log:\n  ' + (await page.$$eval('#log li', (ls) => ls.map((l) => l.textContent))).join('\n  ')); await page.screenshot({ path: join(outDir, 'failure.png') }); } catch {} process.exit(1); });
const files = readdirSync(photoDir).filter((f) => /\.(jpe?g|mrk|csv|gpx|srt)$/i.test(f) && !(process.env.EXCLUDE && new RegExp(process.env.EXCLUDE).test(f))).map((f) => join(photoDir, f));
const t0 = Date.now();
// echo new log lines as they appear (shows where a slow or stuck run is)
let shown = 0;
const echo = setInterval(async () => {
  try {
    const ls = await page.$$eval('#log li', (els) => els.map((l) => l.textContent));
    for (; shown < ls.length; shown++) if (process.env.VERBOSE) console.log(`  [${((Date.now() - t0) / 1000).toFixed(0)} s] ${ls[shown]}`);
  } catch {}
}, 2000);
await page.setInputFiles('#pickFiles', files);
await page.waitForSelector('#inputActions:not([hidden])', { timeout: 120000 });
console.log('summary:', (await page.textContent('#inputSummary')).trim());
await page.click('#btnAnalyse');
await page.waitForSelector('#cardQuality:not([hidden])', { timeout: 600000 });
await page.waitForFunction(() => !document.querySelector('#btnBuild').disabled, null, { timeout: 600000 });
console.log('quality:', (await page.textContent('#qualityStats')).replace(/\s+/g, ' ').trim());
console.log('advice:', (await page.$$eval('#advice li', (ls) => ls.map((l) => `[${l.className}] ${l.textContent}`))).join('\n  '));
await page.screenshot({ path: join(outDir, '1_quality.png') });
await page.click(`#presetSeg button[data-p="${preset}"]`);
if (process.env.EDGES) await page.selectOption('#optEdges', process.env.EDGES);
if (process.env.GAPS) await page.selectOption('#optGaps', process.env.GAPS);
if (process.env.SEAMS === 'off') await page.evaluate(() => { const el = document.querySelector('#optSeams'); el.checked = false; el.dispatchEvent(new Event('input')); });
if (process.env.GAPCOLOR) await page.$eval('#optGapColor', (el, v) => { el.value = v; el.dispatchEvent(new Event('input')); }, process.env.GAPCOLOR);
await page.click('#btnBuild');
await page.waitForSelector('#cardResult:not([hidden])', { timeout: 3600000 });
await page.waitForFunction(() => !document.querySelector('#btnBuild').disabled, null, { timeout: 60000 });
console.log(`built in ${((Date.now() - t0) / 1000).toFixed(0)} s:`, (await page.textContent('#resultStats')).replace(/\s+/g, ' ').trim());
await page.waitForTimeout(1500);
await page.screenshot({ path: join(outDir, '2_map.png') });
// zoom in to native and beyond
const info = await page.evaluate(() => { const p = window.__om.project; return { z: p.map.z, minZ: p.map.minZ, b: p.mapBounds() }; });
for (const dz of [0, 2]) {
  await page.evaluate(({ b, z }) => { const m = window.__om.map; const c = [(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2]; m.setView(c, z, { animate: false }); }, { b: info.b, z: info.z + dz });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: join(outDir, `3_zoom${info.z + dz}.png`) });
}
if (flags.includes('--exports') || flags.includes('--png')) {
  for (const kind of flags.includes('--png') ? ['png'] : ['geotiff', 'png', 'kmz', 'dsm', 'cameras', 'report', 'tiles']) {
    const [dl] = await Promise.all([page.waitForEvent('download', { timeout: 600000 }), page.click(`[data-export="${kind}"]`)]);
    const path = join(outDir, dl.suggestedFilename());
    await dl.saveAs(path);
    await page.waitForFunction(() => !document.querySelector('#btnBuild').disabled, null, { timeout: 600000 });
    console.log('export', kind, '->', path, statSync(path).size, 'bytes;', await page.textContent('#exportStatus'));
  }
}
if (process.env.DUMP) {
  const cams = await page.evaluate(() => {
    const p = window.__om.project, pts = p.recon?.points;
    const z = []; if (pts?.xyz) for (let i = 2; i < pts.xyz.length; i += 3) z.push(pts.xyz[i]);
    z.sort((a, b) => a - b);
    const q = (f) => z[Math.floor(f * (z.length - 1))];
    return { pz: [q(0.05), q(0.25), q(0.5), q(0.75), q(0.95)], cams: p.ds.images.filter((im) => im.C).map((im) => ({ name: im.name, t: im.meta.time, C0: im.C0, C: im.C, aligned: im.aligned })) };
  });
  (await import('fs')).writeFileSync(process.env.DUMP, JSON.stringify(cams));
}
const log = await page.$$eval('#log li', (ls) => ls.map((l) => l.textContent));
console.log('log:\n  ' + log.join('\n  '));
if (errors.length) console.log('PAGE ERRORS:\n  ' + errors.join('\n  '));
clearInterval(echo);
await browser.close();
server.close();
