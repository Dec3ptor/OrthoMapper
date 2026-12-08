// Dev harness: reconstruct, build surface, render the whole mosaic to one RGBA raw image.
import { readFileSync, writeFileSync, existsSync } from 'fs';
import { join } from 'path';
import { runAll } from './dev_recon.mjs';
import { enabledImages, computeFootprints } from '../js/dataset.js';
import { buildSurface, fitPlane } from '../js/surface.js';
import { renderChunk } from '../js/render.js';
import { LocalFrame, lonLatToPx, zoomForGsd, mercPixelSize } from '../js/geo.js';
import { solveRadiometry, exposurePrior } from '../js/color.js';

const [imgDir, grayDir, rgbDir, outBase, mode = 'surface', blend = 'feather', zoomAdj = '0'] = process.argv.slice(2);
const cacheFile = outBase + '.recon.json';
let ds, rec;
if (existsSync(cacheFile)) {
  const { loadSet } = await import('./dev_match.mjs');
  ({ ds } = loadSet(imgDir, grayDir, { metaOnly: true }));
  const c = JSON.parse(readFileSync(cacheFile, 'utf8'));
  for (const im of ds.images) { const k = c.cams[im.name]; if (k) { im.R = k.R; im.C = k.C; } else im.enabled = false; }
  for (const [k, K] of Object.entries(c.K)) ds.cameras[k].K = K;
  const td = c.tracks;
  rec = { points: { n: c.n, xyz: Float64Array.from(c.points) }, trackData: { n: td.n, start: Int32Array.from(td.start), cam: Int32Array.from(td.cam), u: Float64Array.from(td.u), v: Float64Array.from(td.v), lum: Float32Array.from(td.lum) } };
} else {
  ({ ds, rec } = runAll(imgDir, grayDir));
  const td = rec.trackData;
  writeFileSync(cacheFile, JSON.stringify({ cams: Object.fromEntries(enabledImages(ds).map((im) => [im.name, { R: im.R, C: im.C }])), K: Object.fromEntries(Object.entries(ds.cameras).map(([k, c]) => [k, c.K])), n: rec.points.n, points: Array.from(rec.points.xyz), tracks: { n: td.n, start: Array.from(td.start), cam: Array.from(td.cam), u: Array.from(td.u, (x) => +x.toFixed(2)), v: Array.from(td.v, (x) => +x.toFixed(2)), lum: Array.from(td.lum) } }));
}
const ims = enabledImages(ds);
const P = rec.points;
const xs = [], ys = [];
computeFootprints(ds, 0);
for (const im of ims) for (const p of im.footprint || []) { xs.push(p[0]); ys.push(p[1]); }
const bounds = { x0: Math.min(...xs) - 5, y0: Math.min(...ys) - 5, x1: Math.max(...xs) + 5, y1: Math.max(...ys) + 5 };
let surface;
if (mode === 'plane') { const pl = fitPlane(P.xyz, P.n); surface = { plane: pl }; }
else surface = buildSurface(P.xyz, P.n, bounds, mode === 'terrain' ? 4 : 1.5, { mode });
console.log('surface', mode, surface.w, surface.h, surface.zmin, surface.zmax);
// pixels
const pixels = new Map();
for (const im of ims) {
  const [w, h] = readFileSync(join(rgbDir, im.name + '.dim'), 'utf8').split(' ').map(Number);
  pixels.set(im.id, { data: new Uint8ClampedArray(readFileSync(join(rgbDir, im.name + '.rgba'))), w, h });
}
const frame = ds.frame;
const s = pixels.values().next().value.w / ims[0].meta.width;
const gsd = Math.min(...ims.map((im) => (im.C[2] - 0) / ds.cameras[im.cam].K.f)) / s;
const z = zoomForGsd(gsd, frame.lat0) + Number(zoomAdj);
console.log('gsd', gsd.toFixed(3), 'zoom', z, 'px size', mercPixelSize(z, frame.lat0).toFixed(3));
const corners = [[bounds.x0, bounds.y0], [bounds.x1, bounds.y1], [bounds.x0, bounds.y1], [bounds.x1, bounds.y0]].map(([e, n]) => { const g = frame.toGeodetic(e, n, 0); return lonLatToPx(g[1], g[0], z); });
const px0 = Math.floor(Math.min(...corners.map((c) => c[0]))), py0 = Math.floor(Math.min(...corners.map((c) => c[1])));
const px1 = Math.ceil(Math.max(...corners.map((c) => c[0]))), py1 = Math.ceil(Math.max(...corners.map((c) => c[1])));
const W = px1 - px0, H = py1 - py0;
console.log('mosaic', W, H);
const radio = process.env.NOGAIN ? null : solveRadiometry(rec.trackData, ims.map((im) => ({ id: im.id, K: ds.cameras[im.cam].K, R: im.R, prior: exposurePrior(im.meta), group: 0 })));
if (radio) console.log('radiometry', JSON.stringify(radio.stats), 'gains', ims.map((im) => Math.exp(-radio.byId.get(im.id).x).toFixed(2)).join(' '), 'beta', Array.from(radio.beta, (b) => b.toFixed(3)).join(' '));
const out = new Uint8ClampedArray(W * H * 4);
const CH = 512;
const t0 = Date.now();
for (let cy = 0; cy < H; cy += CH) for (let cx = 0; cx < W; cx += CH) {
  const job = {
    z, px0: px0 + cx, py0: py0 + cy, w: Math.min(CH, W - cx), h: Math.min(CH, H - cy), frame: frame.toJSON(), surface,
    beta: radio?.beta, images: ims.map((im) => ({ id: im.id, K: ds.cameras[im.cam].K, R: im.R, C: im.C, rad: radio?.byId.get(im.id) })),
    opts: { blend, sharp: 0.02, interp: 'bicubic', margin: 64, levels: 5 },
  };
  const rgba = renderChunk(job, pixels);
  for (let y = 0; y < job.h; y++) out.set(rgba.subarray(y * job.w * 4, (y + 1) * job.w * 4), ((cy + y) * W + cx) * 4);
}
console.log('render', Date.now() - t0, 'ms');
writeFileSync(outBase + '.rgba', out);
writeFileSync(outBase + '.dim', `${W} ${H}`);
