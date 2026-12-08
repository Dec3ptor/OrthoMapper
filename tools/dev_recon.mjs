// Dev harness: match + reconstruct on pre-decoded grey images; writes results JSON for inspection.
import { writeFileSync } from 'fs';
import { loadSet } from './dev_match.mjs';
import { computeFootprints, findPairs, pairMap, enabledImages } from '../js/dataset.js';
import { detectCorners } from '../js/imgproc.js';
import { matchPair } from '../js/match.js';
import { reconstruct } from '../js/recon.js';
import { yprFromRotation } from '../js/camera.js';

export function runAll(imgDir, grayDir, { kpCell = 40, perCell = 2 } = {}) {
  const { ds, gray } = loadSet(imgDir, grayDir);
  computeFootprints(ds, ds.groundZ);
  const pairs = findPairs(ds, {});
  const t0 = Date.now();
  const res = [];
  const kps = new Map();
  for (const im of enabledImages(ds)) {
    const g = gray.get(im.id);
    g.kp = detectCorners(g.pyr[0].data, g.pyr[0].w, g.pyr[0].h, { cell: kpCell, perCell });
    kps.set(im.id, { kp: g.kp, s: g.s, w: g.pyr[0].w, h: g.pyr[0].h });
  }
  for (const p of pairs) {
    const a = ds.images[p.i], b = ds.images[p.j];
    const ga = gray.get(a.id), gb = gray.get(b.id);
    const map = pairMap(ds.cameras[a.cam].K, a.R, a.C, ga.s, ds.cameras[b.cam].K, b.R, b.C, gb.s, ds.groundZ);
    const r = matchPair(ga.pyr, gb.pyr, ga.kp, map, { priorErrPx: 4 / (a.gsd / ga.s) });
    if (r.n) res.push({ i: p.i, j: p.j, matches: r.matches });
  }
  console.log('matching', Date.now() - t0, 'ms, pairs', pairs.length, 'matched', res.length);
  const t1 = Date.now();
  const s = gray.values().next().value.s;
  const rec = reconstruct(ds, kps, res, { freeIntrinsics: ['f', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2'], huber: 1.5 / s, log: (m) => console.log(m) });
  console.log('recon', Date.now() - t1, 'ms');
  return { ds, rec, gray };
}

if ((process.argv[1] || '').endsWith('dev_recon.mjs')) {
  const [imgDir, grayDir, out] = process.argv.slice(2);
  const { ds, rec } = runAll(imgDir, grayDir);
  console.log(JSON.stringify({ rms: rec.rms, gpsMed: rec.gpsResidualMedian, gpsMax: rec.gpsResidualMax, intr: rec.intrinsics }, null, 1));
  for (const im of enabledImages(ds)) console.log(im.name, 'reproj', im.reproj?.toFixed(2), 'obs', im.tieObs, 'gpsShift', im.gpsShift?.toFixed(2), 'dz', im.gpsShiftZ?.toFixed(2), 'ypr', JSON.stringify(yprFromRotation(im.R), (k, v) => typeof v === 'number' ? +v.toFixed(2) : v), 'prior', JSON.stringify(im.ypr0));
  const z = []; for (let i = 0; i < rec.points.n; i++) z.push(rec.points.xyz[3 * i + 2]);
  z.sort((a, b) => a - b);
  console.log('point z quantiles', [0.01, 0.1, 0.5, 0.9, 0.99].map((q) => z[Math.floor(q * (z.length - 1))].toFixed(2)).join(' '));
  if (out) writeFileSync(out, JSON.stringify({ points: Array.from(rec.points.xyz), cams: enabledImages(ds).map((im) => ({ name: im.name, C: im.C, C0: im.C0, R: im.R })) }));
}
