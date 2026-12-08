// Dev harness: run dataset build + pair matching on pre-decoded grey images.
import { readFileSync, readdirSync } from 'fs';
import { join } from 'path';
import { parseJpegMeta, normalizeMeta } from '../js/exif.js';
import { buildDataset, computeFootprints, findPairs, pairMap, enabledImages } from '../js/dataset.js';
import { buildPyramid, detectCorners } from '../js/imgproc.js';
import { matchPair } from '../js/match.js';

export function loadSet(imgDir, grayDir, { metaOnly = false } = {}) {
  const files = readdirSync(imgDir).filter((f) => /\.jpe?g$/i.test(f)).sort();
  const images = files.map((f) => {
    const b = readFileSync(join(imgDir, f));
    const r = parseJpegMeta(b.buffer.slice(b.byteOffset, b.byteOffset + Math.min(b.length, 262144)));
    return { name: f, path: f, size: b.length, meta: normalizeMeta(r) };
  });
  const ds = buildDataset(images, []);
  const gray = new Map();
  if (!metaOnly) for (const im of enabledImages(ds)) {
    const [w, h] = readFileSync(join(grayDir, im.name + '.dim'), 'utf8').split(' ').map(Number);
    const data = new Uint8Array(readFileSync(join(grayDir, im.name + '.gray')));
    gray.set(im.id, { pyr: buildPyramid(data, w, h), s: w / im.meta.width });
  }
  return { ds, gray };
}

if ((process.argv[1] || '').endsWith('dev_match.mjs')) {
  const [imgDir, grayDir] = process.argv.slice(2);
  const { ds, gray } = loadSet(imgDir, grayDir);
  console.log(ds.warnings.map((w) => w.text).join('\n'));
  computeFootprints(ds, 0);
  const pairs = findPairs(ds, {});
  console.log('images', enabledImages(ds).length, 'pairs', pairs.length);
  const t0 = Date.now();
  let tot = 0;
  for (const p of pairs) {
    const a = ds.images[p.i], b = ds.images[p.j];
    const ga = gray.get(a.id), gb = gray.get(b.id);
    if (!ga.kp) ga.kp = detectCorners(ga.pyr[0].data, ga.pyr[0].w, ga.pyr[0].h, { cell: 40, perCell: 2 });
    const Ka = ds.cameras[a.cam].K, Kb = ds.cameras[b.cam].K;
    const map = pairMap(Ka, a.R, a.C, ga.s, Kb, b.R, b.C, gb.s, 0);
    const prior = 4 / (a.gsd / ga.s);
    const r = matchPair(ga.pyr, gb.pyr, ga.kp, map, { priorErrPx: prior });
    tot += r.n;
    console.log(a.name, b.name, 'ov', p.overlap.toFixed(2), 'n', r.n, r.reason || '', r.stats ? JSON.stringify({ sh: r.stats.shift.map((v) => +v.toFixed(1)), pk: +r.stats.peak.toFixed(3), ra: +r.stats.ratio.toFixed(1), anc: r.stats.anchors, L: r.stats.level, weak: r.stats.weak }) : '');
  }
  console.log('total matches', tot, 'time', Date.now() - t0, 'ms');
}
