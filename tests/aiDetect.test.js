import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { quatFromZ } from '../js/splat.js';
import { topImage } from '../js/topImage.js';
import { aiResult, heightFit, sizeFit, ownWords, VOCAB } from '../js/aiDetect.js';

// the made-up site of the Detect tests (a house, solar panels, a pool, a tree on a sloping lawn)
const src = readFileSync(new URL('./siteDetect.test.js', import.meta.url), 'utf8');
const site = new Function('quatFromZ', src.slice(src.indexOf('function site'), src.indexOf("test('finds")) + '; return site;')(quatFromZ);

test('the picture from above shows the site, and its heights', () => {
  const s = site(), T = topImage(s.S, s.n, { side: 400 });
  assert.ok(Math.abs(T.px - 0.1) < 0.01, `${T.px} m a pixel`);
  const at = (x, y) => Math.round((T.y1 - y) / T.px) * T.w + Math.round((x - T.x0) / T.px);
  const rgb = (x, y) => [0, 1, 2].map((c) => T.rgba[4 * at(x, y) + c]);
  const [r, g, b] = rgb(11, 7.5); assert.ok(b > r + 60 && b > 150, `pool blue ${r},${g},${b}`);
  const [r2, g2] = rgb(15, -12); assert.ok(g2 > r2 + 40, 'lawn green');
  assert.ok(T.z[at(3, 0.2)] > 4 && T.z[at(3, 0.2)] < 5.5, `ridge ${T.z[at(3, 0.2)]}`);
  assert.ok(Math.abs(T.z[at(15, -12)] - (0.02 * 15 - 0.12)) < 0.1, 'lawn on the ground');
});

test('the heights and sizes from the splats correct the AI’s names; duplicates go', () => {
  const s = site(), T = topImage(s.S, s.n, { side: 400 });
  // masks at half the picture's resolution, as the worker gives them
  const mw = Math.ceil(T.w / 2), mh = Math.ceil(T.h / 2), fx = T.w / mw, fy = T.h / mh;
  const cell = (x, y) => [Math.floor((x - T.x0) / T.px / fx), Math.floor((T.y1 - y) / T.px / fy)];
  const box = (ax, ay, bx, by, inside, names) => {
    const [u0, v1] = cell(ax, ay), [u1, v0] = cell(bx, by), bw = u1 - u0 + 1, bits = new Uint8Array(bw * (v1 - v0 + 1));
    for (let v = v0; v <= v1; v++) for (let u = u0; u <= u1; u++) { const X = T.x0 + (u + 0.5) * fx * T.px, Y = T.y1 - (v + 0.5) * fy * T.px; if (inside(X, Y)) bits[(v - v0) * bw + u - u0] = 1; }
    return { x0: u0, y0: v0, x1: u1, y1: v1, bits, score: 0.95, names };
  };
  const masks = [
    // the tree, which CLIP (say) thinks is a lawn: 2–7 m up, so a tree
    box(-15, 7, -9, 13, (x, y) => Math.hypot(x + 12, y - 10) < 2.4, [['a grass lawn', 0.55], ['a tree', 0.35], ['a bush', 0.1]]),
    // the roof, whole and one of its planes (SAM gives both)
    box(-6, -4, 6, 4, () => true, [['a house roof', 0.7], ['concrete paving', 0.3]]),
    box(-6, 0.1, 6, 4, (x, y) => y > 0.1, [['a house roof', 0.6], ['a car park', 0.4]]),
    // a 'bin' as big as a car: a car
    box(16, 0, 18, 4.5, () => true, [['a wheelie bin', 0.6], ['a car', 0.4]]),
    // the pool: on the ground
    box(8, 6, 14, 9, () => true, [['a swimming pool', 0.8], ['a tennis court', 0.2]]),
    // a bit of lawn CLIP thinks is a tree: on the ground, so lawn
    box(10, -15, 16, -10, () => true, [['a tree', 0.5], ['a grass lawn', 0.45], ['a shadow', 0.05]]),
  ];
  const r = aiResult(T, { mw, mh, fx, fy, masks });
  const of = (t) => r.items.filter((it) => it.type === t);
  assert.equal(of('Tree').length, 1, JSON.stringify(r.items.map((it) => it.name)));
  assert.ok(of('Tree')[0].height > 5 && of('Tree')[0].height < 8.5, `tree ${of('Tree')[0].height}`);
  assert.equal(of('Roof').length, 1, 'the plane is part of the roof');
  assert.equal(of('Car').length, 1, 'too big for a bin'); assert.equal(of('Bin').length, 0);
  assert.ok(Math.abs(of('Roof')[0].area - 96) < 12, `roof ${of('Roof')[0].area}`);
  assert.equal(of('Pool').length, 1); assert.ok(Math.abs(of('Pool')[0].area - 18) < 4);
  assert.equal(of('Lawn').length, 1);
  assert.ok(r.types.length === 5 && r.types.every((t) => t.colour));
  assert.match(r.summary, /^5 things/);
  for (const it of r.items) assert.ok(it.outline.length >= 3 && it.outline.every((p) => p.every(Number.isFinite)));
});

test('height fit and the user’s own words', () => {
  assert.ok(heightFit('ground', 5) < 0.1 && heightFit('raised', 0.2) < 0.2 && heightFit('low', 1.5) === 1 && heightFit('any', 9) === 1);
  assert.ok(sizeFit([5, 16], 10) === 1 && sizeFit([0.15, 1.2], 9) < 0.1 && sizeFit([30, null], 1e5) === 1 && sizeFit(null, 3) === 1);
  assert.deepEqual(ownWords('Trampoline, boats ,, a dog').map((o) => o.word), ['a trampoline', 'boats', 'a dog']);
  assert.ok(VOCAB.length > 40 && VOCAB.every((v) => ['ground', 'low', 'raised', 'any'].includes(v.kind)));
});
