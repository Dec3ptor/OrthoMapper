import { test } from 'node:test';
import assert from 'node:assert/strict';
import { coverageMask, heightFn } from '../js/surface.js';
import { fillInvalid } from '../js/render.js';
import { rng } from '../js/linalg.js';

// tie points scattered over a 100 m square, none in a 16 m disc at the centre, plus one stray point far out
function cloud() {
  const r = rng(7), pts = [];
  while (pts.length < 3 * 6000) {
    const x = r() * 100 - 50, y = r() * 100 - 50;
    if (x * x + y * y < 8 * 8) continue;
    pts.push(x, y, 0);
  }
  pts.push(140, 140, 0);
  // a small dense clump of points well away from the rest (a tree a few photos caught)
  for (let k = 0; k < 200; k++) pts.push(115 + r() * 12, -65 + r() * 12, 0);
  return { xyz: Float64Array.from(pts), n: pts.length / 3 };
}
const bounds = { x0: -80, y0: -80, x1: 160, y1: 160 };

test('coverage mask: tie-point area with its holes, trimmed to what the photos see', () => {
  const { xyz, n } = cloud();
  const inside = (m, x, y) => heightFn(m)(x, y) >= 0.5;
  const m = coverageMask(xyz, n, bounds);
  assert.ok(m);
  assert.ok(inside(m, 0, 0), 'a hole in the tie points stays inside the map (it is a gap to fill)');
  assert.ok(inside(m, 30, -40) && inside(m, -49, 0));
  assert.ok(!inside(m, -65, 0) && !inside(m, 0, 70), 'nothing far past the points');
  assert.ok(!inside(m, 140, 140), 'a stray point does not make an island');
  assert.ok(!inside(m, 122, -58), 'nor does a small clump far from the rest');
  // photos see only x < 20: the outline is pulled in there, an unseen disc in the middle stays inside
  const t = coverageMask(xyz, n, bounds, { sees: (x, y) => x < 20 && Math.hypot(x + 20, y) > 6 });
  assert.ok(inside(t, 10, 0) && !inside(t, 25, 0) && !inside(t, 40, 30));
  assert.ok(inside(t, -20, 0), 'an enclosed spot no photo sees is still inside');
});

test('fillInvalid: smooth fill of a hole from its surroundings', () => {
  const w = 64, h = 64, ch = new Float32Array(w * h), mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const hole = (x - 32) ** 2 + (y - 32) ** 2 < 20 ** 2;
    mask[y * w + x] = hole ? 0 : 1;
    ch[y * w + x] = hole ? 0 : 2 * x;
  }
  fillInvalid(ch, mask, w, h);
  let step = 0;
  for (let y = 14; y < 50; y++) for (let x = 14; x < 50; x++) step = Math.max(step, Math.abs(ch[y * w + x] - ch[y * w + x - 1]));
  assert.ok(step < 5, `no blocks (largest step ${step.toFixed(1)} for a ramp of 2 per pixel)`);
  assert.ok(ch[32 * w + 32] > 40 && ch[32 * w + 32] < 90, 'the centre takes a value between the two sides');
});

test('seams go around an object one photo shows and the other does not', async () => {
  const { solveSeams } = await import('../js/seams.js');
  const grid = { x0: 0, y0: 0, cell: 1, w: 40, h: 30 };
  const road = (i, j, q) => 90 + ((i * 7 + j * 13 + q * 5) % 11) * 4; // the same texture in both photos
  const car = (i, j) => i >= 15 && i <= 25 && j >= 10 && j <= 20;
  const photo = (id, from, to, costOf, carToo) => {
    const idx = [], cost = [], samp = [];
    for (let j = 0; j < grid.h; j++) for (let i = from; i <= to; i++) {
      idx.push(j * grid.w + i); cost.push(costOf(i));
      for (let q = 0; q < 9; q++) samp.push(carToo && car(i, j) ? 230 - (q % 3) * 20 : road(i, j, q));
    }
    return { id, idx: Int32Array.from(idx), cost: Float32Array.from(cost), samp: Uint8Array.from(samp) };
  };
  // photo 7 is best on the left and shows the car; photo 9 is best on the right, no car
  const A = photo(7, 0, 32, (i) => i / 100, true), B = photo(9, 8, 39, (i) => (40 - i) / 100, false);
  const L = solveSeams(grid, [A, B]);
  const at = (i, j) => L[j * grid.w + i];
  assert.equal(at(2, 5), 7); assert.equal(at(37, 25), 9);
  const inCar = new Set();
  for (let j = 10; j <= 20; j++) for (let i = 15; i <= 25; i++) inCar.add(at(i, j));
  assert.equal(inCar.size, 1, 'the car comes from one photo, not cut in two');
  // without the car the seam is a straight line near the middle
  const L2 = solveSeams(grid, [photo(7, 0, 32, (i) => i / 100, false), B]);
  for (let j = 0; j < grid.h; j++) { const row = Array.from(L2.subarray(j * grid.w, (j + 1) * grid.w)); const sw = row.indexOf(9); assert.ok(sw >= 17 && sw <= 23, `row ${j} seam at ${sw}`); }

  // choosing the other photo by hand for a spot on the car: the whole car follows, the rest is kept
  const was = at(20, 15), other = was === 7 ? 9 : 7;
  const E = 20.5, N = 15.5, R = 2.5, outer = 12;
  const pin = new Int32Array(grid.w * grid.h).fill(-1);
  for (let j = 0; j < grid.h; j++) for (let i = 0; i < grid.w; i++) {
    const d = Math.hypot(i + 0.5 - E, j + 0.5 - N);
    if (d <= R) pin[j * grid.w + i] = other; else if (d > outer) pin[j * grid.w + i] = at(i, j);
  }
  const L3 = solveSeams(grid, [A, B], { init: L, pin });
  for (let j = 0; j < grid.h; j++) for (let i = 0; i < grid.w; i++) {
    const k = j * grid.w + i, d = Math.hypot(i + 0.5 - E, j + 0.5 - N);
    if (d <= R) assert.equal(L3[k], other, `cell ${i},${j} inside the spot`);
    else if (d > outer) assert.equal(L3[k], L[k], `cell ${i},${j} beyond the ring`);
  }
  for (let j = 10; j <= 20; j++) for (let i = 15; i <= 25; i++) assert.equal(L3[j * grid.w + i], other, `car cell ${i},${j}`);
});

test('minimum cut matches brute force on small graphs', async () => {
  const { MaxFlow } = await import('../js/maxflow.js');
  const r = rng(3);
  for (let t = 0; t < 400; t++) {
    const n = 2 + Math.floor(r() * 8), E = [];
    const u = Array.from({ length: n }, () => [Math.floor(r() * 10), Math.floor(r() * 10)]);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (r() < 0.4) E.push([i, j, Math.floor(r() * 8), Math.floor(r() * 8)]);
    const mf = new MaxFlow(n, E.length + 1);
    mf.reset(n);
    u.forEach(([a, b], i) => mf.addTWeights(i, a, b));
    E.forEach(([i, j, c, d]) => mf.addEdge(i, j, c, d));
    mf.solve();
    const energy = (x) => u.reduce((e, [a, b], i) => e + (x[i] ? b : a), 0) + E.reduce((e, [i, j, c, d]) => e + (!x[i] && x[j] ? c : 0) + (x[i] && !x[j] ? d : 0), 0);
    let best = Infinity;
    for (let m = 0; m < 1 << n; m++) best = Math.min(best, energy(Array.from({ length: n }, (_, i) => (m >> i) & 1)));
    assert.equal(energy(Array.from({ length: n }, (_, i) => (mf.isSink(i) ? 1 : 0))), best);
  }
});
