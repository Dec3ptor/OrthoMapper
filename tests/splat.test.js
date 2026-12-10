// Gaussian splats (js/splat.js): the gradients against finite differences, a small fit, growing and
// pruning, the .ply file and the drawing order.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SF, renderCPU, backwardCPU, quatRot, adamStep, learningRates, l1Grad, densify, writeSplatPLY, readSplatPLY, depthOrder, initSplats, sigmoid, quatFromZ } from '../js/splat.js';

let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const R = Array.from(quatRot(0.98, 0.1, -0.12, 0.05));
const cam = { f: 40, cx: 23.5, cy: 15.5, w: 48, h: 32, R, C: [0.3, -0.2, -5] };
function scene(n, T = Float64Array) {
  const S = new T(SF * n);
  for (let i = 0; i < n; i++) {
    const o = i * SF, x = (rnd() - 0.5) * 4, y = (rnd() - 0.5) * 3, z = 4 + rnd() * 3;
    for (let k = 0; k < 3; k++) S[o + k] = cam.C[k] + R[k] * x + R[3 + k] * y + R[6 + k] * z;
    S[o + 3] = (rnd() - 0.5) * 2;
    for (let k = 4; k < 7; k++) S[o + k] = -1.6 + rnd() * 1.2;
    for (let k = 8; k < 12; k++) S[o + k] = rnd() - 0.5;
    for (let k = 12; k < 15; k++) S[o + k] = rnd();
  }
  return S;
}

test('gradients agree with finite differences', () => {
  const n = 7, S = scene(n), bg = [0.2, 0.3, 0.4];
  const wgt = new Float64Array(3 * cam.w * cam.h).map(() => rnd() - 0.5);
  const loss = () => { const r = renderCPU(S, n, cam, bg); let L = 0; for (let p = 0; p < wgt.length; p++) L += wgt[p] * r.img[p]; return L; };
  const { grad } = backwardCPU(S, n, cam, renderCPU(S, n, cam, bg), wgt, bg);
  let bad = 0, tot = 0;
  for (let i = 0; i < n; i++) for (const k of [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]) {
    const o = i * SF + k, s0 = S[o], h = 1e-6;
    S[o] = s0 + h; const Lp = loss(); S[o] = s0 - h; const Lm = loss(); S[o] = s0;
    const num = (Lp - Lm) / (2 * h);
    tot++;
    if (Math.abs(num - grad[o]) > 2e-3 * Math.max(Math.abs(num), Math.abs(grad[o])) + 1e-4) bad++;
  }
  // (a step can cross the 1/255 cut-off of a pixel: very rarely a value disagrees)
  assert.ok(bad <= 1, `${bad} of ${tot} gradients disagree`);
});

test('Adam fits splats to a picture of other splats', () => {
  const n = 6, target = renderCPU(scene(n), n, cam).img, S = scene(n), A = new Float64Array(2 * SF * n), lr = learningRates(5);
  for (let i = 0; i < n; i++) { S[i * SF + 3] = 0; for (let k = 12; k < 15; k++) S[i * SF + k] = 0.5; }
  let first = 0, loss = 0;
  for (let t = 1; t <= 300; t++) {
    const r = renderCPU(S, n, cam), L = l1Grad(r.img, target);
    if (t === 1) first = L.loss;
    loss = L.loss;
    adamStep(S, A, backwardCPU(S, n, cam, r, L.g).grad, n, lr, t);
  }
  assert.ok(loss < 0.5 * first, `loss ${first.toFixed(4)} → ${loss.toFixed(4)}`);
});

test('growing copies small splats and splits big ones the photos pull at; pruning drops clear and huge ones', () => {
  const n = 6, S = new Float32Array(SF * n), A = new Float32Array(2 * SF * n).fill(1);
  for (let i = 0; i < n; i++) { const o = i * SF; S[o + 3] = 2; S[o + 4] = S[o + 5] = S[o + 6] = Math.log(i < 3 ? 0.01 : 0.5); S[o + 8] = 1; S[o] = i; }
  S[3 * SF + 3] = -8; // nearly clear
  const grad = Float32Array.from([5, 0, 0, 0, 5, 0]);
  const D = densify(S, A, n, grad, { grow: 2, small: 0.1, big: 10 });
  assert.equal(D.pruned, 1);
  assert.equal(D.cloned, 1);
  assert.equal(D.split, 1);
  assert.equal(D.n, n - 1 + 1 + 1);
  // the split pair: 1.6 times smaller, new Adam state
  let halves = 0;
  for (let i = 0; i < D.n; i++) if (Math.abs(D.S[i * SF + 4] - (Math.log(0.5) - Math.log(1.6))) < 1e-5) { halves++; assert.equal(D.A[2 * SF * i], 0); }
  assert.equal(halves, 2);
  const huge = densify(S, A, n, new Float32Array(n), { grow: 0, small: 0.1, big: 0.2 });
  assert.equal(huge.n, 3); // the three big ones go (one of them the clear one)
});

test('first splats lie on the points as flat discs facing along the normals', () => {
  const cloud = { n: 4, spacing: 0.1, xyz: Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]), nrm: Int8Array.from([0, 0, 127, 127, 0, 0, 0, 127, 0, 0, 0, -127]), rgb: Uint8Array.from([255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]) };
  const { S, n } = initSplats(cloud, 10);
  assert.equal(n, 4);
  const Rq = new Float64Array(9);
  for (let i = 0; i < n; i++) {
    const o = i * SF;
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], Rq);
    const nz = [Rq[2], Rq[5], Rq[8]], want = [0, 1, 2].map((k) => cloud.nrm[3 * i + k] / 127);
    for (let k = 0; k < 3; k++) assert.ok(Math.abs(nz[k] - want[k]) < 1e-6, `splat ${i}: ${nz} vs ${want}`);
    assert.ok(S[o + 6] < S[o + 4], 'thin along the normal');
    assert.ok(Math.abs(sigmoid(S[o + 3]) - 0.5) < 1e-6);
  }
  assert.deepEqual(quatFromZ(0, 0, 1).map((v) => Math.abs(v)), [1, 0, 0, 0]);
});

test('the .ply file reads back, and the drawing order runs furthest first', async () => {
  const n = 5, S = scene(n, Float32Array);
  const back = readSplatPLY(await writeSplatPLY(S, n, { comments: ['test'] }).arrayBuffer());
  assert.equal(back.n, n);
  for (let i = 0; i < SF * n; i++) if (i % SF !== 7 && i % SF !== 15) assert.ok(Math.abs(back.S[i] - S[i]) < 1e-5, `value ${i}`);
  const ord = depthOrder(S, n, cam.C, [R[6], R[7], R[8]]);
  const z = (i) => (S[i * SF] - cam.C[0]) * R[6] + (S[i * SF + 1] - cam.C[1]) * R[7] + (S[i * SF + 2] - cam.C[2]) * R[8];
  for (let k = 1; k < n; k++) assert.ok(z(ord[k - 1]) >= z(ord[k]) - 1e-3);
});

test('the CPU sort of the GPU\'s entries, and the check of a sort and its tiles\' lists', async () => {
  const { sortPairs, checkSort } = await import('../js/gpusplat.js');
  // keys: tile << 18 | depth; values: splats
  let seed = 5; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const n = 50, total = 3000, K = new Uint32Array(total), V = new Uint32Array(total);
  for (let i = 0; i < total; i++) { K[i] = ((Math.floor(rnd() * 40) << 18) | Math.floor(rnd() * 262144)) >>> 0; V[i] = i % n; }
  const pairs = [...K].map((k, i) => [k, V[i]]);
  const o = sortPairs(K.slice(), V.slice());
  for (let i = 1; i < total; i++) assert.ok(o.K[i - 1] <= o.K[i]);
  // the same entries, each key still with its own splat
  const key = (k, v) => k * 64 + v;
  assert.deepEqual([...o.K].map((k, i) => key(k, o.V[i])).sort((a, b) => a - b), pairs.map(([k, v]) => key(k, v)).sort((a, b) => a - b));
  // the tiles' lists as the GPU makes them
  const RG = new Uint32Array(2 * 40);
  for (let i = 0; i < total; i++) { const t = o.K[i] >>> 18; if (!i || o.K[i - 1] >>> 18 !== t) RG[2 * t] = i; if (i === total - 1 || o.K[i + 1] >>> 18 !== t) RG[2 * t + 1] = i + 1; }
  assert.equal(checkSort(o.K, o.V, RG, n), '');
  const K2 = o.K.slice(); [K2[10], K2[2000]] = [K2[2000], K2[10]];
  assert.match(checkSort(K2, o.V, RG, n), /out of order/);
  const V2 = o.V.slice(); V2[7] = n;
  assert.match(checkSort(o.K, V2, RG, n), /names splat/);
  const R2 = RG.slice(); R2[2 * 3 + 1] = R2[2 * 3] - 5; // a tile's end before its start
  assert.match(checkSort(o.K, o.V, R2, n), /tile 3/);
});

test('big photos: the sort key gives depth bits to tile bits', async () => {
  const { keyShift, checkSort } = await import('../js/gpusplat.js');
  const tiles = (w, h) => Math.ceil(w / 16) * Math.ceil(h / 16);
  assert.equal(keyShift(tiles(1280, 960)), 18); // Standard and Fine: as before
  assert.equal(keyShift(tiles(2000, 1500)), 18);
  assert.equal(keyShift(tiles(2800, 2100)), 17); // Finest on a computer: 23,100 tiles
  assert.equal(keyShift(tiles(4000, 3000)), 16);
  // every tile number (0 to tiles - 1) fits below the padding's (all ones)
  for (const t of [100, 16382, 16383, 16384, 23100, 65534]) assert.ok(t - 1 < 2 ** (32 - keyShift(t)) - 1, String(t));
  // a sort's lists checked with that split
  const shift = 17, K = Uint32Array.from([0, 1, (5 << shift) >>> 0, ((5 << shift) | 7) >>> 0, (20000 << shift) >>> 0]), V = new Uint32Array(5);
  const RG = new Uint32Array(2 * 20001);
  RG.set([0, 2], 0); RG.set([2, 4], 10); RG.set([4, 5], 40000);
  assert.equal(checkSort(K, V, RG, 1, shift), '');
  assert.match(checkSort(K, V, RG, 1, 18), /wrong/);
});
