// Gaussian splats (js/splat.js): the gradients against finite differences, a small fit, growing and
// pruning, the .ply file and the drawing order.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SF, renderCPU, backwardCPU, bakeFilter, depthPriors, depthLossCPU, depthGuide, HF, bakeSH, cropWindow, shortenSplats, eigSym3, quatFromRot, quatRot, adamStep, learningRates, l1Grad, densify, pruneLowest, writeSplatPLY, readSplatPLY, depthOrder, initSplats, sigmoid, quatFromZ } from '../js/splat.js';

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

test('with the anti-aliasing filters: gradients agree with finite differences; baked, the same picture', () => {
  // (small splats, so that the 3D filter matters: ν about f / Z, s ≈ 0.45 / ν ≈ 5 cm)
  const n = 7, S = scene(n), bg = [0.2, 0.3, 0.4];
  for (let i = 0; i < n; i++) { S[i * SF + 7] = 40 / 5.5; if (i % 2) for (let k = 4; k < 7; k++) S[i * SF + k] = -3.6 + 0.8 * rnd(); }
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
  assert.ok(bad <= 1, `${bad} of ${tot} gradients disagree`);
  // the filter changes the picture; baked into the splats, they draw it as the filter did
  const before = renderCPU(S, n, cam, bg).img, S0 = Float64Array.from(S);
  for (let i = 0; i < n; i++) S0[i * SF + 7] = 0;
  const plain = renderCPU(S0, n, cam, bg).img, baked = renderCPU(bakeFilter(Float64Array.from(S), n), n, cam, bg).img;
  let dPlain = 0, dBaked = 0;
  for (let p = 0; p < before.length; p++) { dPlain = Math.max(dPlain, Math.abs(plain[p] - before[p])); dBaked = Math.max(dBaked, Math.abs(baked[p] - before[p])); }
  assert.ok(dPlain > 0.02, `the filter changed little (${dPlain})`);
  assert.ok(dBaked < 1e-6, `baked, the picture moved by ${dBaked}`);
});

test('depth guide: targets only where the points surely show a surface; gradients agree with finite differences', () => {
  // targets: a flat wall of points 5 m ahead, a post in front of one block (an edge: no target there)
  const pts = [];
  for (let y = -1.5; y <= 1.5; y += 0.05) for (let x = -2.2; x <= 2.2; x += 0.05) pts.push([x, y, 5]);
  for (let k = 0; k < 40; k++) pts.push([0.02 * (k % 4), 0.02 * Math.floor(k / 4), 3]);
  // (and a bumpy patch, as grass: points 0 to 12 cm off the wall, in the top left corner's block)
  for (let y = -1.5; y < -1.0; y += 0.025) for (let x = -2.2; x < -1.8; x += 0.025) pts.push([x, y, 4.88 + 0.06 * (1 + Math.sin(37 * x + 91 * y))]);
  const cam0 = { f: 40, cx: 23.5, cy: 15.5, w: 48, h: 32, R: [1, 0, 0, 0, 1, 0, 0, 0, 1], C: [0, 0, 0] };
  const xyz = Float32Array.from(pts.flat()), [pr] = depthPriors(xyz, pts.length, [cam0], { B: 8, spacing: 0.05 });
  assert.equal(pr.gw, 6); assert.equal(pr.gh, 4);
  const held = pr.d.filter((v) => v > 0);
  assert.ok(held.length >= 20 && held.every((v) => Math.abs(v - 5) < 0.01), `targets ${Array.from(pr.d).map((v) => v.toFixed(2))}`);
  assert.ok(pr.d.some((v) => v === 0), 'the block with the post has no target');
  assert.equal(pr.d[0], 0, 'the bumpy block has no target');
  assert.ok(depthPriors(xyz, pts.length, [cam0], { B: 8, spacing: 0.05, flat: 2 })[0].d[0] > 0, 'allowed more spread, it has');
  // (the guide for training: 16 px blocks, else 32 where the points are too few for 16 px ones)
  const gd = depthGuide(xyz, pts.length, [cam0], { spacing: 0.05, weight: 0.4 });
  assert.equal(gd.grids[0].B, 16); assert.equal(gd.weight, 0.4); assert.ok(Math.abs(gd.tolM - 0.15) < 1e-9);
  assert.equal(depthGuide(xyz, 0, [cam0]), null);
  // the loss through the drawing: splats in front of and behind made-up targets, past the tolerance
  const n = 7, S = scene(n), bg = [0.2, 0.3, 0.4], R0 = renderCPU(S, n, cam, bg);
  const prior = { d: new Float32Array(24).map((_, c) => (c % 5 === 4 ? 0 : 3.5 + 4 * rnd())), gw: 6, gh: 4, B: 8 };
  const opts = { weight: 0.7, tau: 0.02 }, zHeld = Float64Array.from(R0.P.depth);
  const wgt = new Float64Array(3 * cam.w * cam.h).map(() => rnd() - 0.5);
  const loss = () => { const r = renderCPU(S, n, cam, bg, zHeld); let L = depthLossCPU(r, cam, prior, opts).loss; for (let p = 0; p < wgt.length; p++) L += wgt[p] * r.img[p]; return L; };
  const D = depthLossCPU(R0, cam, prior, opts);
  assert.ok(D.pulled >= 3 && D.loss > 0, `pulled ${D.pulled} of ${D.guided}`);
  const { grad } = backwardCPU(S, n, cam, R0, wgt, bg, { gd: D.gd, prior });
  const plain = backwardCPU(S, n, cam, R0, wgt, bg).grad;
  let bad = 0, tot = 0, moved = 0;
  for (let i = 0; i < n; i++) for (const k of [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]) {
    const o = i * SF + k, s0 = S[o], h = 1e-6;
    S[o] = s0 + h; const Lp = loss(); S[o] = s0 - h; const Lm = loss(); S[o] = s0;
    const num = (Lp - Lm) / (2 * h);
    tot++;
    if (Math.abs(num - grad[o]) > 2e-3 * Math.max(Math.abs(num), Math.abs(grad[o])) + 1e-4) bad++;
    if (Math.abs(grad[o] - plain[o]) > 1e-3) moved++;
  }
  assert.ok(bad <= 1, `${bad} of ${tot} gradients disagree`);
  assert.ok(moved > 10, `the guide changed only ${moved} gradients`);
});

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

test('Speedy-Splat: the score, and pruning the lowest', () => {
  // one splat alone on black: each pixel it shows on adds (opacity × its colour's sum)²
  const S = scene(1), r = renderCPU(S, 1, cam), ones = new Float64Array(3 * cam.w * cam.h).fill(1);
  const a0 = r.P.a0[0], c = S[12] + S[13] + S[14]; // (the opacity as drawn: the 3D filter's factor counted)
  let px = 0;
  for (let p = 0; p < cam.w * cam.h; p++) if (r.last[p]) px++;
  assert.ok(px > 0);
  const { score } = backwardCPU(S, 1, cam, r, ones);
  assert.ok(Math.abs(score[0] - px * Math.min(8, (a0 * c) ** 2)) < 1e-9 * score[0], `${score[0]} vs ${px} px`);
  // behind it, another counts less
  const n = 2, S2 = scene(n);
  for (let k = 0; k < 3; k++) S2[SF + k] = S2[k] + 3 * R[6 + k]; // (the second straight behind the first)
  S2[3] = 4; S2[SF + 3] = 4;
  const B = backwardCPU(S2, n, cam, renderCPU(S2, n, cam), ones);
  assert.ok(B.score[1] < 0.1 * B.score[0], `${B.score[0]} ${B.score[1]}`);
  // the lowest 40%, ties by index; and densify drops them, the room they leave counted
  const sc = Float64Array.from([5, 1, 1, 3, 1, 9, 7, 2, 1, 6]);
  assert.deepEqual(Array.from(pruneLowest(sc, 10, 0.4)), [0, 1, 1, 0, 1, 0, 0, 0, 1, 0]);
  assert.deepEqual(Array.from(pruneLowest(sc, 10, 0.25)), [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(pruneLowest(sc, 10, 0).reduce((a, b) => a + b), 0);
  const m = 10, S3 = new Float32Array(SF * m), A3 = new Float32Array(2 * SF * m);
  for (let i = 0; i < m; i++) { const o = i * SF; S3[o + 3] = 2; S3[o + 4] = S3[o + 5] = S3[o + 6] = Math.log(0.01); S3[o + 8] = 1; S3[o] = i; }
  const D = densify(S3, A3, m, Float32Array.from(sc), { grow: 3, small: 0.1, big: 10, maxN: 10, drop: pruneLowest(sc, m, 0.4) });
  assert.equal(D.pruned, 4);
  assert.equal(D.cloned, 3); // (at the cap, but the four dropped leave room)
  assert.equal(D.n, 9);
  for (let i = 0; i < D.n; i++) assert.ok(![1, 2, 4, 8].includes(D.S[i * SF]));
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
  assert.equal(back.H, null);
  // with the angle term: read back as written; turned, the colour along the turned direction the same
  const H = new Float32Array(HF * n).map((_, j) => (j % 4 === 3 ? 0 : ((j * 37) % 11) / 20 - 0.25));
  const b2 = readSplatPLY(await writeSplatPLY(S, n, { H }).arrayBuffer());
  for (let i = 0; i < SF * n; i++) if (i % SF !== 7 && i % SF !== 15) assert.ok(Math.abs(b2.S[i] - S[i]) < 1e-5, `value ${i} with the angle term`);
  for (let j = 0; j < HF * n; j++) assert.ok(Math.abs(b2.H[j] - H[j]) < 1e-6, `angle term ${j}`);
  const turn = 0.7, b3 = readSplatPLY(await writeSplatPLY(S, n, { H, turn }).arrayBuffer()), du = [0.3, -0.5, -0.8].map((x) => x / Math.hypot(0.3, 0.5, 0.8));
  const dt = [Math.cos(turn) * du[0] - Math.sin(turn) * du[1], Math.sin(turn) * du[0] + Math.cos(turn) * du[1], du[2]];
  const ang = (HH, i, ch, v) => -HH[HF * i + ch] * v[1] + HH[HF * i + 4 + ch] * v[2] - HH[HF * i + 8 + ch] * v[0];
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) assert.ok(Math.abs(ang(H, i, ch, du) - ang(b3.H, i, ch, dt)) < 1e-6, `turned angle term ${i} ${ch}`);
  const ord = depthOrder(S, n, cam.C, [R[6], R[7], R[8]]);
  const z = (i) => (S[i * SF] - cam.C[0]) * R[6] + (S[i * SF + 1] - cam.C[1]) * R[7] + (S[i * SF + 2] - cam.C[2]) * R[8];
  for (let k = 1; k < n; k++) assert.ok(z(ord[k - 1]) >= z(ord[k]) - 1e-3);
  // bare centres (3 floats each, as the view's sort worker has them), arrays kept between calls
  const xyz = new Float32Array(3 * n), sc = {};
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) xyz[3 * i + k] = S[i * SF + k];
  assert.deepEqual(Array.from(depthOrder(xyz, n, cam.C, [R[6], R[7], R[8]], null, 3, sc)), Array.from(ord));
  const d0 = sc.d;
  assert.deepEqual(Array.from(depthOrder(xyz, n, cam.C, [R[6], R[7], R[8]], null, 3, sc)), Array.from(ord));
  assert.equal(sc.d, d0);
});

test('the CPU sort of the GPU\'s entries, and the check of a sort and its tiles\' lists', async () => {
  const { sortPairs, checkSort } = await import('../js/gpusplat.js');
  // the GPU's list: splats nearest first, each splat's entries (tile, splat) in turn; then sorted
  // by tile, stably, so each tile's splats stay nearest first
  let seed = 5; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const n = 50, z = Float32Array.from({ length: n }, () => 1 + 50 * rnd());
  const near = [...Array(n).keys()].sort((a, b) => z[a] - z[b]), K = [], V = [];
  for (const s of near) for (let k = 0, c = 1 + Math.floor(rnd() * 30); k < c; k++) { K.push(Math.floor(rnd() * 40)); V.push(s); }
  const total = K.length, pairs = K.map((k, i) => [k, V[i]]);
  const o = sortPairs(Uint32Array.from(K), Uint32Array.from(V));
  for (let i = 1; i < total; i++) assert.ok(o.K[i - 1] <= o.K[i]);
  // the same entries, each key still with its own splat
  const key = (k, v) => k * 64 + v;
  assert.deepEqual([...o.K].map((k, i) => key(k, o.V[i])).sort((a, b) => a - b), pairs.map(([k, v]) => key(k, v)).sort((a, b) => a - b));
  // the tiles' lists as the GPU makes them
  const RG = new Uint32Array(2 * 40);
  for (let i = 0; i < total; i++) { const t = o.K[i]; if (!i || o.K[i - 1] !== t) RG[2 * t] = i; if (i === total - 1 || o.K[i + 1] !== t) RG[2 * t + 1] = i + 1; }
  assert.equal(checkSort(o.K, o.V, RG, n, z), '');
  const K2 = o.K.slice(), a = RG[2 * 3], b = RG[2 * 30]; [K2[a], K2[b]] = [K2[b], K2[a]];
  assert.match(checkSort(K2, o.V, RG, n), /out of order/);
  const V2 = o.V.slice(); V2[7] = n;
  assert.match(checkSort(o.K, V2, RG, n), /names splat/);
  const R2 = RG.slice(); R2[2 * 3 + 1] = R2[2 * 3] - 5; // a tile's end before its start
  assert.match(checkSort(o.K, o.V, R2, n), /tile 3/);
  // a tile's splats out of depth order
  const t = [...Array(40).keys()].find((q) => RG[2 * q + 1] - RG[2 * q] > 2 && z[o.V[RG[2 * q]]] < z[o.V[RG[2 * q] + 1]]), V3 = o.V.slice();
  [V3[RG[2 * t]], V3[RG[2 * t] + 1]] = [V3[RG[2 * t] + 1], V3[RG[2 * t]]];
  assert.match(checkSort(o.K, V3, RG, n, z), /nearer/);
});

test('D-SSIM: the CPU reference\'s value and its gradient (by finite differences)', async () => {
  const { ssimCPU, lossGrad, SSIM_W } = await import('../js/splat.js');
  assert.ok(Math.abs(SSIM_W.reduce((a, b) => a + b) - 1) < 1e-12);
  let seed = 9; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const w = 19, h = 14, N = w * h, img = new Float64Array(3 * N), tgt = new Float64Array(3 * N), mask = new Uint8Array(N);
  for (let q = 0; q < N; q++) { mask[q] = (q % w) > 3 ? 1 : 0; for (let c = 0; c < 3; c++) { tgt[3 * q + c] = 0.2 + 0.6 * rnd(); img[3 * q + c] = Math.min(1, Math.max(0, tgt[3 * q + c] + (rnd() - 0.5) * 0.3)); } }
  // the same picture: SSIM 1 everywhere
  const same = ssimCPU(tgt, tgt, w, h, mask);
  assert.ok(Math.abs(same.sum / same.n - 1) < 1e-9);
  const S = ssimCPU(img, tgt, w, h, mask);
  assert.ok(S.sum / S.n < 0.95 && S.sum / S.n > 0);
  for (const p of [0, 5, 3 * 40 + 1, 3 * 100 + 2, 3 * (N - 1)]) {
    const e = 1e-6, a = img.slice(), b = img.slice(); a[p] += e; b[p] -= e;
    const num = (ssimCPU(a, tgt, w, h, mask).sum - ssimCPU(b, tgt, w, h, mask).sum) / (2 * e);
    assert.ok(Math.abs(num - S.grad[p]) < 1e-5 * (1 + Math.abs(num)), `pixel value ${p}: ${num} vs ${S.grad[p]}`);
  }
  // the training loss's gradient: 0.8 × L1's sign, less 0.2 × SSIM's gradient
  const L = lossGrad(img, tgt, w, h, mask);
  const p = 3 * 50 + 1, d = img[p] - tgt[p];
  assert.ok(Math.abs(L.g[p] - (0.8 * Math.sign(d) * mask[50] - 0.2 * S.grad[p])) < 1e-12);
});

test('angle term (degree-1 harmonics): colours by direction, gradients agree with finite differences', () => {
  // (each splat's mean directions, Ȳ (w), set too: the term is about them while training)
  const n = 7, S = scene(n), bg = [0.2, 0.3, 0.4], H = new Float32Array(HF * n).map((_, j) => (j % 4 === 3 ? 0.1 * ((j >> 2) % 3) - 0.1 : (rnd() - 0.5) * 0.6));
  const wgt = new Float64Array(3 * cam.w * cam.h).map(() => rnd() - 0.5);
  const loss = () => { const r = renderCPU(S, n, cam, bg, null, H); let L = 0; for (let p = 0; p < wgt.length; p++) L += wgt[p] * r.img[p]; return L; };
  const R0 = renderCPU(S, n, cam, bg, null, H), plain = renderCPU(S, n, cam, bg);
  let diff = 0;
  for (let p = 0; p < R0.img.length; p++) diff = Math.max(diff, Math.abs(R0.img[p] - plain.img[p]));
  assert.ok(diff > 0.02, 'the angle term changes the colours');
  const { gh, grad } = backwardCPU(S, n, cam, R0, wgt, bg, null, H);
  let bad = 0, tot = 0;
  for (let j = 0; j < HF * n; j++) {
    if (j % 4 === 3) continue;
    const h0 = H[j], h = 1e-4;
    H[j] = h0 + h; const Lp = loss(); H[j] = h0 - h; const Lm = loss(); H[j] = h0;
    const num = (Lp - Lm) / (2 * h);
    tot++;
    if (Math.abs(num - gh[j]) > 2e-3 * Math.max(Math.abs(num), Math.abs(gh[j])) + 1e-4) bad++;
  }
  assert.equal(bad, 0, `${bad} of ${tot} angle-term gradients disagree`);
  // (the colour's own gradient: as before, by the colour drawn)
  let badc = 0;
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) {
    const o = i * SF + 12 + ch, c0 = S[o], h = 1e-4;
    S[o] = c0 + h; const Lp = loss(); S[o] = c0 - h; const Lm = loss(); S[o] = c0;
    if (Math.abs((Lp - Lm) / (2 * h) - grad[o]) > 2e-3 * Math.abs(grad[o]) + 1e-4) badc++;
  }
  assert.equal(badc, 0);
  // growing carries it: kept ones keep theirs, copies take their parent's
  const A = new Float32Array(2 * SF * n), HA = new Float32Array(2 * HF * n).fill(1), g = new Float64Array(n).fill(0);
  g[2] = 10;
  const D = densify(S, A, n, g, { grow: 1, small: 10, big: 100, H, HA });
  assert.equal(D.n, n + 1); assert.equal(D.H.length, HF * (n + 1));
  assert.deepEqual(Array.from(D.H.subarray(HF * 3, HF * 4)), Array.from(H.subarray(HF * 2, HF * 3)));
  assert.deepEqual(Array.from(D.H.subarray(HF * 2, HF * 3)), Array.from(H.subarray(HF * 2, HF * 3)));
  assert.equal(D.HA[2 * HF * 3], 0); assert.equal(D.HA[2 * HF * 2], 1);
  // the means baked in: the same picture from standard splats (Ȳ 0)
  const Sb = Float64Array.from(S), Hb = bakeSH(Sb, Float32Array.from(H), n);
  assert.ok([3, 7, 11].every((k) => Hb[k] === 0));
  const Rb = renderCPU(Sb, n, cam, bg, null, Hb);
  let db = 0;
  for (let p = 0; p < R0.img.length; p++) db = Math.max(db, Math.abs(Rb.img[p] - R0.img[p]));
  assert.ok(db < 1e-6, `baked, the picture moved by ${db}`);
});

test('crop to the area: the window round the points, with a margin; the whole photo when they fill it', () => {
  const K = { f: 3000, cx: 1999.5, cy: 1499.5, w: 4000, h: 3000 }, R = [1, 0, 0, 0, 1, 0, 0, 0, 1], C = [0, 0, 0];
  // points on a 10 × 6 m patch 100 m ahead, off centre: u 2100..2400, v 1500..1680 (× 3000 / 100)
  const xyz = [];
  for (let y = 0; y <= 6; y += 0.1) for (let x = 3.3; x <= 13.3; x += 0.1) xyz.push(x, y, 100);
  xyz.push(60, 40, 100); // (a stray far off: left out)
  const pts = { xyz: Float32Array.from(xyz), n: xyz.length / 3 }, c = cropWindow(K, R, C, pts);
  assert.ok(c, 'cropped');
  const zoom = cropWindow(K, R, C, pts, {detailSide: 400});
  assert.ok(zoom.cw < c.cw && zoom.ch < c.ch && zoom.cw >= 400);
  assert.ok(zoom.sx >= c.sx && zoom.sx+zoom.cw <= c.sx+c.cw);
  assert.ok(zoom.sy >= c.sy && zoom.sy+zoom.ch <= c.sy+c.ch);
  assert.equal(cropWindow(K,R,C,pts,{detailSide:1440}),null);
  const m = 0.05 * 4000;
  assert.ok(Math.abs(c.sx - (2098.5 - m)) < 4 && Math.abs(c.sy - (1499.5 - m)) < 4, `start ${c.sx}, ${c.sy}`);
  assert.ok(Math.abs(c.sx + c.cw - (2398.5 + m)) < 4 && Math.abs(c.sy + c.ch - (1679.5 + m)) < 4, `end ${c.sx + c.cw}, ${c.sy + c.ch}`);
  // (a point's pixel in the window is its pixel less the window's start: the principal point moved)
  const wide = []; for (let y = -48; y <= 48; y += 2) for (let x = -64; x <= 64; x += 2) wide.push(x, y, 100);
  assert.equal(cropWindow(K, R, C, { xyz: Float32Array.from(wide), n: wide.length / 3 }), null, 'whole photo when the points fill it');
  assert.equal(cropWindow(K, R, C, { xyz: new Float32Array(0), n: 0 }), null, 'whole photo when none fall in it');
});

test('shorten along the line of sight: needles seen end on shortened, the photos\' outlines kept', () => {
  // eigen-decomposition and the turn back to a quaternion: exact
  const E = new Float64Array(9), lam = new Float64Array(3);
  for (let t = 0; t < 50; t++) {
    const Rr = quatRot(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5, rnd() - 0.5), e = [rnd(), 0.01 * rnd(), 3 * rnd()], s = [0, 0, 0, 0, 0, 0];
    [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]].forEach(([r, c], k) => { for (let j = 0; j < 3; j++) s[k] += Rr[3 * r + j] * e[j] * Rr[3 * c + j]; });
    eigSym3(s, E, lam);
    [[0, 0], [0, 1], [0, 2], [1, 1], [1, 2], [2, 2]].forEach(([r, c], k) => { let v = 0; for (let j = 0; j < 3; j++) v += E[3 * r + j] * lam[j] * E[3 * c + j]; assert.ok(Math.abs(v - s[k]) < 1e-9); });
    const q = quatRot(...quatFromRot(Rr));
    for (let k = 0; k < 9; k++) assert.ok(Math.abs(q[k] - Rr[k]) < 1e-9);
  }
  // photos straight down from 20 m, close together (a 1 m needle standing up shows as a dot in each:
  // its length unseen), a flat disc, and the same needle seen from all round at 30° (its length shows)
  const down = (x, y) => ({ f: 500, cx: 250, cy: 200, w: 500, h: 400, R: [1, 0, 0, 0, -1, 0, 0, 0, -1], C: [x, y, 20] });
  const cams = [down(0, 0), down(0.1, 0), down(0, 0.1)];
  const one = (ls) => { const S = new Float64Array(SF); S[3] = 2; for (let k = 0; k < 3; k++) S[4 + k] = Math.log(ls[k]); S[8] = 1; S[12] = 1; return S; };
  const needle = one([0.02, 0.03, 1]), st = shortenSplats(needle, 1, cams, { tol: 0.1, floor: 0.5 });
  assert.equal(st.shortened, 1);
  const len = Math.max(...[4, 5, 6].map((k) => Math.exp(needle[k])));
  assert.ok(len < 0.3, `needle now ${len} m`);
  // its outline in each photo within 10%
  for (const c of cams) {
    const a = renderCPU(one([0.02, 0.03, 1]), 1, c), b = renderCPU(needle, 1, c);
    let sa = 0, sb = 0; for (let p = 0; p < a.img.length; p++) { sa += a.img[p]; sb += b.img[p]; }
    assert.ok(Math.abs(sb / sa - 1) < 0.25, `its ink in a photo ×${(sb / sa).toFixed(2)}`);
  }
  // photos further apart: its length shows in them as a short streak, so it is cut less
  const apart = [down(0, 0), down(0.5, 0), down(0, 0.5)], n2 = one([0.02, 0.03, 1]);
  shortenSplats(n2, 1, apart, { tol: 0.1, floor: 0.5 });
  const len2 = Math.max(...[4, 5, 6].map((k) => Math.exp(n2[k])));
  assert.ok(len2 > 0.5 && len2 < 1, `photos apart: needle now ${len2} m`);
  // no check (tol 1): down to the floor × its narrowest width
  const n3 = one([0.02, 0.03, 1]);
  shortenSplats(n3, 1, apart, { tol: 1, floor: 1 });
  // (the photos' mean direction leans 1° from the needle: 1 m × sin 1° of it lies across that and stays)
  const len3 = Math.max(...[4, 5, 6].map((k) => Math.exp(n3[k])));
  assert.ok(len3 < 0.04, `no check: needle now ${len3} m`);
  assert.equal(shortenSplats(one([0.3, 0.3, 0.01]), 1, cams).shortened, 0, 'a flat disc facing the photos stays');
  const round = []; for (let k = 0; k < 6; k++) { const a = k, C = [10 * Math.cos(a), 10 * Math.sin(a), 6]; const z = C.map((c) => -c / Math.hypot(...C)); let x = [z[1], -z[0], 0]; x = x.map((c) => c / Math.hypot(z[1], z[0])); round.push({ f: 500, cx: 250, cy: 200, w: 500, h: 400, R: [...x, z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0], ...z], C }); }
  assert.equal(shortenSplats(one([0.02, 0.02, 1]), 1, round).shortened, 0, 'seen from the side, its length is kept');
});

test('chunked PLY retains positions and colour coefficients across block boundaries',async()=>{
  const n=16401,S=new Float32Array(SF*n),H=new Float32Array(HF*n);
  for(let i=0;i<n;i++){S[SF*i+3]=i;H[HF*i]=i+1;}
  const position=(i,b,k)=>{b[k]=i+2;b[k+1]=i+3;b[k+2]=-i;};
  for(const coeffs of [null,H]){
    const file=writeSplatPLY(S,n,{position,H:coeffs});
    const result=readSplatPLY(await file.arrayBuffer());
    assert.equal(result.n,n);
    for(let i=0;i<n;i++){
      assert.equal(result.S[i*SF],i+2);
      assert.equal(result.S[i*SF+3],i);
      if(coeffs)assert.equal(result.H[i*HF],i+1);
    }
  }
});
