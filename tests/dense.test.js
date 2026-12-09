// Dense surface: a textured ground with a 3 m block on it, seen by five nadir cameras rendered by
// ray casting (10 cm pixels, 6 m baselines from 30 m: a pixel of parallax is 50 cm of height); the
// search should find the ground and the block's top to within a few centimetres.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { denseTile, levelsFor } from '../js/dense.js';

const hgt = (E, N) => (Math.abs(E - 1) < 2 && Math.abs(N + 0.5) < 2 ? 3 : 0.02 * E);
const tex = (E, N) => {
  const s = Math.sin(E * 2.1 + Math.cos(N * 1.3) * 2) * 50 + Math.sin(N * 3.7 - E * 0.9) * 40 + Math.sin(E * 7.3 + N * 5.1) * 25;
  const h = Math.sin(Math.floor(E * 4) * 12.9898 + Math.floor(N * 4) * 78.233) * 43758.5453;
  return 128 + s * 0.6 + (h - Math.floor(h) - 0.5) * 60;
};
const K = { w: 320, h: 240, f: 300, cx: 160, cy: 120, k1: 0, k2: 0, k3: 0, p1: 0, p2: 0 };
const R = [1, 0, 0, 0, -1, 0, 0, 0, -1]; // looking straight down, image x east, y south

function render(C) {
  const rgba = new Uint8ClampedArray(K.w * K.h * 4);
  for (let v = 0; v < K.h; v++) for (let u = 0; u < K.w; u++) {
    const dx = (u - K.cx) / K.f, dy = -(v - K.cy) / K.f; // world direction per metre down
    let E = 0, N = 0;
    for (let z = 4; z > -2; z -= 0.005) {
      E = C[0] + dx * (C[2] - z); N = C[1] + dy * (C[2] - z);
      if (hgt(E, N) >= z) break;
    }
    const g = tex(E, N), k = 4 * (v * K.w + u);
    rgba[k] = rgba[k + 1] = rgba[k + 2] = g; rgba[k + 3] = 255;
  }
  return rgba;
}

test('dense surface finds the ground and a block on it', () => {
  const cams = [[0, 0, 30], [-6, 0, 30], [6, 0, 30], [0, -5, 30], [0, 5, 30]];
  const views = cams.map((C, i) => ({ id: i, K, R, C, rgba: render(C), pw: K.w, ph: K.h, ox: 0, oy: 0, s: 1 }));
  const cell = 0.1, up = 6, down = 3;
  const job = { x0: -6, y0: -6, cell, w: 121, h: 121, levels: levelsFor(cell, up + down), up, down, minScore: 0.5, surface: { plane: { a: 0, b: 0, c: 0 } } };
  const r = denseTile(job, views);
  const errTop = [], errGround = [];
  let measured = 0;
  for (let j = 0; j < job.h; j++) for (let i = 0; i < job.w; i++) {
    const E = job.x0 + i * cell, N = job.y0 + j * cell, c = j * job.w + i;
    if (r.score[c]) measured++;
    if (!r.score[c]) continue;
    if (Math.abs(E - 1) < 1.6 && Math.abs(N + 0.5) < 1.6) errTop.push(Math.abs(r.z[c] - 3));
    else if (Math.abs(E - 1) > 2.6 || Math.abs(N + 0.5) > 2.6) errGround.push(Math.abs(r.z[c] - hgt(E, N)));
  }
  const med = (a) => a.sort((x, y) => x - y)[a.length >> 1];
  const p90 = (a) => a.sort((x, y) => x - y)[Math.floor(a.length * 0.9)];
  assert.ok(measured > 0.6 * job.w * job.h, `measured ${measured}`);
  assert.ok(errTop.length > 500 && med(errTop) < 0.08 && p90(errTop) < 0.25, `block top: median ${med(errTop)}, p90 ${p90(errTop)} of ${errTop.length}`);
  assert.ok(errGround.length > 2000 && med(errGround) < 0.08 && p90(errGround) < 0.25, `ground: median ${med(errGround)}, p90 ${p90(errGround)} of ${errGround.length}`);
  assert.equal(r.rgb.length, job.w * job.h * 3);
});

test('dense filtering: mild keeps at least what moderate keeps, aggressive no more', () => {
  const cams = [[0, 0, 30], [-6, 0, 30], [6, 0, 30]];
  const views = cams.map((C, i) => ({ id: i, K, R, C, rgba: render(C), pw: K.w, ph: K.h, ox: 0, oy: 0, s: 1 }));
  const cell = 0.15, up = 6, down = 3;
  const base = { x0: -5, y0: -5, cell, w: 67, h: 67, levels: levelsFor(cell, up + down), up, down, surface: { plane: { a: 0, b: 0, c: 0 } } };
  const count = (f) => denseTile({ ...base, ...f }, views).score.reduce((a, s) => a + (s > 0), 0);
  const mild = count({ minScore: 0.3, unique: 0.02, agree: 4 }), mod = count({ minScore: 0.5, unique: 0.05, agree: 2 }), agg = count({ minScore: 0.65, unique: 0.08, agree: 1.5 });
  assert.ok(mild >= mod && mod >= agg && agg > 0, `mild ${mild}, moderate ${mod}, aggressive ${agg}`);
});

test('blendSurface works with coarse cells (one cell per block)', async () => {
  const { blendSurface } = await import('../js/dense.js');
  const w = 40, h = 40, cell = 0.3, n = w * h;
  const zfine = new Float32Array(n).fill(5), rel = new Uint8Array(n), zmeas = new Float32Array(n).fill(2), ok = new Uint8Array(n);
  for (let k = 0; k < n; k += 2) ok[k] = 1;
  const out = blendSurface({ w, h, cell }, zfine, rel, zmeas, ok, zfine);
  assert.notEqual(out, zfine, 'a blended surface, not the fallback');
  assert.ok(Math.abs(out[20 * w + 20] - 2) < 0.01, `unreliable cells follow the measurements: ${out[20 * w + 20]}`);
});
