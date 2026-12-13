// Phone scans (js/scan.js): the scanner's files read, its camera axes found from the depth maps,
// steady frames chosen, and the LiDAR points on the scene.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { deflateSync } from 'node:zlib';
import { parseOdometry, parseCameraMatrix, quatToMat, poseToCam, chooseFrames, decodePNG, decodeNpy, depthMetres, chooseAxes, lidarCloud, depthAgreement } from '../js/scan.js';
import { quatFromRot } from '../js/splat.js';

const T = (A) => [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
const mul = (A, B) => { const o = new Array(9).fill(0); for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) o[3 * i + k] += A[3 * i + j] * B[3 * j + k]; return o; };

/** An app camera at C looking at `at` (z up), as the scanner's row would have it under `axes`. */
function camAt(C, at) {
  const f = [at[0] - C[0], at[1] - C[1], at[2] - C[2]], L = Math.hypot(...f);
  const z = f.map((v) => v / L), x0 = [z[1], -z[0], 0], Lx = Math.hypot(...x0), x = x0.map((v) => v / Lx);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return { R: [...x, ...y, ...z], C };
}
function rowOf(cam, axes, t, frame) {
  const c2w = T(cam.R), Mw = [1, 0, 0, 0, 0, -1, 0, 1, 0]; // ours → ARKit is Mwᵀ… (x, y, z)ours = Mw (x, y, z)ar
  let M = mul(T(Mw), c2w);
  if (axes === 'gl') M = mul(M, [1, 0, 0, 0, -1, 0, 0, 0, -1]);
  const [w, x, y, z] = quatFromRot(M);
  return { t, frame, p: [cam.C[0], cam.C[2], -cam.C[1]], q: [x, y, z, w], fx: NaN, fy: NaN, cx: NaN, cy: NaN };
}
/** A depth map of a box room (walls at x = ±2, y = ±2.5, floor z = 0, ceiling 2.6) from cam. */
function depthOf(cam, K, w, h) {
  const d = new Float32Array(w * h), Rt = T(cam.R);
  for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
    const rc = [(u - K.cx) / K.f, (v - K.cy) / K.f, 1], r = [0, 1, 2].map((i) => Rt[3 * i] * rc[0] + Rt[3 * i + 1] * rc[1] + Rt[3 * i + 2] * rc[2]);
    let best = Infinity;
    for (const [ax, lo, hi] of [[0, -2, 2], [1, -2.5, 2.5], [2, 0, 2.6]]) for (const pl of [lo, hi]) {
      const s = (pl - cam.C[ax]) / r[ax];
      if (s > 0 && s < best) best = s;
    }
    d[v * w + u] = best; // (z depth: the ray has z = 1 in the camera)
  }
  return d;
}

test('odometry and camera matrix read; poses turned into the app\'s world either way round', () => {
  const od = parseOdometry('timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy\n10.5, 000001, 1, 2, 3, 0, 0, 0, 1, 1400, 1401, 959.5, 719.5\n10.2, 000000, 0, 0, 0, 0, 0, 0, 1,,,,\n');
  assert.equal(od.length, 2);
  assert.equal(od[0].frame, 0); assert.equal(od[1].fx, 1400); assert.ok(Number.isNaN(od[0].fx));
  assert.deepEqual(parseCameraMatrix('1400.1,0,959.5\n0,1400.1,719.5\n0,0,1\n'), { fx: 1400.1, fy: 1400.1, cx: 959.5, cy: 719.5 });
  // identity pose: ARKit's camera looks along −z (gl) — with z → −y here, it looks north (+y); 'cv'
  // reads the same pose as looking down ARKit's +z, i.e. south
  const gl = poseToCam(od[0], 'gl'), cv = poseToCam(od[0], 'cv');
  assert.deepEqual(gl.R.slice(6).map((v) => Math.round(v) + 0), [0, 1, 0]);
  assert.deepEqual(cv.R.slice(6).map((v) => Math.round(v) + 0), [0, -1, 0]);
  // gl: the camera's y (down) is the world's −z
  assert.deepEqual(gl.R.slice(3, 6).map((v) => Math.round(v) + 0), [0, 0, -1]);
  assert.deepEqual(poseToCam(od[1]).C, [1, -3, 2]);
  // a turn of 90° about ARKit's y (up) is one about our z
  const q = [0, Math.sin(Math.PI / 4), 0, Math.cos(Math.PI / 4)], M = quatToMat(q);
  assert.ok(Math.abs(M[2] - 1) < 1e-12 && Math.abs(M[6] + 1) < 1e-12);
});

test('PNG (16 and 8 bit, all filters) and .npy depth maps decode', async () => {
  const w = 7, h = 5, vals = Array.from({ length: w * h }, (_, i) => (i * 977) % 65536);
  const png = (bits, filt) => {
    const bpp = bits / 8, stride = w * bpp, raw = new Uint8Array(h * (stride + 1)), img = new Uint8Array(h * stride);
    for (let i = 0; i < w * h; i++) { if (bits === 16) { img[2 * i] = vals[i] >> 8; img[2 * i + 1] = vals[i] & 255; } else img[i] = vals[i] & 255; }
    for (let y = 0; y < h; y++) {
      const ft = filt(y); raw[y * (stride + 1)] = ft;
      for (let x = 0; x < stride; x++) {
        const o = y * stride, a = x >= bpp ? img[o + x - bpp] : 0, b = y ? img[o - stride + x] : 0, c = x >= bpp && y ? img[o - stride + x - bpp] : 0;
        const pp = a + b - c, pa = Math.abs(pp - a), pb = Math.abs(pp - b), pc = Math.abs(pp - c);
        const pred = [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][ft];
        raw[y * (stride + 1) + 1 + x] = (img[o + x] - pred) & 255;
      }
    }
    const chunk = (kind, data) => { const b = Buffer.alloc(12 + data.length); b.writeUInt32BE(data.length, 0); b.write(kind, 4, 'ascii'); Buffer.from(data).copy(b, 8); return b; };
    const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = bits; ihdr[9] = 0;
    const z = deflateSync(raw), half = z.length >> 1;
    return new Uint8Array(Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr), chunk('IDAT', z.subarray(0, half)), chunk('IDAT', z.subarray(half)), chunk('IEND', Buffer.alloc(0))]));
  };
  const m16 = await decodePNG(png(16, (y) => y % 5));
  assert.equal(m16.w, w); assert.equal(m16.h, h);
  assert.deepEqual([...m16.data], vals);
  assert.ok(Math.abs(depthMetres(m16)[3] - vals[3] / 1000) < 1e-6);
  const m8 = await decodePNG(png(8, (y) => (y + 2) % 5));
  assert.deepEqual([...m8.data], vals.map((v) => v & 255));
  // .npy (version 1, uint16, 2 × 3)
  const head = "{'descr': '<u2', 'fortran_order': False, 'shape': (2, 3), }";
  const pad = 64 - ((10 + head.length + 1) % 64), hs = head + ' '.repeat(pad) + '\n';
  const npy = Buffer.concat([Buffer.from([0x93]), Buffer.from('NUMPY'), Buffer.from([1, 0]), Buffer.from([hs.length & 255, hs.length >> 8]), Buffer.from(hs), Buffer.from(new Uint16Array([1, 2, 3, 4, 5, 1500]).buffer)]);
  const a = decodeNpy(new Uint8Array(npy));
  assert.equal(a.w, 3); assert.equal(a.h, 2); assert.deepEqual([...a.data], [1, 2, 3, 4, 5, 1500]);
});

test('steady frames chosen evenly along the way; camera axes found from the depth maps; LiDAR points on the walls', () => {
  // a walk round the room's middle, looking out at the walls, 60 frames a second for 8 s, with a
  // jerk (fast turn back and forth) every second
  const N = 480, times = [], cams = [];
  for (let k = 0; k < N; k++) {
    const t = k / 60, jerk = 0.08 * Math.sin(2 * Math.PI * 7 * t) * Math.exp(-(((t % 1) - 0.5) ** 2) / 0.005);
    const a = (t / 8) * Math.PI * 1.5 + jerk, C = [0.6 * Math.cos(a), 0.6 * Math.sin(a), 1.4];
    times.push(t); cams.push(camAt(C, [3 * Math.cos(a + 0.3), 3 * Math.sin(a + 0.3), 1.1]));
  }
  const sel = chooseFrames(cams, times, 24);
  assert.ok(sel.idx.length >= 22 && sel.idx.length <= 24, `${sel.idx.length} frames`);
  for (let i = 1; i < sel.idx.length; i++) assert.ok(sel.idx[i] > sel.idx[i - 1]);
  assert.ok(sel.idx[0] >= 18, 'the first 0.3 s left out');
  // the frames chosen are away from the jerks (each at the middle of a second)
  const jerky = sel.idx.filter((k) => Math.abs(((k / 60) % 1) - 0.5) < 0.08).length;
  assert.ok(jerky <= 3, `${jerky} frames in a jerk`);
  assert.ok(sel.turned > 4.5 && sel.moved > 2.5);

  // depth maps (64 × 48) of the chosen frames, saved under either axes; found again
  const w = 64, h = 48, K = { f: 52, cx: 31.5, cy: 23.5 };
  for (const axes of ['cv', 'gl']) {
    const frames = sel.idx.map((k) => ({ row: rowOf(cams[k], axes, times[k], k), K, depth: depthOf(cams[k], K, w, h), conf: null, w, h }));
    const back = poseToCam(frames[3].row, axes);
    for (let i = 0; i < 9; i++) assert.ok(Math.abs(back.R[i] - cams[sel.idx[3]].R[i]) < 1e-9);
    const r = chooseAxes(frames);
    assert.equal(r.axes, axes);
    assert.ok(r.agree[axes] > 0.95 && r.agree[axes === 'cv' ? 'gl' : 'cv'] < 0.3, JSON.stringify(r));
    if (axes === 'cv') {
      const F = frames.map((f) => ({ ...f, ...poseToCam(f.row, 'cv'), rgba: null }));
      const cloud = lidarCloud(F, { voxel: 0.05 });
      assert.ok(cloud.n > 1000, `${cloud.n} points`);
      // every point on a wall, the floor or the ceiling, facing into the room
      let off = 0, facing = 0;
      for (let i = 0; i < cloud.n; i++) {
        const x = cloud.xyz[3 * i], y = cloud.xyz[3 * i + 1], z = cloud.xyz[3 * i + 2];
        const dist = Math.min(Math.abs(Math.abs(x) - 2), Math.abs(Math.abs(y) - 2.5), Math.abs(z), Math.abs(z - 2.6));
        if (dist > 0.03) off++;
        const n = [cloud.nrm[3 * i], cloud.nrm[3 * i + 1], cloud.nrm[3 * i + 2]].map((v) => v / 127);
        if (n[0] * -x + n[1] * -y + n[2] * (1.3 - z) > 0) facing++;
      }
      assert.ok(off / cloud.n < 0.01, `${off} of ${cloud.n} off the walls`);
      assert.ok(facing / cloud.n > 0.98);
      assert.ok(Math.abs(cloud.spacing - 0.05) < 1e-12);
      // a pose 30 cm off (forward: a plane's depth along a wall would not change) agrees less
      const fw = F[5].R.slice(6), A = F[2], B = { ...F[5], C: F[5].C.map((c, i) => c + 0.3 * fw[i]) }, good = depthAgreement(A, F[5]).agree, bad = depthAgreement(A, B).agree;
      assert.ok(good > 0.97 && bad < good - 0.2, `${good} ${bad}`);
    }
  }
});
