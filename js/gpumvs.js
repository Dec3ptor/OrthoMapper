// Full 3D's depth search on the GPU (WebGPU): the sweep of mvs.js, the same steps in the same order
// (in 32-bit floats, so scores can differ from the CPU's by rounding). A workgroup takes a 16 × 16
// tile of the reference picture: for each depth and neighbour its threads warp the tile and a
// 3-pixel border into shared memory, then each sums its own 7 × 7 window from there (where the CPU
// uses running box sums). The best depth so far per pixel is kept in a buffer between batches.

import { gpuDevice, pipeline, BufferCache, readBack, guarded } from './gpu.js';
import { HALF, TOPK } from './mvs.js';

const T = 16, A = T + 2 * HALF, NA = A * A, NREC = 24; // tile, tile with border, floats per neighbour
const BATCH = 8; // depths per dispatch (each a short piece of GPU work)

const SWEEP = /* wgsl */ `
struct Prm {
  w: u32, h: u32, nn: u32, mode: u32,
  k0: u32, k1: u32, kc: u32, n: u32,
  a: f32, b: f32, cz: f32, dmin: f32,
  dmax: f32, kf: f32, fs: f32, pad: f32,
};
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> NB: array<f32>;
@group(0) @binding(2) var<storage, read> img: array<f32>;
@group(0) @binding(3) var<storage, read> rf: array<f32>;
@group(0) @binding(4) var<storage, read_write> st: array<f32>;

var<workgroup> sI: array<f32, ${NA}>;
var<workgroup> sW: array<f32, ${NA}>;
var<workgroup> sV: array<f32, ${NA}>;

// the depth of pixel q for hypothesis k (0: none): mode 0 one inverse depth for all, 1 a level
// plane, 2 steps around a given inverse depth per pixel
fn depthAt(q: u32, k: u32) -> f32 {
  let kf = f32(k);
  if (P.mode == 0u) { return 1.0 / (P.a + kf * P.b); }
  if (P.mode == 1u) {
    let rz = rf[3u * P.n + q];
    let t = (P.a + kf * P.b - P.cz) / rz;
    if (rz < -1e-6 && t > P.dmin && t < P.dmax * 1.5) { return t; }
    return 0.0;
  }
  let v = rf[4u * P.n + q] + (kf - P.kf) * P.fs;
  if (v > 0.0) { return 1.0 / v; }
  return 0.0;
}

// neighbour j's picture at pixel q's ray at depth d: (value, 1) or (0, 0) when it doesn't see it
fn warp(j: u32, q: u32, d: f32) -> vec2f {
  if (!(d > 0.0)) { return vec2f(0.0); }
  let X = rf[P.n + q];
  let Y = rf[2u * P.n + q];
  let Z = rf[3u * P.n + q];
  let b = j * ${NREC}u;
  let zc = NB[b + 19u] + d * (NB[b + 14u] * X + NB[b + 15u] * Y + NB[b + 16u] * Z);
  if (zc <= 1e-3) { return vec2f(0.0); }
  let x = (NB[b + 17u] + d * (NB[b + 8u] * X + NB[b + 9u] * Y + NB[b + 10u] * Z)) / zc;
  let y = (NB[b + 18u] + d * (NB[b + 11u] * X + NB[b + 12u] * Y + NB[b + 13u] * Z)) / zc;
  let q2 = x * x + y * y;
  if (q2 > NB[b + 20u]) { return vec2f(0.0); }
  let rad = 1.0 + q2 * (NB[b + 3u] + q2 * (NB[b + 4u] + q2 * NB[b + 5u]));
  let p1 = NB[b + 6u];
  let p2 = NB[b + 7u];
  let u = NB[b] * (x * rad + 2.0 * p1 * x * y + p2 * (q2 + 2.0 * x * x)) + NB[b + 1u];
  let v = NB[b] * (y * rad + p1 * (q2 + 2.0 * y * y) + 2.0 * p2 * x * y) + NB[b + 2u];
  let bw = NB[b + 21u];
  let bh = NB[b + 22u];
  if (!(u >= 0.0 && v >= 0.0 && u < bw - 1.0 && v < bh - 1.0)) { return vec2f(0.0); }
  let ix = floor(u);
  let iy = floor(v);
  let fx = u - ix;
  let fy = v - iy;
  let o = bitcast<u32>(NB[b + 23u]) + u32(iy) * u32(bw) + u32(ix);
  let W = u32(bw);
  let val = (img[o] * (1.0 - fx) + img[o + 1u] * fx) * (1.0 - fy) + (img[o + W] * (1.0 - fx) + img[o + W + 1u] * fx) * fy;
  return vec2f(val, 1.0);
}

@compute @workgroup_size(${T}, ${T})
fn sweep(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3u) {
  let w = P.w;
  let h = P.h;
  let tx = wg.x * ${T}u;
  let ty = wg.y * ${T}u;
  // the tile and its border (clamped to the picture, as the CPU's box sums are), two places a thread
  var qa: array<u32, 2>;
  var has: array<bool, 2>;
  for (var s = 0u; s < 2u; s++) {
    let a = li + s * ${T * T}u;
    has[s] = a < ${NA}u;
    let ax = i32(tx) + i32(a % ${A}u) - ${HALF};
    let ay = i32(ty) + i32(a / ${A}u) - ${HALF};
    let px = u32(clamp(ax, 0, i32(w) - 1));
    let py = u32(clamp(ay, 0, i32(h) - 1));
    qa[s] = py * w + px;
    if (has[s]) { sI[a] = rf[qa[s]]; }
  }
  workgroupBarrier();
  let x = tx + lid.x;
  let y = ty + lid.y;
  let inside = x < w && y < h;
  let p = min(y, h - 1u) * w + min(x, w - 1u);
  let np = f32(${(2 * HALF + 1) ** 2});
  // the reference window's mean and 1 / (n·σ) (0: no texture)
  var si = 0.0;
  var si2 = 0.0;
  for (var dy = 0u; dy <= ${2 * HALF}u; dy++) {
    for (var dx = 0u; dx <= ${2 * HALF}u; dx++) { let v = sI[(lid.y + dy) * ${A}u + lid.x + dx]; si += v; si2 += v * v; }
  }
  let mI = si / np;
  let varI = si2 / np - mI * mI;
  var dI = 0.0;
  if (varI > 4.0) { dI = 1.0 / (np * sqrt(varI)); }
  // the best so far: best, its depth, the scores either side, the best away from it, the last
  let N = P.n;
  var best = st[p];
  var bk = st[N + p];
  var sPrev = st[2u * N + p];
  var sNext = st[3u * N + p];
  var far = st[4u * N + p];
  var last = st[5u * N + p];
  for (var k = P.k0; k < P.k1; k++) {
    var t1 = 0.0;
    var t2 = 0.0;
    var t3 = 0.0;
    let d0 = depthAt(qa[0], k);
    let d1 = depthAt(qa[1], k);
    for (var j = 0u; j < P.nn; j++) {
      let r0 = warp(j, qa[0], d0);
      sW[li] = r0.x; sV[li] = r0.y;
      if (has[1]) { let r1 = warp(j, qa[1], d1); sW[li + ${T * T}u] = r1.x; sV[li + ${T * T}u] = r1.y; }
      workgroupBarrier();
      var sw = 0.0;
      var sw2 = 0.0;
      var siw = 0.0;
      var sv = 0.0;
      for (var dy = 0u; dy <= ${2 * HALF}u; dy++) {
        for (var dx = 0u; dx <= ${2 * HALF}u; dx++) {
          let a = (lid.y + dy) * ${A}u + lid.x + dx;
          let v = sW[a];
          sw += v; sw2 += v * v; siw += sI[a] * v; sv += sV[a];
        }
      }
      workgroupBarrier();
      if (sv >= np - 0.5 && dI != 0.0) {
        let m = sw / np;
        let vv = sw2 / np - m * m;
        if (vv > 1.0) {
          let c = ((siw - np * mI * m) * dI) / sqrt(vv);
          if (c > t1) { t3 = t2; t2 = t1; t1 = c; } else if (c > t2) { t3 = t2; t2 = c; } else if (c > t3) { t3 = c; }
        }
      }
    }
    // this depth's score: the mean of the best neighbours
    var sc = -1.0;
    if (depthAt(p, k) > 0.0) {
      var tot = t1;
      if (P.kc > 1u) { tot += t2; }
      if (P.kc > 2u) { tot += t3; }
      sc = tot / f32(P.kc);
    }
    let kf = f32(k);
    if (sc > best) {
      if (bk >= 0.0 && kf - bk > 2.0 && best > far) { far = best; }
      best = sc; bk = kf; sPrev = last; sNext = -1.0;
    } else {
      if (bk == kf - 1.0) { sNext = sc; }
      if (kf - bk > 2.0 && sc > far) { far = sc; }
    }
    last = sc;
  }
  if (inside) {
    st[p] = best; st[N + p] = bk; st[2u * N + p] = sPrev; st[3u * N + p] = sNext; st[4u * N + p] = far; st[5u * N + p] = last;
  }
}
`;

const caches = new WeakMap();
let queue = Promise.resolve();

/**
 * The sweep of mvs.js on the GPU: L (a level: I, w, h, rays, nbs, C), nh hypotheses described by
 * H ({ mode: 0, a, b } | { mode: 1, a: z0, b: dz, cz, dmin, dmax } | { mode: 2, base, kf, fs }),
 * onStep(done, nh). Returns { best, bk, sPrev, sNext, far } as the CPU's. Throws when the GPU can't.
 */
export function sweepGPU(L, nh, H, onStep) {
  const run = queue.then(async () => {
    const device = await gpuDevice();
    try { return await guarded(device, () => sweepOn(device, L, nh, H, onStep)); }
    finally { caches.get(device)?.clear(); }
  });
  queue = run.catch(() => {});
  return run;
}

async function sweepOn(device, L, nh, H, onStep) {
  const { w, h, I, rays, nbs, C } = L, N = w * h, nn = nbs.length;
  // neighbour records: lens, rotation, the reference's centre in its frame, limits, picture offset
  const rec = new Float32Array(Math.max(1, nn) * NREC), recU = new Uint32Array(rec.buffer);
  let off = 0;
  nbs.forEach((B, j) => {
    const b = j * NREC, K = B.K, R = B.R, dx = C[0] - B.C[0], dy = C[1] - B.C[1], dz = C[2] - B.C[2];
    rec.set([K.f, K.cx, K.cy, K.k1 || 0, K.k2 || 0, K.k3 || 0, K.p1 || 0, K.p2 || 0], b);
    rec.set(R, b + 8);
    rec[b + 17] = R[0] * dx + R[1] * dy + R[2] * dz; rec[b + 18] = R[3] * dx + R[4] * dy + R[5] * dz; rec[b + 19] = R[6] * dx + R[7] * dy + R[8] * dz;
    rec[b + 20] = Math.min(3e38, B.r2); rec[b + 21] = B.w; rec[b + 22] = B.h; recU[b + 23] = off;
    off += B.w * B.h;
  });
  const pix = new Float32Array(Math.max(4, off));
  nbs.forEach((B, j) => pix.set(B.img.subarray(0, B.w * B.h), recU[j * NREC + 23]));
  // the reference: picture, rays, and for mode 2 the inverse depths to step around
  const rf = new Float32Array(5 * N);
  rf.set(I.subarray(0, N), 0); rf.set(rays.rx, N); rf.set(rays.ry, 2 * N); rf.set(rays.rz, 3 * N);
  if (H.mode === 2) rf.set(H.base.subarray(0, N), 4 * N);
  const state = new Float32Array(6 * N);
  state.fill(-1, 0, N); state.fill(-1, N, 2 * N); state.fill(-1, 4 * N, 6 * N);
  let cache = caches.get(device);
  if (!cache) { cache = new BufferCache(device); caches.set(device, cache); }
  const STOR = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const nb = cache.get('nbs', rec.byteLength, STOR), ib = cache.get('img', pix.byteLength, STOR), rb = cache.get('ref', rf.byteLength, STOR), sb = cache.get('state', state.byteLength, STOR);
  const ub = cache.get('prm', 64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(nb, 0, rec); device.queue.writeBuffer(ib, 0, pix); device.queue.writeBuffer(rb, 0, rf); device.queue.writeBuffer(sb, 0, state);
  const p = pipeline(device, SWEEP, 'sweep');
  const bind = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [ub, nb, ib, rb, sb].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const prm = new ArrayBuffer(64), pu = new Uint32Array(prm), pf = new Float32Array(prm);
  const kc = Math.min(TOPK, nn);
  for (let k0 = 0; k0 < nh; k0 += BATCH) {
    const k1 = Math.min(nh, k0 + BATCH);
    pu.set([w, h, nn, H.mode, k0, k1, kc, N]);
    pf.set([H.a ?? 0, H.b ?? 0, H.cz ?? 0, H.dmin ?? 0, H.dmax ?? 0, H.kf ?? 0, H.fs ?? 0, 0], 8);
    device.queue.writeBuffer(ub, 0, prm);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(p); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(w / T), Math.ceil(h / T));
    pass.end();
    device.queue.submit([enc.finish()]);
    // (a step at a time: progress, and no single long piece of GPU work)
    await device.queue.onSubmittedWorkDone();
    if (onStep) for (let k = k0; k < k1; k++) onStep(k + 1, nh);
  }
  const out = new Float32Array(await readBack(device, sb, 5 * N * 4, cache, 'read'));
  const bk = new Int32Array(N);
  for (let q = 0; q < N; q++) bk[q] = out[N + q];
  return { best: out.subarray(0, N), bk, sPrev: out.subarray(2 * N, 3 * N), sNext: out.subarray(3 * N, 4 * N), far: out.subarray(4 * N, 5 * N) };
}
