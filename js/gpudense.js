// The dense surface's height search on the GPU (WebGPU): denseLevel of dense.js, one thread per
// ground cell, the same steps in the same order (in 32-bit floats, so heights can differ from the
// CPU's by rounding). The CPU prepares each level and cleans its result (see denseSteps).

import { gpuDevice, pipeline, BufferCache, readBack, guarded } from './gpu.js';
import { MAXV, MAXC, MAXZ, HALF, UNIQUE } from './dense.js';

const VW = 32; // floats per photo record

const SEARCH = /* wgsl */ `
struct Prm {
  x0: f32, y0: f32, cell: f32, lo: f32, hi: f32, dz: f32, unique: f32, minv: f32,
  w: u32, h: u32, nv: u32, nz: u32, hsz: u32, row: u32, maxc: u32, pad1: u32,
};
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> pix: array<u32>;
@group(0) @binding(3) var<storage, read> zc: array<f32>;
@group(0) @binding(4) var<storage, read_write> outZ: array<f32>;
@group(0) @binding(5) var<storage, read_write> outS: array<f32>;

var<private> pu: f32;
var<private> pv: f32;
var<private> Jxu: array<f32, ${MAXV}>;
var<private> Jxv: array<f32, ${MAXV}>;
var<private> Jyu: array<f32, ${MAXV}>;
var<private> Jyv: array<f32, ${MAXV}>;
var<private> Eu: array<f32, ${MAXV}>;
var<private> Ev: array<f32, ${MAXV}>;
var<private> vu: array<u32, ${MAXV}>;
var<private> dist: array<f32, ${MAXV}>;
var<private> rf: array<f32, ${(2 * HALF + 1) ** 2}>;
var<private> sc: array<f32, ${MAXZ}>;

// ground point -> stored pixel of photo k (pu, pv); false when behind it or outside its lens model
fn proj(k: u32, X: f32, Y: f32, Z: f32) -> bool {
  let b = k * ${VW}u;
  let dx = X - V[b + 17u];
  let dy = Y - V[b + 18u];
  let dzz = Z - V[b + 19u];
  let zcam = V[b + 14u] * dx + V[b + 15u] * dy + V[b + 16u] * dzz;
  if (zcam <= 1e-6) { return false; }
  let x = (V[b + 8u] * dx + V[b + 9u] * dy + V[b + 10u] * dzz) / zcam;
  let y = (V[b + 11u] * dx + V[b + 12u] * dy + V[b + 13u] * dzz) / zcam;
  let r2 = x * x + y * y;
  if (r2 > V[b + 20u]) { return false; }
  let k1 = V[b + 3u];
  let k2 = V[b + 4u];
  let k3 = V[b + 5u];
  let p1 = V[b + 6u];
  let p2 = V[b + 7u];
  let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
  let xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
  let yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
  let f = V[b];
  pu = (f * xd + V[b + 1u] - V[b + 21u] + 0.5) * V[b + 23u] - 0.5;
  pv = (f * yd + V[b + 2u] - V[b + 22u] + 0.5) * V[b + 23u] - 0.5;
  return true;
}

fn seesPatch(k: u32, X: f32, Y: f32, Z: f32) -> bool {
  if (!proj(k, X, Y, Z)) { return false; }
  let b = k * ${VW}u;
  return pu - Eu[k] >= 0.0 && pv - Ev[k] >= 0.0 && pu + Eu[k] <= V[b + 24u] - 2.0 && pv + Ev[k] <= V[b + 25u] - 2.0;
}

fn px(at: u32, i: u32) -> f32 {
  let j = at + i;
  return f32((pix[j >> 2u] >> ((j & 3u) * 8u)) & 255u);
}

fn samplePx(k: u32, u: f32, v: f32) -> f32 {
  let b = k * ${VW}u;
  let pw = u32(V[b + 24u]);
  let at = bitcast<u32>(V[b + 26u]);
  let x = floor(u);
  let y = floor(v);
  let fx = u - x;
  let fy = v - y;
  let i = u32(y) * pw + u32(x);
  return (px(at, i) * (1.0 - fx) + px(at, i + 1u) * fx) * (1.0 - fy) + (px(at, i + pw) * (1.0 - fx) + px(at, i + pw + 1u) * fx) * fy;
}

@compute @workgroup_size(64)
fn search(@builtin(global_invocation_id) g: vec3<u32>) {
  let c = g.x + g.y * P.row;
  if (c >= P.w * P.h) { return; }
  let i = c % P.w;
  let j = c / P.w;
  let E = P.x0 + f32(i) * P.cell;
  let N = P.y0 + f32(j) * P.cell;
  let Zc = zc[c];
  outZ[c] = Zc;
  outS[c] = -2.0;
  let hw = i32(P.hsz);
  let hf = f32(P.hsz);
  let np = f32((2u * P.hsz + 1u) * (2u * P.hsz + 1u));
  // the photos that see the patch at the centre height, nearest (most vertical) first
  var nu = 0u;
  for (var k = 0u; k < P.nv; k++) {
    if (!proj(k, E, N, Zc)) { continue; }
    let u0 = pu;
    let v0 = pv;
    if (!proj(k, E + P.cell, N, Zc)) { continue; }
    let ju = pu - u0;
    let jv = pv - v0;
    if (!proj(k, E, N + P.cell, Zc)) { continue; }
    let ku = pu - u0;
    let kv = pv - v0;
    Jxu[k] = ju; Jxv[k] = jv; Jyu[k] = ku; Jyv[k] = kv;
    Eu[k] = hf * (abs(ju) + abs(ku)) + 1.0;
    Ev[k] = hf * (abs(jv) + abs(kv)) + 1.0;
    if (!seesPatch(k, E, N, Zc)) { continue; }
    let b = k * ${VW}u;
    let d = (V[b + 17u] - E) * (V[b + 17u] - E) + (V[b + 18u] - N) * (V[b + 18u] - N);
    var q = nu;
    nu++;
    while (q > 0u && dist[q - 1u] > d) { vu[q] = vu[q - 1u]; dist[q] = dist[q - 1u]; q--; }
    vu[q] = k;
    dist[q] = d;
  }
  if (nu < max(2u, u32(P.minv))) { return; }
  nu = min(nu, P.maxc);
  let r = vu[0];
  let kc = min(3u, nu - 1u);
  var best = -2.0;
  var bk = -1;
  for (var q = 0u; q < P.nz; q++) {
    let Z = Zc + P.lo + f32(q) * P.dz;
    sc[q] = -2.0;
    if (!seesPatch(r, E, N, Z)) { continue; }
    var s = 0.0;
    var s2 = 0.0;
    var m = 0u;
    for (var b = -hw; b <= hw; b++) {
      for (var a = -hw; a <= hw; a++) {
        let x = samplePx(r, pu + f32(a) * Jxu[r] + f32(b) * Jyu[r], pv + f32(a) * Jxv[r] + f32(b) * Jyv[r]);
        rf[m] = x; m++;
        s += x; s2 += x * x;
      }
    }
    let mean = s / np;
    let vr = s2 - s * mean;
    if (vr < np * 4.0) { continue; }
    let inv = 1.0 / sqrt(vr);
    for (var t = 0u; t < m; t++) { rf[t] = (rf[t] - mean) * inv; }
    var t1 = -2.0;
    var t2 = -2.0;
    var t3 = -2.0;
    var n = 0u;
    for (var u = 1u; u < nu; u++) {
      let k = vu[u];
      if (!seesPatch(k, E, N, Z)) { continue; }
      var ps = 0.0;
      var ps2 = 0.0;
      var pc = 0.0;
      var t = 0u;
      for (var b = -hw; b <= hw; b++) {
        for (var a = -hw; a <= hw; a++) {
          let x = samplePx(k, pu + f32(a) * Jxu[k] + f32(b) * Jyu[k], pv + f32(a) * Jxv[k] + f32(b) * Jyv[k]);
          ps += x; ps2 += x * x; pc += x * rf[t];
          t++;
        }
      }
      let pvv = ps2 - ps * ps / np;
      let nc = select(0.0, pc / sqrt(pvv), pvv > 1e-6);
      n++;
      if (nc > t1) { t3 = t2; t2 = t1; t1 = nc; } else if (nc > t2) { t3 = t2; t2 = nc; } else if (nc > t3) { t3 = nc; }
    }
    if (n == 0u) { continue; }
    let v = (t1 + select(0.0, t2, kc > 1u && n > 1u) + select(0.0, t3, kc > 2u && n > 2u)) / f32(kc);
    sc[q] = v;
    if (v > best) { best = v; bk = i32(q); }
  }
  if (bk < 0) { return; }
  var farS = -2.0;
  for (var q = 0; q < i32(P.nz); q++) {
    if (q >= bk - 2 && q <= bk + 2) { continue; }
    let v = sc[q];
    if (v > farS && (q == 0 || v >= sc[q - 1]) && (q == i32(P.nz) - 1 || v >= sc[q + 1])) { farS = v; }
  }
  var off = 0.0;
  if (bk > 0 && bk < i32(P.nz) - 1 && sc[bk - 1] > -2.0 && sc[bk + 1] > -2.0) {
    let d = sc[bk - 1] - 2.0 * best + sc[bk + 1];
    if (d < 0.0) { off = clamp(0.5 * (sc[bk - 1] - sc[bk + 1]) / d, -0.5, 0.5); }
  }
  outZ[c] = Zc + P.lo + (f32(bk) + off) * P.dz;
  outS[c] = select(best, -1.0, best - farS < P.unique);
}
`;

const caches = new WeakMap();
let queue = Promise.resolve();

/** denseLevel on the GPU (same arguments and result). Throws when the GPU can't. */
export function denseLevelGPU(g, zc, lo, hi, dz, views) {
  const run = queue.then(async () => {
    const device = await gpuDevice();
    try { return await guarded(device, () => searchLevel(device, g, zc, lo, hi, dz, views)); }
    finally { caches.get(device)?.clear(); }
  });
  queue = run.catch(() => {});
  return run;
}

async function searchLevel(device, g, zc, lo, hi, dz, views) {
  const { w, h } = g, nv = views.length, n = w * h;
  if (nv > MAXV) throw new Error('too many photos for the GPU search');
  const nz = Math.floor((hi - lo) / dz + 1e-9) + 1;
  if (nz > MAXZ) throw new Error('too many heights for the GPU search');
  // photo records and their grey pixels, packed 4 to a word
  const rec = new Float32Array(Math.max(1, nv) * VW), recU = new Uint32Array(rec.buffer);
  let bytes = 0;
  const at = views.map((v) => { const a = bytes; bytes += Math.ceil((v.pw * v.ph + 1) / 4) * 4; return a; });
  const pix = new Uint8Array(Math.max(4, bytes));
  views.forEach((v, k) => {
    const b = k * VW, K = v.K;
    rec.set([K.f, K.cx, K.cy, K.k1 || 0, K.k2 || 0, K.k3 || 0, K.p1 || 0, K.p2 || 0], b);
    rec.set(v.R, b + 8); rec.set(v.C, b + 17);
    rec[b + 20] = Math.min(3e38, v.r2); rec[b + 21] = v.ox; rec[b + 22] = v.oy; rec[b + 23] = v.s;
    rec[b + 24] = v.pw; rec[b + 25] = v.ph; recU[b + 26] = at[k];
    pix.set(v.img.subarray(0, v.pw * v.ph), at[k]);
  });
  let cache = caches.get(device);
  if (!cache) { cache = new BufferCache(device); caches.set(device, cache); }
  const STOR = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const vb = cache.get('views', rec.byteLength, STOR), pb = cache.get('pix', pix.byteLength, STOR);
  const zb = cache.get('zc', n * 4, STOR), oz = cache.get('outZ', n * 4, STOR), os = cache.get('outS', n * 4, STOR);
  const ub = cache.get('prm', 64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(vb, 0, rec);
  device.queue.writeBuffer(pb, 0, pix);
  device.queue.writeBuffer(zb, 0, zc);
  const groups = Math.ceil(n / 64), gx = Math.min(groups, 32768), gy = Math.ceil(groups / gx);
  const prm = new ArrayBuffer(64), pf = new Float32Array(prm), pu = new Uint32Array(prm);
  pf.set([g.x0, g.y0, g.cell, lo, hi, dz, g.unique ?? UNIQUE, g.minViews ?? 2]);
  pu.set([w, h, nv, nz, HALF, gx * 64, MAXC, 0], 8);
  device.queue.writeBuffer(ub, 0, prm);
  const p = pipeline(device, SEARCH, 'search');
  const bind = device.createBindGroup({
    layout: p.getBindGroupLayout(0),
    entries: [ub, vb, pb, zb, oz, os].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(p); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(gx, gy);
  pass.end();
  device.queue.submit([enc.finish()]);
  const z = new Float32Array(await readBack(device, oz, n * 4, cache, 'readZ'));
  const score = new Float32Array(await readBack(device, os, n * 4, cache, 'readS'));
  return { z, score };
}
