// Training Gaussian splats on the GPU (WebGPU): splat.js's drawing and its gradients, step by step on
// one photo at a time, then Adam. Each step:
//   project  each splat as the photo's camera sees it (centre, 2D shape, tiles it touches); a
//            running count hands each its place in the list of (tile, splat) entries
//   (the count comes back: the list's length)
//   emit     the entries' keys (tile, then depth) and splats; sort them (bitonic, in 512-entry
//            chunks in shared memory, longer strides in passes); where each tile's run starts and ends
//   forward  a workgroup per 16 × 16 tile: its splats in batches of 256 through shared memory, each
//            pixel taking them nearest first; then the L1 loss's gradient against the photo (where
//            its mask says the scene is)
//   backward the same tiles, the batches back to front: each pixel's share of each splat's 2D
//            gradients, summed for the batch in shared memory (fixed point) and added to the splat's
//            (a compare-and-swap loop, once per batch)
//   update   each splat seen: the 2D gradients through the projection (as splat.js
//            projectBackward), then Adam; and the 2D gradient's size, for growing
// Growing and pruning happen in JavaScript (splat.js densify) every so many steps.

import { gpuDevice, gpuLoss, pipelineChecked, readBack, guarded } from './gpu.js';
import { SF, densify, logit, learningRates } from './splat.js';

const TILE = 16, CHUNK = 512, QPAIRS = 64;

const PRELUDE = /* wgsl */ `
struct U {
  r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, // the camera's rotation (world → camera) by rows; w: f, cx, cy
  c: vec4<f32>,   // its centre; w: the background's grey
  dim: vec4<u32>, // picture w, h, tiles across, down
  cnt: vec4<u32>, // splats, entries, sort length, the photo's offset
  lr0: vec4<f32>, // learning rates: centre, opacity, size, turn
  lr1: vec4<f32>, // colour, 1 − β1^t, 1 − β2^t, mode (0 train, 1 keep the gradients)
};
const NEAR = 0.2;
const LOWPASS = 0.3;
const ALPHA_MIN = 0.00392156862745098;
const ALPHA_MAX = 0.99;
const T_MIN = 0.0001;

struct Cov { q0: vec3<f32>, q1: vec3<f32>, q2: vec3<f32>, e: vec3<f32>, m0: vec3<f32>, m1: vec3<f32>, m2: vec3<f32> };
// M = Rq diag(exp s) by rows; Σ = M Mᵀ
fn cov3(s: vec4<f32>, q4: vec4<f32>) -> Cov {
  var c: Cov;
  var L = length(q4);
  if (L == 0.0) { L = 1.0; }
  let q = q4 / L;
  let w = q.x; let x = q.y; let y = q.z; let z = q.w;
  c.q0 = vec3<f32>(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y));
  c.q1 = vec3<f32>(2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x));
  c.q2 = vec3<f32>(2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y));
  c.e = exp(s.xyz);
  c.m0 = c.q0 * c.e; c.m1 = c.q1 * c.e; c.m2 = c.q2 * c.e;
  return c;
}
// Mᵀ v
fn mt(c: Cov, v: vec3<f32>) -> vec3<f32> { return c.m0 * v.x + c.m1 * v.y + c.m2 * v.z; }
// M w
fn mm(c: Cov, w: vec3<f32>) -> vec3<f32> { return vec3<f32>(dot(c.m0, w), dot(c.m1, w), dot(c.m2, w)); }

fn depthKey(z: f32) -> u32 {
  let t = (log(max(z, NEAR)) - log(NEAR)) / (log(20000.0) - log(NEAR));
  return u32(clamp(floor(t * 262143.0), 0.0, 262143.0));
}
// not infinite or NaN (by the bits: a compiler may assume a float never is, and drop x != x)
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
`;

const PROJECT = PRELUDE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> S: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> PJ: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> TL: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> CNT: array<atomic<u32>>;

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= u.cnt.x) { return; }
  PJ[3u * i + 1u] = vec4<f32>(0.0);
  TL[i] = vec4<u32>(0u);
  let p = S[4u * i];
  let R0 = u.r0.xyz; let R1 = u.r1.xyz; let R2 = u.r2.xyz;
  let f = u.r0.w; let cx = u.r1.w; let cy = u.r2.w;
  let d = p.xyz - u.c.xyz;
  let X = dot(R0, d); let Y = dot(R1, d); let Z = dot(R2, d);
  if (Z < NEAR) { return; }
  let c = cov3(S[4u * i + 1u], S[4u * i + 2u]);
  let W = f32(u.dim.x); let H = f32(u.dim.y);
  let limx = 1.3 * (W / 2.0 / f); let limy = 1.3 * (H / 2.0 / f);
  let xz = clamp(X / Z, -limx, limx); let yz = clamp(Y / Z, -limy, limy);
  let T0 = (f / Z) * R0 - (f * xz / Z) * R2;
  let T1 = (f / Z) * R1 - (f * yz / Z) * R2;
  let P0 = mt(c, T0); let P1 = mt(c, T1);
  let a = dot(P0, P0) + LOWPASS; let b = dot(P0, P1); let cc = dot(P1, P1) + LOWPASS;
  let det = a * cc - b * b;
  if (!(det > 0.0)) { return; }
  let mid = 0.5 * (a + cc);
  let lam = mid + sqrt(max(0.1, mid * mid - det));
  let r = ceil(3.0 * sqrt(lam));
  let uu = f * (X / Z) + cx; let vv = f * (Y / Z) + cy;
  if (!(finite(uu) && finite(vv) && finite(r) && finite(det) && finite(a) && finite(cc) && finite(p.w))) { return; }
  let tx = f32(u.dim.z); let ty = f32(u.dim.w);
  let x0 = clamp(floor((uu - r) / 16.0), 0.0, tx); let x1 = clamp(floor((uu + r) / 16.0) + 1.0, 0.0, tx);
  let y0 = clamp(floor((vv - r) / 16.0), 0.0, ty); let y1 = clamp(floor((vv + r) / 16.0) + 1.0, 0.0, ty);
  if (x1 <= x0 || y1 <= y0) { return; }
  let n = u32((x1 - x0) * (y1 - y0));
  let col = S[4u * i + 3u];
  PJ[3u * i] = vec4<f32>(uu, vv, cc / det, -b / det);
  PJ[3u * i + 1u] = vec4<f32>(a / det, 1.0 / (1.0 + exp(-p.w)), Z, r);
  PJ[3u * i + 2u] = vec4<f32>(col.xyz, 0.0);
  let off = atomicAdd(&CNT[0], n);
  TL[i] = vec4<u32>(off, n, u32(x0) | (u32(y0) << 16u), u32(x1) | (u32(y1) << 16u));
}
`;

/**
 * The sort key: a tile's number in the high bits, the splat's depth (log, nearest first) in the low
 * `shift` bits: 18 bits of depth for up to 16,383 tiles a photo; bigger photos give up depth bits
 * for tile bits (keyShift).
 */
export const keyShift = (tiles) => 32 - Math.max(14, Math.ceil(Math.log2(tiles + 1)));
const emitCode = (shift = 18) => /* wgsl */ `
struct U { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, c: vec4<f32>, dim: vec4<u32>, cnt: vec4<u32>, lr0: vec4<f32>, lr1: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> PJ: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> TL: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> K: array<u32>;
@group(0) @binding(4) var<storage, read_write> V: array<u32>;
const NEAR = 0.2;
fn depthKey(z: f32) -> u32 {
  let t = (log(max(z, NEAR)) - log(NEAR)) / (log(20000.0) - log(NEAR));
  return u32(clamp(floor(t * 262143.0), 0.0, 262143.0));
}
@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= u.cnt.x) { return; }
  let t = TL[i];
  if (t.y == 0u) { return; }
  let dk = depthKey(PJ[3u * i + 1u].z);
  let x0 = t.z & 0xffffu; let y0 = t.z >> 16u; let x1 = t.w & 0xffffu; let y1 = t.w >> 16u;
  var o = t.x; let end = t.x + t.y;
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      if (o >= end) { return; } // (never past its own share)
      K[o] = ((y * u.dim.z + x) << ${shift}u) | (dk >> ${18 - shift}u);
      V[o] = i;
      o++;
    }
  }
}
// the sort's padding (past the entries: last)
@compute @workgroup_size(256)
fn pad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = u.cnt.y + gid.x + gid.y * 65535u * 256u;
  if (i < u.cnt.z) { K[i] = 0xffffffffu; }
}
`;

const SORT = /* wgsl */ `
@group(0) @binding(0) var<uniform> sp: vec4<u32>; // k, j, length
@group(0) @binding(1) var<storage, read_write> K: array<u32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;
var<workgroup> lk: array<u32, ${CHUNK}>;
var<workgroup> lv: array<u32, ${CHUNK}>;

fn cmpSwap(i: u32, l: u32, asc: bool) {
  let a = lk[i]; let b = lk[l];
  if (a != b && (a > b) == asc) { lk[i] = b; lk[l] = a; let t = lv[i]; lv[i] = lv[l]; lv[l] = t; }
}
// each 512-entry chunk sorted (k up to 512), up or down as the network has it
@compute @workgroup_size(256)
fn sortLocal(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let base = (wg.x + wg.y * 65535u) * ${CHUNK}u;
  lk[li] = K[base + li]; lk[li + 256u] = K[base + li + 256u];
  lv[li] = V[base + li]; lv[li + 256u] = V[base + li + 256u];
  workgroupBarrier();
  for (var k = 2u; k <= ${CHUNK}u; k = k << 1u) {
    for (var j = k >> 1u; j > 0u; j = j >> 1u) {
      let i = 2u * j * (li / j) + (li % j);
      cmpSwap(i, i + j, ((base + i) & k) == 0u);
      workgroupBarrier();
    }
  }
  K[base + li] = lk[li]; K[base + li + 256u] = lk[li + 256u];
  V[base + li] = lv[li]; V[base + li + 256u] = lv[li + 256u];
}
// one long stride j of step k: a pair per thread
@compute @workgroup_size(256)
fn sortStep(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x + gid.y * 65535u * 256u;
  if (p >= sp.z / 2u) { return; }
  let k = sp.x; let j = sp.y;
  let i = 2u * j * (p / j) + (p % j); let l = i + j;
  let a = K[i]; let b = K[l];
  if (a != b && (a > b) == ((i & k) == 0u)) { K[i] = b; K[l] = a; let t = V[i]; V[i] = V[l]; V[l] = t; }
}
// the strides under 512 of step k, in shared memory
@compute @workgroup_size(256)
fn sortMerge(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let base = (wg.x + wg.y * 65535u) * ${CHUNK}u;
  let k = sp.x;
  lk[li] = K[base + li]; lk[li + 256u] = K[base + li + 256u];
  lv[li] = V[base + li]; lv[li + 256u] = V[base + li + 256u];
  workgroupBarrier();
  for (var j = ${CHUNK / 2}u; j > 0u; j = j >> 1u) {
    let i = 2u * j * (li / j) + (li % j);
    cmpSwap(i, i + j, ((base + i) & k) == 0u);
    workgroupBarrier();
  }
  K[base + li] = lk[li]; K[base + li + 256u] = lk[li + 256u];
  V[base + li] = lv[li]; V[base + li + 256u] = lv[li + 256u];
}
`;

const rangesCode = (shift = 18) => /* wgsl */ `
struct U { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, c: vec4<f32>, dim: vec4<u32>, cnt: vec4<u32>, lr0: vec4<f32>, lr1: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> K: array<u32>;
// (a tile's start and end as two words: one thread writes the start, another the end, and a write to
// half of a vec2 can store the whole of it, so that one would undo the other, as on an iPhone)
@group(0) @binding(2) var<storage, read_write> RG: array<u32>;
@compute @workgroup_size(256)
fn ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  let n = u.cnt.y;
  if (i >= n) { return; }
  let t = K[i] >> ${shift}u;
  if (i == 0u || (K[i - 1u] >> ${shift}u) != t) { RG[2u * t] = i; }
  if (i == n - 1u || (K[i + 1u] >> ${shift}u) != t) { RG[2u * t + 1u] = i + 1u; }
}
`;

// the tile programs' common part: bindings, the batch in shared memory (N splats), and adding to
// the splats' 2D gradients. Those are sums in 64-bit fixed point (SC per unit), each a low and a high
// word: two plain atomic adds, the second carrying when the first wraps round (a float
// compare-and-swap loop is the usual way, but Safari's Metal compiler refused it)
const rasterBase = PRELUDE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> PJ: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> V: array<u32>;
@group(0) @binding(3) var<storage, read> RG: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> IMG: array<u32>;
@group(0) @binding(5) var<storage, read_write> PX: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> CNT: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> G: array<atomic<u32>>;

const BB = 128u; // the backward pass's batch
const SC = 32768.0; // fixed point for the sums

// a tile's entries, start ≤ end ≤ all (a sort gone wrong cannot send a tile round 4 billion times)
fn tileRange(tile: u32) -> vec2<u32> {
  let r = RG[tile]; let n = u.cnt.y;
  let a = min(r.x, n);
  return vec2<u32>(a, clamp(r.y, a, n));
}
// a photo's pixel: RGBA8 as four numbers 0–1
fn rgba(x: u32) -> vec4<f32> {
  return vec4<f32>(f32(x & 255u), f32((x >> 8u) & 255u), f32((x >> 16u) & 255u), f32(x >> 24u)) / 255.0;
}

// G[i], G[i + 1] (low, high word) += hi·2³² + lo
fn add64(i: u32, lo: u32, hi: u32) {
  let old = atomicAdd(&G[i], lo);
  let sum = old + lo;
  var h = hi;
  if (sum < old) { h = h + 1u; }
  if (h != 0u) { atomicAdd(&G[i + 1u], h); }
}
fn addI(i: u32, v: i32) {
  if (v == 0) { return; }
  var hi = 0u;
  if (v < 0) { hi = 0xffffffffu; }
  add64(i, bitcast<u32>(v), hi);
}
// x: in fixed-point units already
fn addX(i: u32, x: f32) {
  if (abs(x) < 2147483000.0) { addI(i, i32(round(x))); return; }
  let hi = floor(x / 4294967296.0);
  add64(i, u32(clamp(x - hi * 4294967296.0, 0.0, 4294967295.0)), bitcast<u32>(i32(hi)));
}
`;
// the batch in shared memory (N splats)
const rasterHead = (N) => rasterBase + /* wgsl */ `
var<workgroup> sA: array<vec4<f32>, ${N}>; // u, v, A, B
var<workgroup> sB: array<vec4<f32>, ${N}>; // Cc, opacity, red, green
var<workgroup> sb: array<f32, ${N}>;       // blue
var<workgroup> sE: array<u32, ${N}>;

fn load(e: u32, end: u32, li: u32) {
  if (e < end) {
    let s = V[e];
    let b = PJ[3u * s + 1u]; let c = PJ[3u * s + 2u];
    sE[li] = s; sA[li] = PJ[3u * s]; sB[li] = vec4<f32>(b.x, b.y, c.x, c.y); sb[li] = c.z;
  }
}
`;

// the forward pass's end (both kinds): the pixel's colour, the loss against the photo
const FORWARD_END = /* wgsl */ `
  if (!inside) { return; }
  let q = py * u.dim.x + px;
  let out = col + vec3<f32>(T * u.c.w);
  // the loss against the photo (its alpha: the mask)
  let ph = rgba(IMG[u.cnt.w + q]);
  var g = vec3<f32>(0.0);
  if (ph.w > 0.5) {
    let dd = out - ph.xyz;
    g = sign(dd);
    atomicAdd(&CNT[1], u32(round((abs(dd.x) + abs(dd.y) + abs(dd.z)) * 64.0)));
    atomicAdd(&CNT[2], 1u);
  }
  PX[2u * q] = vec4<f32>(T, f32(last), 0.0, 0.0);
  PX[2u * q + 1u] = vec4<f32>(g, 0.0);
  if (u.lr1.w > 1.5) { PX[2u * q] = vec4<f32>(out, T); }
`;

const FORWARD = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn forward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let tile = wg.y * u.dim.z + wg.x;
  // (read-only storage at the tile's index: the same for the whole workgroup)
  let r = tileRange(tile);
  let px = wg.x * 16u + l.x; let py = wg.y * 16u + l.y;
  let inside = px < u.dim.x && py < u.dim.y;
  let pf = vec2<f32>(f32(px), f32(py));
  var T = 1.0; var col = vec3<f32>(0.0); var last = 0u; var done = !inside;
  let nb = (r.y - r.x + 255u) / 256u;
  for (var b = 0u; b < nb; b++) {
    workgroupBarrier();
    load(r.x + b * 256u + li, r.y, li);
    workgroupBarrier();
    let m = min(256u, r.y - r.x - b * 256u);
    for (var j = 0u; j < m; j++) {
      if (done) { continue; }
      let A = sA[j]; let d = A.xy - pf;
      let power = -0.5 * (A.z * d.x * d.x + sB[j].x * d.y * d.y) - A.w * d.x * d.y;
      if (power > 0.0) { continue; }
      let al = min(ALPHA_MAX, sB[j].y * exp(power));
      if (al < ALPHA_MIN) { continue; }
      let Tn = T * (1.0 - al);
      if (Tn < T_MIN) { done = true; continue; }
      col += vec3<f32>(sB[j].z, sB[j].w, sb[j]) * (al * T);
      T = Tn;
      last = b * 256u + j + 1u;
    }
  }
${FORWARD_END}
}
`;

// the backward pass's start for each pixel: its transmittance at the end, its last splat, the loss's
// gradient there, and what lies behind (the background)
const BACK_START = /* wgsl */ `
  let tile = wg.y * u.dim.z + wg.x;
  let r = tileRange(tile);
  let px = wg.x * 16u + l.x; let py = wg.y * 16u + l.y;
  let inside = px < u.dim.x && py < u.dim.y;
  let pf = vec2<f32>(f32(px), f32(py));
  var T = 1.0; var last = 0u; var g = vec3<f32>(0.0);
  if (inside) {
    let q = py * u.dim.x + px;
    let a = PX[2u * q];
    T = a.x; last = u32(a.y); g = PX[2u * q + 1u].xyz;
  }
  var behind = vec3<f32>(T * u.c.w);
  let nb = (r.y - r.x + BB - 1u) / BB;
`;

// backward, first choice: each batch's sums in shared memory with atomic adds (fixed point)
const BACKWARD_ATOMIC = /* wgsl */ `
var<workgroup> acc: array<atomic<i32>, 1152>; // 9 per splat of its batch
@compute @workgroup_size(16, 16)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
${BACK_START}
  for (var bi = 0u; bi < nb; bi++) {
    let b = nb - 1u - bi;
    workgroupBarrier();
    if (li < BB) {
      load(r.x + b * BB + li, r.y, li);
      for (var k = 0u; k < 9u; k++) { atomicStore(&acc[9u * li + k], 0); }
    }
    workgroupBarrier();
    let m = min(BB, r.y - r.x - b * BB);
    for (var jj = 0u; jj < m; jj++) {
      let j = m - 1u - jj;
      if (b * BB + j >= last) { continue; }
      let A = sA[j]; let d = A.xy - pf; let Cc = sB[j].x; let a0 = sB[j].y;
      let power = -0.5 * (A.z * d.x * d.x + Cc * d.y * d.y) - A.w * d.x * d.y;
      if (power > 0.0) { continue; }
      let G0 = exp(power); let raw = a0 * G0; let al = min(ALPHA_MAX, raw);
      if (al < ALPHA_MIN) { continue; }
      let Tb = T / (1.0 - al);
      let c = vec3<f32>(sB[j].z, sB[j].w, sb[j]);
      let dAl = dot(g, c * Tb - behind / (1.0 - al));
      let dc = g * (al * Tb);
      behind += c * (al * Tb);
      T = Tb;
      atomicAdd(&acc[9u * j + 6u], i32(round(dc.x * SC)));
      atomicAdd(&acc[9u * j + 7u], i32(round(dc.y * SC)));
      atomicAdd(&acc[9u * j + 8u], i32(round(dc.z * SC)));
      if (raw > ALPHA_MAX) { continue; }
      let dP = dAl * a0 * G0;
      atomicAdd(&acc[9u * j + 5u], i32(round(dAl * G0 * a0 * (1.0 - a0) * SC)));
      atomicAdd(&acc[9u * j], i32(round(dP * -(A.z * d.x + A.w * d.y) * SC)));
      atomicAdd(&acc[9u * j + 1u], i32(round(dP * -(Cc * d.y + A.w * d.x) * SC)));
      // (the shape's, scaled to about one: × A, √(A Cc), Cc)
      atomicAdd(&acc[9u * j + 2u], i32(round(dP * -0.5 * d.x * d.x * A.z * SC)));
      atomicAdd(&acc[9u * j + 3u], i32(round(dP * -d.x * d.y * sqrt(A.z * Cc) * SC)));
      atomicAdd(&acc[9u * j + 4u], i32(round(dP * -0.5 * d.y * d.y * Cc * SC)));
    }
    workgroupBarrier();
    if (li < BB && r.x + b * BB + li < r.y) {
      let s = sE[li];
      for (var k = 0u; k < 9u; k++) { addI(20u * s + 2u * k, atomicLoad(&acc[9u * li + k])); }
    }
  }
}
`;

// backward, second choice (no atomics in shared memory): splat by splat, every pixel's share
// summed over the tile in shared memory, halving each round
const BACKWARD_REDUCE = /* wgsl */ `
var<workgroup> red: array<f32, 2304>; // 9 × 256
@compute @workgroup_size(16, 16)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
${BACK_START}
  for (var bi = 0u; bi < nb; bi++) {
    let b = nb - 1u - bi;
    workgroupBarrier();
    if (li < BB) { load(r.x + b * BB + li, r.y, li); }
    workgroupBarrier();
    let m = min(BB, r.y - r.x - b * BB);
    for (var jj = 0u; jj < m; jj++) {
      let j = m - 1u - jj;
      var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0; var v4 = 0.0; var v5 = 0.0; var v6 = 0.0; var v7 = 0.0; var v8 = 0.0;
      let A = sA[j]; let d = A.xy - pf; let Cc = sB[j].x; let a0 = sB[j].y;
      let power = -0.5 * (A.z * d.x * d.x + Cc * d.y * d.y) - A.w * d.x * d.y;
      if (b * BB + j < last && power <= 0.0) {
        let G0 = exp(power); let raw = a0 * G0; let al = min(ALPHA_MAX, raw);
        if (al >= ALPHA_MIN) {
          let Tb = T / (1.0 - al);
          let c = vec3<f32>(sB[j].z, sB[j].w, sb[j]);
          let dAl = dot(g, c * Tb - behind / (1.0 - al));
          let dc = g * (al * Tb);
          behind += c * (al * Tb);
          T = Tb;
          v6 = dc.x; v7 = dc.y; v8 = dc.z;
          if (raw <= ALPHA_MAX) {
            let dP = dAl * a0 * G0;
            v5 = dAl * G0 * a0 * (1.0 - a0);
            v0 = dP * -(A.z * d.x + A.w * d.y);
            v1 = dP * -(Cc * d.y + A.w * d.x);
            v2 = dP * -0.5 * d.x * d.x * A.z;
            v3 = dP * -d.x * d.y * sqrt(A.z * Cc);
            v4 = dP * -0.5 * d.y * d.y * Cc;
          }
        }
      }
      red[li] = v0; red[256u + li] = v1; red[512u + li] = v2; red[768u + li] = v3; red[1024u + li] = v4;
      red[1280u + li] = v5; red[1536u + li] = v6; red[1792u + li] = v7; red[2048u + li] = v8;
      workgroupBarrier();
      for (var h = 128u; h > 0u; h = h >> 1u) {
        if (li < h) {
          for (var k = 0u; k < 9u; k++) { red[256u * k + li] += red[256u * k + li + h]; }
        }
        workgroupBarrier();
      }
      if (li < 9u) { addX(20u * sE[j] + 2u * li, red[256u * li] * SC); }
      workgroupBarrier();
    }
  }
}
`;

// the simple kind (a fallback): no shared memory and no barriers, each pixel reading its tile's
// splats itself and adding its share of each gradient straight to the sums
const FORWARD_SIMPLE = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn forward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let tile = wg.y * u.dim.z + wg.x;
  let r = tileRange(tile);
  let px = wg.x * 16u + l.x; let py = wg.y * 16u + l.y;
  let inside = px < u.dim.x && py < u.dim.y;
  let pf = vec2<f32>(f32(px), f32(py));
  var T = 1.0; var col = vec3<f32>(0.0); var last = 0u;
  if (inside) {
    for (var e = r.x; e < r.y; e++) {
      let s = V[e];
      let A = PJ[3u * s]; let B = PJ[3u * s + 1u];
      let d = A.xy - pf;
      let power = -0.5 * (A.z * d.x * d.x + B.x * d.y * d.y) - A.w * d.x * d.y;
      if (power > 0.0) { continue; }
      let al = min(ALPHA_MAX, B.y * exp(power));
      if (al < ALPHA_MIN) { continue; }
      let Tn = T * (1.0 - al);
      if (Tn < T_MIN) { break; }
      col += PJ[3u * s + 2u].xyz * (al * T);
      T = Tn;
      last = e - r.x + 1u;
    }
  }
${FORWARD_END}
}
`;
const BACKWARD_SIMPLE = /* wgsl */ `
@compute @workgroup_size(16, 16)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
${BACK_START}
  for (var k = min(last, r.y - r.x); k > 0u; k--) {
    let s = V[r.x + k - 1u];
    let A = PJ[3u * s]; let B = PJ[3u * s + 1u];
    let d = A.xy - pf; let Cc = B.x; let a0 = B.y;
    let power = -0.5 * (A.z * d.x * d.x + Cc * d.y * d.y) - A.w * d.x * d.y;
    if (power > 0.0) { continue; }
    let G0 = exp(power); let raw = a0 * G0; let al = min(ALPHA_MAX, raw);
    if (al < ALPHA_MIN) { continue; }
    let Tb = T / (1.0 - al);
    let c = PJ[3u * s + 2u].xyz;
    let dAl = dot(g, c * Tb - behind / (1.0 - al));
    let dc = g * (al * Tb);
    behind += c * (al * Tb);
    T = Tb;
    let o = 20u * s;
    addX(o + 12u, dc.x * SC); addX(o + 14u, dc.y * SC); addX(o + 16u, dc.z * SC);
    if (raw > ALPHA_MAX) { continue; }
    let dP = dAl * a0 * G0;
    addX(o + 10u, dAl * G0 * a0 * (1.0 - a0) * SC);
    addX(o, dP * -(A.z * d.x + A.w * d.y) * SC);
    addX(o + 2u, dP * -(Cc * d.y + A.w * d.x) * SC);
    // (the shape's, scaled to about one: × A, √(A Cc), Cc)
    addX(o + 4u, dP * -0.5 * d.x * d.x * A.z * SC);
    addX(o + 6u, dP * -d.x * d.y * sqrt(A.z * Cc) * SC);
    addX(o + 8u, dP * -0.5 * d.y * d.y * Cc * SC);
  }
}
`;

const RASTER = rasterHead(256) + FORWARD + BACKWARD_ATOMIC;
const RASTER2 = rasterHead(128) + BACKWARD_REDUCE;
const RASTER3 = rasterBase + FORWARD_SIMPLE + BACKWARD_SIMPLE;

const UPDATE = PRELUDE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> S: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> PJ: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> G: array<u32>;
@group(0) @binding(5) var<storage, read_write> ST: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> GR: array<vec4<f32>>;

// the 2D gradient sums (64-bit fixed point: low, high word) as numbers
fn get64(i: u32) -> f32 {
  let lo = G[i]; let hi = bitcast<i32>(G[i + 1u]);
  if (hi == 0 && lo < 0x80000000u) { return f32(lo) / 32768.0; }
  if (hi == -1 && lo >= 0x80000000u) { return f32(bitcast<i32>(lo)) / 32768.0; }
  return (f32(hi) * 4294967296.0 + f32(lo)) / 32768.0;
}

fn adam(j: u32, g: vec4<f32>, lr: vec4<f32>) {
  let m = 0.9 * M[2u * j] + 0.1 * g;
  let v = 0.999 * M[2u * j + 1u] + 0.001 * g * g;
  M[2u * j] = m; M[2u * j + 1u] = v;
  S[j] -= lr * (m / u.lr1.y) / (sqrt(v / u.lr1.z) + 1e-15);
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= u.cnt.x || PJ[3u * i + 1u].w == 0.0) { return; }
  // (the shape's sums were scaled by A, √(A Cc), Cc)
  let cA = PJ[3u * i].z; let cC = PJ[3u * i + 1u].x;
  let gu = get64(20u * i); let gv = get64(20u * i + 2u);
  let gA = get64(20u * i + 4u) / cA; let gB = get64(20u * i + 6u) / sqrt(cA * cC); let gC = get64(20u * i + 8u) / cC;
  let R0 = u.r0.xyz; let R1 = u.r1.xyz; let R2 = u.r2.xyz; let f = u.r0.w;
  let p = S[4u * i];
  let dd = p.xyz - u.c.xyz;
  let X = dot(R0, dd); let Y = dot(R1, dd); let Z = dot(R2, dd);
  let c = cov3(S[4u * i + 1u], S[4u * i + 2u]);
  let W = f32(u.dim.x); let H = f32(u.dim.y);
  let limx = 1.3 * (W / 2.0 / f); let limy = 1.3 * (H / 2.0 / f);
  let cxz = clamp(X / Z, -limx, limx); let cyz = clamp(Y / Z, -limy, limy);
  let freeX = cxz == X / Z; let freeY = cyz == Y / Z;
  let T0 = (f / Z) * R0 - (f * cxz / Z) * R2;
  let T1 = (f / Z) * R1 - (f * cyz / Z) * R2;
  let P0 = mt(c, T0); let P1 = mt(c, T1);
  let a = dot(P0, P0) + LOWPASS; let b = dot(P0, P1); let cc = dot(P1, P1) + LOWPASS;
  let det = a * cc - b * b; let d2 = det * det;
  let ga = (-cc * cc * gA + b * cc * gB - b * b * gC) / d2;
  let gb = (2.0 * b * cc * gA - (det + 2.0 * b * b) * gB + 2.0 * a * b * gC) / d2;
  let gc = (-b * b * gA + a * b * gB - a * a * gC) / d2;
  let ST0 = mm(c, P0); let ST1 = mm(c, P1);
  let gT0 = 2.0 * ga * ST0 + gb * ST1; let gT1 = 2.0 * gc * ST1 + gb * ST0;
  let h0 = 2.0 * ga * P0 + gb * P1; let h1 = gb * P0 + 2.0 * gc * P1;
  let gM0 = T0.x * h0 + T1.x * h1; let gM1 = T0.y * h0 + T1.y * h1; let gM2 = T0.z * h0 + T1.z * h1;
  let gJ00 = dot(gT0, R0); let gJ02 = dot(gT0, R2); let gJ11 = dot(gT1, R1); let gJ12 = dot(gT1, R2);
  let Z2 = Z * Z;
  var gX = gu * (f / Z); var gY = gv * (f / Z);
  var gZ = -gu * (f * X / Z2) - gv * (f * Y / Z2) - (gJ00 + gJ11) * (f / Z2);
  if (freeX) { gX += gJ02 * (-f / Z2); gZ += gJ02 * (2.0 * f * X / (Z2 * Z)); } else { gZ += gJ02 * (f * cxz / Z2); }
  if (freeY) { gY += gJ12 * (-f / Z2); gZ += gJ12 * (2.0 * f * Y / (Z2 * Z)); } else { gZ += gJ12 * (f * cyz / Z2); }
  let gp = R0 * gX + R1 * gY + R2 * gZ;
  let gs = c.e * (c.q0 * gM0 + c.q1 * gM1 + c.q2 * gM2);
  let r0 = gM0 * c.e; let r1 = gM1 * c.e; let r2 = gM2 * c.e;
  let q4 = S[4u * i + 2u];
  var qn = length(q4);
  if (qn == 0.0) { qn = 1.0; }
  let q = q4 / qn;
  let qw = q.x; let qx = q.y; let qy = q.z; let qz = q.w;
  let gw = 2.0 * (-qz * r0.y + qy * r0.z + qz * r1.x - qx * r1.z - qy * r2.x + qx * r2.y);
  let gx = 2.0 * (qy * r0.y + qz * r0.z + qy * r1.x - 2.0 * qx * r1.y - qw * r1.z + qz * r2.x + qw * r2.y - 2.0 * qx * r2.z);
  let gy = 2.0 * (-2.0 * qy * r0.x + qx * r0.y + qw * r0.z + qx * r1.x + qz * r1.z - qw * r2.x + qz * r2.y - 2.0 * qy * r2.z);
  let gz = 2.0 * (-2.0 * qz * r0.x - qw * r0.y + qx * r0.z + qw * r1.x - 2.0 * qz * r1.y + qy * r1.z + qx * r2.x + qy * r2.y);
  let gq = vec4<f32>(gw, gx, gy, gz);
  let gqn = (gq - q * dot(q, gq)) / qn;
  let gpo = vec4<f32>(gp, get64(20u * i + 10u));
  let gsz = vec4<f32>(gs, 0.0);
  let gcol = vec4<f32>(get64(20u * i + 12u), get64(20u * i + 14u), get64(20u * i + 16u), 0.0);
  ST[i] += vec2<f32>(length(vec2<f32>(gu, gv)), 1.0);
  if (u.lr1.w > 0.5) {
    GR[4u * i] = gpo; GR[4u * i + 1u] = gsz; GR[4u * i + 2u] = gqn; GR[4u * i + 3u] = gcol;
    return;
  }
  adam(4u * i, gpo, vec4<f32>(u.lr0.x, u.lr0.x, u.lr0.x, u.lr0.y));
  adam(4u * i + 1u, gsz, vec4<f32>(u.lr0.z, u.lr0.z, u.lr0.z, 0.0));
  adam(4u * i + 2u, gqn, vec4<f32>(u.lr0.w));
  adam(4u * i + 3u, gcol, vec4<f32>(u.lr1.x, u.lr1.x, u.lr1.x, 0.0));
}
`;

/** The shaders (for checking them with other compilers). */
const EMIT = emitCode(18), RANGES = rangesCode(18);
export const WGSL = { PROJECT, EMIT, EMIT16: emitCode(16), SORT, RANGES, RANGES16: rangesCode(16), RASTER, RASTER2, RASTER3, UPDATE };

const STOR = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const pow2 = (n) => 2 ** Math.ceil(Math.log2(Math.max(CHUNK, n)));

/** Sort the entries by key (K: keys, V: their splats; two 16-bit radix passes). Returns { K, V }. */
export function sortPairs(K, V) {
  const n = K.length, cnt = new Uint32Array(65536);
  let k1 = K, v1 = V, k2 = new Uint32Array(n), v2 = new Uint32Array(n);
  for (let shift = 0; shift < 32; shift += 16) {
    cnt.fill(0);
    for (let i = 0; i < n; i++) cnt[(k1[i] >>> shift) & 0xffff]++;
    for (let b = 0, sum = 0; b < 65536; b++) { const c = cnt[b]; cnt[b] = sum; sum += c; }
    for (let i = 0; i < n; i++) { const o = cnt[(k1[i] >>> shift) & 0xffff]++; k2[o] = k1[i]; v2[o] = v1[i]; }
    [k1, k2] = [k2, k1]; [v1, v2] = [v2, v1];
  }
  return { K: k1, V: v1 };
}

/**
 * Whether the GPU's sort and tiles' lists are right: K in order, V's splats under n, and each
 * tile's (start, end) in RG holding that tile's entries, all of them. Returns '' or what is wrong.
 */
export function checkSort(K, V, RG, n, shift = 18) {
  const total = K.length;
  for (let i = 0; i < total; i++) {
    if (i && K[i - 1] > K[i]) return `entry ${i} of ${total} out of order`;
    if (V[i] >= n) return `entry ${i} names splat ${V[i]} of ${n}`;
  }
  let sum = 0;
  for (let t = 0; t < RG.length / 2; t++) {
    const a = RG[2 * t], b = RG[2 * t + 1];
    if (a === 0 && b === 0) continue;
    if (!(a < b && b <= total) || K[a] >>> shift !== t || K[b - 1] >>> shift !== t) return `tile ${t}'s list (${a} to ${b}) is wrong`;
    sum += b - a;
  }
  return sum === total ? '' : `the tiles' lists hold ${sum} of ${total} entries`;
}
// workgroups for n threads of 256 (two dimensions past 65535)
const groups = (n) => { const g = Math.max(1, Math.ceil(n / 256)); return g <= 65535 ? [g, 1] : [65535, Math.ceil(g / 65535)]; };

/**
 * Splats on the GPU, with the photos to fit them to. views: [{ cam: { f, cx, cy, w, h, R, C },
 * img: Uint32Array (RGBA8 per pixel, alpha 255 where the scene is, 0 elsewhere) }].
 */
export class SplatGPU {
  static async create(views, { bg = 0, backward = null, raster = 'shared', sort = 'gpu', maxN = Infinity } = {}) {
    const device = await gpuDevice();
    const g = new SplatGPU();
    g.device = device; g.views = views; g.bg = bg;
    // the programs first, one at a time (each checked: a refusal names the step and the reason)
    g.raster = raster; g.sortMode = sort; g.maxN = maxN;
    // the photos' size: the sort key's split between tile and depth bits
    const maxPix = Math.max(...views.map((v) => v.cam.w * v.cam.h)), maxTiles = Math.max(...views.map((v) => Math.ceil(v.cam.w / TILE) * Math.ceil(v.cam.h / TILE)));
    if (maxTiles >= 65535) { const e = new Error(`Gaussian splats: the photos are too large (${maxTiles} tiles of ${TILE} px; at most 65,534)`); e.fatal = true; throw e; }
    g.shift = keyShift(maxTiles);
    const emit = g.shift === 18 ? EMIT : emitCode(g.shift), ranges = g.shift === 18 ? RANGES : rangesCode(g.shift);
    const want = [['project', PROJECT], ['emit', emit], ['pad', emit], ['sortLocal', SORT], ['sortStep', SORT], ['sortMerge', SORT], ['ranges', ranges], ['forward', raster === 'simple' ? RASTER3 : RASTER], ['update', UPDATE]];
    g.p = {};
    const bad = [];
    for (const [entry, code] of want) {
      try { g.p[entry] = await pipelineChecked(device, code, entry); } catch (e) { bad.push(e.message); }
    }
    // the backward pass: with atomic sums in shared memory, else (that refused) without; the
    // simple kind with the simple forward pass
    const kinds = raster === 'simple' ? ['simple'] : backward ? [backward] : ['atomic', 'reduce'], why = [];
    for (const kind of kinds) {
      try { g.p.backward = await pipelineChecked(device, { atomic: RASTER, reduce: RASTER2, simple: RASTER3 }[kind], 'backward'); g.backwardKind = kind; break; } catch (e) { why.push(e.message); }
    }
    if (!g.p.backward) bad.push(...why);
    if (bad.length) { const e = new Error(`Gaussian splats: ${bad.join('; ')}`); e.fatal = !device.isLost; throw e; }
    // one photo on the GPU at a time (each step puts its own there): little GPU memory on a phone
    g.img = device.createBuffer({ size: Math.max(16, maxPix * 4), usage: STOR() });
    g.imgView = -1;
    g.px = device.createBuffer({ size: maxPix * 32, usage: STOR() });
    g.rg = device.createBuffer({ size: maxTiles * 8, usage: STOR() });
    g.cnt = device.createBuffer({ size: 16, usage: STOR() });
    g.u = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    g.cap = 0; g.n = 0; g.ncap = 0; g.sortU = new Map();
    // (timed steps: each pass's time on the GPU, where it offers timestamps)
    if (device.features?.has('timestamp-query')) {
      try { g.qs = device.createQuerySet({ type: 'timestamp', count: 2 * QPAIRS }); g.qsBuf = device.createBuffer({ size: 16 * QPAIRS, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }); } catch { g.qs = null; }
    }
    return g;
  }

  /** The splats (S: SF floats each) and their Adam state (A: 2·SF each, zeros when null). */
  setSplats(S, n, A = null) {
    const d = this.device;
    if (n > this.ncap) {
      for (const b of [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR]) b?.destroy();
      // (room to grow, but never past the most there can be)
      const c = Math.min(Math.ceil(n * 1.3), Math.max(n, this.maxN || Infinity)) + 1024;
      this.ncap = c;
      this.S = d.createBuffer({ size: c * SF * 4, usage: STOR() });
      this.M = d.createBuffer({ size: c * SF * 8, usage: STOR() });
      this.PJ = d.createBuffer({ size: c * 48, usage: STOR() });
      this.TL = d.createBuffer({ size: c * 16, usage: STOR() });
      this.G = d.createBuffer({ size: c * 80, usage: STOR() });
      this.ST = d.createBuffer({ size: c * 8, usage: STOR() });
      this.GR = null; // (the gradients kept: only when a step asks, mode 1)
      this.binds = null;
    }
    this.n = n;
    d.queue.writeBuffer(this.S, 0, S.buffer, S.byteOffset, n * SF * 4);
    const M = A || new Float32Array(2 * SF * n);
    d.queue.writeBuffer(this.M, 0, M.buffer, M.byteOffset, n * SF * 8);
    const enc = d.createCommandEncoder();
    enc.clearBuffer(this.ST);
    d.queue.submit([enc.finish()]);
  }

  ensureEntries(total) {
    const size = pow2(total);
    if (size <= this.cap) return;
    this.K?.destroy(); this.V?.destroy();
    this.cap = size;
    this.K = this.device.createBuffer({ size: size * 4, usage: STOR() });
    this.V = this.device.createBuffer({ size: size * 4, usage: STOR() });
    this.binds = null;
    this.sortU.clear();
  }

  bindings() {
    if (this.binds) return this.binds;
    // (each entry point's own bindings: layouts made from the shader hold only those it uses)
    const d = this.device, B = (p, list) => d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: Object.entries(list).map(([binding, buffer]) => ({ binding: +binding, resource: { buffer } })) });
    const p = this.p;
    this.binds = {
      project: B(p.project, [this.u, this.S, this.PJ, this.TL, this.cnt]),
      emit: this.K && B(p.emit, [this.u, this.PJ, this.TL, this.K, this.V]),
      pad: this.K && B(p.pad, { 0: this.u, 3: this.K }),
      ranges: this.K && B(p.ranges, [this.u, this.K, this.rg]),
      forward: this.K && B(p.forward, [this.u, this.PJ, this.V, this.rg, this.img, this.px, this.cnt]),
      backward: this.K && B(p.backward, { 0: this.u, 1: this.PJ, 2: this.V, 3: this.rg, 5: this.px, 7: this.G }),
      update: B(p.update, [this.u, this.S, this.M, this.PJ, this.G, this.ST, this.GR || (this.noGR ||= d.createBuffer({ size: 64, usage: STOR() }))]),
    };
    return this.binds;
  }

  sortBind(name, k, j) {
    const key = `${name}|${k}|${j}`;
    let e = this.sortU.get(key);
    if (!e) {
      const buf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buf, 0, Uint32Array.from([k, j, this.cap, 0]));
      const list = name === 'sortLocal' ? [[1, this.K], [2, this.V]] : [[0, buf], [1, this.K], [2, this.V]];
      e = this.device.createBindGroup({ layout: this.p[name].getBindGroupLayout(0), entries: list.map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
      e.buf = buf;
      this.sortU.set(key, e);
    }
    return e;
  }

  writeUniform(v, { t = 1, lr = null, mode = 0, total = 0, size = 0 }) {
    const { cam } = this.views[v], R = cam.R, b = new ArrayBuffer(128), f = new Float32Array(b), u = new Uint32Array(b);
    f.set([R[0], R[1], R[2], cam.f, R[3], R[4], R[5], cam.cx, R[6], R[7], R[8], cam.cy, cam.C[0], cam.C[1], cam.C[2], this.bg]);
    u.set([cam.w, cam.h, Math.ceil(cam.w / TILE), Math.ceil(cam.h / TILE), this.n, total, size, 0], 16);
    const L = lr || new Float32Array(SF);
    f.set([L[0], L[3], L[4], L[8], L[12], 1 - 0.9 ** t, 1 - 0.999 ** t, mode], 24);
    this.device.queue.writeBuffer(this.u, 0, b);
  }

  /**
   * One step on view v: draw, compare, gradients, and (mode 0) Adam with learning rates lr at step t.
   * mode 1: keep the gradients (GR) instead; 2: also keep the picture (in PX: rgb, T).
   */
  async step(v, { t = 1, lr = null, mode = 0, time = null } = {}) {
    const d = this.device, { cam, img } = this.views[v], n = this.n;
    // timed (time: { gpu: { stage: ms } } to add to): by the GPU's timestamps, else each part waited for
    const qs = time && this.qs, labels = [];
    let clock = 0;
    if (time && !qs) { await d.queue.onSubmittedWorkDone(); clock = performance.now(); }
    const begin = (e, name) => {
      if (!qs || labels.length >= QPAIRS) return e.beginComputePass();
      const i = labels.push(name) - 1;
      return e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
    };
    const tick = async (name) => {
      if (!time || qs) return;
      await d.queue.onSubmittedWorkDone();
      const now = performance.now();
      time.gpu[name] = (time.gpu[name] || 0) + now - clock; clock = now;
    };
    if (mode === 1 && !this.GR) { this.GR = d.createBuffer({ size: this.ncap * SF * 4, usage: STOR() }); this.binds = null; }
    if (this.imgView !== v) { d.queue.writeBuffer(this.img, 0, img.buffer, img.byteOffset, cam.w * cam.h * 4); this.imgView = v; }
    this.writeUniform(v, { t, lr, mode });
    // watched steps (each try's first; a careful try's first three): each part waited for, so a
    // part the GPU fails on is named, and the sort checked. Careful: each part a GPU job of its own
    const watch = this.watch > 0;
    if (watch) this.watch--;
    const parted = this.careful || watch || this.sortMode !== 'gpu' || (time && !qs);
    let enc = d.createCommandEncoder();
    const part = async (name, fn, stage = name) => {
      this.doing = name;
      const pass = begin(enc, stage); fn(pass); pass.end();
      if (!parted) return;
      d.queue.submit([enc.finish()]);
      enc = d.createCommandEncoder();
      if (watch) await this.probe(name);
      await tick(stage);
    };
    const run = (pass, p, b, g) => { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(...g); };
    enc.clearBuffer(this.cnt, 0, 4);
    this.doing = 'placing the splats';
    const pass = begin(enc, 'placing');
    run(pass, this.p.project, this.bindings().project, groups(n));
    pass.end();
    d.queue.submit([enc.finish()]);
    const total = new Uint32Array(await this.probe(watch ? 'placing the splats' : null, 'total'))[0];
    await tick('placing');
    this.lastTotal = total;
    this.ensureEntries(total);
    const size = pow2(total), B = this.bindings(), tiles = Math.ceil(cam.w / TILE) * Math.ceil(cam.h / TILE);
    this.writeUniform(v, { t, lr, mode, total, size });
    enc = d.createCommandEncoder();
    enc.clearBuffer(this.rg, 0, tiles * 8);
    enc.clearBuffer(this.G, 0, n * 80);
    await part('listing the splats by tile', (p) => { run(p, this.p.emit, B.emit, groups(n)); run(p, this.p.pad, B.pad, groups(size - total)); }, 'listing');
    // the sort: on the GPU (each step of it a GPU job of its own, 'split'), or on the CPU
    this.doing = 'sorting';
    if (this.sortMode === 'cpu') {
      if (total) {
        const K = new Uint32Array(await readBack(d, this.K, total * 4, this.rb, 'sk')), V = new Uint32Array(await readBack(d, this.V, total * 4, this.rb, 'sv'));
        const o = sortPairs(K, V);
        d.queue.writeBuffer(this.K, 0, o.K.buffer, o.K.byteOffset, total * 4);
        d.queue.writeBuffer(this.V, 0, o.V.buffer, o.V.byteOffset, total * 4);
      }
      await tick('sorting');
    } else {
      const chunks = size / CHUNK, cg = chunks <= 65535 ? [chunks, 1] : [65535, Math.ceil(chunks / 65535)];
      const one = this.sortMode === 'split' ? async (p, b, g) => part('sorting', (q) => run(q, p, b, g)) : null;
      if (one) await one(this.p.sortLocal, this.sortBind('sortLocal', 0, 0), cg);
      else await part('sorting', (p) => run(p, this.p.sortLocal, this.sortBind('sortLocal', 0, 0), cg));
      for (let k = 2 * CHUNK; k <= size; k *= 2) {
        if (one) {
          for (let j = k / 2; j >= CHUNK; j /= 2) await one(this.p.sortStep, this.sortBind('sortStep', k, j), groups(size / 2));
          await one(this.p.sortMerge, this.sortBind('sortMerge', k, 0), cg);
          continue;
        }
        await part('sorting', (p) => {
          for (let j = k / 2; j >= CHUNK; j /= 2) run(p, this.p.sortStep, this.sortBind('sortStep', k, j), groups(size / 2));
          run(p, this.p.sortMerge, this.sortBind('sortMerge', k, 0), cg);
        });
      }
    }
    await part('finding the tiles\' lists', (p) => run(p, this.p.ranges, B.ranges, groups(total)), 'tile lists');
    if (watch && total) {
      // the sort and the tiles' lists checked here (on the CPU)
      const K = new Uint32Array(await readBack(d, this.K, total * 4, this.rb, 'ck')), V = new Uint32Array(await readBack(d, this.V, total * 4, this.rb, 'cv'));
      const RG = new Uint32Array(await readBack(d, this.rg, tiles * 8, this.rb, 'cr'));
      const bad = checkSort(K, V, RG, n, this.shift);
      this.sortChecked = !bad;
      if (bad) { const e = new Error(`the sort came out wrong: ${bad}`); e.sortWrong = true; e.stage = 'sorting'; throw e; }
    }
    const tx = Math.ceil(cam.w / TILE), ty = Math.ceil(cam.h / TILE);
    await part('drawing', (p) => run(p, this.p.forward, B.forward, [tx, ty]));
    if (mode < 2) {
      await part('the gradients', (p) => run(p, this.p.backward, B.backward, [tx, ty]), 'gradients');
      await part('the update', (p) => run(p, this.p.update, B.update, groups(n)), 'update');
    }
    if (qs && labels.length) {
      enc.resolveQuerySet(qs, 0, 2 * labels.length, this.qsBuf, 0);
      d.queue.submit([enc.finish()]);
      const ns = new BigUint64Array(await readBack(d, this.qsBuf, 16 * labels.length, this.rb, 'ts'));
      labels.forEach((name, i) => {
        const ms = Number(ns[2 * i + 1] - ns[2 * i]) / 1e6;
        if (ms >= 0 && ms < 60000) time.gpu[name] = (time.gpu[name] || 0) + ms;
      });
    } else if (!parted) d.queue.submit([enc.finish()]);
    return total;
  }

  /**
   * Wait for the GPU's work so far (a read-back of the counts): when the GPU stopped, the error
   * names the part last sent (`stage`: name, when all before it was waited for). Returns the counts
   * read (an ArrayBuffer).
   */
  async probe(name, as = 'probe') {
    try { return await readBack(this.device, this.cnt, 4, this.rb || (this.rb = new MiniCache(this.device)), as); }
    catch (e) { if (!name) throw e; const err = new Error(e.message); err.stage = name; throw err; }
  }

  /** GPU memory held (bytes). */
  get bytes() {
    return [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR, this.K, this.V, this.img, this.px, this.rg].reduce((a, b) => a + (b ? b.size : 0), 0);
  }

  /** The loss since the last call: mean |difference| per colour value over the masked pixels. */
  async takeLoss() {
    const c = new Uint32Array(await readBack(this.device, this.cnt, 12, this.rb, 'cnt'));
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.cnt, 4, 8);
    this.device.queue.submit([enc.finish()]);
    return c[2] ? c[1] / 64 / (3 * c[2]) : 0;
  }

  /** The picture of view v (mode 2 step first): rgb Float32Array. */
  async picture(v) {
    const { cam } = this.views[v], N = cam.w * cam.h, px = new Float32Array(await readBack(this.device, this.px, N * 32, this.rb, 'px'));
    const img = new Float32Array(3 * N);
    for (let q = 0; q < N; q++) { img[3 * q] = px[8 * q]; img[3 * q + 1] = px[8 * q + 1]; img[3 * q + 2] = px[8 * q + 2]; }
    return img;
  }

  /** The last step's gradients (mode 1): SF per splat, and the 2D ones (10 per splat). */
  async gradients() {
    const n = this.n;
    const G = new Uint32Array(await readBack(this.device, this.G, n * 80, this.rb, 'g2'));
    const PJ = new Float32Array(await readBack(this.device, this.PJ, n * 48, this.rb, 'pj'));
    // the sums (64-bit fixed point) as numbers; the shape's were scaled by A, √(A Cc), Cc
    const d2 = new Float32Array(10 * n);
    for (let i = 0; i < n; i++) {
      const A = PJ[12 * i + 2], Cc = PJ[12 * i + 4], un = [1, 1, 1 / A, 1 / Math.sqrt(A * Cc), 1 / Cc, 1, 1, 1, 1];
      for (let k = 0; k < 9; k++) {
        const v = ((G[20 * i + 2 * k + 1] | 0) * 4294967296 + G[20 * i + 2 * k]) / 32768;
        d2[10 * i + k] = v === 0 ? 0 : v * un[k];
      }
    }
    return { grad: new Float32Array(await readBack(this.device, this.GR, n * SF * 4, this.rb, 'gr')), d2 };
  }

  /** The splats, their Adam state and growth statistics (sum of 2D gradient sizes, views) back. */
  async splats() {
    const n = this.n, d = this.device;
    return {
      S: new Float32Array(await readBack(d, this.S, n * SF * 4, this.rb, 's')), A: new Float32Array(await readBack(d, this.M, n * SF * 8, this.rb, 'm')),
      st: new Float32Array(await readBack(d, this.ST, n * 8, this.rb, 'st')), n,
    };
  }

  destroy() {
    for (const b of [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR, this.noGR, this.K, this.V, this.img, this.px, this.rg, this.cnt, this.u, this.qsBuf]) b?.destroy();
    this.qs?.destroy();
    for (const e of this.sortU.values()) e.buf.destroy();
    this.rb?.clear();
  }
}

// read-back buffers by name (gpu.js BufferCache's shape)
class MiniCache {
  constructor(d) { this.d = d; this.m = new Map(); }
  get(name, bytes, usage) {
    bytes = Math.max(16, Math.ceil(bytes / 16) * 16);
    let b = this.m.get(name);
    if (b && b.size >= bytes) return b;
    b?.destroy();
    b = this.d.createBuffer({ size: bytes, usage });
    this.m.set(name, b);
    return b;
  }
  clear() { for (const b of this.m.values()) b.destroy(); this.m.clear(); }
}

/**
 * Train: steps over the views in random order, growing and pruning every 100 steps from step 300 to
 * 60% of the way (at most maxN splats), opacities lowered every 1000 steps (3000 in runs of 6000
 * or more, as the paper; so clutter fades and
 * goes). extent: the scene's size (metres, for the centre's learning rate and what counts as small
 * and big); box: [x0, y0, z0, x1, y1, z1] splats must stay in. onProgress(fraction, { loss, n }).
 * The splats are read back every 100 steps: when the GPU stops (on a phone: the screen locked or the
 * app went to the background), training waits, takes the GPU again and goes on from there (three
 * times in a row at most). Each try's first step waits for each part (to name the part the GPU fails
 * on) and checks the sort. When the GPU stopped before any was kept, the next try sends each part of
 * a step as a GPU job of its own and goes round what failed: the gradients the slower way, then
 * drawing the simple way (no shared memory); a sort gone wrong, step by step, then on the CPU.
 * Returns { S, n, loss, backward, note } (note: how it went on after a try failed, or '').
 */
export async function trainSplats(views, S0, n0, { steps = 3000, extent = 10, maxN = 1e6, box = null, onProgress = () => {}, rnd = Math.random, bg = 0, waits = [1000, 3000, 6000, 10000], careful = false, backward = null, raster = 'shared', sort = 'gpu' } = {}) {
  const lr0 = learningRates(extent), lr = Float32Array.from(lr0), until = Math.floor(0.6 * steps);
  let saved = { S: S0, A: null, n: n0, t: 0 }, last = { loss: 0, n: n0 }, tries = 0, savedAt = performance.now();
  // where the time goes (see timingText): GPU stages on sampled steps, waits, the work every 100 steps
  const timing = { how: '', sampled: 0, gpu: {}, steps: 0, ms: 0, photo: 0, loss: 0, back: [0, 0], grow: [0, 0], send: [0, 0] }, t00 = performance.now();
  const how = { careful, backward, raster, sort }, history = []; // (careful … sort: to start another way)
  const way = (h) => [h.careful ? 'part by part' : 'all at once',
    h.raster === 'simple' ? 'simple drawing' : `${h.kind === 'reduce' ? 'slower' : 'quicker'} gradients`,
    { gpu: '', split: 'sorted step by step', cpu: 'sorted on the CPU' }[h.sort]].filter(Boolean).join(', ');
  for (;;) {
    let g = null, at = 'the start';
    const from = saved.t;
    try {
      g = await SplatGPU.create(views, { bg, backward: how.backward, raster: how.raster, sort: how.sort, maxN });
      g.careful = how.careful; g.watch = how.careful ? 3 : 1;
      const backward = g.backwardKind;
      return await guarded(g.device, async () => {
        g.setSplats(saved.S, saved.n, saved.A);
        let order = [], loss = 0, lossN = 0;
        for (let t = saved.t + 1; t <= steps; t++) {
          at = `step ${t} of ${steps}`;
          if (!order.length) { order = views.map((_, i) => i); for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } }
          // the centre's rate falls a hundredfold over the run
          lr[0] = lr[1] = lr[2] = lr0[0] * 0.01 ** (t / steps);
          const v = order.pop(), next = order.length ? order[order.length - 1] : -1;
          // (photos kept as JPEGs: this one made whole, and the next one while the GPU works)
          let c0 = performance.now();
          if (views[v].load) await views[v].load();
          if (next >= 0 && views[next].load) views[next].load().catch(() => {});
          timing.photo += performance.now() - c0;
          // (every 20th step timed: by the GPU's timestamps, else every 50th, each part waited for)
          const timed = !(g.watch > 0) && t % (g.qs ? 20 : 50) === 7;
          if (timed) { timing.sampled++; timing.how = g.qs ? 'timestamps' : 'waits'; }
          await g.step(v, { t, lr, time: timed ? timing : null });
          if (t % 25 === 0 || t === steps) {
            c0 = performance.now();
            loss += await g.takeLoss(); lossN++;
            timing.loss += performance.now() - c0;
            last = { loss: loss / lossN, n: g.n };
            loss = 0; lossN = 0;
            onProgress(t / steps, last);
          }
          const grow = t >= 300 && t <= until && t % 100 === 0, reset = t % (steps >= 6000 ? 3000 : 1000) === 0 && t <= until;
          // (kept to go on from when the GPU stops: at each growth, else every 100 steps once 8 s
          // have gone by since the last; a read-back of all the splats is slow on a big run)
          if (grow || reset || (t % 100 === 0 && performance.now() - savedAt > 8000)) {
            c0 = performance.now();
            const s = await g.splats();
            let { S, A, n } = s;
            timing.back[0] += performance.now() - c0; timing.back[1]++;
            if (grow) {
              c0 = performance.now();
              const mean = new Float32Array(n);
              for (let i = 0; i < n; i++) mean[i] = s.st[2 * i + 1] ? s.st[2 * i] / s.st[2 * i + 1] : 0;
              const D = densify(S, A, n, mean, { grow: Math.max(1000, Math.floor(0.15 * n)), small: 0.01 * extent, big: 0.1 * extent, box, maxN, rnd });
              ({ S, A, n } = D);
              timing.grow[0] += performance.now() - c0; timing.grow[1]++;
            }
            if (reset) { const lo = logit(0.01); for (let i = 0; i < n; i++) if (S[i * SF + 3] > lo) S[i * SF + 3] = lo; }
            if (grow || reset) { c0 = performance.now(); g.setSplats(S, n, A); timing.send[0] += performance.now() - c0; timing.send[1]++; }
            saved = { S, A, n, t };
            savedAt = performance.now();
            tries = 0;
          }
          timing.steps++;
        }
        at = 'the end';
        const s = await g.splats();
        const h0 = history[0], note = !h0 ? '' : `${h0.sortWrong ? 'the GPU sorted wrongly' : `the GPU stopped${h0.stage ? ` in ${h0.stage}` : ''}`}${history.length > 1 ? ` (${history.length} tries)` : ''}; went on ${way({ ...how, kind: backward })}`;
        timing.ms = performance.now() - t00;
        return { S: s.S, n: s.n, loss: last.loss, backward, note, timing };
      });
    } catch (e) {
      if (e.fatal) throw e;
      const kind = g?.backwardKind, rec = { at, stage: e.stage, careful: how.careful, kind, raster: how.raster, sort: how.sort, sortOK: g?.sortChecked, total: g?.lastTotal, mb: g?.bytes / 1048576 };
      if (e.sortWrong) {
        // the GPU's sort went wrong (the GPU itself goes on): sort step by step, then on the CPU
        history.push({ ...rec, sortWrong: true, why: e.message });
        if (how.sort === 'cpu') throw new Error(`Gaussian splats: ${e.message}`);
        how.sort = how.sort === 'gpu' ? 'split' : 'cpu';
        continue;
      }
      // only a stopped GPU or a failed read-back is worth waiting out; anything else would fail again
      const lost = gpuLoss(), stopped = g?.device?.isLost || /map ?async|lost|destroyed|stopped/i.test(e.message);
      if (!stopped) throw e;
      const why = (m) => m.replace(/^the GPU stopped \((.*)\)$/s, '$1'), list = [why(e.message)];
      if (lost && !list.includes(why(lost.message))) list.push(why(lost.message));
      history.push({ ...rec, why: list.join('; ') });
      // stopped before any was kept: round what failed next time, part by part from now on
      if (saved.t === from) {
        const st = e.stage || '', other = () => { if (kind === 'atomic') how.backward = 'reduce'; else how.raster = 'simple'; };
        if (/^drawing/.test(st) && how.raster !== 'simple') how.raster = 'simple';
        else if (/^the gradients/.test(st) && how.raster !== 'simple') other();
        else if (/^sorting/.test(st) && how.sort !== 'cpu') how.sort = how.sort === 'gpu' ? 'split' : 'cpu';
        else if (!how.careful) { /* (part by part only) */ }
        else if (how.raster !== 'simple') other();
        else if (how.sort !== 'cpu') how.sort = 'cpu';
        how.careful = true;
      }
      if (tries >= waits.length) {
        const h = history[history.length - 1], size = views[0] ? `${views[0].cam.w} × ${views[0].cam.h}` : '?';
        const tried = history.map((x, i) => `${i + 1}. ${x.at}${x.stage ? `, ${x.stage}` : ''} (${way(x)}${x.sortOK ? '; sort right' : ''}${x.why !== h.why ? `; ${x.why}` : ''})`).join(' ');
        throw new Error(`Gaussian splats: the GPU stopped (${h.why}). Tries: ${tried}. Sizes: ${(h.total ?? 0).toLocaleString('en-GB')} splat-tile pairs, ${saved.n.toLocaleString('en-GB')} splats, ${Math.round(h.mb || 0)} MB on the GPU, photos ${size}. On a phone, keep the app in front while it trains.`);
      }
      await new Promise((r) => setTimeout(r, waits[tries++]));
    } finally { g?.destroy(); }
  }
}
