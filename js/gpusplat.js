// Training Gaussian splats on the GPU (WebGPU): splat.js's drawing and its gradients, step by step on
// one photo at a time, then Adam. Each step:
//   project  each splat as the photo's camera sees it (centre, 2D shape, tiles it touches, depth)
//   sort     the splats nearest first (radix sort of their depths)
//   list     each splat's place in the list of (tile, splat) entries (a scan of their tile counts,
//            nearest first), the list's length (kept on the GPU: it sizes the GPU's own later
//            dispatches, so the page never waits for it), the entries
//   sort     the list by tile (radix sort, stable: each tile's splats stay nearest first); where
//            each tile's run starts and ends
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
import { samplePreview, SF, SH1, HF, densify, pruneLowest, logit, learningRates, bakeFilter, bakeSH, shortenSplats, SSIM_W, SSIM_WEIGHT } from './splat.js';

const TILE = 16, QPAIRS = 64, BLOCK = 4096, SB = 2048, SLOT = 256;

// surface training: a splat's thinnest size pulled to this share of its middle one (see SURFACE_TRAINING)
export const FLAT = 0.05;
const PRELUDE = /* wgsl */ `
struct U {
  r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, // the camera's rotation (world → camera) by rows; w: f, cx, cy
  c: vec4<f32>,   // its centre; w: the background's grey
  dim: vec4<u32>, // picture w, h, tiles across, down
  cnt: vec4<u32>, // splats, room for entries, flags (1: grow by AbsGS's statistic; 2: each photo's exposure), the photo
  lr0: vec4<f32>, // learning rates: centre, opacity, size, turn
  lr1: vec4<f32>, // colour, 1 − β1^t, 1 − β2^t, mode (0 train, 1 keep the gradients)
  x0: vec4<f32>,  // how many times smaller the photo is than its full size, ln(the most stretch), depth guide: weight, tolerance
  x1: vec4<u32>,  // depth guide: this photo's blocks' start, blocks across, down, block size (px, full size)
  x2: vec4<f32>,  // x: depth guide: the tolerance in metres (the points' error); y: the far fade's start (flag 64);
                  // z: surface training's flattening a step (ln size), w: its opacity push a step (logit)
};
const NEAR = 0.2;
// against aliasing (splat.js): the 3D filter, Σ + s² I with s² = MIP3 / ν² (ν: the most pixels a metre
// a photo gives the splat, kept in its sizes' fourth number), the opacity × √(det before / det after);
// then the 2D blur, + DILATE px²
const MIP3 = 0.2;
const DILATE = 0.3;
// surface training: the thinnest size at most this (ln) below the middle one (a twentieth)
const FLAT_RATIO = ${Math.log(FLAT).toFixed(6)};
// the 3D filter's factor for the opacity, squared: Π e² / (e² + s²)
fn k3of(e: vec3<f32>, s2: f32) -> f32 {
  if (s2 <= 0.0) { return 1.0; }
  let e2 = e * e;
  return (e2.x / (e2.x + s2)) * (e2.y / (e2.y + s2)) * (e2.z / (e2.z + s2));
}
// the angle term (degree-1 harmonics, splat.js shBasis; flag 32): its basis for the direction from
// the camera c to the splat at p
const SH1 = ${SH1};
fn shY(p: vec3<f32>, c: vec3<f32>) -> vec3<f32> { let d = normalize(p - c); return SH1 * vec3<f32>(-d.y, d.z, -d.x); }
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

// not infinite or NaN (by the bits: a compiler may assume a float never is, and drop x != x)
fn finite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u; }
`;

// A splat's tiles, as tight as they go (Speedy-Splat's SnugBox and AccuTile): the ellipse where its
// opacity is 1/255 or more (outside it the drawing leaves the splat out anyway), and in each row of
// tiles only those from the ellipse's left edge to its right within that row's band of pixels. Tiles
// a square box three sizes wide would hold (corners, the far side of a thin splat's slant) are left
// out, and a faint splat's box is smaller: the same picture, with fewer splat-tile pairs to sort,
// draw and take gradients over. (Pixel centres are whole numbers: a tile's run from 16x to 16x + 15.)
const ELLIPSE = /* wgsl */ `
const CUT = ${1 / 255};
const EPS = 0.01; // (a hundredth of a pixel to spare: never a tile short by rounding)
struct Ell { u: f32, v: f32, A: f32, B: f32, C: f32, D: f32, t: f32, hx: f32, hy: f32 };
// from its projection: (u, v, A, B) and (C, opacity): the exponent −½(A dx² + 2B dx dy + C dy²)
// Count and emit must always use the same threshold. Keep faint splats
// eligible even in the coarse phase so they can recover after opacity resets.
fn ellOf(pa: vec4<f32>, pb: vec4<f32>, flags: u32) -> Ell {
  var e: Ell;
  e.u = pa.x; e.v = pa.y; e.A = pa.z; e.B = pa.w; e.C = pb.x;
  e.D = e.A * e.C - e.B * e.B;
  let factor = 1.0 + f32((flags >> 8u) & 3u);
  let cut = max(CUT, min(CUT * factor, 0.25 * pb.y));
  e.t = 2.0 * log(max(pb.y, cut) / cut);
  e.hx = sqrt(max(0.0, e.t * e.C / e.D)); e.hy = sqrt(max(0.0, e.t * e.A / e.D));
  return e;
}
// its rows of tiles: first, past the last
fn ellRows(e: Ell, ty: u32) -> vec2<u32> {
  let a = clamp(ceil((e.v - e.hy - EPS - 15.0) / 16.0), 0.0, f32(ty));
  let b = clamp(floor((e.v + e.hy + EPS) / 16.0) + 1.0, 0.0, f32(ty));
  return vec2<u32>(u32(a), u32(b));
}
// the ellipse's left (s = −1) or right (s = 1) edge at height dy
fn ellX(e: Ell, dy: f32, s: f32) -> f32 { return (-e.B * dy + s * sqrt(max(0.0, e.A * e.t - e.D * dy * dy))) / e.A; }
// its tiles in row y: first, past the last (none when the second is not past the first)
fn ellSpan(e: Ell, y: u32, tx: u32) -> vec2<u32> {
  let lo = max(f32(y) * 16.0 - e.v, -e.hy); let hi = min(f32(y) * 16.0 + 15.0 - e.v, e.hy);
  if (lo > hi) { return vec2<u32>(0u, 0u); }
  var xl = min(ellX(e, lo, -1.0), ellX(e, hi, -1.0));
  var xr = max(ellX(e, lo, 1.0), ellX(e, hi, 1.0));
  // (the edge turns back at the leftmost and rightmost points: in the band, they are its ends)
  let dl = e.B * e.hx / e.C;
  if (lo <= dl && dl <= hi) { xl = -e.hx; }
  if (lo <= -dl && -dl <= hi) { xr = e.hx; }
  let a = clamp(ceil((e.u + xl - EPS - 15.0) / 16.0), 0.0, f32(tx));
  let b = clamp(floor((e.u + xr + EPS) / 16.0) + 1.0, 0.0, f32(tx));
  return vec2<u32>(u32(a), u32(b));
}
`;

const PROJECT = PRELUDE + ELLIPSE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> S: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> PJ: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> TL: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> DK: array<u32>;
@group(0) @binding(5) var<storage, read_write> DV: array<u32>;
@group(0) @binding(6) var<storage, read> SH: array<vec4<f32>>; // the angle term: 3 (r, g, b, 0) a splat

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  if (i >= u.cnt.x) { return; }
  PJ[3u * i + 1u] = vec4<f32>(0.0);
  TL[i] = vec4<u32>(0u);
  DK[i] = 0xffffffffu; DV[i] = i;
  let p = S[4u * i];
  let R0 = u.r0.xyz; let R1 = u.r1.xyz; let R2 = u.r2.xyz;
  let f = u.r0.w; let cx = u.r1.w; let cy = u.r2.w;
  let d = p.xyz - u.c.xyz;
  let X = dot(R0, d); let Y = dot(R1, d); let Z = dot(R2, d);
  if (Z < NEAR) { return; }
  let sv = S[4u * i + 1u];
  let c = cov3(sv, S[4u * i + 2u]);
  let W = f32(u.dim.x); let H = f32(u.dim.y);
  let limx = 1.3 * (W / 2.0 / f); let limy = 1.3 * (H / 2.0 / f);
  let xz = clamp(X / Z, -limx, limx); let yz = clamp(Y / Z, -limy, limy);
  let T0 = (f / Z) * R0 - (f * xz / Z) * R2;
  let T1 = (f / Z) * R1 - (f * yz / Z) * R2;
  let P0 = mt(c, T0); let P1 = mt(c, T1);
  // (the filters: 3D, then 2D)
  var s2 = 0.0;
  if (sv.w > 0.0) { s2 = MIP3 / (sv.w * sv.w); }
  let a0 = dot(P0, P0) + s2 * dot(T0, T0); let b = dot(P0, P1) + s2 * dot(T0, T1); let c0 = dot(P1, P1) + s2 * dot(T1, T1);
  let a = a0 + DILATE; let cc = c0 + DILATE;
  let det = a * cc - b * b;
  if (!(det > 0.0)) { return; }
  let uu = f * (X / Z) + cx; let vv = f * (Y / Z) + cy;
  var op = sqrt(k3of(c.e, s2)) / (1.0 + exp(-p.w));
  // (flag 64, drawing only, as the 3D view: from over M times (x2.y, viewFit) as far as the photos saw a
  // baked splat (ν kept as −ν), m times, its opacity × √(det with the blur (M / m)² as big / det): as
  // trained till then, from far off as Mip-Splatting's 2D filter, so splats finer than a pixel do not
  // add up too bright)
  if ((u.cnt.z & 64u) != 0u && sv.w < 0.0) {
    let M = max(1.0, u.x2.y); let m = -sv.w * Z / f;
    if (m > M) { let e = DILATE * (M * M) / (m * m); op *= sqrt(max(0.0, (a0 + e) * (c0 + e) - b * b) / det); }
  }
  if (!(finite(uu) && finite(vv) && finite(det) && finite(a) && finite(cc) && finite(p.w)) || op < CUT) { return; }
  // its tiles (ELLIPSE): counted here row by row, listed the same way (emit) from the same numbers
  let pa = vec4<f32>(uu, vv, cc / det, -b / det); let pb = vec4<f32>(a / det, op, Z, 0.0);
  let e = ellOf(pa, pb, u.cnt.z);
  if (!(finite(e.hx) && finite(e.hy))) { return; }
  let rows = ellRows(e, u.dim.w);
  var n = 0u;
  for (var y = rows.x; y < rows.y; y++) { let sp = ellSpan(e, y, u.dim.z); if (sp.y > sp.x) { n += sp.y - sp.x; } }
  if (n == 0u) { return; }
  // its colour from here (with the angle term)
  var col = S[4u * i + 3u].xyz;
  if ((u.cnt.z & 32u) != 0u) { let y = shY(p.xyz, u.c.xyz); let h0 = SH[3u * i]; let h1 = SH[3u * i + 1u]; let h2 = SH[3u * i + 2u]; col += h0.xyz * (y.x - h0.w) + h1.xyz * (y.y - h1.w) + h2.xyz * (y.z - h2.w); }
  PJ[3u * i] = pa;
  PJ[3u * i + 1u] = vec4<f32>(pb.x, op, Z, max(e.hx, e.hy)); // (w: its reach, px; 0: not seen)
  PJ[3u * i + 2u] = vec4<f32>(col, 0.0);
  TL[i] = vec4<u32>(0u, n, rows.x, rows.y);
  DK[i] = bitcast<u32>(Z); // (a positive float's bits sort as the float does)
}
`;

/**
 * The splats' list, nearest first (after the depth sort): each splat's count of tiles (gather), its
 * place in the list (a scan of those), the list's length and the sizes of the GPU's own later
 * dispatches (setup), and the entries (emit: a tile's number, the splat), left out past the room.
 */
const LIST = ELLIPSE + /* wgsl */ `
struct U { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, c: vec4<f32>, dim: vec4<u32>, cnt: vec4<u32>, lr0: vec4<f32>, lr1: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> TL: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> DV: array<u32>;
@group(0) @binding(3) var<storage, read_write> OFF: array<u32>;
@group(0) @binding(4) var<storage, read_write> K: array<u32>;
@group(0) @binding(5) var<storage, read_write> V: array<u32>;
@group(0) @binding(6) var<storage, read_write> CNT: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> INFO: array<u32>;
@group(0) @binding(8) var<storage, read_write> IND: array<u32>;
@group(0) @binding(9) var<storage, read> PJ: array<vec4<f32>>;

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x + gid.y * 65535u * 256u;
  if (j >= u.cnt.x) { return; }
  OFF[j] = TL[DV[j]].y;
}

@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x + gid.y * 65535u * 256u;
  if (j >= u.cnt.x) { return; }
  let s = DV[j]; let t = TL[s];
  if (t.y == 0u) { return; }
  let e = ellOf(PJ[3u * s], PJ[3u * s + 1u], u.cnt.z);
  var o = OFF[j]; let end = min(o + t.y, u.cnt.y);
  for (var y = t.z; y < t.w; y++) {
    let sp = ellSpan(e, y, u.dim.z);
    for (var x = sp.x; x < sp.y; x++) {
      if (o >= end) { return; } // (never past its own share, nor the room)
      K[o] = y * u.dim.z + x;
      V[o] = s;
      o++;
    }
  }
  // (a compiler's rounding here unlike the count's: the share's rest as no tile, sorted last)
  for (; o < end; o++) { K[o] = 0xffffffffu; V[o] = s; }
}

// an indirect dispatch's workgroups (two dimensions past 65535)
fn wgs(g: u32, at: u32) {
  if (g <= 65535u) { IND[at] = g; IND[at + 1u] = 1u; } else { IND[at] = 65535u; IND[at + 1u] = (g + 65534u) / 65535u; }
  IND[at + 2u] = 1u;
}
@compute @workgroup_size(1)
fn setup() {
  let n = u.cnt.x;
  var total = 0u;
  if (n > 0u) { total = OFF[n - 1u] + TL[DV[n - 1u]].y; }
  atomicStore(&CNT[0], total);
  atomicMax(&CNT[3], total);
  if (total > u.cnt.y) { atomicAdd(&CNT[4], 1u); }
  let m = min(total, u.cnt.y);
  let blocks = (m + ${BLOCK - 1}u) / ${BLOCK}u;
  // the tile sort's length, blocks and the tiles (slot 3), its counts' length (slot 4)
  INFO[${(3 * SLOT) / 4}] = m; INFO[${(3 * SLOT) / 4 + 1}] = blocks; INFO[${(3 * SLOT) / 4 + 2}] = u.dim.z * u.dim.w; INFO[${(4 * SLOT) / 4}] = 256u * blocks;
  wgs(blocks, 0u); wgs((256u * blocks + ${SB - 1}u) / ${SB}u, 3u); wgs((m + 255u) / 256u, 6u);
}
`;

/**
 * Radix sort (stable, least significant digit first): 8 bits a pass, each pass a count of each
 * block's digits (BLOCK keys a workgroup), a scan of the counts (SCAN), then each key to its place.
 * A key's place among its block's keys with the same digit: from a bit per thread for each digit
 * (shared memory), the bits below its own counted, so equal keys keep their order.
 */
const RADIX = /* wgsl */ `
@group(0) @binding(0) var<uniform> rp: vec4<u32>; // the digit's shift
@group(0) @binding(1) var<storage, read> L: array<u32>; // the keys, the blocks
@group(0) @binding(2) var<storage, read> KI: array<u32>;
@group(0) @binding(3) var<storage, read> VI: array<u32>;
@group(0) @binding(4) var<storage, read_write> KO: array<u32>;
@group(0) @binding(5) var<storage, read_write> VO: array<u32>;
@group(0) @binding(6) var<storage, read_write> H: array<u32>; // the counts, digit by digit, block by block
var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> masks: array<atomic<u32>, 2048>; // 256 digits × 8 words: a bit for each thread
var<workgroup> run: array<u32, 256>; // each digit's next place

@compute @workgroup_size(256)
fn sortCount(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let b = wg.x + wg.y * 65535u; let n = L[0]; let nb = L[1];
  if (b >= nb) { return; }
  atomicStore(&hist[li], 0u);
  workgroupBarrier();
  let base = b * ${BLOCK}u;
  for (var k = 0u; k < ${BLOCK / 256}u; k++) {
    let i = base + k * 256u + li;
    if (i < n) { atomicAdd(&hist[(KI[i] >> rp.x) & 255u], 1u); }
  }
  workgroupBarrier();
  H[li * nb + b] = atomicLoad(&hist[li]);
}

@compute @workgroup_size(256)
fn sortScatter(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let b = wg.x + wg.y * 65535u; let n = L[0]; let nb = L[1];
  if (b >= nb) { return; }
  run[li] = H[li * nb + b];
  let base = b * ${BLOCK}u;
  let word = li >> 5u; let bit = 1u << (li & 31u);
  for (var k = 0u; k < ${BLOCK / 256}u; k++) {
    for (var w = 0u; w < 8u; w++) { atomicStore(&masks[li * 8u + w], 0u); }
    workgroupBarrier();
    let i = base + k * 256u + li;
    let ok = i < n;
    var key = 0u; var d = 0u;
    if (ok) { key = KI[i]; d = (key >> rp.x) & 255u; atomicOr(&masks[d * 8u + word], bit); }
    workgroupBarrier();
    if (ok) {
      var rank = countOneBits(atomicLoad(&masks[d * 8u + word]) & (bit - 1u));
      for (var w = 0u; w < word; w++) { rank += countOneBits(atomicLoad(&masks[d * 8u + w])); }
      let o = run[d] + rank;
      KO[o] = key; VO[o] = VI[i];
    }
    workgroupBarrier();
    var c = 0u;
    for (var w = 0u; w < 8u; w++) { c += countOneBits(atomicLoad(&masks[li * 8u + w])); }
    run[li] += c;
    workgroupBarrier();
  }
}
`;

/**
 * Exclusive prefix sums of D (length L[0]), in place: each workgroup's SB values summed
 * (scanReduce), those sums scanned by one workgroup (scanTop), then each workgroup's values scanned
 * from its sum's place (scanDown).
 */
const SCAN = /* wgsl */ `
@group(0) @binding(0) var<storage, read> L: array<u32>;
@group(0) @binding(1) var<storage, read_write> D: array<u32>;
@group(0) @binding(2) var<storage, read_write> P: array<u32>;
var<workgroup> sh: array<u32, 256>;

// sh scanned (inclusive) across the workgroup
fn scanShared(li: u32) {
  for (var o = 1u; o < 256u; o = o << 1u) {
    workgroupBarrier();
    var v = 0u;
    if (li >= o) { v = sh[li - o]; }
    workgroupBarrier();
    sh[li] += v;
  }
  workgroupBarrier();
}

@compute @workgroup_size(256)
fn scanReduce(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let w = wg.x + wg.y * 65535u; let n = L[0];
  if (w * ${SB}u >= n) { return; }
  let base = w * ${SB}u + li * ${SB / 256}u;
  var s = 0u;
  for (var k = 0u; k < ${SB / 256}u; k++) { if (base + k < n) { s += D[base + k]; } }
  sh[li] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h >> 1u) {
    if (li < h) { sh[li] += sh[li + h]; }
    workgroupBarrier();
  }
  if (li == 0u) { P[w] = sh[0]; }
}

@compute @workgroup_size(256)
fn scanTop(@builtin(local_invocation_index) li: u32) {
  let m = (L[0] + ${SB - 1}u) / ${SB}u;
  var carry = 0u;
  for (var b = 0u; b < m; b += 256u) {
    let i = b + li;
    var v = 0u;
    if (i < m) { v = P[i]; }
    sh[li] = v;
    scanShared(li);
    if (i < m) { P[i] = carry + sh[li] - v; }
    carry += sh[255];
    workgroupBarrier();
  }
}

@compute @workgroup_size(256)
fn scanDown(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let w = wg.x + wg.y * 65535u; let n = L[0];
  if (w * ${SB}u >= n) { return; }
  let base = w * ${SB}u + li * ${SB / 256}u;
  var v: array<u32, ${SB / 256}>;
  var s = 0u;
  for (var k = 0u; k < ${SB / 256}u; k++) { var x = 0u; if (base + k < n) { x = D[base + k]; } v[k] = x; s += x; }
  sh[li] = s;
  scanShared(li);
  var at = P[w] + sh[li] - s;
  for (var k = 0u; k < ${SB / 256}u; k++) { if (base + k < n) { D[base + k] = at; } at += v[k]; }
}
`;

/**
 * Each photo's exposure: a gain (its log) and an offset for each colour, which the drawing is put
 * through before it is compared with the photo, learned with the splats (Adam) and drawn back
 * towards none. The splats keep the colours the photos have in common. expoGrad: the loss's
 * gradients by the photo's six (summed, fixed point) and, through the gain, by the drawing's
 * colours (for the backward pass); expoUpdate: Adam's step for the photo. Per photo, 6 vec4: gain,
 * offset, their first moments, second moments (w of the first: the photo's steps so far).
 */
const EXPO = /* wgsl */ `
struct U { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, c: vec4<f32>, dim: vec4<u32>, cnt: vec4<u32>, lr0: vec4<f32>, lr1: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> PX: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> EX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> EG: array<atomic<u32>>;
var<workgroup> red: array<f32, 1536>;
const SC = 1024.0;
const LR = 0.002;
const REG = 0.05; // (the pull towards no change, a mean pixel's worth)

fn add64(i: u32, lo: u32, hi: u32) {
  let old = atomicAdd(&EG[i], lo);
  var h = hi;
  if (old + lo < old) { h = h + 1u; }
  if (h != 0u) { atomicAdd(&EG[i + 1u], h); }
}
fn addX(i: u32, x: f32) {
  if (abs(x) < 2147483000.0) {
    let v = i32(round(x));
    if (v == 0) { return; }
    var hi = 0u;
    if (v < 0) { hi = 0xffffffffu; }
    add64(i, bitcast<u32>(v), hi);
    return;
  }
  let hi = floor(x / 4294967296.0);
  add64(i, u32(clamp(x - hi * 4294967296.0, 0.0, 4294967295.0)), bitcast<u32>(i32(hi)));
}
fn get64(i: u32) -> f32 {
  let lo = atomicLoad(&EG[i]); let hi = bitcast<i32>(atomicLoad(&EG[i + 1u]));
  return (f32(hi) * 4294967296.0 + f32(lo)) / SC;
}

@compute @workgroup_size(256)
fn expoGrad(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let q = (wg.x + wg.y * 65535u) * 256u + li;
  let v = u.cnt.w;
  var c = array<f32, 6>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (q < u.dim.x * u.dim.y) {
    let a = exp(EX[6u * v].xyz); let b = EX[6u * v + 1u].xyz;
    let p0 = PX[2u * q]; let p1 = PX[2u * q + 1u];
    let raw = (vec3<f32>(p0.z, p0.w, p1.w) - b) / a;
    let g = p1.xyz;
    let ga = g * raw * a;
    c = array<f32, 6>(ga.x, ga.y, ga.z, g.x, g.y, g.z);
    PX[2u * q + 1u] = vec4<f32>(g * a, p1.w);
  }
  for (var k = 0u; k < 6u; k++) { red[256u * k + li] = c[k]; }
  workgroupBarrier();
  for (var h = 128u; h > 0u; h = h >> 1u) {
    if (li < h) { for (var k = 0u; k < 6u; k++) { red[256u * k + li] += red[256u * k + li + h]; } }
    workgroupBarrier();
  }
  if (li < 6u) { addX(2u * li, red[256u * li] * SC); }
}

@compute @workgroup_size(1)
fn expoUpdate() {
  let v = u.cnt.w; let o = 6u * v;
  let t = EX[o + 2u].w + 1.0;
  let reg = REG * 3.0 * f32(u.dim.x * u.dim.y);
  var g = vec4<f32>(0.0); var h = vec4<f32>(0.0);
  for (var k = 0u; k < 3u; k++) { g[k] = get64(2u * k); h[k] = get64(6u + 2u * k); }
  g += 2.0 * reg * EX[o]; h += 2.0 * reg * EX[o + 1u];
  let m1 = 0.9 * EX[o + 2u] + 0.1 * g; let m2 = 0.9 * EX[o + 3u] + 0.1 * h;
  let v1 = 0.999 * EX[o + 4u] + 0.001 * g * g; let v2 = 0.999 * EX[o + 5u] + 0.001 * h * h;
  let c1 = 1.0 - pow(0.9, t); let c2 = 1.0 - pow(0.999, t);
  EX[o] = vec4<f32>((EX[o] - LR * (m1 / c1) / (sqrt(v1 / c2) + 1e-15)).xyz, 0.0);
  EX[o + 1u] = vec4<f32>((EX[o + 1u] - LR * (m2 / c1) / (sqrt(v2 / c2) + 1e-15)).xyz, 0.0);
  EX[o + 2u] = vec4<f32>(m1.xyz, t); EX[o + 3u] = m2; EX[o + 4u] = v1; EX[o + 5u] = v2;
  for (var k = 0u; k < 12u; k++) { atomicStore(&EG[k], 0u); }
}
`;

/**
 * A photo made smaller (sh.z times, for the early steps): each pixel the mean of its block (of the
 * pixels in the photo's mask, when some are), in the mask when half its block is.
 */
const SHRINK = /* wgsl */ `
@group(0) @binding(0) var<uniform> sh: vec4<u32>; // the photo's width, height; times smaller; the small width
@group(0) @binding(1) var<storage, read> SRC: array<u32>;
@group(0) @binding(2) var<storage, read_write> DST: array<u32>;
@compute @workgroup_size(256)
fn shrink(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  let k = sh.z; let sw = sh.w; let shh = (sh.y + k - 1u) / k;
  if (i >= sw * shh) { return; }
  let x0 = (i % sw) * k; let y0 = (i / sw) * k;
  var all = vec3<f32>(0.0); var inside = vec3<f32>(0.0); var c = 0u; var m = 0u;
  for (var y = y0; y < min(y0 + k, sh.y); y++) {
    for (var x = x0; x < min(x0 + k, sh.x); x++) {
      let p = SRC[y * sh.x + x];
      let col = vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
      all += col; c++;
      if ((p >> 24u) > 127u) { inside += col; m++; }
    }
  }
  var col = all / f32(max(c, 1u));
  if (m > 0u) { col = inside / f32(m); }
  let q = vec3<u32>(round(clamp(col, vec3<f32>(0.0), vec3<f32>(255.0))));
  var a = 0u;
  if (2u * m >= c && m > 0u) { a = 255u; }
  DST[i] = q.x | (q.y << 8u) | (q.z << 16u) | (a << 24u);
}
`;

/** Where each tile's run of the sorted list starts and ends (L[0]: the list's length). */
const RANGES = /* wgsl */ `
@group(0) @binding(0) var<storage, read> L: array<u32>;
@group(0) @binding(1) var<storage, read> K: array<u32>;
// (a tile's start and end as two words: one thread writes the start, another the end, and a write to
// half of a vec2 can store the whole of it, so that one would undo the other, as on an iPhone)
@group(0) @binding(2) var<storage, read_write> RG: array<u32>;
@compute @workgroup_size(256)
fn ranges(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x + gid.y * 65535u * 256u;
  let n = L[0];
  if (i >= n) { return; }
  let t = K[i];
  if (t >= L[2]) { return; } // (an entry of no tile: see emit)
  if (i == 0u || K[i - 1u] != t) { RG[2u * t] = i; }
  if (i == n - 1u || K[i + 1u] != t) { RG[2u * t + 1u] = i + 1u; }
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
@group(0) @binding(8) var<storage, read> EX: array<vec4<f32>>; // each photo's exposure (EXPO)
// the depth guide (flag 16): each pixel's Σ weight × depth (forward), each block's gradient and target (DEPTH)
@group(0) @binding(9) var<storage, read_write> DZ: array<f32>;
@group(0) @binding(10) var<storage, read> DG: array<vec2<f32>>;

const BB = 128u; // the backward pass's batch
const SC = 32768.0; // fixed point for the sums
// Speedy-Splat's score (mode 3): a pixel's share is (opacity × the picture's sum's gradient by the
// splat's alpha)², capped at 8 (no tile overflows its 32-bit sums) and × 16 (small shares kept)
fn scoreOf(x: f32) -> f32 { return min(8.0, x * x) * 16.0; }
// growth by error: how badly a pixel is drawn (its mean colour difference past 0.04, so that the
// noise of a texture no splat could follow counts for little), × 16 as the score
fn errShare(d: vec3<f32>) -> f32 { return max(0.0, (d.x + d.y + d.z) / 3.0 - 0.04) * 16.0; }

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
var<workgroup> sZ: array<f32, ${N}>;       // depth (the depth guide's)

fn load(e: u32, end: u32, li: u32) {
  if (e < end) {
    let s = V[e];
    let b = PJ[3u * s + 1u]; let c = PJ[3u * s + 2u];
    sE[li] = s; sA[li] = PJ[3u * s]; sB[li] = vec4<f32>(b.x, b.y, c.x, c.y); sb[li] = c.z; sZ[li] = b.z;
  }
}
`;

// the forward pass's end (both kinds): the pixel's colour, the loss against the photo
const FORWARD_END = /* wgsl */ `
  if (!inside) { return; }
  let q = py * u.dim.x + px;
  let raw = col + vec3<f32>(T * u.c.w);
  // (as the photo's exposure would have it: each colour's gain and offset, learned with the splats)
  var out = raw;
  if ((u.cnt.z & 2u) != 0u) { out = exp(EX[6u * u.cnt.w].xyz) * raw + EX[6u * u.cnt.w + 1u].xyz; }
  // the loss against the photo (its alpha: the mask)
  let ph = rgba(IMG[q]);
  var g = vec3<f32>(0.0);
  if (ph.w > 0.5) {
    let dd = out - ph.xyz;
    g = sign(dd);
    // (mode 3, Speedy-Splat's score: the loss the picture's sum, its gradient one everywhere)
    if (u.lr1.w > 2.5) { g = vec3<f32>(1.0); } else {
      atomicAdd(&CNT[1], u32(round((abs(dd.x) + abs(dd.y) + abs(dd.z)) * 64.0)));
      atomicAdd(&CNT[2], 1u);
    }
  }
  PX[2u * q] = vec4<f32>(T, f32(last), out.x, out.y);
  PX[2u * q + 1u] = vec4<f32>(g, out.z);
  if ((u.cnt.z & 16u) != 0u) { DZ[q] = z; }
  if (u.lr1.w > 1.5 && u.lr1.w < 2.5) { PX[2u * q] = vec4<f32>(raw, T); }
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
  var T = 1.0; var col = vec3<f32>(0.0); var z = 0.0; var last = 0u; var done = !inside;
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
      z += sZ[j] * (al * T);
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
  // (growth by error, FastGS's idea: each splat's share of the badly drawn pixels, in the tenth sum)
  let errGrow = (u.cnt.z & 4u) != 0u;
  var perr = 0.0;
  if (inside) {
    let q = py * u.dim.x + px;
    let a = PX[2u * q]; let b = PX[2u * q + 1u];
    T = a.x; last = u32(a.y); g = b.xyz;
    if (errGrow) { let ph = rgba(IMG[q]); if (ph.w > 0.5) { perr = errShare(abs(vec3<f32>(a.z, a.w, b.w) - ph.xyz)); } }
  }
  var behind = vec3<f32>(T * u.c.w);
  // (the depth guide: a fourth colour, each splat's (depth − P) / P against its block's target P,
  // nothing behind; gz its gradient, 0 where there is no guide)
  var gz = 0.0; var Pz = 1.0; var az = 0.0;
  if (inside && (u.cnt.z & 16u) != 0u && rgba(IMG[py * u.dim.x + px]).w > 0.5) {
    let kb = u.x0.x / f32(u.x1.w);
    let bx = min(u32((f32(px) + 0.5) * kb), u.x1.y - 1u); let by = min(u32((f32(py) + 0.5) * kb), u.x1.z - 1u);
    let dg = DG[by * u.x1.y + bx];
    if (dg.y > 0.0) { gz = dg.x; Pz = dg.y; }
  }
  let nb = (r.y - r.x + BB - 1u) / BB;
  // (mode 3: only the score, in the tenth sum: see SCORE)
  let score = u.lr1.w > 2.5;
`;

// backward, first choice: each batch's sums in shared memory with atomic adds (fixed point)
const BACKWARD_ATOMIC = /* wgsl */ `
var<workgroup> acc: array<atomic<i32>, 1280>; // 10 per splat of its batch
@compute @workgroup_size(16, 16)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
${BACK_START}
  for (var bi = 0u; bi < nb; bi++) {
    let b = nb - 1u - bi;
    workgroupBarrier();
    if (li < BB) {
      load(r.x + b * BB + li, r.y, li);
      for (var k = 0u; k < 10u; k++) { atomicStore(&acc[10u * li + k], 0); }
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
      var dAl = dot(g, c * Tb - behind / (1.0 - al));
      if (gz != 0.0) { let cz = (sZ[j] - Pz) / Pz; dAl += gz * (cz * Tb - az / (1.0 - al)); az += cz * (al * Tb); }
      let dc = g * (al * Tb);
      behind += c * (al * Tb);
      T = Tb;
      if (score) { atomicAdd(&acc[10u * j + 9u], i32(round(scoreOf(a0 * dAl) * SC))); continue; }
      if (errGrow) { atomicAdd(&acc[10u * j + 9u], i32(round(al * Tb * perr * SC))); }
      atomicAdd(&acc[10u * j + 6u], i32(round(dc.x * SC)));
      atomicAdd(&acc[10u * j + 7u], i32(round(dc.y * SC)));
      atomicAdd(&acc[10u * j + 8u], i32(round(dc.z * SC)));
      if (raw > ALPHA_MAX) { continue; }
      let dP = dAl * a0 * G0;
      atomicAdd(&acc[10u * j + 5u], i32(round(dAl * G0 * SC)));
      let gu = dP * -(A.z * d.x + A.w * d.y); let gv = dP * -(Cc * d.y + A.w * d.x);
      atomicAdd(&acc[10u * j], i32(round(gu * SC)));
      atomicAdd(&acc[10u * j + 1u], i32(round(gv * SC)));
      if (!errGrow) { atomicAdd(&acc[10u * j + 9u], i32(round(length(vec2<f32>(gu, gv)) * SC))); }
      // (the shape's, scaled to about one: × A, √(A Cc), Cc)
      atomicAdd(&acc[10u * j + 2u], i32(round(dP * -0.5 * d.x * d.x * A.z * SC)));
      atomicAdd(&acc[10u * j + 3u], i32(round(dP * -d.x * d.y * sqrt(A.z * Cc) * SC)));
      atomicAdd(&acc[10u * j + 4u], i32(round(dP * -0.5 * d.y * d.y * Cc * SC)));
    }
    workgroupBarrier();
    if (li < BB && r.x + b * BB + li < r.y) {
      let s = sE[li];
      for (var k = 0u; k < 10u; k++) { addI(20u * s + 2u * k, atomicLoad(&acc[10u * li + k])); }
    }
  }
}
`;

// backward, second choice (no atomics in shared memory): splat by splat, every pixel's share
// summed over the tile in shared memory, halving each round
const BACKWARD_REDUCE = /* wgsl */ `
var<workgroup> red: array<f32, 2560>; // 10 × 256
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
      var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0; var v4 = 0.0; var v5 = 0.0; var v6 = 0.0; var v7 = 0.0; var v8 = 0.0; var v9 = 0.0;
      let A = sA[j]; let d = A.xy - pf; let Cc = sB[j].x; let a0 = sB[j].y;
      let power = -0.5 * (A.z * d.x * d.x + Cc * d.y * d.y) - A.w * d.x * d.y;
      if (b * BB + j < last && power <= 0.0) {
        let G0 = exp(power); let raw = a0 * G0; let al = min(ALPHA_MAX, raw);
        if (al >= ALPHA_MIN) {
          let Tb = T / (1.0 - al);
          let c = vec3<f32>(sB[j].z, sB[j].w, sb[j]);
          var dAl = dot(g, c * Tb - behind / (1.0 - al));
          if (gz != 0.0) { let cz = (sZ[j] - Pz) / Pz; dAl += gz * (cz * Tb - az / (1.0 - al)); az += cz * (al * Tb); }
          let dc = g * (al * Tb);
          behind += c * (al * Tb);
          T = Tb;
          v6 = dc.x; v7 = dc.y; v8 = dc.z;
          if (errGrow) { v9 = al * Tb * perr; }
          if (score) { v9 = scoreOf(a0 * dAl); } else if (raw <= ALPHA_MAX) {
            let dP = dAl * a0 * G0;
            v5 = dAl * G0;
            v0 = dP * -(A.z * d.x + A.w * d.y);
            v1 = dP * -(Cc * d.y + A.w * d.x);
            if (!errGrow) { v9 = length(vec2<f32>(v0, v1)); }
            v2 = dP * -0.5 * d.x * d.x * A.z;
            v3 = dP * -d.x * d.y * sqrt(A.z * Cc);
            v4 = dP * -0.5 * d.y * d.y * Cc;
          }
        }
      }
      red[li] = v0; red[256u + li] = v1; red[512u + li] = v2; red[768u + li] = v3; red[1024u + li] = v4;
      red[1280u + li] = v5; red[1536u + li] = v6; red[1792u + li] = v7; red[2048u + li] = v8; red[2304u + li] = v9;
      workgroupBarrier();
      for (var h = 128u; h > 0u; h = h >> 1u) {
        if (li < h) {
          for (var k = 0u; k < 10u; k++) { red[256u * k + li] += red[256u * k + li + h]; }
        }
        workgroupBarrier();
      }
      if (li < 10u) { addX(20u * sE[j] + 2u * li, red[256u * li] * SC); }
      workgroupBarrier();
    }
  }
}
`;

// backward, quickest (where the GPU has subgroups: Chrome and Edge 134 on): as the first choice,
// but each pixel's shares summed across its subgroup (32 pixels on most PC GPUs) first, and added
// in shared memory once a subgroup, not once a pixel: a tile's pixels add to the same splat's sums
// at the same moment, and atomic adds to one place wait for each other. Splats a subgroup's pixels
// do not touch (most, in most tiles) cost no adds at all
const BACKWARD_SUBGROUP = /* wgsl */ `
var<workgroup> acc: array<atomic<i32>, 1280>; // 10 per splat of its batch
fn put(o: u32, x: f32) { atomicAdd(&acc[o], i32(round(x * SC))); }
@compute @workgroup_size(16, 16)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) sl: u32) {
${BACK_START}
  for (var bi = 0u; bi < nb; bi++) {
    let b = nb - 1u - bi;
    workgroupBarrier();
    if (li < BB) {
      load(r.x + b * BB + li, r.y, li);
      for (var k = 0u; k < 10u; k++) { atomicStore(&acc[10u * li + k], 0); }
    }
    workgroupBarrier();
    let m = min(BB, r.y - r.x - b * BB);
    for (var jj = 0u; jj < m; jj++) {
      let j = m - 1u - jj;
      var dc = vec3<f32>(0.0); var s01 = vec2<f32>(0.0); var s234 = vec3<f32>(0.0); var s59 = vec2<f32>(0.0);
      var hit = false; var shape = false;
      let A = sA[j]; let d = A.xy - pf; let Cc = sB[j].x; let a0 = sB[j].y;
      let power = -0.5 * (A.z * d.x * d.x + Cc * d.y * d.y) - A.w * d.x * d.y;
      if (b * BB + j < last && power <= 0.0) {
        let G0 = exp(power); let raw = a0 * G0; let al = min(ALPHA_MAX, raw);
        if (al >= ALPHA_MIN) {
          hit = true;
          let Tb = T / (1.0 - al);
          let c = vec3<f32>(sB[j].z, sB[j].w, sb[j]);
          var dAl = dot(g, c * Tb - behind / (1.0 - al));
          if (gz != 0.0) { let cz = (sZ[j] - Pz) / Pz; dAl += gz * (cz * Tb - az / (1.0 - al)); az += cz * (al * Tb); }
          dc = g * (al * Tb);
          behind += c * (al * Tb);
          T = Tb;
          if (errGrow) { shape = true; s59 = vec2<f32>(0.0, al * Tb * perr); }
          if (score) { shape = true; s59 = vec2<f32>(0.0, scoreOf(a0 * dAl)); } else if (raw <= ALPHA_MAX) {
            shape = true;
            let dP = dAl * a0 * G0;
            s01 = vec2<f32>(dP * -(A.z * d.x + A.w * d.y), dP * -(Cc * d.y + A.w * d.x));
            s234 = vec3<f32>(dP * -0.5 * d.x * d.x * A.z, dP * -d.x * d.y * sqrt(A.z * Cc), dP * -0.5 * d.y * d.y * Cc);
            s59 = vec2<f32>(dAl * G0, select(length(s01), s59.y, errGrow));
          }
        }
      }
      // (the subgroup agrees on these branches: all its pixels go the same way)
      if (subgroupAny(hit)) {
        let tc = subgroupAdd(dc);
        if (sl == 0u) { put(10u * j + 6u, tc.x); put(10u * j + 7u, tc.y); put(10u * j + 8u, tc.z); }
        if (subgroupAny(shape)) {
          let t01 = subgroupAdd(s01); let t234 = subgroupAdd(s234); let t59 = subgroupAdd(s59);
          if (sl == 0u) {
            put(10u * j, t01.x); put(10u * j + 1u, t01.y);
            put(10u * j + 2u, t234.x); put(10u * j + 3u, t234.y); put(10u * j + 4u, t234.z);
            put(10u * j + 5u, t59.x); put(10u * j + 9u, t59.y);
          }
        }
      }
    }
    workgroupBarrier();
    if (li < BB && r.x + b * BB + li < r.y) {
      let s = sE[li];
      for (var k = 0u; k < 10u; k++) { addI(20u * s + 2u * k, atomicLoad(&acc[10u * li + k])); }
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
  var T = 1.0; var col = vec3<f32>(0.0); var z = 0.0; var last = 0u;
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
      z += B.z * (al * T);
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
    var dAl = dot(g, c * Tb - behind / (1.0 - al));
    if (gz != 0.0) { let cz = (B.z - Pz) / Pz; dAl += gz * (cz * Tb - az / (1.0 - al)); az += cz * (al * Tb); }
    let dc = g * (al * Tb);
    behind += c * (al * Tb);
    T = Tb;
    let o = 20u * s;
    if (score) { addX(o + 18u, scoreOf(a0 * dAl) * SC); continue; }
    if (errGrow) { addX(o + 18u, al * Tb * perr * SC); }
    addX(o + 12u, dc.x * SC); addX(o + 14u, dc.y * SC); addX(o + 16u, dc.z * SC);
    if (raw > ALPHA_MAX) { continue; }
    let dP = dAl * a0 * G0;
    addX(o + 10u, dAl * G0 * SC);
    let gu = dP * -(A.z * d.x + A.w * d.y); let gv = dP * -(Cc * d.y + A.w * d.x);
    addX(o, gu * SC);
    addX(o + 2u, gv * SC);
    if (!errGrow) { addX(o + 18u, length(vec2<f32>(gu, gv)) * SC); }
    // (the shape's, scaled to about one: × A, √(A Cc), Cc)
    addX(o + 4u, dP * -0.5 * d.x * d.x * A.z * SC);
    addX(o + 6u, dP * -d.x * d.y * sqrt(A.z * Cc) * SC);
    addX(o + 8u, dP * -0.5 * d.y * d.y * Cc * SC);
  }
}
`;

// (the forward pass with batches of 256; the backward kinds 128, BB: within 16 KB of shared memory)
const RASTER = rasterHead(256) + FORWARD;
const BB_N = 128;
const RASTER1 = rasterHead(BB_N) + BACKWARD_ATOMIC;
const RASTER2 = rasterHead(BB_N) + BACKWARD_REDUCE;
const RASTER3 = rasterBase + FORWARD_SIMPLE + BACKWARD_SIMPLE;
// (subgroups switched on, and the check that their calls are where all a subgroup's pixels make
// them switched off: the branches they are in are the same for a whole subgroup, which the check
// cannot see)
const RASTER4 = 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' + rasterHead(BB_N) + BACKWARD_SUBGROUP;

/**
 * D-SSIM's part of the loss, after the forward pass (which keeps each pixel's colour): SSIM per
 * colour in an 11 × 11 Gaussian window (σ 1.5; zeros past the edges), as splat.js ssimCPU. A
 * workgroup per 16 × 16 tile, its pixels and a 5-pixel border through shared memory, one colour at
 * a time. ssimA: each window's statistics (blurs of x, y, x², y², xy: across, then down) and SSIM's
 * derivatives by them where the photo's mask is (half floats, 5 words a pixel); ssimB: those blurred
 * back, the gradient by each pixel, and the loss's gradient: (1 − w) · L1's + w · D-SSIM's.
 */
const SSIM = /* wgsl */ `
struct U { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, c: vec4<f32>, dim: vec4<u32>, cnt: vec4<u32>, lr0: vec4<f32>, lr1: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> IMG: array<u32>;
@group(0) @binding(2) var<storage, read_write> PX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> SM: array<u32>;
var<private> WS: array<f32, 11> = array<f32, 11>(${SSIM_W.map((w) => w.toPrecision(9)).join(', ')});
const C1 = 0.0001;
const C2 = 0.0009;
const KS = ${SSIM_WEIGHT};
var<workgroup> ia: array<f32, 676>;  // 26 × 26: the drawing
var<workgroup> ib: array<f32, 676>;  // the photo
var<workgroup> hz: array<f32, 2080>; // 26 × 16 × 5: blurred across
var<workgroup> mp: array<f32, 2028>; // 26 × 26 × 3: the derivatives
var<workgroup> hb: array<f32, 1248>; // 26 × 16 × 3: blurred across

fn photo(x: u32, c: u32) -> f32 { return f32((x >> (8u * c)) & 255u) / 255.0; }
// the forward pass's colour of pixel q
fn drawn(q: u32, c: u32) -> f32 {
  if (c == 0u) { return PX[2u * q].z; }
  if (c == 1u) { return PX[2u * q].w; }
  return PX[2u * q + 1u].w;
}
// pixel q's derivative i (colour c's: 3c, 3c + 1, 3c + 2)
fn dmap(q: u32, i: u32) -> f32 { return unpack2x16float(SM[5u * q + i / 2u])[i % 2u]; }

@compute @workgroup_size(16, 16)
fn ssimA(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let ox = i32(wg.x * 16u) - 5; let oy = i32(wg.y * 16u) - 5;
  let px = wg.x * 16u + l.x; let py = wg.y * 16u + l.y;
  let inside = px < u.dim.x && py < u.dim.y;
  var q = 0u; var masked = false;
  if (inside) { q = py * u.dim.x + px; masked = (IMG[q] >> 24u) > 127u; }
  var out = array<f32, 10>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  for (var c = 0u; c < 3u; c++) {
    workgroupBarrier();
    for (var k = li; k < 676u; k += 256u) {
      let x = ox + i32(k % 26u); let y = oy + i32(k / 26u);
      var a = 0.0; var b = 0.0;
      if (x >= 0 && y >= 0 && x < i32(u.dim.x) && y < i32(u.dim.y)) { let p = u32(y) * u.dim.x + u32(x); a = drawn(p, c); b = photo(IMG[p], c); }
      ia[k] = a; ib[k] = b;
    }
    workgroupBarrier();
    for (var k = li; k < 416u; k += 256u) {
      let o = (k / 16u) * 26u + k % 16u;
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0; var s3 = 0.0; var s4 = 0.0;
      for (var t = 0u; t < 11u; t++) {
        let w = WS[t]; let a = ia[o + t]; let b = ib[o + t];
        s0 += w * a; s1 += w * b; s2 += w * a * a; s3 += w * b * b; s4 += w * a * b;
      }
      hz[5u * k] = s0; hz[5u * k + 1u] = s1; hz[5u * k + 2u] = s2; hz[5u * k + 3u] = s3; hz[5u * k + 4u] = s4;
    }
    workgroupBarrier();
    if (masked) {
      var m1 = 0.0; var m2 = 0.0; var s11 = 0.0; var s22 = 0.0; var s12 = 0.0;
      for (var t = 0u; t < 11u; t++) {
        let o = 5u * ((l.y + t) * 16u + l.x); let w = WS[t];
        m1 += w * hz[o]; m2 += w * hz[o + 1u]; s11 += w * hz[o + 2u]; s22 += w * hz[o + 3u]; s12 += w * hz[o + 4u];
      }
      let A1 = 2.0 * m1 * m2 + C1; let A2 = 2.0 * (s12 - m1 * m2) + C2;
      let B1 = m1 * m1 + m2 * m2 + C1; let B2 = s11 - m1 * m1 + s22 - m2 * m2 + C2;
      let D = B1 * B2; let S = A1 * A2 / D;
      out[3u * c] = (2.0 * m2 * (A2 - A1) - 2.0 * m1 * (B2 - B1) * S) / D;
      out[3u * c + 1u] = -S / B2;
      out[3u * c + 2u] = 2.0 * A1 / D;
    }
  }
  if (inside) {
    for (var k = 0u; k < 5u; k++) { SM[5u * q + k] = pack2x16float(vec2<f32>(out[2u * k], out[2u * k + 1u])); }
  }
}

@compute @workgroup_size(16, 16)
fn ssimB(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let ox = i32(wg.x * 16u) - 5; let oy = i32(wg.y * 16u) - 5;
  let px = wg.x * 16u + l.x; let py = wg.y * 16u + l.y;
  let inside = px < u.dim.x && py < u.dim.y;
  var q = 0u;
  if (inside) { q = py * u.dim.x + px; }
  var gs = vec3<f32>(0.0);
  for (var c = 0u; c < 3u; c++) {
    workgroupBarrier();
    for (var k = li; k < 676u; k += 256u) {
      let x = ox + i32(k % 26u); let y = oy + i32(k / 26u);
      var a = 0.0; var b = 0.0; var d = 0.0;
      if (x >= 0 && y >= 0 && x < i32(u.dim.x) && y < i32(u.dim.y)) { let p = u32(y) * u.dim.x + u32(x); a = dmap(p, 3u * c); b = dmap(p, 3u * c + 1u); d = dmap(p, 3u * c + 2u); }
      mp[3u * k] = a; mp[3u * k + 1u] = b; mp[3u * k + 2u] = d;
    }
    workgroupBarrier();
    for (var k = li; k < 416u; k += 256u) {
      let o = (k / 16u) * 26u + k % 16u;
      var s0 = 0.0; var s1 = 0.0; var s2 = 0.0;
      for (var t = 0u; t < 11u; t++) { let w = WS[t]; let m = 3u * (o + t); s0 += w * mp[m]; s1 += w * mp[m + 1u]; s2 += w * mp[m + 2u]; }
      hb[3u * k] = s0; hb[3u * k + 1u] = s1; hb[3u * k + 2u] = s2;
    }
    workgroupBarrier();
    if (inside) {
      var g0 = 0.0; var g1 = 0.0; var g2 = 0.0;
      for (var t = 0u; t < 11u; t++) { let o = 3u * ((l.y + t) * 16u + l.x); let w = WS[t]; g0 += w * hb[o]; g1 += w * hb[o + 1u]; g2 += w * hb[o + 2u]; }
      gs[c] = g0 + 2.0 * drawn(q, c) * g1 + photo(IMG[q], c) * g2;
    }
  }
  if (inside) {
    let g = PX[2u * q + 1u];
    PX[2u * q + 1u] = vec4<f32>((1.0 - KS) * g.xyz - KS * gs, g.w);
  }
}
`;

// the depth guide's gradient (splat.js depthLossCPU), after the forward pass: a thread per block of
// the photo (B px at full size: at this size those pixels whose full-size centre falls in it), its
// mean of Σ weight × (depth − P) / P over the pixels in the mask, against the target P, past the
// tolerance (the larger of x0.w and x2.x / P). Out: (gradient, P) per block, the gradient 0 where
// there is none. Counts: CNT[6] blocks with a target, CNT[5] those past the tolerance
const DEPTH = PRELUDE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> IMG: array<u32>;
@group(0) @binding(2) var<storage, read> PX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> DZ: array<f32>;
@group(0) @binding(4) var<storage, read> PRIOR: array<f32>;
@group(0) @binding(5) var<storage, read_write> DG: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> CNT: array<atomic<u32>>;
@compute @workgroup_size(64)
fn depthGrad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gw = u.x1.y; let c = gid.x;
  if (c >= gw * u.x1.z) { return; }
  let P = PRIOR[u.x1.x + c];
  DG[c] = vec2<f32>(0.0, P);
  if (P <= 0.0) { return; }
  // (pixel x is in block floor((x + ½) k / B): from ceil(b B / k − ½) to before ceil((b + 1) B / k − ½))
  let Bk = f32(u.x1.w) / u.x0.x; let bx = f32(c % gw); let by = f32(c / gw);
  let x0 = u32(max(0.0, ceil(bx * Bk - 0.5))); let x1 = min(u.dim.x, u32(max(0.0, ceil((bx + 1.0) * Bk - 0.5))));
  let y0 = u32(max(0.0, ceil(by * Bk - 0.5))); let y1 = min(u.dim.y, u32(max(0.0, ceil((by + 1.0) * Bk - 0.5))));
  var sum = 0.0; var N = 0u;
  for (var y = y0; y < y1; y++) {
    for (var x = x0; x < x1; x++) {
      let q = y * u.dim.x + x;
      if ((IMG[q] >> 24u) < 128u) { continue; }
      sum += (DZ[q] - (1.0 - PX[2u * q].x) * P) / P; N++;
    }
  }
  if (N == 0u) { return; }
  atomicAdd(&CNT[6], 1u);
  let R = sum / f32(N); let t = max(u.x0.w, u.x2.x / P); let a = abs(R);
  if (a <= t) { return; }
  atomicAdd(&CNT[5], 1u);
  DG[c] = vec2<f32>(u.x0.z * sign(R) * min(1.0, (a - t) / t), P);
}
`;

const UPDATE = PRELUDE + /* wgsl */ `
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> S: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> M: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> PJ: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> G: array<u32>;
@group(0) @binding(5) var<storage, read_write> ST: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> GR: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> SH: array<vec4<f32>>;  // the angle term (3 a splat)
@group(0) @binding(8) var<storage, read_write> SHM: array<vec4<f32>>; // its Adam state (6 a splat)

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

// a splat's share of the photo's place's gradient (flag 1024): by its centre (dL/dC = −Σ gp) and by a
// turn θ about it (dL/dθ = −Σ (p − C) × gp); the signs taken in the trainer
// (each workgroup's sums kept at the end of ST, past the splats' room: four a group, from the end back,
// so the stage holds no more than the 8 storage buffers every GPU allows)
struct PoseG { t: vec3<f32>, r: vec3<f32> };
var<workgroup> pgT: array<vec3<f32>, 256>;
var<workgroup> pgR: array<vec3<f32>, 256>;

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let pz = one(gid.x + gid.y * 65535u * 256u);
  if ((u.cnt.z & 1024u) != 0u) {
    pgT[li] = pz.t; pgR[li] = pz.r;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (li < s) { pgT[li] += pgT[li + s]; pgR[li] += pgR[li + s]; }
      workgroupBarrier();
    }
    if (li == 0u) {
      let b = arrayLength(&ST) - 4u * (wid.x + wid.y * nw.x + 1u);
      ST[b] = pgT[0].xy; ST[b + 1u] = vec2<f32>(pgT[0].z, 0.0); ST[b + 2u] = pgR[0].xy; ST[b + 3u] = vec2<f32>(pgR[0].z, 0.0);
    }
  }
}

fn one(i: u32) -> PoseG {
  if (i >= u.cnt.x || PJ[3u * i + 1u].w == 0.0) { return PoseG(vec3<f32>(0.0), vec3<f32>(0.0)); }
  // (the shape's sums were scaled by A, √(A Cc), Cc)
  let cA = PJ[3u * i].z; let cC = PJ[3u * i + 1u].x;
  let gu = get64(20u * i); let gv = get64(20u * i + 2u);
  let gA = get64(20u * i + 4u) / cA; let gB = get64(20u * i + 6u) / sqrt(cA * cC); let gC = get64(20u * i + 8u) / cC;
  let R0 = u.r0.xyz; let R1 = u.r1.xyz; let R2 = u.r2.xyz; let f = u.r0.w;
  let p = S[4u * i];
  let dd = p.xyz - u.c.xyz;
  let X = dot(R0, dd); let Y = dot(R1, dd); let Z = dot(R2, dd);
  let sv = S[4u * i + 1u];
  let c = cov3(sv, S[4u * i + 2u]);
  let W = f32(u.dim.x); let H = f32(u.dim.y);
  let limx = 1.3 * (W / 2.0 / f); let limy = 1.3 * (H / 2.0 / f);
  let cxz = clamp(X / Z, -limx, limx); let cyz = clamp(Y / Z, -limy, limy);
  let freeX = cxz == X / Z; let freeY = cyz == Y / Z;
  let T0 = (f / Z) * R0 - (f * cxz / Z) * R2;
  let T1 = (f / Z) * R1 - (f * cyz / Z) * R2;
  let P0 = mt(c, T0); let P1 = mt(c, T1);
  var s2 = 0.0;
  if (sv.w > 0.0) { s2 = MIP3 / (sv.w * sv.w); }
  let a = dot(P0, P0) + s2 * dot(T0, T0) + DILATE; let b = dot(P0, P1) + s2 * dot(T0, T1); let cc = dot(P1, P1) + s2 * dot(T1, T1) + DILATE;
  let det = a * cc - b * b; let d2 = det * det;
  let ga = (-cc * cc * gA + b * cc * gB - b * b * gC) / d2;
  let gb = (2.0 * b * cc * gA - (det + 2.0 * b * b) * gB + 2.0 * a * b * gC) / d2;
  let gc = (-b * b * gA + a * b * gB - a * a * gC) / d2;
  // the opacity drawn: sigmoid × k, k the 3D filter's factor (splat.js projectBackward; dL/d ln k
  // with the sizes below)
  let sg = 1.0 / (1.0 + exp(-p.w));
  let k = sqrt(k3of(c.e, s2));
  let gop = get64(20u * i + 10u);
  let gk = gop * sg * k;
  let ST0 = mm(c, P0) + s2 * T0; let ST1 = mm(c, P1) + s2 * T1;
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
  let pz = PoseG(gp, cross(dd, gp));
  var gs = c.e * (c.q0 * gM0 + c.q1 * gM1 + c.q2 * gM2);
  if (s2 > 0.0) { gs += gk * s2 / (c.e * c.e + vec3<f32>(s2)); }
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
  let gpo = vec4<f32>(gp, gop * k * sg * (1.0 - sg));
  let gsz = vec4<f32>(gs, 0.0);
  let gcol = vec4<f32>(get64(20u * i + 12u), get64(20u * i + 14u), get64(20u * i + 16u), 0.0);
  // (for growing: the 2D position gradient's size; AbsGS: the sum of each pixel's share's size, so
  // shares that cancel out, where one splat covers detail, still count)
  var grow = length(vec2<f32>(gu, gv));
  if ((u.cnt.z & 5u) != 0u) { grow = get64(20u * i + 18u); }
  ST[i] += vec2<f32>(grow, 1.0);
  if (u.lr1.w > 0.5) {
    GR[4u * i] = gpo; GR[4u * i + 1u] = gsz; GR[4u * i + 2u] = gqn; GR[4u * i + 3u] = gcol;
    return pz;
  }
  adam(4u * i, gpo, vec4<f32>(u.lr0.x, u.lr0.x, u.lr0.x, u.lr0.y));
  adam(4u * i + 1u, gsz, vec4<f32>(u.lr0.z, u.lr0.z, u.lr0.z, 0.0));
  adam(4u * i + 2u, gqn, vec4<f32>(u.lr0.w));
  adam(4u * i + 3u, gcol, vec4<f32>(u.lr1.x, u.lr1.x, u.lr1.x, 0.0));
  // the angle term (flag 32): its gradient the colour's × its basis less the splat's mean of it (the
  // direction held; splat.js), a twentieth the colour's rate (as the paper's). The means (w; flag 128,
  // from the start: settled by the time the term is learned) move a fiftieth of the way to this
  // photo's each time it sees the splat.
  if ((u.cnt.z & 160u) != 0u) {
    let y = shY(p.xyz, u.c.xyz);
    for (var k = 0u; k < 3u; k++) {
      let j = 3u * i + k; var h = SH[j];
      if ((u.cnt.z & 32u) != 0u) {
        let gh = vec4<f32>(gcol.xyz * (y[k] - h.w), 0.0);
        let m = 0.9 * SHM[2u * j] + 0.1 * gh;
        let v = 0.999 * SHM[2u * j + 1u] + 0.001 * gh * gh;
        SHM[2u * j] = m; SHM[2u * j + 1u] = v;
        h = vec4<f32>(h.xyz - (u.lr1.x / 20.0) * (m.xyz / u.lr1.y) / (sqrt(v.xyz / u.lr1.z) + 1e-15), h.w);
      }
      if ((u.cnt.z & 128u) != 0u) { h.w += 0.02 * (y[k] - h.w); }
      SH[j] = h;
    }
  }
  var sz = S[4u * i + 1u];
  // no needles: the longest size at most the stretch (x0.y, its log) times the middle one (a flat
  // disc keeps its thinness: only a splat long one way and thin the other two is cut short)
  if (u.x0.y > 0.0) {
    let mx = max(sz.x, max(sz.y, sz.z)); let mn = min(sz.x, min(sz.y, sz.z)); let md = sz.x + sz.y + sz.z - mx - mn;
    let top = md + u.x0.y;
    if (mx > top) { if (sz.x == mx) { sz.x = top; } else if (sz.y == mx) { sz.y = top; } else { sz.z = top; } }
  }
  // surface training (as 2DGS, PGSR, Gaussian surfels): each splat's thinnest size pulled down a
  // little each time a photo sees it, to a twentieth of its middle one (a flat disc lying on the
  // surface, its facing a surface normal: a constant pull, an L1 penalty on the ln size, that the
  // photos can still push back against); later, its opacity pushed away from half (solid or gone:
  // no haze for a mesh to wrap)
  if (u.x2.z > 0.0) {
    let mx = max(sz.x, max(sz.y, sz.z)); let mn = min(sz.x, min(sz.y, sz.z)); let md = sz.x + sz.y + sz.z - mx - mn;
    let thin = md + FLAT_RATIO;
    if (mn > thin) {
      let to = max(thin, mn - u.x2.z);
      if (sz.x == mn) { sz.x = to; } else if (sz.y == mn) { sz.y = to; } else { sz.z = to; }
    }
  }
  if (u.x2.w > 0.0) {
    var po = S[4u * i];
    po.w = clamp(po.w + select(-u.x2.w, u.x2.w, po.w > 0.0), -9.0, 9.0);
    S[4u * i] = po;
  }
  // the 3D filter's ν: the most pixels a metre any photo has given it (at the photos' full size)
  if ((u.cnt.z & 8u) != 0u) { sz.w = max(sz.w, f * u.x0.x / Z); }
  S[4u * i + 1u] = sz;
  return pz;
}
`;

// the photo's place's gradient: the workgroups' sums (update, flag 1024) added up, in one group
const POSE = /* wgsl */ `
@group(0) @binding(0) var<uniform> pn: vec4<u32>; // x: the groups
@group(0) @binding(1) var<storage, read> ST: array<vec2<f32>>; // (the update's sums at its end)
@group(0) @binding(2) var<storage, read_write> PF: array<vec4<f32>>;
var<workgroup> sT: array<vec4<f32>, 256>;
var<workgroup> sR: array<vec4<f32>, 256>;
@compute @workgroup_size(256)
fn poseSum(@builtin(local_invocation_index) li: u32) {
  var a = vec4<f32>(0.0); var b = vec4<f32>(0.0);
  let L = arrayLength(&ST);
  for (var k = li; k < pn.x; k += 256u) { let o = L - 4u * (k + 1u); a += vec4<f32>(ST[o], ST[o + 1u]); b += vec4<f32>(ST[o + 2u], ST[o + 3u]); }
  sT[li] = a; sR[li] = b;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) { sT[li] += sT[li + s]; sR[li] += sR[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { PF[0] = sT[0]; PF[1] = sR[0]; }
}
`;

/** The shaders (for checking them with other compilers). */
// At the cap there can only be deletions. A conservative four-byte
// test avoids downloading and re-uploading the entire optimiser when none
// qualify. The CPU makes the final decision for all borderline cases.
const CHECK_KEEP = /* wgsl */ `
struct Limits { lo: vec4<f32>, hi: vec4<f32>, n: u32 };
@group(0) @binding(0) var<uniform> lim: Limits;
@group(0) @binding(1) var<storage, read> items: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> changed: atomic<u32>;
@compute @workgroup_size(256)
fn checkKeep(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x + id.y * 65535u * 256u;
  if (i >= lim.n) { return; }
  let p = items[4u * i];
  let size = items[4u * i + 1u].xyz;
  if (!(all(p > lim.lo) && all(p.xyz < lim.hi.xyz) && all(size < vec3<f32>(lim.hi.w)))) {
    atomicStore(&changed, 1u);
  }
}
`;
export const WGSL = { CHECK_KEEP, POSE, PROJECT, LIST, RADIX, SCAN, RANGES, SHRINK, RASTER, RASTER1, RASTER2, RASTER3, RASTER4, SSIM, EXPO, DEPTH, UPDATE };

const STOR = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;

/** Sort the entries by key (K: keys, V: their splats; two 16-bit radix passes, stable). Returns { K, V }. */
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
 * Whether the GPU's lists are right: K (tiles' numbers) in order, V's splats under n, each tile's
 * (start, end) in RG holding that tile's entries, all of them (entries of no tile, 0xffffffff, at
 * the end), and (z: each splat's depth, when given) each tile's splats nearest first. Returns '' or
 * what is wrong.
 */
export function checkSort(K, V, RG, n, z = null) {
  const total = K.length;
  let none = 0; // (entries of no tile, 0xffffffff: last, and left out of the tiles' lists; see emit)
  for (let i = 0; i < total; i++) {
    if (K[i] === 0xffffffff) none++;
    if (i && K[i - 1] > K[i]) return `entry ${i} of ${total} out of order`;
    if (V[i] >= n) return `entry ${i} names splat ${V[i]} of ${n}`;
    if (z && i && K[i - 1] === K[i] && z[V[i - 1]] > z[V[i]]) return `entry ${i} of ${total} nearer than the one before`;
  }
  let sum = 0;
  for (let t = 0; t < RG.length / 2; t++) {
    const a = RG[2 * t], b = RG[2 * t + 1];
    if (a === 0 && b === 0) continue;
    if (!(a < b && b <= total) || K[a] !== t || K[b - 1] !== t) return `tile ${t}'s list (${a} to ${b}) is wrong`;
    sum += b - a;
  }
  return sum === total - none ? '' : `the tiles' lists hold ${sum} of ${total} entries`;
}
// workgroups for n threads of 256, and n workgroups (two dimensions past 65535)
const wg2 = (g) => (g <= 65535 ? [Math.max(1, g), 1] : [65535, Math.ceil(g / 65535)]);
const groups = (n) => wg2(Math.ceil(n / 256));
// radix passes for keys under `count` (8 bits a pass; an even number, so the sorted keys end where they began)
const passes = (count) => { const p = Math.ceil(Math.max(1, Math.ceil(Math.log2(Math.max(2, count)))) / 8); return p + (p & 1); };

/**
 * Splats on the GPU, with the photos to fit them to. views: [{ cam: { f, cx, cy, w, h, R, C },
 * img: Uint32Array (RGBA8 per pixel, alpha 255 where the scene is, 0 elsewhere) }].
 */
export class SplatGPU {
  static async create(views, { bg = 0, backward = null, raster = 'shared', sort = 'gpu', maxN = Infinity, ssim = true, absgs = false, exposure = true, errGrow = false, mip3 = false, stretch = 0, depth = null, sh = false } = {}) {
    const device = await gpuDevice();
    const g = new SplatGPU();
    g.device = device; g.views = views; g.bg = bg;
    // the programs first, one at a time (each checked: a refusal names the step and the reason)
    g.raster = raster; g.sortMode = sort; g.maxN = maxN; g.ssim = ssim; g.absgs = absgs; g.exposure = exposure; g.errGrow = errGrow; g.mip3 = mip3; g.stretch = stretch;
    // the angle term (sh: its buffers, and each splat's mean direction kept from the start; shOn: the
    // term used and learned, from when the trainer says)
    g.sh = !!sh; g.shOn = false;
    // the depth guide (depth: { grids: per view { d, gw, gh, B } (depthPriors), tau, tolM }): all the
    // views' targets in one buffer, each view's start
    g.depth = depth && depth.grids?.some((p) => p && p.d.some((x) => x > 0)) ? depth : null;
    const maxPix = Math.max(...views.map((v) => v.cam.w * v.cam.h)), maxTiles = Math.max(...views.map((v) => Math.ceil(v.cam.w / TILE) * Math.ceil(v.cam.h / TILE)));
    if (maxTiles >= 2 ** 24) { const e = new Error(`Gaussian splats: the photos are too large (${maxTiles} tiles of ${TILE} px)`); e.fatal = true; throw e; }
    const want = [['project', PROJECT], ['sortCount', RADIX], ['sortScatter', RADIX], ['scanReduce', SCAN], ['scanTop', SCAN], ['scanDown', SCAN],
      ['gather', LIST], ['emit', LIST], ['setup', LIST], ['ranges', RANGES], ['shrink', SHRINK], ['forward', raster === 'simple' ? RASTER3 : RASTER], ['update', UPDATE], ['poseSum', POSE],
      ...(ssim ? [['ssimA', SSIM], ['ssimB', SSIM]] : []), ...(exposure ? [['expoGrad', EXPO], ['expoUpdate', EXPO]] : []), ...(g.depth ? [['depthGrad', DEPTH]] : [])];
    g.p = {};
    const bad = [];
    for (const [entry, code] of want) {
      try { g.p[entry] = await pipelineChecked(device, code, entry); } catch (e) { bad.push(e.message); }
    }
    // the backward pass: summed by subgroups (where the GPU has them), else with atomic sums in
    // shared memory, else (those refused) without; the simple kind with the simple forward pass
    const sg = device.features?.has('subgroups') ? ['subgroup'] : [];
    const kinds = raster === 'simple' ? ['simple'] : backward ? [backward] : [...sg, 'atomic', 'reduce'], why = [];
    for (const kind of kinds) {
      try { g.p.backward = await pipelineChecked(device, { subgroup: RASTER4, atomic: RASTER1, reduce: RASTER2, simple: RASTER3 }[kind], 'backward'); g.backwardKind = kind; break; } catch (e) { why.push(e.message); }
    }
    if (!g.p.backward) bad.push(...why);
    if (bad.length) { const e = new Error(`Gaussian splats: ${bad.join('; ')}`); e.fatal = !device.isLost; throw e; }
    // one photo on the GPU at a time (each step puts its own there): little GPU memory on a phone
    g.img = device.createBuffer({ size: Math.max(16, maxPix * 4), usage: STOR() });
    g.imgView = -1;
    g.px = device.createBuffer({ size: maxPix * 32, usage: STOR() });
    if (g.depth) {
      const grids = g.depth.grids, at = [];
      let total = 0;
      for (const p of grids) { at.push(total); total += p ? p.d.length : 0; }
      // Adaptive+ uses one reusable GPU slot. Queue ordering keeps the current
      // photo's depth targets valid until all work for that step has finished.
      if (g.depth.paged) {
        total = grids.reduce((m,p) => Math.max(m,p?.d.length || 0),0);
        at.fill(0);
      }
      g.depthAt = at;
      g.prior = device.createBuffer({ size: Math.max(16,total*4), usage: STOR() | GPUBufferUsage.COPY_DST });
      if (!g.depth.paged) grids.forEach((p,i) => { if(p) device.queue.writeBuffer(g.prior,4*at[i],p.d); });
      g.dz = device.createBuffer({ size: maxPix * 4, usage: STOR() });
      g.dg = device.createBuffer({ size: Math.max(16, Math.max(...grids.map((p) => (p ? p.d.length : 0))) * 8), usage: STOR() });
    } else g.dz = g.dg = device.createBuffer({ size: 16, usage: STOR() });
    g.depthStats = { guided: 0, pulled: 0 };
    // (stand-ins without it: two, as a step may not write one buffer through two bindings)
    g.noSH = device.createBuffer({ size: 16, usage: STOR() }); g.noSHM = device.createBuffer({ size: 16, usage: STOR() });
    if (ssim) g.sm = device.createBuffer({ size: maxPix * 20, usage: STOR() });
    // each photo's exposure (none to start with), and a step's gradients by it
    g.ex = device.createBuffer({ size: Math.max(1, views.length) * 96, usage: STOR() });
    g.eg = device.createBuffer({ size: 48, usage: STOR() });
    g.rg = device.createBuffer({ size: maxTiles * 8, usage: STOR() });
    // counts: the list's length, the loss (two), the longest list since last read, steps past the room
    g.cnt = device.createBuffer({ size: 32, usage: STOR() });
    // the sorts' sizes (slots of SLOT bytes: 0 the depth sort, 1 its counts, 2 the splats' places,
    // 3 the tile sort (the GPU's own), 4 its counts) and the GPU's own dispatches' sizes
    g.info = device.createBuffer({ size: 5 * SLOT, usage: STOR() });
    g.ind = device.createBuffer({ size: 64, usage: STOR() | GPUBufferUsage.INDIRECT });
    g.u = device.createBuffer({ size: 176, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    g.rp = [0, 8, 16, 24].map((shift) => {
      const b = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, Uint32Array.of(shift, 0, 0, 0));
      return b;
    });
    g.shU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // the photos' places' gradients (poseOn): the groups' count, the sum, read-back buffers in turn
    g.poseU = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    g.PF = device.createBuffer({ size: 32, usage: STOR() });
    g.poseFree = []; g.poseOut = 0; g.poseOn = false; g.onPose = null;
    g.cap = 0; g.n = 0; g.ncap = 0; g.inflight = []; g.over = 0; g.lastTotal = 0; g.cams = new Map(); g.ratio = {};
    // (timed steps: each pass's time on the GPU, where it offers timestamps)
    if (device.features?.has('timestamp-query')) {
      try { g.qs = device.createQuerySet({ type: 'timestamp', count: 2 * QPAIRS }); g.qsBuf = device.createBuffer({ size: 16 * QPAIRS, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }); } catch { g.qs = null; }
    }
    return g;
  }

  /**
   * The splats (S: SF floats each) and their Adam state (A: 2·SF each, zeros when null); with the
   * angle term (sh), its values (H: HF each) and Adam state (HA: 2·HF each), zeros when null.
   */
  setSplats(S, n, A = null, H = null, HA = null) {
    const d = this.device;
    if (n > this.ncap) {
      for (const b of [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR, this.DK, this.DV, this.DK2, this.DV2, this.OFF, this.SHB, this.SHM]) b?.destroy();
      // (room to grow, but never past the most there can be)
      const c = Math.min(Math.ceil(n * 1.3), Math.max(n, this.maxN || Infinity)) + 1024;
      this.ncap = c;
      this.S = d.createBuffer({ size: c * SF * 4, usage: STOR() });
      this.M = d.createBuffer({ size: c * SF * 8, usage: STOR() });
      this.PJ = d.createBuffer({ size: c * 48, usage: STOR() });
      this.TL = d.createBuffer({ size: c * 16, usage: STOR() });
      this.G = d.createBuffer({ size: c * 80, usage: STOR() });
      { const [gx, gy] = groups(c); this.ST = d.createBuffer({ size: c * 8 + gx * gy * 32, usage: STOR() }); }
      for (const k of ['DK', 'DV', 'DK2', 'DV2', 'OFF']) this[k] = d.createBuffer({ size: c * 4, usage: STOR() });
      if (this.sh) { this.SHB = d.createBuffer({ size: c * HF * 4, usage: STOR() }); this.SHM = d.createBuffer({ size: c * HF * 8, usage: STOR() }); }
      this.GR = null; // (the gradients kept: only when a step asks, mode 1)
      this.binds = null;
      this.scratch();
    }
    // (the list's room sized again on the next step: more splats, longer lists)
    if (n > this.n * 1.02) this.sized = false;
    this.n = n;
    d.queue.writeBuffer(this.S, 0, S.buffer, S.byteOffset, n * SF * 4);
    const M = A || new Float32Array(2 * SF * n);
    d.queue.writeBuffer(this.M, 0, M.buffer, M.byteOffset, n * SF * 8);
    if (this.sh) {
      const h = H || new Float32Array(HF * n), hm = HA || new Float32Array(2 * HF * n);
      d.queue.writeBuffer(this.SHB, 0, h.buffer, h.byteOffset, n * HF * 4);
      d.queue.writeBuffer(this.SHM, 0, hm.buffer, hm.byteOffset, n * HF * 8);
    }
    // the depth sort's and the splats' places' sizes
    const blocks = Math.ceil(n / BLOCK);
    d.queue.writeBuffer(this.info, 0, Uint32Array.of(n, blocks, 0, 0));
    d.queue.writeBuffer(this.info, SLOT, Uint32Array.of(256 * blocks, 0, 0, 0));
    d.queue.writeBuffer(this.info, 2 * SLOT, Uint32Array.of(n, 0, 0, 0));
    const enc = d.createCommandEncoder();
    enc.clearBuffer(this.ST);
    d.queue.submit([enc.finish()]);
  }

  // the sorts' counts and the scans' sums, for the longest sort there may be
  scratch() {
    const blocks = Math.ceil(Math.max(this.ncap, this.cap) / BLOCK), h = 256 * blocks, p = Math.ceil(Math.max(h, this.ncap) / SB) + 1;
    if (!this.H || this.H.size < h * 4) { this.H?.destroy(); this.H = this.device.createBuffer({ size: h * 4, usage: STOR() }); this.binds = null; }
    if (!this.P || this.P.size < p * 4) { this.P?.destroy(); this.P = this.device.createBuffer({ size: p * 4, usage: STOR() }); this.binds = null; }
  }

  /** Room for `total` entries in the list (never less than there is). Returns whether it grew. */
  ensureEntries(total) {
    const most = Math.floor(Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize) / 4);
    const size = Math.min(most, Math.max(BLOCK, Math.ceil(total)));
    if (size <= this.cap) return false;
    for (const b of [this.K, this.V, this.K2, this.V2]) b?.destroy();
    this.cap = size;
    for (const k of ['K', 'V', 'K2', 'V2']) this[k] = this.device.createBuffer({ size: size * 4, usage: STOR() });
    this.binds = null;
    this.scratch();
    return true;
  }

  bindings() {
    if (this.binds) return this.binds;
    // (each entry point's own bindings: layouts made from the shader hold only those it uses)
    const d = this.device, p = this.p, slot = (i) => ({ buffer: this.info, offset: i * SLOT, size: 16 });
    const B = (pl, list) => d.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: Object.entries(list).map(([binding, r]) => ({ binding: +binding, resource: r.buffer ? r : { buffer: r } })) });
    const radix = (L, k, [KI, VI, KO, VO]) => ({
      count: B(p.sortCount, { 0: this.rp[k], 1: L, 2: KI, 6: this.H }),
      scatter: B(p.sortScatter, { 0: this.rp[k], 1: L, 2: KI, 3: VI, 4: KO, 5: VO, 6: this.H }),
    });
    const scan = (L, D) => ({ reduce: B(p.scanReduce, { 0: L, 1: D, 2: this.P }), top: B(p.scanTop, { 0: L, 2: this.P }), down: B(p.scanDown, { 0: L, 1: D, 2: this.P }) });
    const way = (a, b) => [a, b, a, b].map((_, k) => (k & 1 ? [...b, ...a] : [...a, ...b]));
    const depth = way([this.DK, this.DV], [this.DK2, this.DV2]), tile = way([this.K, this.V], [this.K2, this.V2]);
    this.binds = {
      project: B(p.project, [this.u, this.S, this.PJ, this.TL, this.DK, this.DV, this.SHB || this.noSH]),
      depth: depth.map((bufs, k) => radix(slot(0), k, bufs)), depthScan: scan(slot(1), this.H),
      gather: B(p.gather, { 0: this.u, 1: this.TL, 2: this.DV, 3: this.OFF }), offScan: scan(slot(2), this.OFF),
      setup: B(p.setup, { 0: this.u, 1: this.TL, 2: this.DV, 3: this.OFF, 6: this.cnt, 7: this.info, 8: this.ind }),
      emit: B(p.emit, { 0: this.u, 1: this.TL, 2: this.DV, 3: this.OFF, 4: this.K, 5: this.V, 9: this.PJ }),
      tile: tile.map((bufs, k) => radix(slot(3), k, bufs)), tileScan: scan(slot(4), this.H),
      ranges: B(p.ranges, [slot(3), this.K, this.rg]),
      // (the photo whole in the pixels' buffer first: free before the drawing)
      shrink: B(p.shrink, [this.shU, this.px, this.img]),
      forward: B(p.forward, { 0: this.u, 1: this.PJ, 2: this.V, 3: this.rg, 4: this.img, 5: this.px, 6: this.cnt, 8: this.ex, 9: this.dz }),
      depthGrad: this.depth && B(p.depthGrad, { 0: this.u, 1: this.img, 2: this.px, 3: this.dz, 4: this.prior, 5: this.dg, 6: this.cnt }),
      expoGrad: this.exposure && B(p.expoGrad, { 0: this.u, 1: this.px, 2: this.ex, 3: this.eg }), expoUpdate: this.exposure && B(p.expoUpdate, { 0: this.u, 2: this.ex, 3: this.eg }),
      ssimA: this.ssim && B(p.ssimA, [this.u, this.img, this.px, this.sm]), ssimB: this.ssim && B(p.ssimB, [this.u, this.img, this.px, this.sm]),
      backward: B(p.backward, { 0: this.u, 1: this.PJ, 2: this.V, 3: this.rg, 4: this.img, 5: this.px, 7: this.G, 10: this.dg }),
      update: B(p.update, [this.u, this.S, this.M, this.PJ, this.G, this.ST, this.GR || (this.noGR ||= d.createBuffer({ size: 64, usage: STOR() })), this.SHB || this.noSH, this.SHM || this.noSHM]),
      poseSum: B(p.poseSum, [this.poseU, this.ST, this.PF]),
    };
    return this.binds;
  }

  /** View v's camera for its photo made k times smaller (pixel centres where they fall). */
  camAt(v, k = 1) {
    const c = this.views[v].cam;
    if (k === 1) return c;
    const key = `${v}|${k}`;
    let s = this.cams.get(key);
    if (!s) this.cams.set(key, (s = { ...c, f: c.f / k, cx: (c.cx - (k - 1) / 2) / k, cy: (c.cy - (k - 1) / 2) / k, w: Math.ceil(c.w / k), h: Math.ceil(c.h / k) }));
    return s;
  }

  writeUniform(v, { t = 1, lr = null, mode = 0, k = 1, dw = 0 }) {
    const cam = this.camAt(v, k), R = cam.R, b = new ArrayBuffer(176), f = new Float32Array(b), u = new Uint32Array(b);
    f.set([R[0], R[1], R[2], cam.f, R[3], R[4], R[5], cam.cx, R[6], R[7], R[8], cam.cy, cam.C[0], cam.C[1], cam.C[2], this.bg]);
    // (the depth guide this step: training, a weight, and targets for this photo)
    const grid = this.depth && mode <= 1 && dw > 0 ? this.depth.grids[v] : null;
    u.set([cam.w, cam.h, Math.ceil(cam.w / TILE), Math.ceil(cam.h / TILE), this.n, this.cap, (this.absgs ? 1 : 0) | (this.exposure ? 2 : 0) | (this.errGrow ? 4 : 0) | (this.mip3 ? 8 : 0) | (grid ? 16 : 0) | (this.shOn ? 32 : 0) | (this.viewFit ? 64 : 0) | (this.sh ? 128 : 0) | ((this.coarseTiles || 0) << 8) | (this.poseOn && mode === 0 ? 1024 : 0), v], 16);
    const L = lr || new Float32Array(SF);
    f.set([L[0], L[3], L[4], L[8], L[12], 1 - 0.9 ** t, 1 - 0.999 ** t, mode], 24);
    f.set([k, this.stretch > 1 ? Math.log(this.stretch) : 0, grid ? dw : 0, grid ? this.depth.tau ?? 0.01 : 0], 32);
    if (grid && this.depth.paged && this.priorView !== v) {
      this.device.queue.writeBuffer(this.prior, 0, grid.d);
      this.priorView = v;
    }
    if (grid) { u.set([this.depthAt[v], grid.gw, grid.gh, grid.B], 36); f.set([this.depth.tolM || 0], 40); }
    f[41] = this.viewFit ? +this.viewFit : 0;
    // (surface training, while training only)
    f[42] = mode === 0 ? this.flatRate || 0 : 0; f[43] = mode === 0 ? this.solidRate || 0 : 0;
    this.depthOn = !!grid;
    this.device.queue.writeBuffer(this.u, 0, b);
  }

  /**
   * One step on view v: draw, compare, gradients, and (mode 0) Adam with learning rates lr at step t.
   * mode 1: keep the gradients (GR) instead; 2: also keep the picture (in PX: rgb, T); 3: add this
   * view's share of each splat's score (scoreStart before the first view, scores after). The list's
   * length stays on the GPU (its own dispatches sized from it): a step is sent and the next made
   * while the GPU works, two at most ahead.
   */
  async step(v, { t = 1, lr = null, mode = 0, time = null, scale = 1, dw = 0 } = {}) {
    const d = this.device, { img } = this.views[v], n = this.n, ks = scale > 1 ? scale : 1, cam = this.camAt(v, ks), full = this.views[v].cam;
    // timed (time: { gpu: { stage: ms } } to add to): by the GPU's timestamps, else each part waited for
    const qs = time && this.qs, labels = [];
    let clock = 0;
    if (time && !qs) { await this.idle(); clock = performance.now(); }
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
    // (more room for the list, when the last counts read asked for it)
    if (this.wantCap > this.cap) { await this.idle(); this.ensureEntries(this.wantCap); this.wantCap = 0; }
    if (!this.cap) this.ensureEntries(n);
    // (the photos at another size: longer or shorter lists, the room sized again now)
    if (ks !== this.lastScale) { this.sized = false; this.lastScale = ks; }
    // the photo (made smaller on the GPU, for the early steps)
    const shrunk = this.imgView !== `${v}|${ks}` && ks > 1;
    if (this.imgView !== `${v}|${ks}`) {
      d.queue.writeBuffer(ks > 1 ? this.px : this.img, 0, img.buffer, img.byteOffset, full.w * full.h * 4);
      if (ks > 1) d.queue.writeBuffer(this.shU, 0, Uint32Array.of(full.w, full.h, ks, cam.w));
      this.imgView = `${v}|${ks}`;
    }
    this.writeUniform(v, { t, lr, mode, k: ks, dw });
    // watched steps (each try's first; a careful try's first three): each part waited for, so a
    // part the GPU fails on is named, and the sort checked. Careful: each part a GPU job of its own
    const watch = this.watch > 0;
    if (watch) this.watch--;
    const parted = this.careful || watch || this.sortMode !== 'gpu' || (time && !qs);
    let enc = d.createCommandEncoder();
    const send = () => { d.queue.submit([enc.finish()]); enc = d.createCommandEncoder(); };
    const part = async (name, fn, stage = name) => {
      this.doing = name;
      const pass = begin(enc, stage); fn(pass); pass.end();
      if (!parted) return;
      send();
      if (watch) await this.probe(name);
      await tick(stage);
    };
    const run = (pass, p, b, g) => { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroups(...g); };
    const runI = (pass, p, b, at) => { pass.setPipeline(p); pass.setBindGroup(0, b); pass.dispatchWorkgroupsIndirect(this.ind, at); };
    // one radix pass: count, scan the counts, place (sized here, or by the GPU: `at` null)
    const radix = async (name, stage, R, S, sz) => {
      const go = (p, [pl, b, k]) => (k === 'top' ? run(p, pl, b, [1, 1]) : sz ? run(p, pl, b, sz[k]) : runI(p, pl, b, k === 'g' ? 0 : 12));
      const list = [[this.p.sortCount, R.count, 'g'], [this.p.scanReduce, S.reduce, 'p'], [this.p.scanTop, S.top, 'top'], [this.p.scanDown, S.down, 'p'], [this.p.sortScatter, R.scatter, 'g']];
      if (this.sortMode === 'split') for (const s of list) await part(name, (p) => go(p, s), stage);
      else await part(name, (p) => { for (const s of list) go(p, s); }, stage);
    };
    const tx = Math.ceil(cam.w / TILE), ty = Math.ceil(cam.h / TILE), tiles = tx * ty;
    let B = this.bindings();
    if (shrunk) await part('making the photo smaller', (p) => run(p, this.p.shrink, B.shrink, groups(cam.w * cam.h)), 'photo');
    enc.clearBuffer(this.rg, 0, tiles * 8);
    // (mode 3 adds to the score over views: cleared by scoreStart)
    if (mode !== 3) enc.clearBuffer(this.G, 0, n * 80);
    await part('placing the splats', (p) => run(p, this.p.project, B.project, groups(n)), 'placing');
    // the splats nearest first
    this.doing = 'sorting by depth';
    if (this.sortMode === 'cpu') {
      if (!parted) send();
      const o = sortPairs(new Uint32Array(await readBack(d, this.DK, n * 4, this.rb ||= new MiniCache(d), 'dk')), new Uint32Array(await readBack(d, this.DV, n * 4, this.rb, 'dv')));
      d.queue.writeBuffer(this.DV, 0, o.V.buffer, o.V.byteOffset, n * 4);
      await tick('depth sort');
    } else {
      const blocks = Math.ceil(n / BLOCK), sz = { g: wg2(blocks), p: wg2(Math.ceil((256 * blocks) / SB)) };
      for (let k = 0; k < 4; k++) await radix('sorting by depth', 'depth sort', B.depth[k], B.depthScan, sz);
    }
    // each splat's place in the list, the list's length (the GPU sizes the rest from it)
    const places = (p) => {
      const g = wg2(Math.ceil(n / SB));
      run(p, this.p.gather, B.gather, groups(n));
      run(p, this.p.scanReduce, B.offScan.reduce, g); run(p, this.p.scanTop, B.offScan.top, [1, 1]); run(p, this.p.scanDown, B.offScan.down, g);
      run(p, this.p.setup, B.setup, [1, 1]);
    };
    await part('listing the splats by tile', places, 'listing');
    // (the list's length read here only to size its room: the first step, after growing, or to check)
    if (!this.sized || this.sortMode === 'cpu' || watch) {
      if (!parted) send();
      const total = new Uint32Array(await this.probe(watch ? 'listing the splats by tile' : null, 'total'))[0];
      this.lastTotal = total;
      const fresh = !this.ratio[ks];
      this.noteLength(total, ks);
      // (room for this photo's list and a third more, and for the longest list a splat has had at
      // this size: the photo that sees the most of the scene has the longest. At a size not drawn at
      // yet, three fifths more, till the counts read every 25 steps show the longest)
      if (!this.sized && this.ensureEntries(Math.ceil(Math.max(total * (fresh ? 1.6 : 1.3), (this.ratio[ks] || 0) * n * 1.1)))) {
        this.writeUniform(v, { t, lr, mode, k: ks, dw });
        B = this.bindings();
        enc.clearBuffer(this.cnt, 12, 8);
        await part('listing the splats by tile', (p) => run(p, this.p.setup, B.setup, [1, 1]), 'listing');
      }
      this.sized = true;
    }
    await part('listing the splats by tile', (p) => run(p, this.p.emit, B.emit, groups(n)), 'listing');
    // the list by tile (stable: each tile's splats stay nearest first)
    this.doing = 'sorting';
    if (this.sortMode === 'cpu') {
      if (!parted) send();
      const m = Math.min(new Uint32Array(await this.probe(null, 'total'))[0], this.cap);
      if (m) {
        const o = sortPairs(new Uint32Array(await readBack(d, this.K, m * 4, this.rb, 'sk')), new Uint32Array(await readBack(d, this.V, m * 4, this.rb, 'sv')));
        d.queue.writeBuffer(this.K, 0, o.K.buffer, o.K.byteOffset, m * 4);
        d.queue.writeBuffer(this.V, 0, o.V.buffer, o.V.byteOffset, m * 4);
      }
      await tick('tile sort');
    } else {
      for (let k = 0; k < passes(tiles + 1); k++) await radix('sorting', 'tile sort', B.tile[k], B.tileScan, null);
    }
    await part('finding the tiles\' lists', (p) => runI(p, this.p.ranges, B.ranges, 24), 'tile lists');
    if (watch) {
      // the sorts and the tiles' lists checked here (on the CPU)
      const m = Math.min(new Uint32Array(await this.probe('finding the tiles\' lists', 'total'))[0], this.cap);
      const K = new Uint32Array(await readBack(d, this.K, Math.max(4, m * 4), this.rb, 'ck')).subarray(0, m), V = new Uint32Array(await readBack(d, this.V, Math.max(4, m * 4), this.rb, 'cv')).subarray(0, m);
      const RG = new Uint32Array(await readBack(d, this.rg, tiles * 8, this.rb, 'cr'));
      const PJ = new Float32Array(await readBack(d, this.PJ, n * 48, this.rb, 'cz')), z = new Float32Array(n);
      for (let i = 0; i < n; i++) z[i] = PJ[12 * i + 6];
      const bad = checkSort(K, V, RG, n, z);
      this.sortChecked = !bad;
      if (bad) { const e = new Error(`the sort came out wrong: ${bad}`); e.sortWrong = true; e.stage = 'sorting'; throw e; }
    }
    await part('drawing', (p) => run(p, this.p.forward, B.forward, [tx, ty]));
    if (mode < 2 && this.ssim) await part('comparing', (p) => { run(p, this.p.ssimA, B.ssimA, [tx, ty]); run(p, this.p.ssimB, B.ssimB, [tx, ty]); }, 'ssim');
    if (mode < 2 && this.exposure) await part('the photo\'s exposure', (p) => run(p, this.p.expoGrad, B.expoGrad, groups(cam.w * cam.h)), 'exposure');
    if (mode === 3) await part('the gradients', (p) => run(p, this.p.backward, B.backward, [tx, ty]), 'gradients');
    if (this.depthOn) { const gr = this.depth.grids[v]; await part('the depth guide', (p) => run(p, this.p.depthGrad, B.depthGrad, wg2(Math.ceil((gr.gw * gr.gh) / 64))), 'depth'); }
    if (mode < 2) {
      await part('the gradients', (p) => run(p, this.p.backward, B.backward, [tx, ty]), 'gradients');
      await part('the update', (p) => { run(p, this.p.update, B.update, groups(n)); if (this.exposure && mode === 0) run(p, this.p.expoUpdate, B.expoUpdate, [1, 1]); }, 'update');
      // the photo's place's gradient (poseOn): summed, copied out and read when the GPU gets there
      // (at most six on their way: past that this step's is let go)
      if (this.poseOn && mode === 0 && this.onPose && this.poseOut < 6) {
        const [gx, gy] = groups(n);
        d.queue.writeBuffer(this.poseU, 0, Uint32Array.of(gx * gy, 0, 0, 0));
        await part('the photo\'s place', (p) => run(p, this.p.poseSum, B.poseSum, [1, 1]), 'update');
        const rb = this.poseFree.pop() || d.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        enc.copyBufferToBuffer(this.PF, 0, rb, 0, 32);
        send();
        this.poseOut++;
        const fn = this.onPose;
        rb.mapAsync(GPUMapMode.READ).then(() => {
          const g6 = new Float32Array(rb.getMappedRange().slice(0));
          rb.unmap(); this.poseOut--; this.poseFree.push(rb);
          fn(v, g6);
        }, () => { this.poseOut--; rb.destroy(); });
      }
    }
    if (qs && labels.length) {
      enc.resolveQuerySet(qs, 0, 2 * labels.length, this.qsBuf, 0);
      send();
      const ns = new BigUint64Array(await readBack(d, this.qsBuf, 16 * labels.length, this.rb ||= new MiniCache(d), 'ts'));
      labels.forEach((name, i) => {
        const ms = Number(ns[2 * i + 1] - ns[2 * i]) / 1e6;
        if (ms >= 0 && ms < 60000) time.gpu[name] = (time.gpu[name] || 0) + ms;
      });
    } else if (!parted) send();
    // (two steps at most ahead of the GPU)
    const done = this.idle();
    done.catch(() => {});
    this.inflight.push(done);
    while (this.inflight.length > 2) await this.inflight.shift();
    return this.lastTotal;
  }

  /** The longest list for a splat yet at photo scale k (entries per splat). */
  noteLength(total, k) { if (this.n) this.ratio[k] = Math.max(this.ratio[k] || 0, total / this.n); }

  /** When the GPU has done all sent so far (an error when it stops first). */
  idle() {
    const d = this.device;
    return Promise.race([d.queue.onSubmittedWorkDone(), d.lost.then((i) => { throw new Error(`the GPU stopped (${i.message || i.reason || 'lost'})`); })]);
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
    return [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR, this.DK, this.DV, this.DK2, this.DV2, this.OFF, this.K, this.V, this.K2, this.V2, this.H, this.P, this.img, this.px, this.sm, this.rg]
      .reduce((a, b) => a + (b ? b.size : 0), 0);
  }

  /**
   * The loss since the last call: mean |difference| per colour value over the masked pixels (a
   * promise: the counts are copied out after the steps sent so far, and read when the GPU gets
   * there, so nothing waits). Also the longest list since: past 85% of the room, more room for the
   * next step (a step past the room leaves out its farthest splats' entries; counted in `over`).
   */
  takeLoss() {
    const d = this.device, rb = d.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.cnt, 0, rb, 0, 32);
    enc.clearBuffer(this.cnt, 4, 24);
    d.queue.submit([enc.finish()]);
    return rb.mapAsync(GPUMapMode.READ).then(() => {
      const c = new Uint32Array(rb.getMappedRange().slice(0));
      rb.destroy();
      this.lastTotal = c[0]; this.over += c[4];
      this.depthStats.pulled += c[5]; this.depthStats.guided += c[6];
      this.noteLength(c[3], this.lastScale || 1);
      if (c[3] > 0.85 * this.cap) this.wantCap = Math.ceil(c[3] * 1.4);
      return c[2] ? c[1] / 64 / (3 * c[2]) : 0;
    }, (e) => { rb.destroy(); throw e; });
  }

  /** The picture of view v (mode 2 step first): rgb Float32Array. */
  async picture(v) {
    const { cam } = this.views[v], N = cam.w * cam.h, px = new Float32Array(await readBack(this.device, this.px, N * 32, this.rb, 'px'));
    const img = new Float32Array(3 * N);
    for (let q = 0; q < N; q++) { img[3 * q] = px[8 * q]; img[3 * q + 1] = px[8 * q + 1]; img[3 * q + 2] = px[8 * q + 2]; }
    return img;
  }

  /** The loss's gradient by each pixel's colour (a mode 1 step first): rgb Float32Array. */
  async lossGradient(v) {
    const { cam } = this.views[v], N = cam.w * cam.h, px = new Float32Array(await readBack(this.device, this.px, N * 32, this.rb, 'px'));
    const g = new Float32Array(3 * N);
    for (let q = 0; q < N; q++) { g[3 * q] = px[8 * q + 4]; g[3 * q + 1] = px[8 * q + 5]; g[3 * q + 2] = px[8 * q + 6]; }
    return g;
  }

  /** The last step's gradients (mode 1): SF per splat, and the 2D ones (10 per splat: the tenth AbsGS's sum). */
  async gradients() {
    const n = this.n;
    const G = new Uint32Array(await readBack(this.device, this.G, n * 80, this.rb, 'g2'));
    const PJ = new Float32Array(await readBack(this.device, this.PJ, n * 48, this.rb, 'pj'));
    // the sums (64-bit fixed point) as numbers; the shape's were scaled by A, √(A Cc), Cc
    const d2 = new Float32Array(10 * n);
    for (let i = 0; i < n; i++) {
      const A = PJ[12 * i + 2], Cc = PJ[12 * i + 4], un = [1, 1, 1 / A, 1 / Math.sqrt(A * Cc), 1 / Cc, 1, 1, 1, 1, 1];
      for (let k = 0; k < 10; k++) {
        const v = ((G[20 * i + 2 * k + 1] | 0) * 4294967296 + G[20 * i + 2 * k]) / 32768;
        d2[10 * i + k] = v === 0 ? 0 : v * un[k];
      }
    }
    return { grad: new Float32Array(await readBack(this.device, this.GR, n * SF * 4, this.rb, 'gr')), d2 };
  }

  /**
   * Speedy-Splat's score (Hanson et al. 2025): how much each splat matters to the pictures, summed
   * over the views given mode 3 steps after scoreStart: the sum over their pixels of (opacity × the
   * gradient of the picture's sum by the splat's alpha)². scores() reads it (Float64Array) and
   * clears the sums for training to go on.
   */
  scoreStart() {
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.G, 0, this.n * 80);
    this.device.queue.submit([enc.finish()]);
  }
  async scores() {
    const n = this.n, G = new Uint32Array(await readBack(this.device, this.G, n * 80, this.rb ||= new MiniCache(this.device), 'g2'));
    const s = new Float64Array(n);
    for (let i = 0; i < n; i++) s[i] = ((G[20 * i + 19] | 0) * 4294967296 + G[20 * i + 18]) / (32768 * 16);
    this.scoreStart();
    return s;
  }

  clearGrowth() {
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.ST);
    this.device.queue.submit([enc.finish()]);
  }

  async unchangedAtCap(box, big) {
    const d = this.device;
    if (this.keepPipeline === false) return false;
    if (!this.keepPipeline) {
      try { this.keepPipeline = await pipelineChecked(d, CHECK_KEEP, 'checkKeep'); }
      catch { this.keepPipeline = false; return false; }
      this.keepLimits = d.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.keepFlag = d.createBuffer({ size: 4, usage: STOR() });
    }
    const bounds = box || [-3e38, -3e38, -3e38, 3e38, 3e38, 3e38];
    const data = new Float32Array(12);
    data.set([bounds[0], bounds[1], bounds[2], logit(0.005) + 1e-5,
      bounds[3], bounds[4], bounds[5], Math.log(big) - 1e-5]);
    new Uint32Array(data.buffer)[8] = this.n;
    d.queue.writeBuffer(this.keepLimits, 0, data);
    const enc = d.createCommandEncoder();
    enc.clearBuffer(this.keepFlag);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.keepPipeline);
    pass.setBindGroup(0, d.createBindGroup({ layout: this.keepPipeline.getBindGroupLayout(0),
      entries: [this.keepLimits, this.S, this.keepFlag].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    pass.dispatchWorkgroups(...groups(this.n));
    pass.end();
    d.queue.submit([enc.finish()]);
    const flag = await readBack(d, this.keepFlag, 4, this.rb ||= new MiniCache(d), 'keep');
    return new Uint32Array(flag)[0] === 0;
  }

  // Fixed-size readback, sampling blocks throughout the array so both
  // initial points and recently split splats are represented.
  async preview(limit) {
    const d = this.device, n = Math.min(this.n, limit), stride = SF * 4;
    const rb = (this.rb ||= new MiniCache(d)).get('preview', n * stride, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const enc = d.createCommandEncoder();
    const block = n === this.n ? n : 128;
    for (let i = 0; i < n; i += block) {
      const count = Math.min(block, n - i);
      const start = Math.floor(i + (i + count / 2) * (this.n - n) / n);
      enc.copyBufferToBuffer(this.S, start * stride, rb, i * stride, count * stride);
    }
    d.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ, 0, n * stride);
    try { return new Float32Array(rb.getMappedRange(0, n * stride).slice(0)); }
    finally { rb.unmap(); }
  }

  /** The splats, their Adam state and growth statistics (sum of 2D gradient sizes, views) back. */
  async splats(final = false) {
    const n = this.n, d = this.device;
    return {
      S: new Float32Array(await readBack(d, this.S, n * SF * 4, this.rb, 's')), A: final ? null : new Float32Array(await readBack(d, this.M, n * SF * 8, this.rb, 'm')),
      st: final ? null : new Float32Array(await readBack(d, this.ST, n * 8, this.rb, 'st')), n,
      ...(this.sh ? { H: new Float32Array(await readBack(d, this.SHB, n * HF * 4, this.rb, 'h')), HA: final ? null : new Float32Array(await readBack(d, this.SHM, n * HF * 8, this.rb, 'ha')) } : {}),
    };
  }

  destroy() {
    for (const b of [this.S, this.M, this.PJ, this.TL, this.G, this.ST, this.GR, this.noGR, this.DK, this.DV, this.DK2, this.DV2, this.OFF, this.shU,
      this.K, this.V, this.K2, this.V2, this.H, this.P, this.img, this.px, this.sm, this.ex, this.eg, this.rg, this.prior, this.dz, this.dg, this.SHB, this.SHM, this.noSH, this.noSHM, this.keepLimits, this.keepFlag, this.cnt, this.info, this.ind, this.u, this.qsBuf, this.PF, this.poseU, ...(this.poseFree || []), ...(this.rp || [])]) b?.destroy();
    this.qs?.destroy();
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

/** Speedy-Splat's pruning (trainSplats' prune, the Speedy splats' quality): see there. */
/**
 * Surface training (trainSplats meshReady): for splats that make clean meshes. flat: how far (ln size)
 * a splat's thinnest size is pulled down each time a photo sees it, to FLAT of its middle size, from
 * flatFrom of the steps; solid: how far (logit) its opacity is pushed away from a half each time,
 * from solidFrom (after the last opacity reset at 60%); each ramping in over a tenth of the steps.
 */
export const SURFACE_TRAINING = { flat: 0.01, flatFrom: 0.15, solid: 0.003, solidFrom: 0.62 };
export function surfaceRates(o, t, steps) {
  const ramp = (from) => Math.max(0, Math.min(1, (t / steps - from) / 0.1));
  return { flat: (o.flat ?? 0) * ramp(o.flatFrom ?? 0.15), solid: (o.solid ?? 0) * ramp(o.solidFrom ?? 0.62) };
}
/** One splat's surface-training step on the CPU (as the GPU's update; for tests): S at o. */
export function surfaceStep(S, o, flat, solid) {
  if (flat > 0) {
    const sz = [S[o + 4], S[o + 5], S[o + 6]], mx = Math.max(...sz), mn = Math.min(...sz), md = sz[0] + sz[1] + sz[2] - mx - mn, floor = md + Math.log(FLAT);
    if (mn > floor) S[o + 4 + sz.indexOf(mn)] = Math.max(floor, mn - flat);
  }
  if (solid > 0) S[o + 3] = Math.max(-9, Math.min(9, S[o + 3] + (S[o + 3] > 0 ? solid : -solid)));
}
export const PRUNE = { soft: 0.3, softAt: [0.2, 0.3, 0.4], hard: 0.3, hardAt: [0.65, 0.75, 0.85], regrow: false };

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
 * Options: ssim (the loss with D-SSIM), exposure (each photo's own gain and offset), coarse (the
 * early steps on smaller photos, never under coarseMin px across), absgs (growth by the pixels'
 * summed sizes of pull, AbsGS: off, as it did no better on views left out in our tests), prune
 * (Speedy-Splat's pruning: PRUNE, or null), errGrow (growth by error, as FastGS: the splats grown
 * are those with the biggest share of the badly drawn pixels, by the weight each has in them,
 * instead of those pulled at most), mip3 (the 3D filter against aliasing, splat.js: each splat no
 * sharper than the photos could show it; baked into the splats at the end), stretch (the longest of
 * a splat's sizes at most this many times the middle one: no needles; 0 for no limit), depth (the
 * depth guide, splat.js: { grids: each view's targets from depthPriors, weight, tau, tolM (the
 * tolerance, relative and in metres) }, or null; timing.depth counts its blocks), sh (the angle
 * term, degree-1 harmonics: colours that change with the direction they are seen from, learned from
 * shFrom of the way; returned as H, HF floats a splat).
 * Returns { S, H, n, loss, backward, note, timing } (note: how it went on after a try failed, or '').
 */
/** The rotation (row-major) turning by the vector (x, y, z) (its length the angle, radians). */
export function rotVec(x, y, z) {
  const a = Math.hypot(x, y, z);
  if (a < 1e-12) return [1, -z, y, z, 1, -x, -y, x, 1];
  const k = [x / a, y / a, z / a], c = Math.cos(a), s = Math.sin(a), t = 1 - c;
  return [t * k[0] * k[0] + c, t * k[0] * k[1] - s * k[2], t * k[0] * k[2] + s * k[1],
    t * k[0] * k[1] + s * k[2], t * k[1] * k[1] + c, t * k[1] * k[2] - s * k[0],
    t * k[0] * k[2] - s * k[1], t * k[1] * k[2] + s * k[0], t * k[2] * k[2] + c];
}

export async function trainSplats(views, S0, n0, { steps = 3000, extent = 10, maxN = 1e6, box = null, onProgress = () => {}, rnd = Math.random, bg = 0, waits = [1000, 3000, 6000, 10000], careful = false, backward = null, raster = 'shared', sort = 'gpu', ssim = true, absgs = false, coarse = true, coarseMin = 320, exposure = true, prune = null, errGrow = false, mip3 = true, stretch = 10, depth = null, sh = false, shFrom = 0.3, adaptive = false, surface = null, shorten = null, meshReady = null, onPreview = null, previewLimit = 98304, poses = false } = {}) {
  // (surface training: no 3D filter, which thickens every splat by about a pixel's footprint and,
  // baked in at the end, makes thin discs thicker and fainter, the opposite of what a mesh wants;
  // 2DGS and PGSR draw without it too)
  if (meshReady) mip3 = false;
  const lr0 = learningRates(extent), lr = Float32Array.from(lr0), until = Math.floor(0.6 * steps);
  // Speedy-Splat's pruning (prune: PRUNE, or null for none): at each step of the schedule (a
  // fraction of the steps, to the nearest 100th step), each splat scored over the views (48 at most,
  // spread through them) and the lowest pruned: prune.soft of them while growing, prune.hard after
  // (prune.regrow: as many grown again while growing; the paper does not, as here by default)
  const cuts = new Map(), at100 = (f) => Math.round((f * steps) / 100) * 100;
  if (prune) for (const [list, frac] of [[prune.softAt, prune.soft], [prune.hardAt, prune.hard]]) for (const f of list || []) if (frac > 0 && at100(f) >= 100) cuts.set(at100(f), frac);
  // shorten ({ tol, floor, at }): the splats shortened along the photos' line of sight (shortenSplats)
  // at that fraction of the steps, the steps after fitting them to the photos again
  const shortAt = shorten ? Math.max(1, Math.round((shorten.at ?? 0.75) * steps)) : -1;
  const scored = views.length <= 48 ? views.map((_, i) => i) : Array.from({ length: 48 }, (_, k) => Math.floor((k * views.length) / 48));
  // coarse to fine (as DashGaussian): the photos 4 times smaller for the first tenth, twice till 35%,
  // whole after (never under coarseMin px across): the early steps, which learn the broad shapes, cheaper
  const side = Math.max(...views.map((v) => Math.max(v.cam.w, v.cam.h)));
  // the depth guide (depth: { grids, weight, tau, tolM }; see SplatGPU.create): its weight whole while
  // the splats grow, then fading to a quarter by the end (the photos' fine detail last word)
  const depthAt = (t) => (!depth ? 0 : (depth.weight ?? 0.5) * (t <= until ? 1 : 1 - (0.75 * (t - until)) / Math.max(1, steps - until)));
  const scaleAt = (t) => { let k = !coarse ? 1 : t <= 0.1 * steps ? 4 : t <= 0.35 * steps ? 2 : 1; while (k > 1 && side / k < coarseMin) k /= 2; return k; };
  // the photos' places corrected while training (poses: from 15% to 90% of the steps): each photo's
  // centre and turn, as small corrections to where the alignment put it, moved by Adam on the
  // gradients the update step sums (dL/dC = −Σ gp, dL/dθ = −Σ (p − C) × gp); the corrections' mean
  // over the photos taken off after each round of the photos, so the whole scene keeps its place on
  // the map. (views' cams changed in place: what is drawn after uses the corrected places)
  const P6 = poses && views.length >= 3 ? views.map((w) => ({ R0: Float64Array.from(w.cam.R), C0: Float64Array.from(w.cam.C), th: [0, 0, 0], dc: [0, 0, 0], m: new Float64Array(6), s: new Float64Array(6), k: 0 })) : null;
  // (each photo's steps sized so its corrections can reach about 0.4% of the scene's size and 0.6°
  // over the updates it gets: about 0.75 × steps / photos, the steps fading to a tenth)
  const poseUpdates = Math.max(4, (0.75 * steps) / Math.max(1, views.length));
  const poseLR = [(2 * 0.004 * extent) / poseUpdates, (2 * 0.0105) / poseUpdates];
  let poseG = null;
  const placeCam = (v) => {
    const q = P6[v], R = rotVec(-q.th[0], -q.th[1], -q.th[2]), c = views[v].cam, R0 = q.R0;
    const out = new Array(9);
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) out[3 * r + k] = R0[3 * r] * R[k] + R0[3 * r + 1] * R[3 + k] + R0[3 * r + 2] * R[6 + k];
    c.R = out; c.C = [q.C0[0] + q.dc[0], q.C0[1] + q.dc[1], q.C0[2] + q.dc[2]];
    if (poseG) for (const key of [...poseG.cams.keys()]) if (key.startsWith(`${v}|`)) poseG.cams.delete(key);
  };
  const onPose = (fade) => (v, g6) => {
    const q = P6[v], g = [-g6[0], -g6[1], -g6[2], -g6[4], -g6[5], -g6[6]];
    if (!g.every(Number.isFinite)) return;
    q.k++;
    for (let j = 0; j < 6; j++) {
      q.m[j] = 0.9 * q.m[j] + 0.1 * g[j]; q.s[j] = 0.999 * q.s[j] + 0.001 * g[j] * g[j];
      const d = (poseLR[j < 3 ? 0 : 1] * fade() * (q.m[j] / (1 - 0.9 ** q.k))) / (Math.sqrt(q.s[j] / (1 - 0.999 ** q.k)) + 1e-12);
      if (j < 3) q.dc[j] -= d; else q.th[j - 3] -= d;
    }
    placeCam(v);
  };
  // the corrections' mean taken off (the scene's place and turn on the map kept)
  const poseGauge = () => {
    const live = P6.filter((q) => q.k);
    if (live.length < 3) return;
    for (const key of ['dc', 'th']) for (let a = 0; a < 3; a++) { const m = live.reduce((x, q) => x + q[key][a], 0) / live.length; for (const q of live) q[key][a] -= m; }
    P6.forEach((q, v) => { if (q.k) placeCam(v); });
  };
  let previewAt = 0, directPreview = true;
  let saved = { S: S0, A: null, n: n0, t: 0 }, last = { loss: 0, n: n0 }, tries = 0, savedAt = performance.now();
  // where the time goes (see timingText): GPU stages on sampled steps, waits, the work every 100 steps
  const timing = { how: '', sampled: 0, gpu: {}, steps: 0, ms: 0, setup: 0, photo: 0, back: [0, 0], grow: [0, 0], send: [0, 0], prune: [0, 0], pruned: 0 }, t00 = performance.now();
  const how = { careful, backward, raster, sort }, history = []; // (careful … sort: to start another way)
  const way = (h) => [h.careful ? 'part by part' : 'all at once',
    h.raster === 'simple' ? 'simple drawing' : `${h.kind === 'reduce' ? 'slower' : 'quicker'} gradients`,
    { gpu: '', split: 'sorted step by step', cpu: 'sorted on the CPU' }[h.sort]].filter(Boolean).join(', ');
  for (;;) {
    let g = null, at = 'the start';
    const from = saved.t;
    try {
      const c00 = performance.now();
      g = await SplatGPU.create(views, { bg, backward: how.backward, raster: how.raster, sort: how.sort, maxN, ssim, absgs, exposure, errGrow, mip3, stretch, depth, sh });
      g.careful = how.careful; g.watch = how.careful ? 3 : 1;
      if (P6) { poseG = g; g.onPose = onPose(() => 1 - 0.9 * Math.min(1, Math.max(0, (g.t - 0.15 * steps) / (0.75 * steps)))); }
      const backward = g.backwardKind;
      return await guarded(g.device, async () => {
        g.setSplats(saved.S, saved.n, saved.A, saved.H, saved.HA);
        timing.setup += performance.now() - c00;
        let order = [], lossP = null;
        const baseViews = views.map((_, i) => i).filter(i => !views[i].detail);
        const allViews = views.map((_, i) => i);
        for (let t = saved.t + 1; t <= steps; t++) {
          at = `step ${t} of ${steps}`;
          if (!order.length && P6 && t > 0.15 * steps) poseGauge();
          if (!order.length) { order = (t > 0.65 * steps ? allViews : baseViews).slice(); for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } }
          // the centre's rate falls a hundredfold over the run
          lr[0] = lr[1] = lr[2] = lr0[0] * 0.01 ** (t / steps);
          const v = order.pop(), next = order.length ? order[order.length - 1] : -1;
          // (photos kept as JPEGs: this one made whole, and the next one while the GPU works)
          let c0 = performance.now();
          if (views[v].load) await views[v].load();
          if (next >= 0 && views[next].load && views[next].prefetch !== false) views[next].load().catch(() => {});
          timing.photo += performance.now() - c0;
          // (every 20th step timed: by the GPU's timestamps, else every 50th, each part waited for)
          const timed = !(g.watch > 0) && t % (g.qs ? 20 : 50) === 7;
          if (timed) { timing.sampled++; timing.how = g.qs ? 'timestamps' : 'waits'; }
          // (the angle term from shFrom of the way: the broad colours first)
          // Approximate only early tile bounds. Use the exact footprint
          // from 35% onward, including the entire final refinement.
          g.coarseTiles = adaptive && t <= 0.35 * steps ? (t <= 0.1 * steps ? 3 : 1) : 0;
          g.shOn = sh && t > shFrom * steps;
          g.t = t; g.poseOn = !!P6 && t >= 0.15 * steps && t <= 0.9 * steps;
          // surface training (meshReady: SURFACE_TRAINING): splats flattened from flatFrom of the way,
          // opacities made decisive from solidFrom (after the last opacity reset), both ramping in
          if (meshReady) { const r = surfaceRates(meshReady, t, steps); g.flatRate = r.flat; g.solidRate = r.solid; }
          await g.step(v, { t, lr, time: timed ? timing : null, scale: scaleAt(t), dw: depthAt(t) });
          // One snapshot in flight. Never copy optimiser or gradient buffers.
          // Skip the opacity reset while the colours recover.
          if (onPreview && directPreview && t < steps && (t === 1 || t % 5 === 0) && t % 1000 !== 0 && g.n && performance.now() >= previewAt) {
            try {
              onPreview(await g.preview(previewLimit), g.n, t);
              previewAt = performance.now() + 3000;
            } catch (err) {
              // Some devices reject an extra mapping. Reuse the ordinary
              // checkpoint readbacks instead of permanently losing previews.
              directPreview = false;
              previewAt = 0;
              console.warn('Switching to checkpoint previews', err);
            }
          }
          if (t % 25 === 0 || t === steps) {
            // (read when the GPU gets there: the page goes on sending steps)
            const at = t, n = g.n;
            lossP = g.takeLoss().then((l) => { last = { loss: l, n }; onProgress(at / steps, last); });
            lossP.catch(() => {});
          }
          const grow = t >= 300 && t <= until && t % 100 === 0, reset = t % (steps >= 6000 ? 3000 : 1000) === 0 && t <= until, cut = cuts.get(t) || 0, short = t === shortAt;
          // (kept to go on from when the GPU stops: at each growth, else every 100 steps once 20 s
          // have gone by since the last; a read-back of all the splats is slow on a big run)
          const checkpoint = (t % 100 === 0 && performance.now() - savedAt > 20000) ||
            (onPreview && !directPreview && t % 25 === 0 && performance.now() >= previewAt);
          // Reuse two growth checkpoints. Leave the final 40% for fitting
          // the photos after the geometry correction.
          const refine = surface && grow && (t === at100(0.4) || t === Math.floor(until / 100) * 100);
          if (!refine && grow && g.n >= maxN && !reset && !cut && !short && !checkpoint &&
              await g.unchangedAtCap(box, 0.1 * extent)) {
            g.clearGrowth();
            timing.resident = (timing.resident || 0) + 1;
          } else if (grow || reset || cut || short || checkpoint) {
            // (the GPU's steps sent so far finished first: the read-back's own time counted)
            await g.idle();
            let drop = null;
            if (cut) {
              c0 = performance.now();
              g.scoreStart();
              for (const u of scored) { if (views[u].load) await views[u].load(); await g.step(u, { t, mode: 3, scale: scaleAt(t) }); }
              drop = pruneLowest(await g.scores(), g.n, cut);
              timing.prune[0] += performance.now() - c0; timing.prune[1]++;
            }
            c0 = performance.now();
            const s = await g.splats();
            let { S, A, n, H, HA } = s;
            if (onPreview && n && t < steps && performance.now() >= previewAt) {
              onPreview(samplePreview(S, n, previewLimit), n, t);
              previewAt = performance.now() + 3000;
            }
            timing.back[0] += performance.now() - c0; timing.back[1]++;
            if (grow || cut) {
              c0 = performance.now();
              const mean = grow && (n < maxN || drop || refine) ? new Float32Array(n) : null;
              // Regularise the mean for rarely observed candidates. Counts
              // are observations, not necessarily distinct cameras.
              if (mean) for (let i = 0; i < n; i++) {
                const hits = s.st[2 * i + 1];
                mean[i] = hits ? s.st[2 * i] / (hits + (adaptive && views.length > 1 ? 2 : 0)) : 0;
              }
              if (refine) {
                const patch = surface.refine(S, n, mean, A);
                timing.removed = (timing.removed || 0) + patch.removed;
                timing.flattened = (timing.flattened || 0) + patch.flattened;
                timing.clipped = (timing.clipped || 0) + (patch.clipped || 0);
                timing.reinforced = (timing.reinforced || 0) + (patch.reinforced || 0);
                timing.edges = (timing.edges || 0) + (patch.edges || 0);
                if (!drop) drop = patch.drop;
                else for (let i = 0; i < n; i++) drop[i] |= patch.drop[i];
              }
              let gone = 0;
              if (drop) for (let i = 0; i < n; i++) gone += drop[i];
              // (while growing, as many again grown as were pruned: the weakest swapped for new ones
              // where the photos pull, as the paper's growth, which grows wherever they pull, would)
              const more = grow ? Math.max(1000, Math.floor(0.15 * n)) + (prune?.regrow === false ? 0 : gone) : 0;
              const D = densify(S, A, n, mean, { correctOpacity: adaptive, grow: more, small: 0.01 * extent, big: 0.1 * extent, box, maxN, rnd, drop, H, HA });
              timing.pruned += gone;
              ({ S, A, n, H, HA } = D);
              timing.grow[0] += performance.now() - c0; timing.grow[1]++;
            }
            if (reset) { const lo = logit(0.01); for (let i = 0; i < n; i++) if (S[i * SF + 3] > lo) S[i * SF + 3] = lo; }
            if (short) { c0 = performance.now(); timing.shorten = { ...shortenSplats(S, n, views.map((w) => w.cam), shorten), of: n, at: t, ms: performance.now() - c0 }; }
            if (refine || reset || short || S !== s.S) { c0 = performance.now(); g.setSplats(S, n, A, H, HA); timing.send[0] += performance.now() - c0; timing.send[1]++; }
            else if (grow || cut) g.clearGrowth();
            saved = { S, A, n, t, H, HA };
            savedAt = performance.now();
            tries = 0;
          }
          timing.steps++;
        }
        at = 'the end';
        await lossP;
        const s = await g.splats(true);
        const h0 = history[0], note = !h0 ? '' : `${h0.sortWrong ? 'the GPU sorted wrongly' : `the GPU stopped${h0.stage ? ` in ${h0.stage}` : ''}`}${history.length > 1 ? ` (${history.length} tries)` : ''}; went on ${way({ ...how, kind: backward })}`;
        timing.ms = performance.now() - t00; timing.over = (timing.over || 0) + g.over;
        if (g.depth) { let a = 0, b = 0; for (const p of g.depth.grids) { b += p.d.length; for (const x of p.d) if (x > 0) a++; } timing.depth = { ...g.depthStats, share: b ? a / b : 0 }; }
        // (the 3D filter baked in: standard splats, drawn the same with no filter)
        // (and the angle term's mean directions: standard splats)
        if (s.H) bakeSH(s.S, s.H, s.n);
        if (P6) {
          await g.idle(); poseGauge();
          const live = P6.filter((q) => q.k), cm = live.map((q) => Math.hypot(...q.dc)), deg = live.map((q) => (Math.hypot(...q.th) * 180) / Math.PI);
          timing.poses = { photos: live.length, meanM: cm.reduce((a, b) => a + b, 0) / Math.max(1, cm.length), maxM: Math.max(0, ...cm), meanDeg: deg.reduce((a, b) => a + b, 0) / Math.max(1, deg.length), maxDeg: Math.max(0, ...deg) };
        }
        return { S: bakeFilter(s.S, s.n), H: s.H || null, n: s.n, loss: last.loss, backward, note, timing };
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
        const st = e.stage || '', other = () => { if (kind === 'subgroup') how.backward = 'atomic'; else if (kind === 'atomic') how.backward = 'reduce'; else how.raster = 'simple'; };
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
