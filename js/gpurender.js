// Drawing a chunk of the map on the GPU (WebGPU compute shaders): the same steps as renderSteps in
// render.js, pixel for pixel, in 32-bit floats instead of 64-bit. Results match the CPU's to within
// a grey level here and there; the tests compare them.
//
//   classify   each map pixel: ground position, height, which photos see it, the one chosen (seam
//              map or most vertical view); feathered presets blend the photos' colours here too
//   per photo  (multi-band) project and sample the photo, brightness correction, fill what it
//              doesn't cover (push-pull), Gaussian pyramid, add its Laplacian pyramid to the sums
//   collapse   normalise the sums and add the levels back up into the final colours
//
// The block's pixels stay on the GPU throughout; only the photo crops go up and the finished block
// comes back.
import { chunkSetup } from './render.js';
import { NPHI } from './color.js';
import { gpuDevice, pipeline, BufferCache, readBack, guarded } from './gpu.js';

export const GPU_MAX_PHOTOS = 64; // photos per chunk the GPU path takes (the CPU takes any number)
const IMG = 40; // words per photo record
const FMAX = 3.0e38; // stands for "no limit" (WGSL leaves infinities undefined)
// buffer usages (read when drawing: browsers without WebGPU have no GPUBufferUsage)
const STOR = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
const UNI = () => GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

const COMMON = /* wgsl */ `
struct Prm {
  W: u32, H: u32, w: u32, h: u32,
  margin: u32, n: u32, gw: u32, gh: u32,
  flags: u32, oNodes: u32, oSurf: u32, oMask: u32,
  oLab: u32, oArea: u32, oImg: u32, oBeta: u32,
  G: f32, tau: f32, s2: f32, soft: f32,
  photo: u32, p1: u32, p2: u32, p3: u32,
};
const IMG = ${IMG}u;
const MULTIBAND = 1u; const TRIM = 2u; const BICUBIC = 4u;
fn fl(i: u32) -> f32 { return bitcast<f32>(D[i]); }
// height (or mask) grid lookup, as heightFn in surface.js: type 0 none, 1 plane, 2 grid
fn gridZ(o: u32, x: f32, y: f32) -> f32 {
  let t = D[o];
  if (t == 0u) { return 0.0; }
  if (t == 1u) { return fl(o + 1u) * x + fl(o + 2u) * y + fl(o + 3u); }
  let w = D[o + 4u]; let h = D[o + 5u];
  let fx = clamp((x - fl(o + 1u)) / fl(o + 3u), 0.0, f32(w - 1u));
  let fy = clamp((y - fl(o + 2u)) / fl(o + 3u), 0.0, f32(h - 1u));
  let ix = min(w - 2u, u32(fx)); let iy = min(h - 2u, u32(fy));
  let tx = fx - f32(ix); let ty = fy - f32(iy); let k = o + 6u + iy * w + ix;
  return (fl(k) * (1.0 - tx) + fl(k + 1u) * tx) * (1.0 - ty) + (fl(k + w) * (1.0 - tx) + fl(k + w + 1u) * tx) * ty;
}
struct Pr { u: f32, v: f32, d: f32, ok: bool };
// camera.project: pinhole with Brown-Conrady distortion; b = the photo's record
fn proj(b: u32, X: f32, Y: f32, Z: f32) -> Pr {
  var r: Pr; r.ok = false;
  let dx = X - fl(b + 19u); let dy = Y - fl(b + 20u); let dz = Z - fl(b + 21u);
  let zc = fl(b + 16u) * dx + fl(b + 17u) * dy + fl(b + 18u) * dz;
  if (zc <= 1e-6) { return r; }
  let x = (fl(b + 10u) * dx + fl(b + 11u) * dy + fl(b + 12u) * dz) / zc;
  let y = (fl(b + 13u) * dx + fl(b + 14u) * dy + fl(b + 15u) * dz) / zc;
  let r2 = x * x + y * y;
  if (r2 > fl(b + 22u)) { return r; }
  let k1 = fl(b + 3u); let k2 = fl(b + 4u); let k3 = fl(b + 5u); let p1 = fl(b + 6u); let p2 = fl(b + 7u);
  let rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
  let xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
  let yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
  r.u = fl(b) * xd + fl(b + 1u); r.v = fl(b) * yd + fl(b + 2u); r.d = zc; r.ok = true;
  return r;
}
// color.correction × the photo's gain
fn corr(b: u32, E: f32, N: f32, Z: f32, u: f32, v: f32) -> f32 {
  let gain = fl(b + 30u);
  if (D[b + 34u] == 0u) { return gain; }
  let dx = E - fl(b + 19u); let dy = N - fl(b + 20u); let dz = Z - fl(b + 21u);
  var n = sqrt(dx * dx + dy * dy + dz * dz);
  if (n == 0.0) { n = 1.0; }
  let e = dx / n; let nn = dy / n;
  let hx = fl(b + 8u) / 2.0; let hy = fl(b + 9u) / 2.0;
  let cu = u - fl(b + 1u); let cv = v - fl(b + 2u);
  let g = prm.oBeta + D[b + 33u] * ${NPHI}u;
  let s = fl(b + 32u) + fl(g) * e + fl(g + 1u) * nn + fl(g + 2u) * e * e + fl(g + 3u) * nn * nn + fl(g + 4u) * e * nn
    + fl(g + 5u) * ((cu * cu + cv * cv) / (hx * hx + hy * hy));
  return exp(-s) * gain;
}
fn px(i: u32) -> vec3<f32> { let c = PX[i]; return vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)); }
fn bilinear(o: u32, w: i32, h: i32, x: f32, y: f32) -> vec3<f32> {
  let x0 = i32(floor(x)); let y0 = i32(floor(y));
  let fx = x - f32(x0); let fy = y - f32(y0);
  let x1 = min(w - 1, x0 + 1); let y1 = min(h - 1, y0 + 1);
  return px(o + u32(y0 * w + x0)) * ((1.0 - fx) * (1.0 - fy)) + px(o + u32(y0 * w + x1)) * (fx * (1.0 - fy))
    + px(o + u32(y1 * w + x0)) * ((1.0 - fx) * fy) + px(o + u32(y1 * w + x1)) * (fx * fy);
}
fn cubicW(t: f32) -> vec4<f32> {
  let t2 = t * t; let t3 = t2 * t;
  return vec4<f32>(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
}
fn samplePx(b: u32, x: f32, y: f32) -> vec3<f32> {
  let o = D[b + 35u]; let w = i32(fl(b + 26u)); let h = i32(fl(b + 27u));
  let x0 = i32(floor(x)); let y0 = i32(floor(y));
  if ((prm.flags & BICUBIC) == 0u || x0 < 1 || y0 < 1 || x0 > w - 3 || y0 > h - 3) {
    return bilinear(o, w, h, min(f32(w - 1), max(0.0, x)), min(f32(h - 1), max(0.0, y)));
  }
  let wx = cubicW(x - f32(x0)); let wy = cubicW(y - f32(y0));
  var c = vec3<f32>(0.0);
  for (var j = 0; j < 4; j++) {
    let row = (y0 - 1 + j) * w + x0 - 1;
    let r = px(o + u32(row)) * wx.x + px(o + u32(row + 1)) * wx.y + px(o + u32(row + 2)) * wx.z + px(o + u32(row + 3)) * wx.w;
    c += r * wy[j];
  }
  return c;
}
`;

const CLASSIFY = /* wgsl */ `
@group(0) @binding(0) var<uniform> prm: Prm;
@group(0) @binding(1) var<storage, read> D: array<u32>;
@group(0) @binding(2) var<storage, read> PX: array<u32>;
@group(0) @binding(3) var<storage, read_write> geo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outp: array<u32>;
@group(0) @binding(5) var<storage, read_write> gflags: array<u32>;
@group(0) @binding(6) var<storage, read_write> stats: array<atomic<u32>>;
${COMMON}
fn insideArea(E: f32, N: f32) -> bool {
  let o = prm.oArea; let n = D[o];
  if (n == 0u) { return true; }
  if (E < fl(o + 1u) || E > fl(o + 3u) || N < fl(o + 2u) || N > fl(o + 4u)) { return false; }
  var inside = false;
  var j = n - 1u;
  for (var i = 0u; i < n; i++) {
    let xi = fl(o + 5u + 2u * i); let yi = fl(o + 6u + 2u * i); let xj = fl(o + 5u + 2u * j); let yj = fl(o + 6u + 2u * j);
    if ((yi > N) != (yj > N) && E < ((xj - xi) * (N - yi)) / (yj - yi) + xi) { inside = !inside; }
    j = i;
  }
  return inside;
}
// seams.seamShare: the photos' shares at a point from the seam map
var<private> LI: array<u32, 16>;
var<private> LW: array<f32, 16>;
var<private> nl: u32;
fn seamShare(E: f32, N: f32) {
  let o = prm.oLab; nl = 0u;
  let lw = i32(D[o + 4u]); let lh = i32(D[o + 5u]);
  let fx = (E - fl(o + 1u)) / fl(o + 3u) - 0.5; let fy = (N - fl(o + 2u)) / fl(o + 3u) - 0.5;
  let ix = i32(floor(fx)); let iy = i32(floor(fy));
  var tot = 0.0;
  for (var b = -1; b <= 2; b++) {
    let y = iy + b;
    if (y < 0 || y >= lh) { continue; }
    let dy = fy - f32(y);
    for (var a = -1; a <= 2; a++) {
      let x = ix + a;
      if (x < 0 || x >= lw) { continue; }
      let id = D[o + 6u + u32(y * lw + x)];
      if (id == 65535u) { continue; }
      let dx = fx - f32(x);
      let wt = exp(-(dx * dx + dy * dy) / (2.0 * 0.7 * 0.7));
      tot += wt;
      var k = 0u;
      for (; k < nl; k++) { if (LI[k] == id) { LW[k] += wt; break; } }
      if (k == nl) { LI[nl] = id; LW[nl] = wt; nl++; }
    }
  }
  for (var k = 0u; k < nl; k++) { LW[k] /= tot; }
}
fn shareOf(id: u32) -> f32 {
  for (var q = 0u; q < nl; q++) { if (LI[q] == id) { return min(1.0, max(0.0, 0.5 + (LW[q] - 0.5) / prm.soft)); } }
  return 0.0;
}
fn packRGB(c: vec3<f32>) -> u32 {
  let q = vec3<u32>(clamp(round(c), vec3<f32>(0.0), vec3<f32>(255.0)));
  return q.x | (q.y << 8u) | (q.z << 16u) | (255u << 24u);
}
struct Seen { us: f32, vs: f32, fu: f32, fv: f32, c: f32, t: f32, ok: bool };
// a photo's seen grid (bytes from word a) on the chunk's frame (header at prm.p1): bilinear
fn seenByte(a: u32, k: u32) -> f32 { return f32((D[a + (k >> 2u)] >> ((k & 3u) * 8u)) & 255u); }
fn seenHere(a: u32, E: f32, N: f32) -> f32 {
  let h = prm.p1; let fw = D[h + 3u]; let fh = D[h + 4u];
  let fx = clamp((E - fl(h)) / fl(h + 2u), 0.0, f32(fw) - 1.001); let fy = clamp((N - fl(h + 1u)) / fl(h + 2u), 0.0, f32(fh) - 1.001);
  let i = u32(floor(fx)); let j = u32(floor(fy)); let tx = fx - f32(i); let ty = fy - f32(j); let k = j * fw + i;
  return (seenByte(a, k) * (1.0 - tx) + seenByte(a, k + 1u) * tx) * (1.0 - ty) + (seenByte(a, k + fw) * (1.0 - tx) + seenByte(a, k + fw + 1u) * tx) * ty;
}
fn seenAt(b: u32, E: f32, N: f32, Z: f32, vis: bool) -> Seen {
  var r: Seen; r.ok = false;
  let pr = proj(b, E, N, Z);
  if (!pr.ok) { return r; }
  let s = fl(b + 25u);
  let us = (pr.u - fl(b + 23u) + 0.5) * s - 0.5; let vs = (pr.v - fl(b + 24u) + 0.5) * s - 0.5;
  if (us < 0.0 || vs < 0.0 || us > fl(b + 26u) - 1.0 || vs > fl(b + 27u) - 1.0) { return r; }
  // true ortho: not where something nearer hides the ground from this photo (seenGrid in render.js)
  if (vis && D[b + 36u] != 0u && seenHere(D[b + 36u], E, N) < 0.5) { return r; }
  let edge = min(min(pr.u, fl(b + 8u) - pr.u), min(pr.v, fl(b + 9u) - pr.v)) / fl(b + 28u);
  if (edge <= 0.0) { return r; }
  var t = 1.0;
  if (edge < 1.0) { t = edge * edge * (3.0 - 2.0 * edge); }
  let dE = E - fl(b + 19u); let dN = N - fl(b + 20u);
  r.c = sqrt(dE * dE + dN * dN) / max(1.0, fl(b + 21u) - Z) + fl(b + 29u) + (1.0 - t) * 0.5;
  r.us = us; r.vs = vs; r.fu = pr.u; r.fv = pr.v; r.t = max(t, 1e-4); r.ok = true;
  return r;
}
fn agree(d: vec3<f32>) -> f32 { return exp(-dot(d, d) / (3.0 * prm.s2)); }
var<private> CC: array<vec3<f32>, ${GPU_MAX_PHOTOS}>;
var<private> WB: array<f32, ${GPU_MAX_PHOTOS}>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x; let y = gid.y;
  if (x >= prm.W || y >= prm.H) { return; }
  let p = y * prm.W + x;
  geo[p] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
  let mg = prm.margin;
  let inner = x >= mg && y >= mg && x < mg + prm.w && y < mg + prm.h;
  var o = 0u;
  if (inner) { o = (y - mg) * prm.w + (x - mg); outp[o] = 0u; gflags[o] = 0u; }
  // ground position from the node grid
  let gyf = f32(y) / prm.G; let gy0 = min(f32(prm.gh - 2u), floor(gyf)); let ty = gyf - gy0;
  let gxf = f32(x) / prm.G; let gx0 = min(f32(prm.gw - 2u), floor(gxf)); let tx = gxf - gx0;
  let k = prm.oNodes + 2u * (u32(gy0) * prm.gw + u32(gx0)); let r = 2u * prm.gw;
  let E = (fl(k) * (1.0 - tx) + fl(k + 2u) * tx) * (1.0 - ty) + (fl(k + r) * (1.0 - tx) + fl(k + r + 2u) * tx) * ty;
  let N = (fl(k + 1u) * (1.0 - tx) + fl(k + 3u) * tx) * (1.0 - ty) + (fl(k + r + 1u) * (1.0 - tx) + fl(k + r + 3u) * tx) * ty;
  if (!insideArea(E, N)) { return; }
  let hasMask = D[prm.oMask] != 0u;
  var inside = true;
  if (hasMask) { inside = gridZ(prm.oMask, E, N) >= 0.5; }
  if ((prm.flags & TRIM) != 0u && hasMask && !inside) { return; }
  let Z = gridZ(prm.oSurf, E, N);
  var cmin = 3.0e38; var cnt = 0u; var best = -1;
  var valid = vec2<u32>(0u, 0u);
  // true ortho: photos that see this spot of ground (when none do, all that look this way)
  var vis = prm.p1 != 0u;
  loop {
    for (var i = 0u; i < prm.n; i++) {
      let v = seenAt(prm.oImg + i * IMG, E, N, Z, vis);
      if (!v.ok) { continue; }
      valid[i >> 5u] |= 1u << (i & 31u); cnt++;
      if (v.c < cmin) { cmin = v.c; best = i32(i); }
    }
    if (cnt > 0u || !vis) { break; }
    vis = false;
  }
  if (cnt == 0u) {
    if (hasMask && inside && inner) { gflags[o] = 1u; atomicAdd(&stats[8], 1u); }
    return;
  }
  let multiband = (prm.flags & MULTIBAND) != 0u;
  var useLab = false;
  if (D[prm.oLab] != 0u) {
    seamShare(E, N);
    var shMax = 0.0;
    for (var i = 0u; i < prm.n; i++) {
      if ((valid[i >> 5u] & (1u << (i & 31u))) == 0u) { continue; }
      let sh = shareOf(D[prm.oImg + i * IMG + 31u]);
      if (sh > shMax) { shMax = sh; if (multiband) { best = i32(i); } }
    }
    useLab = shMax > 0.0;
  }
  if (multiband) {
    geo[p] = vec4<f32>(E, N, Z, f32(best));
    atomicOr(&stats[u32(best) >> 5u], 1u << (u32(best) & 31u));
    return;
  }
  // feathered: the candidates' colours, averaged only where they agree (see render.js)
  var m = 0u;
  for (var i = 0u; i < prm.n; i++) {
    if ((valid[i >> 5u] & (1u << (i & 31u))) == 0u) { continue; }
    let b = prm.oImg + i * IMG;
    let v = seenAt(b, E, N, Z, vis);
    let dc = v.c - cmin;
    var sh = 0.0;
    if (useLab) { sh = shareOf(D[b + 31u]); if (!(sh > 0.0)) { continue; } }
    else if (dc > 12.0 * prm.tau) { continue; }
    let g = corr(b, E, N, Z, v.fu, v.fv);
    CC[m] = samplePx(b, v.us, v.vs) * g;
    if (useLab) { WB[m] = v.t * sh; } else { WB[m] = v.t * exp(-dc / prm.tau); }
    m++;
  }
  var rf = 0u;
  if (m > 1u) {
    var bestS = -1.0;
    for (var a = 0u; a < m; a++) {
      var s = 0.0;
      for (var b2 = 0u; b2 < m; b2++) { s += WB[b2] * agree(CC[a] - CC[b2]); }
      if (s > bestS) { bestS = s; rf = a; }
    }
  }
  var sum = vec3<f32>(0.0); var sw = 0.0;
  for (var b2 = 0u; b2 < m; b2++) {
    var wgt = WB[b2];
    if (b2 != rf) { wgt *= agree(CC[rf] - CC[b2]); }
    sum += wgt * CC[b2]; sw += wgt;
  }
  if (inner) { outp[o] = packRGB(sum / sw); }
}
`;

const WARP = /* wgsl */ `
@group(0) @binding(0) var<uniform> prm: Prm;
@group(0) @binding(1) var<storage, read> D: array<u32>;
@group(0) @binding(2) var<storage, read> PX: array<u32>;
@group(0) @binding(3) var<storage, read> geo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> G0: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> M0: array<u32>;
${COMMON}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= prm.W || gid.y >= prm.H) { return; }
  let p = gid.y * prm.W + gid.x;
  G0[p] = vec4<f32>(0.0); M0[p] = 0u;
  let g = geo[p];
  if (g.w < 0.0) { return; }
  let b = prm.oImg + prm.photo * IMG;
  let pr = proj(b, g.x, g.y, g.z);
  if (!pr.ok) { return; }
  let s = fl(b + 25u);
  let us = (pr.u - fl(b + 23u) + 0.5) * s - 0.5; let vs = (pr.v - fl(b + 24u) + 0.5) * s - 0.5;
  if (us < 0.0 || vs < 0.0 || us > fl(b + 26u) - 1.0 || vs > fl(b + 27u) - 1.0) { return; }
  let c = samplePx(b, us, vs) * corr(b, g.x, g.y, g.z, pr.u, pr.v);
  var wt = 0.0;
  if (u32(g.w) == prm.photo) { wt = 1.0; }
  G0[p] = vec4<f32>(c, wt); M0[p] = 1u;
}
`;

// level kernels: L.w × L.h is the finer level, L.W × L.H the coarser one
const LEVEL = /* wgsl */ `
struct Lv { w: u32, h: u32, W: u32, H: u32, top: u32, q1: u32, q2: u32, q3: u32 };
@group(0) @binding(0) var<uniform> L: Lv;
`;
const EXPAND = /* wgsl */ `
// render.js expand: the coarser level up to the finer size at (x, y), same 3- and 2-tap weights
fn expandAt(x: u32, y: u32) -> vec4<f32> {
  let y0 = y / 2u; let x0 = x / 2u;
  var rows: array<u32, 3>; var wy: array<f32, 3>;
  if (y % 2u == 0u) { rows = array<u32, 3>(select(y0 - 1u, 0u, y0 == 0u), min(L.H - 1u, y0), min(L.H - 1u, y0 + 1u)); wy = array<f32, 3>(0.125, 0.75, 0.125); }
  else { rows = array<u32, 3>(min(L.H - 1u, y0), min(L.H - 1u, y0 + 1u), 0u); wy = array<f32, 3>(0.5, 0.5, 0.0); }
  var cols: array<u32, 3>; var wx: array<f32, 3>;
  if (x % 2u == 0u) { cols = array<u32, 3>(select(x0 - 1u, 0u, x0 == 0u), min(L.W - 1u, x0), min(L.W - 1u, x0 + 1u)); wx = array<f32, 3>(0.125, 0.75, 0.125); }
  else { cols = array<u32, 3>(min(L.W - 1u, x0), min(L.W - 1u, x0 + 1u), 0u); wx = array<f32, 3>(0.5, 0.5, 0.0); }
  var o = vec4<f32>(0.0);
  for (var j = 0u; j < 3u; j++) {
    if (wy[j] == 0.0) { continue; }
    var r = vec4<f32>(0.0);
    for (var i = 0u; i < 3u; i++) { if (wx[i] != 0.0) { r += C[rows[j] * L.W + cols[i]] * wx[i]; } }
    o += r * wy[j];
  }
  return o;
}
`;
const FILL_DOWN = /* wgsl */ `${LEVEL}
@group(0) @binding(1) var<storage, read> F: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> FM: array<u32>;
@group(0) @binding(3) var<storage, read_write> C: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> CM: array<u32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let X = gid.x; let Y = gid.y;
  if (X >= L.W || Y >= L.H) { return; }
  var s = vec3<f32>(0.0); var k = 0u;
  for (var dy = 0u; dy < 2u; dy++) { for (var dx = 0u; dx < 2u; dx++) {
    let x = 2u * X + dx; let y = 2u * Y + dy;
    if (x < L.w && y < L.h && FM[y * L.w + x] != 0u) { s += F[y * L.w + x].xyz; k++; }
  } }
  var c = vec3<f32>(0.0);
  if (k > 0u) { c = s / f32(k); }
  C[Y * L.W + X] = vec4<f32>(c, 0.0); CM[Y * L.W + X] = select(0u, 1u, k > 0u);
}
`;
const FILL_UP = /* wgsl */ `${LEVEL}
@group(0) @binding(1) var<storage, read_write> F: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> FM: array<u32>;
@group(0) @binding(3) var<storage, read> C: array<vec4<f32>>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x; let y = gid.y;
  if (x >= L.w || y >= L.h || FM[y * L.w + x] != 0u) { return; }
  // render.js fillInvalid's bilinear upsampling, with its index clamps
  let Hc = i32(L.H); let Wc = i32(L.W);
  let v = min(f32(Hc - 1), max(0.0, (f32(y) + 0.5) / 2.0 - 0.5));
  let v0 = min(Hc - 2, i32(v)); let fv = v - f32(max(0, v0));
  let r0 = u32(max(0, v0)) * L.W; let r1 = u32(min(Hc - 1, v0 + 1)) * L.W;
  let u = min(f32(Wc - 1), max(0.0, (f32(x) + 0.5) / 2.0 - 0.5));
  let u0 = max(0, min(Wc - 2, i32(u))); let u1 = min(Wc - 1, u0 + 1); let fu = u - f32(u0);
  let c = (C[r0 + u32(u0)].xyz * (1.0 - fu) + C[r0 + u32(u1)].xyz * fu) * (1.0 - fv) + (C[r1 + u32(u0)].xyz * (1.0 - fu) + C[r1 + u32(u1)].xyz * fu) * fv;
  let p = y * L.w + x;
  F[p] = vec4<f32>(c, F[p].w);
}
`;
const REDUCE = /* wgsl */ `${LEVEL}
@group(0) @binding(1) var<storage, read> F: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> C: array<vec4<f32>>;
fn rowAt(r: u32, x: u32) -> vec4<f32> {
  let a = r * L.w;
  return (F[a + select(x - 2u, 0u, x < 2u)] + 4.0 * F[a + select(x - 1u, 0u, x < 1u)] + 6.0 * F[a + x]
    + 4.0 * F[a + min(L.w - 1u, x + 1u)] + F[a + min(L.w - 1u, x + 2u)]) / 16.0;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let X = gid.x; let Y = gid.y;
  if (X >= L.W || Y >= L.H) { return; }
  let x = 2u * X; let y = 2u * Y;
  C[Y * L.W + X] = (rowAt(select(y - 2u, 0u, y < 2u), x) + 4.0 * rowAt(select(y - 1u, 0u, y < 1u), x) + 6.0 * rowAt(y, x)
    + 4.0 * rowAt(min(L.h - 1u, y + 1u), x) + rowAt(min(L.h - 1u, y + 2u), x)) / 16.0;
}
`;
const ACCUM = /* wgsl */ `${LEVEL}
@group(0) @binding(1) var<storage, read> F: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> C: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> A: array<vec4<f32>>;
${EXPAND}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x; let y = gid.y;
  if (x >= L.w || y >= L.h) { return; }
  let p = y * L.w + x;
  let g = F[p];
  var lap = g.xyz;
  if (L.top == 0u) { lap -= expandAt(x, y).xyz; }
  A[p] += vec4<f32>(lap * g.w, g.w);
}
`;
const COLLAPSE = /* wgsl */ `${LEVEL}
@group(0) @binding(1) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> C: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> R: array<vec4<f32>>;
${EXPAND}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x; let y = gid.y;
  if (x >= L.w || y >= L.h) { return; }
  let p = y * L.w + x;
  let a = A[p];
  var v = vec3<f32>(0.0);
  if (a.w > 1e-6) { v = a.xyz / a.w; }
  if (L.top == 0u) { v += expandAt(x, y).xyz; }
  R[p] = vec4<f32>(v, 0.0);
}
`;
const OUTPUT = /* wgsl */ `
@group(0) @binding(0) var<uniform> prm: Prm;
@group(0) @binding(1) var<storage, read> geo: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> R0: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> outp: array<u32>;
struct Prm {
  W: u32, H: u32, w: u32, h: u32,
  margin: u32, n: u32, gw: u32, gh: u32,
  flags: u32, oNodes: u32, oSurf: u32, oMask: u32,
  oLab: u32, oArea: u32, oImg: u32, oBeta: u32,
  G: f32, tau: f32, s2: f32, soft: f32,
  photo: u32, p1: u32, p2: u32, p3: u32,
};
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = gid.x; let y = gid.y;
  if (x >= prm.w || y >= prm.h) { return; }
  let p = (y + prm.margin) * prm.W + x + prm.margin;
  var c = 0u;
  if (geo[p].w >= 0.0) {
    let q = vec3<u32>(clamp(round(R0[p].xyz), vec3<f32>(0.0), vec3<f32>(255.0)));
    c = q.x | (q.y << 8u) | (q.z << 16u) | (255u << 24u);
  }
  outp[y * prm.w + x] = c;
}
`;

/** The job's inputs as one array of 32-bit words (floats stored by their bits). */
function packData(job, set) {
  const { gw, gh, nE, nN, imgs } = set;
  const grid = (S) => (!S ? [0] : S.plane ? [1, S.plane.a, S.plane.b, S.plane.c] : null);
  const parts = [];
  let at = 0;
  const add = (len) => { const o = at; at += len; return o; };
  const oNodes = add(2 * gw * gh);
  const surfLen = (S) => (!S || S.plane ? 4 : 6 + S.w * S.h);
  const oSurf = add(surfLen(job.surface)), oMask = add(surfLen(job.mask));
  const lab = job.labels;
  const oLab = add(lab ? 6 + lab.w * lab.h : 1);
  const area = job.area;
  const oArea = add(area ? 5 + 2 * area.length : 1);
  const oImg = add(IMG * imgs.length);
  const beta = job.beta || new Float64Array(NPHI * 8);
  const oBeta = add(beta.length);
  // true ortho: the frame of the seen grids, then each photo's grid, bytes packed four to a word
  const VF = set.vis, oVF = VF ? add(5) : 0;
  const oSeen = imgs.map((im) => (VF && im.seen ? add(Math.ceil(im.seen.length / 4)) : 0));
  const buf = new ArrayBuffer(at * 4), F = new Float32Array(buf), U = new Uint32Array(buf);
  for (let k = 0; k < gw * gh; k++) { F[oNodes + 2 * k] = nE[k]; F[oNodes + 2 * k + 1] = nN[k]; }
  const putGrid = (o, S) => {
    const g = grid(S);
    if (g) { U[o] = g[0]; for (let i = 1; i < g.length; i++) F[o + i] = g[i]; return; }
    U[o] = 2; F[o + 1] = S.x0; F[o + 2] = S.y0; F[o + 3] = S.cell; U[o + 4] = S.w; U[o + 5] = S.h;
    F.set(S.z, o + 6);
  };
  putGrid(oSurf, job.surface); putGrid(oMask, job.mask);
  if (lab) { U[oLab] = 1; F[oLab + 1] = lab.x0; F[oLab + 2] = lab.y0; F[oLab + 3] = lab.cell; U[oLab + 4] = lab.w; U[oLab + 5] = lab.h; U.set(lab.ids, oLab + 6); } else U[oLab] = 0;
  if (area) {
    U[oArea] = area.length;
    F[oArea + 1] = Math.min(...area.map((p) => p[0])); F[oArea + 2] = Math.min(...area.map((p) => p[1]));
    F[oArea + 3] = Math.max(...area.map((p) => p[0])); F[oArea + 4] = Math.max(...area.map((p) => p[1]));
    area.forEach(([x, y], i) => { F[oArea + 5 + 2 * i] = x; F[oArea + 6 + 2 * i] = y; });
  } else U[oArea] = 0;
  imgs.forEach((im, i) => {
    const b = oImg + i * IMG, K = im.K;
    F.set([K.f, K.cx, K.cy, K.k1 || 0, K.k2 || 0, K.k3 || 0, K.p1 || 0, K.p2 || 0, K.w, K.h], b);
    F.set(im.R, b + 10); F.set(im.C, b + 19);
    F[b + 22] = isFinite(im.r2) ? im.r2 : FMAX;
    F[b + 23] = im.ox; F[b + 24] = im.oy; F[b + 25] = im.s; F[b + 26] = im.pw; F[b + 27] = im.ph;
    F[b + 28] = im.taper; F[b + 29] = im.penalty || 0; F[b + 30] = im.gain || 1;
    U[b + 31] = im.id;
    if (im.rad) { F[b + 32] = im.rad.x; U[b + 33] = im.rad.group || 0; U[b + 34] = 1; }
    U[b + 35] = im.pixAt || 0;
    if (oSeen[i]) { U[b + 36] = oSeen[i]; new Uint8Array(buf, oSeen[i] * 4, im.seen.length).set(im.seen); }
  });
  F.set(beta, oBeta);
  if (VF) { F[oVF] = VF.x0; F[oVF + 1] = VF.y0; F[oVF + 2] = VF.cell; U[oVF + 3] = VF.w; U[oVF + 4] = VF.h; }
  return { buf, oNodes, oSurf, oMask, oLab, oArea, oImg, oBeta, oVF };
}

/** Level sizes, from W × H halving (rounding up) down to 1 × 1. */
function levelSizes(W, H) {
  const s = [[W, H]];
  while (s[s.length - 1][0] > 1 || s[s.length - 1][1] > 1) { const [a, b] = s[s.length - 1]; s.push([Math.ceil(a / 2), Math.ceil(b / 2)]); }
  return s;
}

const caches = new WeakMap();

/**
 * Draw a chunk on the GPU. where: Map id -> { w, h, ox, oy, s } (where each photo crop lies);
 * load(id): Promise of the crop's RGBA pixels. Returns what renderSteps returns.
 * Throws when the GPU can't take the chunk (the caller draws it on the CPU then).
 */
let queue = Promise.resolve(), pending = 0;
export function renderGPU(job, where, load) {
  pending++;
  const run = queue.then(async () => {
    const device = await gpuDevice();
    try { return await guarded(device, () => drawChunk(device, job, where, load)); }
    finally {
      // give the GPU memory back between blocks: on phones it is the same memory the page uses
      if (--pending === 0) caches.get(device)?.clear();
    }
  });
  queue = run.catch(() => {});
  return run;
}

async function drawChunk(device, job, where, load) {
  const { w, h, opts = {} } = job;
  const set = chunkSetup(job, where);
  const { multiband, margin, W, H, G, gw, gh, imgs } = set;
  const n = imgs.length;
  const out = new Uint8ClampedArray(w * h * 4);
  if (!n) return out;
  if (n > GPU_MAX_PHOTOS) throw new Error(`${n} photos reach this block, more than the GPU path takes`);
  let cache = caches.get(device);
  if (!cache) { cache = new BufferCache(device); caches.set(device, cache); }
  const levels = opts.levels ?? 5;

  // photo pixels: every crop at once (feathered), or one at a time (multi-band)
  let pixWords = 0;
  for (const im of imgs) {
    if (multiband) { im.pixAt = 0; pixWords = Math.max(pixWords, im.pw * im.ph); }
    else { im.pixAt = pixWords; pixWords += im.pw * im.ph; }
  }
  pixWords = Math.max(1, pixWords);
  const pix = cache.get('pix', pixWords * 4, STOR());
  const crops = [];
  if (!multiband) {
    for (const im of imgs) crops.push(load(im.id).then((d) => { device.queue.writeBuffer(pix, im.pixAt * 4, d.buffer, d.byteOffset, im.pw * im.ph * 4); }));
    await Promise.all(crops);
  }

  const pk = packData(job, set);
  const data = cache.get('data', pk.buf.byteLength, STOR());
  device.queue.writeBuffer(data, 0, pk.buf);
  const prmBuf = new ArrayBuffer(96), PU = new Uint32Array(prmBuf), PF = new Float32Array(prmBuf);
  PU.set([W, H, w, h, margin, n, gw, gh, (multiband ? 1 : 0) | (opts.trim ? 2 : 0) | (opts.interp === 'bicubic' ? 4 : 0), pk.oNodes, pk.oSurf, pk.oMask, pk.oLab, pk.oArea, pk.oImg, pk.oBeta]);
  PF[16] = G; PF[17] = opts.sharp ?? 0.03; PF[18] = 2 * (opts.agree ?? 24) ** 2; PF[19] = opts.seamSoft ?? 0.5;
  PU[21] = pk.oVF; // p1: the seen grids' frame (0: no true-ortho check)
  const prm = cache.get('prm', 96, UNI());
  device.queue.writeBuffer(prm, 0, prmBuf);

  const N = W * H;
  const geo = cache.get('geo', N * 16, STOR()), outp = cache.get('out', w * h * 4, STOR()), gflags = cache.get('gaps', w * h * 4, STOR());
  const stats = cache.get('stats', 64, STOR());
  const wg = (a, b) => [Math.ceil(a / 8), Math.ceil(b / 8)];
  const bind = (p, bufs) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });

  let enc = device.createCommandEncoder();
  enc.clearBuffer(stats);
  let pass = enc.beginComputePass();
  const pc = pipeline(device, CLASSIFY, 'main');
  pass.setPipeline(pc); pass.setBindGroup(0, bind(pc, [prm, data, pix, geo, outp, gflags, stats]));
  pass.dispatchWorkgroups(...wg(W, H));
  pass.end();
  device.queue.submit([enc.finish()]);
  const st = new Uint32Array(await readBack(device, stats, 64, cache, 'readStats'));
  const gapCount = st[8];

  if (multiband) {
    const sizes = levelSizes(W, H);
    const Lf = sizes.length - 1, L = Math.min(levels, Lf);
    const Gb = sizes.map(([a, b], l) => cache.get('G' + l, a * b * 16, STOR()));
    const Mb = sizes.map(([a, b], l) => cache.get('M' + l, a * b * 4, STOR()));
    const Ab = sizes.slice(0, L + 1).map(([a, b], l) => cache.get('A' + l, a * b * 16, STOR()));
    // per-level dimensions: level l (finer) with l + 1 (coarser)
    const lv = sizes.map(([a, b], l) => {
      const u = cache.get('lv' + l, 32, UNI()), [c, d] = sizes[Math.min(Lf, l + 1)];
      device.queue.writeBuffer(u, 0, new Uint32Array([a, b, c, d, l >= L ? 1 : 0, 0, 0, 0]));
      return u;
    });
    const pw = pipeline(device, WARP, 'main'), pd = pipeline(device, FILL_DOWN, 'main'), pu = pipeline(device, FILL_UP, 'main');
    const pr = pipeline(device, REDUCE, 'main'), pa = pipeline(device, ACCUM, 'main'), pcl = pipeline(device, COLLAPSE, 'main'), po = pipeline(device, OUTPUT, 'main');
    const bWarp = bind(pw, [prm, data, pix, geo, Gb[0], Mb[0]]);
    const bDown = sizes.slice(0, Lf).map((_, l) => bind(pd, [lv[l], Gb[l], Mb[l], Gb[l + 1], Mb[l + 1]]));
    const bUp = sizes.slice(0, Lf).map((_, l) => bind(pu, [lv[l], Gb[l], Mb[l], Gb[l + 1]]));
    const bRed = sizes.slice(0, L).map((_, l) => bind(pr, [lv[l], Gb[l], Gb[l + 1]]));
    const bAcc = sizes.slice(0, L + 1).map((_, l) => bind(pa, [lv[l], Gb[l], Gb[Math.min(Lf, l + 1)], Ab[l]]));
    enc = device.createCommandEncoder();
    for (const A of Ab) enc.clearBuffer(A);
    device.queue.submit([enc.finish()]);
    for (let i = 0; i < n; i++) {
      if (!(st[i >> 5] & (1 << (i & 31)))) continue; // never the chosen photo anywhere here
      const im = imgs[i], d = await load(im.id);
      device.queue.writeBuffer(pix, 0, d.buffer, d.byteOffset, im.pw * im.ph * 4);
      device.queue.writeBuffer(prm, 80, new Uint32Array([i]));
      enc = device.createCommandEncoder();
      pass = enc.beginComputePass();
      pass.setPipeline(pw); pass.setBindGroup(0, bWarp); pass.dispatchWorkgroups(...wg(W, H));
      pass.setPipeline(pd);
      for (let l = 0; l < Lf; l++) { pass.setBindGroup(0, bDown[l]); pass.dispatchWorkgroups(...wg(...sizes[l + 1])); }
      pass.setPipeline(pu);
      for (let l = Lf - 1; l >= 0; l--) { pass.setBindGroup(0, bUp[l]); pass.dispatchWorkgroups(...wg(...sizes[l])); }
      pass.setPipeline(pr);
      for (let l = 0; l < L; l++) { pass.setBindGroup(0, bRed[l]); pass.dispatchWorkgroups(...wg(...sizes[l + 1])); }
      pass.setPipeline(pa);
      for (let l = 0; l <= L; l++) { pass.setBindGroup(0, bAcc[l]); pass.dispatchWorkgroups(...wg(...sizes[l])); }
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    // normalise and collapse into the G buffers, then the block's pixels
    enc = device.createCommandEncoder();
    pass = enc.beginComputePass();
    pass.setPipeline(pcl);
    const none = cache.get('none', 16, STOR());
    for (let l = L; l >= 0; l--) {
      pass.setBindGroup(0, bind(pcl, [lv[l], Ab[l], l < Lf ? Gb[l + 1] : none, Gb[l]]));
      pass.dispatchWorkgroups(...wg(...sizes[l]));
    }
    pass.setPipeline(po); pass.setBindGroup(0, bind(po, [prm, geo, Gb[0], outp]));
    pass.dispatchWorkgroups(...wg(w, h));
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  const res = new Uint8Array(await readBack(device, outp, w * h * 4, cache));
  out.set(res);
  if (gapCount) {
    const gf = new Uint32Array(await readBack(device, gflags, w * h * 4, cache, 'readGaps'));
    const gapFlags = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) gapFlags[i] = gf[i];
    const c = opts.gapColor;
    if (c) for (let i = 0; i < w * h; i++) if (gapFlags[i]) { out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
    out.gapFlags = gapFlags;
  }
  return out;
}
