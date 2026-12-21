// A mesh from splats. By default it meshes what the splats look like (as 2DGS does): drawn from nine
// viewpoints, each pixel's surface point is where the light through it is half used up (the median
// depth), facing the way of the disc it lies on. Real splats are mostly see-through, so meshing only
// the solid ones (splatPoints, still here as from: 'splats') loses lawns and roads. The points go to
// the full-3D mesher (mesh3d.js pointsMesh: a signed distance on a voxel grid, its zero level cut
// out, stray bits dropped, holes filled, simplified), and each corner takes the colour around it.
import { quatRot, projectSplats } from './splat.js';
import { pointsMesh } from './mesh3d.js';
import { lookAt } from './objectViews.js';

const sig = (x) => 1 / (1 + Math.exp(-x));

/**
 * The splats as oriented points: { xyz (Float32, metres, less origin), nrm (Int8 ×127), size (disc
 * radius), rgb (Uint8), n, origin, flat (share of solid splats that are flat), span }.
 * Normals face a point high above the middle (drone scenes: up and outward).
 */
export function splatPoints(S, n, { minOpacity = 0.4, maxThin = 0.35, surfaceShare = 0.8 } = {}) {
  const loose = Math.min(minOpacity, 0.1), op = (i) => sig(S[i * 16 + 3]);
  const seen = [];
  for (let i = 0; i < n; i++) { const o = i * 16; if (op(i) >= loose && Number.isFinite(S[o] + S[o + 1] + S[o + 2])) seen.push(i); }
  const solid = seen.filter((i) => op(i) >= minOpacity);
  if (solid.length < 200) throw Error('Too few solid splats to make a mesh.');
  const ratio = (o) => { const s = [S[o + 4], S[o + 5], S[o + 6]].sort((a, b) => a - b); return Math.exp(s[0] - s[1]); };
  let use = solid.filter((i) => ratio(i * 16) <= maxThin);
  const flat = use.length / solid.length;
  // (not trained for surfaces: grass, leaves and gravel are not flat discs, and a lawn is often many
  // faint splats on top of each other, so every splat that is not nearly clear counts; else the mesh
  // would be roofs and paving only)
  if (flat < surfaceShare) use = seen;
  // the middle, and a point well above it for the normals to face
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const i of use) for (let a = 0; a < 3; a++) { const v = S[i * 16 + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; }
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1;
  const origin = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]];
  const eye = [0, 0, hi[2] - origin[2] + 3 * span];
  const m = use.length, xyz = new Float32Array(3 * m), nrm = new Int8Array(3 * m), size = new Float32Array(m), rgb = new Uint8Array(3 * m), R = new Float64Array(9);
  use.forEach((i, j) => {
    const o = i * 16, sz = [S[o + 4], S[o + 5], S[o + 6]];
    const a = sz[0] <= sz[1] && sz[0] <= sz[2] ? 0 : sz[1] <= sz[2] ? 1 : 2;
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], R);
    let nx = R[a], ny = R[3 + a], nz = R[6 + a];
    // (a round splat's thinnest axis says little: on a drone site it is mostly grass, leaves or
    // gravel, so up, toward the camera, is the better guess)
    if (Math.exp(Math.min(...sz) - [...sz].sort((p, q) => p - q)[1]) > maxThin) { nx = 0; ny = 0; nz = 1; }
    const x = S[o] - origin[0], y = S[o + 1] - origin[1], z = S[o + 2] - origin[2];
    if (nx * (eye[0] - x) + ny * (eye[1] - y) + nz * (eye[2] - z) < 0) { nx = -nx; ny = -ny; nz = -nz; }
    xyz[3 * j] = x; xyz[3 * j + 1] = y; xyz[3 * j + 2] = z;
    nrm[3 * j] = Math.round(nx * 127); nrm[3 * j + 1] = Math.round(ny * 127); nrm[3 * j + 2] = Math.round(nz * 127);
    size[j] = 1.5 * Math.exp(Math.min(sz[(a + 1) % 3], sz[(a + 2) % 3]));
    for (let c = 0; c < 3; c++) rgb[3 * j + c] = Math.max(0, Math.min(255, Math.round(S[o + 12 + c] * 255)));
  });
  return { xyz, nrm, size, rgb, n: m, origin, flat, span };
}

// ---------------- the surface the splats show ----------------
//
// Per splat, only solid ones say where a surface is, and on a drone site most are faint (a lawn or a
// road is many faint splats on top of each other): a mesh from the solid ones alone is roofs with
// holes all round. So, as 2D Gaussian splatting and its followers extract meshes, the splats are
// drawn from many viewpoints (straight above and eight sides at 45°, as a drone flight), and each
// pixel where the view is at least half covered gives a point of the surface: on the disc where the
// light left drops through half (the "median depth"), facing as that disc does (or as the depths
// around it do, for a splat that is not flat), coloured as drawn. Faint layered splats add up there
// as they do in the viewer.

/** The robust box of the splats (without the stray half percent each side): [lo, hi]. */
function extentOf(S, n, minOpacity) {
  const xs = [[], [], []], step = Math.max(1, Math.floor(n / 60000));
  for (let i = 0; i < n; i += step) { if (sig(S[i * 16 + 3]) < minOpacity) continue; for (let a = 0; a < 3; a++) xs[a].push(S[i * 16 + a]); }
  const lo = [], hi = [];
  for (let a = 0; a < 3; a++) { const v = xs[a].sort((p, q) => p - q); lo.push(v[Math.floor(0.005 * (v.length - 1))]); hi.push(v[Math.floor(0.995 * (v.length - 1))]); }
  return [lo, hi];
}

/** The viewpoints: straight above, and eight sides at `elev`°, each seeing the whole site. gsd: metres a pixel. */
export function surveyCameras(lo, hi, gsd, { elev = 45, sides = 8, fov = 30 } = {}) {
  const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const r = 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  const half = (fov * Math.PI) / 360, dist = (1.05 * r) / Math.sin(half);
  // the size: the ball round the site across the picture, at the wanted ground size a pixel
  const size = Math.max(64, Math.min(1400, Math.ceil((2.1 * r) / gsd))), f = size / 2 / Math.tan(half);
  const cams = [lookAt([c[0], c[1], c[2] + dist], c, f, size)];
  const e = (elev * Math.PI) / 180;
  for (let k = 0; k < sides; k++) {
    const t = (2 * Math.PI * k) / sides;
    cams.push(lookAt([c[0] + dist * Math.cos(e) * Math.sin(t), c[1] + dist * Math.cos(e) * Math.cos(t), c[2] + dist * Math.sin(e)], c, f, size));
  }
  return cams;
}

/**
 * The surface points one camera sees: pushes into out ({ xyz, nrm, size, rgb } arrays) each
 * pixel (every `stride`-th) where the splats cover at least half the view.
 */
function surfaceFrom(S, n, cam, out, { stride = 1, maxThin = 0.35 } = {}) {
  const P = projectSplats(S, n, cam), { w, h, f, cx, cy, R, C } = cam;
  const order = [];
  for (let i = 0; i < n; i++) if (P.radius[i]) order.push(i);
  const key = Float32Array.from(P.depth);
  order.sort((a, b) => key[a] - key[b] || a - b);
  const T = new Float32Array(w * h).fill(1), col = new Float32Array(3 * w * h), hit = new Int32Array(w * h).fill(-1);
  for (const i of order) {
    const u = P.u[i], v = P.v[i], A = P.A[i], B = P.B[i], Cc = P.Cc[i], a0 = P.a0[i];
    const t = 2 * Math.log(a0 * 255), D = A * Cc - B * B;
    if (!(t > 0) || !(D > 0)) continue;
    const hy = Math.sqrt((t * A) / D), y0 = Math.max(0, Math.ceil(v - hy)), y1 = Math.min(h - 1, Math.floor(v + hy));
    for (let py = y0; py <= y1; py++) {
      const dy = v - py, disc = B * B * dy * dy - A * (Cc * dy * dy - t);
      if (disc < 0) continue;
      const sq = Math.sqrt(disc), x0 = Math.max(0, Math.ceil(u - (-B * dy + sq) / A)), x1 = Math.min(w - 1, Math.floor(u - (-B * dy - sq) / A));
      for (let px = x0; px <= x1; px++) {
        const p = py * w + px, tt = T[p];
        if (tt < 1e-4) continue;
        const dx = u - px, power = -0.5 * (A * dx * dx + Cc * dy * dy) - B * dx * dy;
        if (power > 0) continue;
        const al = Math.min(0.99, a0 * Math.exp(power));
        if (al < 1 / 255) continue;
        const tn = tt * (1 - al), wt = al * tt;
        col[3 * p] += P.col[3 * i] * wt; col[3 * p + 1] += P.col[3 * i + 1] * wt; col[3 * p + 2] += P.col[3 * i + 2] * wt;
        if (tt >= 0.5 && tn < 0.5) hit[p] = i; // (where the light left drops through half)
        T[p] = tn < 1e-4 ? 0 : tn;
      }
    }
  }
  const Rq = new Float64Array(9), facing = new Map();
  // a splat's facing: its thinnest axis, toward the camera; null when it is not flat
  const face = (i) => {
    if (facing.has(i)) return facing.get(i);
    const o = i * 16, sz = [S[o + 4], S[o + 5], S[o + 6]], srt = [...sz].sort((a, b) => a - b);
    let r = null;
    if (Math.exp(srt[0] - srt[1]) <= maxThin) {
      const a = sz.indexOf(srt[0]);
      quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], Rq);
      r = [Rq[a], Rq[3 + a], Rq[6 + a]];
      if (r[0] * (C[0] - S[o]) + r[1] * (C[1] - S[o + 1]) + r[2] * (C[2] - S[o + 2]) < 0) r = r.map((x) => -x);
    }
    facing.set(i, r);
    return r;
  };
  // each pixel's point: on its splat's disc where the pixel's ray meets it (else at the splat's depth)
  const pt = new Float32Array(3 * w * h).fill(NaN);
  for (let p = 0; p < w * h; p++) {
    const i = hit[p];
    if (i < 0) continue;
    const px = p % w, py = (p - px) / w, cxr = (px - cx) / f, cyr = (py - cy) / f;
    const ray = [R[0] * cxr + R[3] * cyr + R[6], R[1] * cxr + R[4] * cyr + R[7], R[2] * cxr + R[5] * cyr + R[8]];
    const nf = face(i), o = i * 16;
    let s = P.depth[i];
    if (nf) { const den = nf[0] * ray[0] + nf[1] * ray[1] + nf[2] * ray[2]; if (Math.abs(den) > 0.15) s = (nf[0] * (S[o] - C[0]) + nf[1] * (S[o + 1] - C[1]) + nf[2] * (S[o + 2] - C[2])) / den; }
    if (!(s > 0)) continue;
    pt[3 * p] = C[0] + s * ray[0]; pt[3 * p + 1] = C[1] + s * ray[1]; pt[3 * p + 2] = C[2] + s * ray[2];
  }
  for (let py = 0; py < h; py += stride) for (let px = 0; px < w; px += stride) {
    const p = py * w + px, i = hit[p];
    if (i < 0 || Number.isNaN(pt[3 * p])) continue;
    let nf = face(i);
    if (!nf) {
      // (not flat: the facing of the depths around it)
      const q = (dx, dy) => { const xx = px + dx, yy = py + dy; if (xx < 0 || yy < 0 || xx >= w || yy >= h) return null; const k = 3 * (yy * w + xx); return Number.isNaN(pt[k]) ? null : [pt[k], pt[k + 1], pt[k + 2]]; };
      const a = q(1, 0) || q(-1, 0), b = q(0, 1) || q(0, -1);
      if (!a || !b) continue;
      const u1 = [a[0] - pt[3 * p], a[1] - pt[3 * p + 1], a[2] - pt[3 * p + 2]], u2 = [b[0] - pt[3 * p], b[1] - pt[3 * p + 1], b[2] - pt[3 * p + 2]];
      let m = [u1[1] * u2[2] - u1[2] * u2[1], u1[2] * u2[0] - u1[0] * u2[2], u1[0] * u2[1] - u1[1] * u2[0]];
      const L = Math.hypot(...m); if (!(L > 0)) continue;
      m = m.map((x) => x / L);
      if (m[0] * (C[0] - pt[3 * p]) + m[1] * (C[1] - pt[3 * p + 1]) + m[2] * (C[2] - pt[3 * p + 2]) < 0) m = m.map((x) => -x);
      nf = m;
    }
    const d = Math.hypot(pt[3 * p] - C[0], pt[3 * p + 1] - C[1], pt[3 * p + 2] - C[2]);
    const cov = 1 - T[p];
    out.xyz.push(pt[3 * p], pt[3 * p + 1], pt[3 * p + 2]);
    out.nrm.push(Math.round(nf[0] * 127), Math.round(nf[1] * 127), Math.round(nf[2] * 127));
    out.size.push((stride * d) / f);
    for (let c = 0; c < 3; c++) out.rgb.push(Math.max(0, Math.min(255, Math.round((255 * col[3 * p + c]) / cov))));
  }
}

/**
 * The surface the splats show, as oriented points (as splatPoints returns, but from what they draw):
 * { xyz, nrm, size, rgb, n, origin, span, gsd }. gsd: metres a pixel (default: the site's size / 700);
 * maxPoints: a cap (every k-th pixel past it).
 */
export function surfacePoints(S, n, { gsd = null, minOpacity = 0.02, maxPoints = 3e6, onProgress = null } = {}) {
  const [lo, hi] = extentOf(S, n, minOpacity);
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) || 1, g = gsd || span / 700;
  const cams = surveyCameras(lo, hi, g);
  const per = cams[0].w * cams[0].h, stride = Math.max(1, Math.ceil(Math.sqrt((cams.length * per * 0.6) / maxPoints)));
  const out = { xyz: [], nrm: [], size: [], rgb: [] };
  cams.forEach((cam, k) => { surfaceFrom(S, n, cam, out, { stride }); onProgress?.((k + 1) / cams.length); });
  const m = out.size.length, origin = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]];
  const xyz = new Float32Array(3 * m);
  for (let j = 0; j < m; j++) for (let a = 0; a < 3; a++) xyz[3 * j + a] = out.xyz[3 * j + a] - origin[a];
  return { xyz, nrm: Int8Array.from(out.nrm), size: Float32Array.from(out.size), rgb: Uint8Array.from(out.rgb), n: m, origin, span, gsd: g * stride };
}

/**
 * The mesh: { pos (Float32, absolute, z up), idx (Uint32), rgba (Uint8, a colour a corner), nv, nt,
 * voxel, flat, points }. maxTris: triangle budget.
 */
export function meshSplats(S, n, { maxTris = 6e5, onProgress = null, voxel = null, from = 'surface' } = {}) {
  // the surface the splats show (drawn from all round: the first third of the work), else each solid flat splat
  const P = from === 'splats' ? splatPoints(S, n) : surfacePoints(S, n, { onProgress: onProgress && ((p) => onProgress(p / 3)) });
  if (P.n < 200) throw Error('Too little surface to make a mesh from.');
  // the grid: about one of the pictures' (strided) pixels (else the splats' typical size), within what the triangle budget allows
  const sizes = Array.from(P.size).filter((_, i) => i % Math.max(1, Math.floor(P.n / 20000)) === 0).sort((a, b) => a - b);
  const typical = P.gsd ? P.gsd : sizes[sizes.length >> 1] || P.span / 300;
  const v = voxel ?? Math.min(P.span / 60, Math.max(P.span / 1500, typical));
  const M = pointsMesh(P, { voxel: v, maxTris, onProgress: onProgress && (from === 'splats' ? onProgress : (p) => onProgress(1 / 3 + (2 * p) / 3)) });
  const [ox, oy] = M.origin || [0, 0], nv = M.nv ?? M.pos.length / 3;
  const pos = new Float32Array(3 * nv);
  for (let i = 0; i < nv; i++) { pos[3 * i] = M.pos[3 * i] + ox + P.origin[0]; pos[3 * i + 1] = M.pos[3 * i + 1] + oy + P.origin[1]; pos[3 * i + 2] = M.pos[3 * i + 2] + P.origin[2]; }
  const rgba = colours(P, M, v, [ox, oy]);
  return { pos, idx: M.idx, rgba, nv, nt: M.idx.length / 3, voxel: v, flat: P.flat, points: P.n };
}

/** Each corner's colour: the splats within a voxel and a half, nearer ones counting more. */
function colours(P, M, voxel, [ox, oy]) {
  const cell = voxel * 1.5, key = (a, b, c) => `${a},${b},${c}`, grid = new Map();
  for (let i = 0; i < P.n; i++) {
    const k = key(Math.floor(P.xyz[3 * i] / cell), Math.floor(P.xyz[3 * i + 1] / cell), Math.floor(P.xyz[3 * i + 2] / cell));
    let l = grid.get(k); if (!l) grid.set(k, (l = [])); l.push(i);
  }
  const nv = M.pos.length / 3, out = new Uint8Array(4 * nv);
  for (let v = 0; v < nv; v++) {
    const x = M.pos[3 * v] + ox, y = M.pos[3 * v + 1] + oy, z = M.pos[3 * v + 2];
    const a = Math.floor(x / cell), b = Math.floor(y / cell), c = Math.floor(z / cell);
    let w = 0, r = 0, g = 0, bl = 0;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) {
      const l = grid.get(key(a + i, b + j, c + k)); if (!l) continue;
      for (const p of l) {
        const d2 = (P.xyz[3 * p] - x) ** 2 + (P.xyz[3 * p + 1] - y) ** 2 + (P.xyz[3 * p + 2] - z) ** 2;
        if (d2 > cell * cell * 4) continue;
        const wt = 1 / (d2 + 0.05 * voxel * voxel);
        w += wt; r += wt * P.rgb[3 * p]; g += wt * P.rgb[3 * p + 1]; bl += wt * P.rgb[3 * p + 2];
      }
    }
    out[4 * v] = w ? Math.round(r / w) : 160; out[4 * v + 1] = w ? Math.round(g / w) : 160; out[4 * v + 2] = w ? Math.round(bl / w) : 160; out[4 * v + 3] = 255;
  }
  return out;
}

/** The mesh as glTF axes (x east, y up, z south), about its middle: { pos, offset }. */
export function gltfAxes(pos) {
  const n = pos.length / 3; let cx = 0, cy = 0, z0 = Infinity;
  for (let i = 0; i < n; i++) { cx += pos[3 * i] / n; cy += pos[3 * i + 1] / n; z0 = Math.min(z0, pos[3 * i + 2]); }
  const G = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { G[3 * i] = pos[3 * i] - cx; G[3 * i + 1] = pos[3 * i + 2] - z0; G[3 * i + 2] = -(pos[3 * i + 1] - cy); }
  return { pos: G, offset: [cx, cy, z0] };
}
