// A mesh from splats: each solid, flat splat is a small disc on the surface, its facing (the
// thinnest axis) the surface's normal, so the splats are an oriented point cloud; the full-3D
// mesher (mesh3d.js pointsMesh: a signed distance from the discs on a voxel grid, its zero level cut
// out, stray bits dropped, holes filled, simplified) makes the surface, and each corner takes the
// colour of the splats around it. Splats trained with surface training (gpusplat.js
// SURFACE_TRAINING) are flat and solid, which is what this wants; others give a rougher mesh.
import { quatRot } from './splat.js';
import { pointsMesh } from './mesh3d.js';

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

/**
 * The mesh: { pos (Float32, absolute, z up), idx (Uint32), rgba (Uint8, a colour a corner), nv, nt,
 * voxel, flat, points }. maxTris: triangle budget.
 */
export function meshSplats(S, n, { maxTris = 6e5, onProgress = null, voxel = null } = {}) {
  const P = splatPoints(S, n);
  // the grid: about a disc across (the splats' typical size), within what the triangle budget allows
  const sizes = Array.from(P.size).filter((_, i) => i % Math.max(1, Math.floor(P.n / 20000)) === 0).sort((a, b) => a - b);
  const typical = sizes[sizes.length >> 1] || P.span / 300;
  const v = voxel ?? Math.min(P.span / 60, Math.max(P.span / 1500, typical));
  const M = pointsMesh(P, { voxel: v, maxTris, onProgress });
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
