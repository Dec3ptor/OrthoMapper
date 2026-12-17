// The height map (DSM) from the full 3D model: the top of its mesh, cell by cell. The height map
// made with the map comes from the photos' points over a grid, and where they are noisy (trees,
// roof edges, glass) it spikes; the full 3D model is fused from far more points, so its top is a
// truer height map. Where the model has no surface (its edges, gaps) the map's own surface fills in.

import { heightFn } from './surface.js';

/**
 * The top of a mesh ({ pos (x, y relative to origin, z), idx, nv, nt, origin, step }) as a surface
 * grid { x0, y0, cell, w, h, z, zmin, zmax, fromModel: true, filled (share not from the model) }.
 * base: the surface to fill gaps from, its shape lifted onto the model's own ground nearby (so the
 * two meet without a step); extent: [x0, y0, x1, y1] to cover (default the mesh's, and the base
 * grid's); cell: grid step (default the mesh's step, or the base's), coarser if the grid would be
 * over maxCells.
 */
export function meshDSM(mesh, { base = null, extent = null, cell = null, maxCells = 6e6 } = {}) {
  const P = mesh.pos, I = mesh.idx, nv = mesh.nv ?? P.length / 3, nt = mesh.nt ?? I.length / 3;
  const [ox, oy] = mesh.origin || [0, 0];
  let mx0 = Infinity, my0 = Infinity, mx1 = -Infinity, my1 = -Infinity;
  for (let v = 0; v < nv; v++) {
    const x = P[3 * v] + ox, y = P[3 * v + 1] + oy;
    if (x < mx0) mx0 = x; if (x > mx1) mx1 = x; if (y < my0) my0 = y; if (y > my1) my1 = y;
  }
  if (!(mx1 > mx0 && my1 > my0)) return null;
  const grid = base && !base.plane && base.w ? base : null;
  const box = extent || (grid ? [Math.min(mx0, grid.x0), Math.min(my0, grid.y0), Math.max(mx1, grid.x0 + (grid.w - 1) * grid.cell), Math.max(my1, grid.y0 + (grid.h - 1) * grid.cell)] : [mx0, my0, mx1, my1]);
  const [x0, y0, x1, y1] = box;
  let c = cell || mesh.step || grid?.cell || 0.25;
  c = Math.max(c, Math.sqrt(((x1 - x0) * (y1 - y0)) / maxCells), 0.02);
  const w = Math.max(2, Math.floor((x1 - x0) / c) + 1), h = Math.max(2, Math.floor((y1 - y0) / c) + 1);
  const z = new Float32Array(w * h).fill(-Infinity);
  const gx = (v) => (P[3 * v] + ox - x0) / c, gy = (v) => (P[3 * v + 1] + oy - y0) / c;

  // each triangle over the cell centres inside it (the highest wins)
  for (let t = 0; t < nt; t++) {
    const a = I[3 * t], b = I[3 * t + 1], d = I[3 * t + 2];
    const ax = gx(a), ay = gy(a), bx = gx(b), by = gy(b), dx = gx(d), dy = gy(d);
    const az = P[3 * a + 2], bz = P[3 * b + 2], dz = P[3 * d + 2];
    const i0 = Math.max(0, Math.ceil(Math.min(ax, bx, dx))), i1 = Math.min(w - 1, Math.floor(Math.max(ax, bx, dx)));
    const j0 = Math.max(0, Math.ceil(Math.min(ay, by, dy))), j1 = Math.min(h - 1, Math.floor(Math.max(ay, by, dy)));
    if (i0 > i1 || j0 > j1) continue;
    const det = (by - dy) * (ax - dx) + (dx - bx) * (ay - dy);
    if (Math.abs(det) < 1e-9) continue; // (on edge, seen from above: its corners below cover it)
    const e = -1e-6 * Math.abs(det);
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const l1 = (by - dy) * (i - dx) + (dx - bx) * (j - dy), l2 = (dy - ay) * (i - dx) + (ax - dx) * (j - dy);
      if (det > 0 ? l1 < e || l2 < e || det - l1 - l2 < e : l1 > -e || l2 > -e || det - l1 - l2 > -e) continue;
      const zz = (l1 * az + l2 * bz + (det - l1 - l2) * dz) / det, k = j * w + i;
      if (zz > z[k]) z[k] = zz;
    }
  }
  // corners too: triangles smaller than a cell, and walls seen edge on
  for (let v = 0; v < nv; v++) {
    const i = Math.round(gx(v)), j = Math.round(gy(v));
    if (i < 0 || j < 0 || i >= w || j >= h) continue;
    const k = j * w + i;
    if (P[3 * v + 2] > z[k]) z[k] = P[3 * v + 2];
  }

  // a lone cell standing well above all its neighbours: a stray bit of mesh, not a pole
  const out = z.slice();
  for (let j = 1; j < h - 1; j++) for (let i = 1; i < w - 1; i++) {
    const k = j * w + i, v = z[k];
    if (v === -Infinity) continue;
    let hi = -Infinity, near = 0;
    for (let q = -1; q <= 1; q++) for (let p = -1; p <= 1; p++) {
      if (!p && !q) continue;
      const u = z[k + q * w + p];
      if (u > hi) hi = u;
      if (u > v - 0.75) near++;
    }
    if (hi > -Infinity && !near && v > hi + 1) out[k] = hi;
  }

  // gaps: the base's shape, lifted onto the model's ground (the low third of model minus base, in
  // blocks about 10 m across, spread over the blocks with no model); with no base, spread in
  let have = 0;
  for (let k = 0; k < out.length; k++) if (out[k] !== -Infinity) have++;
  if (!have) return null;
  if (have < out.length) {
    const hf = base ? heightFn(base) : null;
    if (hf) {
      const B = Math.max(2, Math.round(10 / c)), bw = Math.ceil(w / B), bh = Math.ceil(h / B), off = new Float32Array(bw * bh).fill(-Infinity), d = [];
      for (let bj = 0; bj < bh; bj++) for (let bi = 0; bi < bw; bi++) {
        d.length = 0;
        for (let j = bj * B; j < Math.min(h, bj * B + B); j++) for (let i = bi * B; i < Math.min(w, bi * B + B); i++) {
          const v = out[j * w + i];
          if (v !== -Infinity) d.push(v - hf(x0 + i * c, y0 + j * c));
        }
        if (d.length >= 0.1 * B * B) { d.sort((a, b) => a - b); off[bj * bw + bi] = d[Math.floor(0.3 * (d.length - 1))]; }
      }
      spread(off, bw, bh);
      const offAt = (i, j) => {
        // (bilinear between block centres)
        let fx = (i + 0.5) / B - 0.5, fy = (j + 0.5) / B - 0.5;
        fx = Math.max(0, Math.min(bw - 1, fx)); fy = Math.max(0, Math.min(bh - 1, fy));
        const a = Math.min(bw - 2, fx | 0), b = Math.min(bh - 2, fy | 0);
        if (bw < 2 || bh < 2) return off[Math.min(bh - 1, Math.round(fy)) * bw + Math.min(bw - 1, Math.round(fx))];
        const tx = fx - a, ty = fy - b, k = b * bw + a;
        return (off[k] * (1 - tx) + off[k + 1] * tx) * (1 - ty) + (off[k + bw] * (1 - tx) + off[k + bw + 1] * tx) * ty;
      };
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const k = j * w + i;
        if (out[k] === -Infinity) { const v = hf(x0 + i * c, y0 + j * c) + offAt(i, j); if (Number.isFinite(v)) out[k] = v; }
      }
    }
    spread(out, w, h);
  }
  const filled = 1 - have / out.length;
  let zmin = Infinity, zmax = -Infinity;
  for (let k = 0; k < out.length; k++) { const v = out[k]; if (v < zmin) zmin = v; if (v > zmax) zmax = v; }
  return { x0, y0, cell: c, w, h, z: out, zmin, zmax, fromModel: true, filled };
}

/** Fill the -Infinity cells from their filled neighbours, a ring at a time (the mean of those). */
function spread(z, w, h) {
  let todo = [];
  for (let k = 0; k < z.length; k++) if (z[k] === -Infinity) todo.push(k);
  while (todo.length) {
    const set = [], next = [];
    for (const k of todo) {
      const i = k % w, j = (k - i) / w;
      let s = 0, m = 0;
      if (i > 0 && z[k - 1] > -Infinity) { s += z[k - 1]; m++; }
      if (i < w - 1 && z[k + 1] > -Infinity) { s += z[k + 1]; m++; }
      if (j > 0 && z[k - w] > -Infinity) { s += z[k - w]; m++; }
      if (j < h - 1 && z[k + w] > -Infinity) { s += z[k + w]; m++; }
      if (m) set.push(k, s / m); else next.push(k);
    }
    if (!set.length) { for (const k of next) z[k] = 0; break; }
    for (let q = 0; q < set.length; q += 2) z[set[q]] = set[q + 1];
    todo = next;
  }
}

/**
 * The project's height map from its full 3D model, when it has one (null when not): kept until the
 * model or the map changes. base: the map's own surface (for the gaps and the extent).
 */
export function projectDSM(project) {
  const m = project?.cache3d?.fullMesh?.mesh, r = project?.recon;
  if (!m?.nt || !r) return null;
  const base = r.dense?.surface || r.surface || null, c = project.cache3d.fullDsm;
  if (c && c.mesh === m && c.base === base) return c.S;
  // over the model and the whole map (its well-covered part)
  let extent = null;
  const P = m.pos, [ox, oy] = m.origin || [0, 0], box = [Infinity, Infinity, -Infinity, -Infinity];
  for (let v = 0; v < m.nv; v++) {
    const x = P[3 * v] + ox, y = P[3 * v + 1] + oy;
    if (x < box[0]) box[0] = x; if (y < box[1]) box[1] = y; if (x > box[2]) box[2] = x; if (y > box[3]) box[3] = y;
  }
  const more = (x, y) => { box[0] = Math.min(box[0], x); box[1] = Math.min(box[1], y); box[2] = Math.max(box[2], x); box[3] = Math.max(box[3], y); };
  const cov = r.coverage;
  if (cov?.z) {
    for (let j = 0; j < cov.h; j++) for (let i = 0; i < cov.w; i++) if (cov.z[j * cov.w + i] >= 0.5) more(cov.x0 + i * cov.cell, cov.y0 + j * cov.cell);
    extent = box;
  } else if (base?.w) { more(base.x0, base.y0); more(base.x0 + (base.w - 1) * base.cell, base.y0 + (base.h - 1) * base.cell); extent = box; }
  const S = meshDSM(m, { base, extent, maxCells: project.mobile || project.lowMem ? 2.5e6 : 8e6 });
  project.cache3d.fullDsm = { mesh: m, base, S };
  return S;
}
