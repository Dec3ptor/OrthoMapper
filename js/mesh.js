// Triangle meshes of the surface model, for the 3D view and for 3D model files. The surface is
// cut into square tiles of right-angled triangles, split only where the surface bends (a
// right-triangulated irregular network, as in Mapbox's Martini), and trimmed to the mapped ground.
// Neighbouring tiles take the larger of their two errors along their common edge, so both split it
// at the same points and the mesh has no cracks; the trimmed outline is kept at full detail.
import { heightFn } from './surface.js';

const TILE = 512; // grid cells per tile side (a power of two)

/**
 * A simplified mesh of a height grid S {x0, y0, cell, w, h, z} (or a plane).
 *  bounds [x0, y0, x1, y1]: the part to mesh (default: the whole grid)
 *  inside(x, y): whether a point belongs to the model (default: everywhere)
 *  maxCells: grid points at most (sets the spacing, never finer than the surface's own cells)
 *  maxTris: triangle budget: the height tolerance is the smallest that keeps within it
 * Returns { pos: Float32Array (x, y, z; x and y relative to origin), idx: Uint32Array (triangles,
 * counter-clockwise seen from above), nv, nt, origin: [x, y], step, tolerance }.
 */
export function surfaceMesh(S, { bounds = null, inside = null, maxCells = 4e6, maxTris = 1e6, tile = TILE, onProgress } = {}) {
  const hf = heightFn(S);
  const [bx0, by0, bx1, by1] = bounds || [S.x0, S.y0, S.x0 + (S.w - 1) * S.cell, S.y0 + (S.h - 1) * S.cell];
  const step = Math.max(S.cell || 0, Math.sqrt(Math.max(1e-6, (bx1 - bx0) * (by1 - by0)) / maxCells), 1e-3);
  const GW = Math.max(1, Math.ceil((bx1 - bx0) / step)), GH = Math.max(1, Math.ceil((by1 - by0) / step));
  let T = 2;
  while (T < tile && T < Math.max(GW, GH)) T *= 2;
  const ntx = Math.ceil(GW / T), nty = Math.ceil(GH / T), size = T + 1;
  const grid = [];
  let maxErr = 0;
  for (let tj = 0; tj < nty; tj++) for (let ti = 0; ti < ntx; ti++) {
    const t = errorTile(hf, inside, bx0, by0, step, ti * T, tj * T, T, GW, GH);
    grid.push(t);
    if (t && t.maxErr > maxErr) maxErr = t.maxErr;
    onProgress?.((0.6 * (tj * ntx + ti + 1)) / (ntx * nty));
  }
  // shared edges: the larger error of the two sides, then up through each tile again
  if (grid.length > 1) {
    for (let tj = 0; tj < nty; tj++) for (let ti = 0; ti < ntx; ti++) {
      const A = grid[tj * ntx + ti];
      if (!A) continue;
      const R = ti + 1 < ntx ? grid[tj * ntx + ti + 1] : null, U = tj + 1 < nty ? grid[(tj + 1) * ntx + ti] : null;
      for (let k = 0; k < size; k++) {
        if (R) { const a = k * size + T, b = k * size, e = Math.max(A.err[a], R.err[b]); A.err[a] = R.err[b] = e; }
        if (U) { const a = T * size + k, b = k, e = Math.max(A.err[a], U.err[b]); A.err[a] = U.err[b] = e; }
      }
    }
    for (const t of grid) if (t) propagate(t.err, T);
  }
  const tiles = grid.filter(Boolean);
  onProgress?.(0.8);
  // the tolerance: the smallest that keeps within the budget (searched on a log scale)
  const count = (tol, limit) => { let n = 0; for (const t of tiles) { n += countTile(t, T, tol, limit - n); if (n > limit) break; } return n; };
  let tol = 0;
  if (count(0, maxTris) > maxTris) {
    let lo = Math.log(1e-4), hi = Math.log(Math.max(2e-4, maxErr));
    if (count(Math.exp(hi), maxTris) > maxTris) tol = Math.exp(hi);
    else {
      for (let it = 0; it < 18; it++) { const mid = (lo + hi) / 2; if (count(Math.exp(mid), maxTris) > maxTris) lo = mid; else hi = mid; }
      tol = Math.exp(hi);
    }
  }
  // the triangles; points on tile edges are shared between tiles
  const ox = (bx0 + bx1) / 2, oy = (by0 + by1) / 2, rowG = ntx * T + 1;
  let pos = new Float32Array(3 * 1024), idx = new Uint32Array(3 * 1024), nv = 0, nt = 0;
  const shared = new Map(), local = new Int32Array(size * size);
  for (const t of tiles) {
    local.fill(-1);
    const vert = (i, j) => {
      const k = j * size + i;
      if (local[k] >= 0) return local[k];
      const gi = t.i0 + i, gj = t.j0 + j, edge = i === 0 || j === 0 || i === T || j === T;
      let v = edge ? shared.get(gj * rowG + gi) : undefined;
      if (v === undefined) {
        if (3 * nv + 3 > pos.length) { const p = new Float32Array(pos.length * 2); p.set(pos); pos = p; }
        v = nv++;
        pos[3 * v] = bx0 + gi * step - ox; pos[3 * v + 1] = by0 + gj * step - oy; pos[3 * v + 2] = t.z[k];
        if (edge) shared.set(gj * rowG + gi, v);
      }
      return (local[k] = v);
    };
    const { err, inn } = t;
    const tri = (ax, ay, bx, by, cx, cy) => {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (Math.abs(ax - cx) + Math.abs(ay - cy) > 1 && err[my * size + mx] > tol) { tri(cx, cy, ax, ay, mx, my); tri(bx, by, cx, cy, mx, my); return; }
      if (!inn[ay * size + ax] || !inn[by * size + bx] || !inn[cy * size + cx]) return;
      if (3 * nt + 3 > idx.length) { const q = new Uint32Array(idx.length * 2); q.set(idx); idx = q; }
      const a = vert(ax, ay), b = vert(bx, by), c = vert(cx, cy);
      // counter-clockwise seen from above (x east, y north)
      const ccw = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) > 0;
      idx[3 * nt] = a; idx[3 * nt + 1] = ccw ? b : c; idx[3 * nt + 2] = ccw ? c : b; nt++;
    };
    tri(0, 0, T, T, T, 0); tri(T, T, 0, 0, 0, T);
  }
  onProgress?.(1);
  return { pos: pos.slice(0, 3 * nv), idx: idx.slice(0, 3 * nt), nv, nt, origin: [ox, oy], step, tolerance: tol };
}

/**
 * One tile's heights, which points are inside, and the error of each split (the height difference
 * at the middle of a triangle's long edge, the largest of it and its children's). Triangles on the
 * tile's edge and those the model's outline runs through always split, down to single cells.
 */
function errorTile(hf, inside, bx0, by0, step, i0, j0, T, GW, GH) {
  const size = T + 1, z = new Float32Array(size * size), inn = new Uint8Array(size * size);
  let any = 0;
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const gi = i0 + i, gj = j0 + j, x = bx0 + gi * step, y = by0 + gj * step, k = j * size + i;
    z[k] = hf(x, y);
    if (gi <= GW && gj <= GH && (!inside || inside(x, y))) { inn[k] = 1; any = 1; }
  }
  if (!any) return null;
  const err = new Float32Array(size * size);
  const numTri = T * T * 2 - 2, numParent = numTri - T * T;
  let maxErr = 0;
  for (let i = numTri - 1; i >= 0; i--) {
    let id = i + 2, ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0;
    if (id & 1) { bx = by = cx = T; } else { ax = ay = cy = T; }
    while ((id >>= 1) > 1) {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (id & 1) { bx = ax; by = ay; ax = cx; ay = cy; } else { ax = bx; ay = by; bx = cx; by = cy; }
      cx = mx; cy = my;
    }
    const ia = ay * size + ax, ib = by * size + bx, m = ((ay + by) >> 1) * size + ((ax + bx) >> 1);
    let e = inn[m] ? Math.abs((z[ia] + z[ib]) / 2 - z[m]) : 0;
    if (e > maxErr) maxErr = e;
    if (i >= numParent) {
      const ic = cy * size + cx, f = inn[ia];
      if (f !== inn[ib] || f !== inn[ic] || f !== inn[m]) e = Infinity;
    } else {
      const l = ((ay + cy) >> 1) * size + ((ax + cx) >> 1), r = ((by + cy) >> 1) * size + ((bx + cx) >> 1);
      if (err[l] > e) e = err[l];
      if (err[r] > e) e = err[r];
    }
    if (e > err[m]) err[m] = e;
  }
  return { i0, j0, z, inn, err, maxErr };
}

/** Each split's error again as the largest of its own and its two children's (after edges changed). */
function propagate(err, T) {
  const size = T + 1, numParent = T * T - 2;
  for (let i = numParent - 1; i >= 0; i--) {
    let id = i + 2, ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0;
    if (id & 1) { bx = by = cx = T; } else { ax = ay = cy = T; }
    while ((id >>= 1) > 1) {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (id & 1) { bx = ax; by = ay; ax = cx; ay = cy; } else { ax = bx; ay = by; bx = cx; by = cy; }
      cx = mx; cy = my;
    }
    const m = ((ay + by) >> 1) * size + ((ax + bx) >> 1);
    const l = ((ay + cy) >> 1) * size + ((ax + cx) >> 1), r = ((by + cy) >> 1) * size + ((bx + cx) >> 1);
    const e = err[l] > err[r] ? err[l] : err[r];
    if (e > err[m]) err[m] = e;
  }
}

/** Triangles a tile keeps at a tolerance (stops counting past limit). */
function countTile({ err, inn }, T, tol, limit) {
  const size = T + 1;
  let n = 0;
  const tri = (ax, ay, bx, by, cx, cy) => {
    if (n > limit) return;
    const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
    if (Math.abs(ax - cx) + Math.abs(ay - cy) > 1 && err[my * size + mx] > tol) { tri(cx, cy, ax, ay, mx, my); tri(bx, by, cx, cy, mx, my); return; }
    if (inn[ay * size + ax] && inn[by * size + bx] && inn[cy * size + cx]) n++;
  };
  tri(0, 0, T, T, T, 0); tri(T, T, 0, 0, 0, T);
  return n;
}

/** The box around the mapped ground: coverage (≥ 0.5) and the area to map, plus a margin. */
export function modelBounds(S, cov, area, margin = 1) {
  let b = S.plane ? null : [S.x0, S.y0, S.x0 + (S.w - 1) * S.cell, S.y0 + (S.h - 1) * S.cell];
  if (cov) {
    let i0 = Infinity, j0 = Infinity, i1 = -Infinity, j1 = -Infinity;
    for (let j = 0; j < cov.h; j++) for (let i = 0; i < cov.w; i++) if (cov.z[j * cov.w + i] >= 0.5) { if (i < i0) i0 = i; if (i > i1) i1 = i; if (j < j0) j0 = j; if (j > j1) j1 = j; }
    if (i1 >= i0) {
      const c = [cov.x0 + i0 * cov.cell - margin, cov.y0 + j0 * cov.cell - margin, cov.x0 + i1 * cov.cell + margin, cov.y0 + j1 * cov.cell + margin];
      b = b ? [Math.max(b[0], c[0]), Math.max(b[1], c[1]), Math.min(b[2], c[2]), Math.min(b[3], c[3])] : c;
    }
  }
  if (area?.length >= 3) {
    const xs = area.map((p) => p[0]), ys = area.map((p) => p[1]);
    const c = [Math.min(...xs) - margin, Math.min(...ys) - margin, Math.max(...xs) + margin, Math.max(...ys) + margin];
    b = b ? [Math.max(b[0], c[0]), Math.max(b[1], c[1]), Math.min(b[2], c[2]), Math.min(b[3], c[3])] : c;
  }
  return b && b[2] > b[0] && b[3] > b[1] ? b : null;
}

/**
 * The mesh as a closed solid (for 3D printing): walls down from its outline to a flat base at
 * height base, and the base itself (the mesh's own triangles laid flat, facing down). pos: x, y, z
 * (z up), idx: triangles counter-clockwise from above. Returns { pos, idx }.
 */
export function closeSolid(pos, idx, base) {
  const nv = pos.length / 3, nt = idx.length / 3;
  // edges used by one triangle only: the outline
  const keys = new Float64Array(3 * nt);
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    const a = idx[3 * t + k], b = idx[3 * t + ((k + 1) % 3)];
    keys[3 * t + k] = a < b ? a * nv + b : b * nv + a;
  }
  const sorted = keys.slice().sort();
  const once = [];
  for (let i = 0; i < sorted.length; ) { let j = i + 1; while (j < sorted.length && sorted[j] === sorted[i]) j++; if (j - i === 1) once.push(sorted[i]); i = j; }
  const outline = new Float64Array(once);
  const isOutline = (key) => { let lo = 0, hi = outline.length - 1; while (lo <= hi) { const m = (lo + hi) >> 1; if (outline[m] === key) return true; if (outline[m] < key) lo = m + 1; else hi = m - 1; } return false; };
  const P = new Float32Array(6 * nv);
  P.set(pos);
  for (let i = 0; i < nv; i++) { P[3 * (nv + i)] = pos[3 * i]; P[3 * (nv + i) + 1] = pos[3 * i + 1]; P[3 * (nv + i) + 2] = base; }
  const I = new Uint32Array(3 * (2 * nt + 2 * outline.length));
  I.set(idx);
  let m = 3 * nt;
  for (let t = 0; t < nt; t++) { I[m++] = nv + idx[3 * t]; I[m++] = nv + idx[3 * t + 2]; I[m++] = nv + idx[3 * t + 1]; }
  for (let t = 0; t < nt; t++) for (let k = 0; k < 3; k++) {
    if (!isOutline(keys[3 * t + k])) continue;
    // the outside is to the right of a → b: (a, a', b') and (a, b', b) face it
    const a = idx[3 * t + k], b = idx[3 * t + ((k + 1) % 3)];
    I[m++] = a; I[m++] = nv + a; I[m++] = nv + b;
    I[m++] = a; I[m++] = nv + b; I[m++] = b;
  }
  return { pos: P, idx: I };
}
