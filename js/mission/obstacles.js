// What stands on a mapped site, for planning flights around it: the surface (the map's heights, and
// the Gaussian splats' where they are made: finer, walls and tree crowns included), the bare ground
// under it, the height of everything above that ground, and the things standing there (trees,
// buildings) each with its outline, height and walls. Then, for a route: where it comes closer to
// any of it than a safety margin. Pure (no browser): the planner, the simulator and the tests share it.
//
// The ground is found as the lowest surface around each place (a morphological opening over blocks,
// so things narrower than the window come out, slopes stay), then refined from the cells that sit
// on it. Things are cells more than minHeight above it, joined with their neighbours. Whether one is
// a tree or a building is a guess from its colour (green), how rough its top is, and how well it
// fills a rectangle: say "probably".
//
// Frames: everything is in the map's own east-north-up frame (metres; heights as its heights).

import { SF, sigmoid } from '../splat.js';

const NaNf = NaN;

/**
 * The surface on a grid over bbox [x0, y0, x1, y1]: from dsm (a heights grid as surface.js makes:
 * { x0, y0, cell, w, h, z } or { plane }) and from the splats (S, n: splat.js) where they are
 * opaque and small, both only where valid(x, y), by the second highest in each cell (one stray splat in the air
 * does not make a wall). Returns { x0, y0, cell, w, h, z (NaN: unknown), rgb (Uint8Array, 3 a
 * cell, from the splats; 0 where none), n (splats per cell) }.
 */
export function surfaceGrid({ bbox, dsm = null, valid = null, splats = null, maxCells = 1.5e6, minCell = 0.5 }) {
  const [bx0, by0, bx1, by1] = bbox;
  const span = Math.max(1, (bx1 - bx0) * (by1 - by0));
  let cell = Math.max(minCell, Math.sqrt(span / maxCells));
  // with splats: cells big enough for several each (else a roof is a scatter of cells, half of them
  // missed), up to 1.2 m
  if (splats?.n) {
    let nq = 0, nv = 0;
    for (let s = 0; s < splats.n; s++) {
      const o = s * SF, x = splats.S[o], y = splats.S[o + 1];
      if (x >= bx0 && x <= bx1 && y >= by0 && y <= by1 && sigmoid(splats.S[o + 3]) >= 0.5) nq++;
    }
    for (let j = 0; j < 40; j++) for (let i = 0; i < 40; i++) if (!valid || valid(bx0 + ((i + 0.5) * (bx1 - bx0)) / 40, by0 + ((j + 0.5) * (by1 - by0)) / 40)) nv++;
    if (nq) cell = Math.max(cell, Math.min(1.2, Math.sqrt((5 * span * (nv / 1600)) / nq)));
  }
  const w = Math.max(2, Math.ceil((bx1 - bx0) / cell) + 1), h = Math.max(2, Math.ceil((by1 - by0) / cell) + 1);
  const z = new Float32Array(w * h).fill(NaNf);
  // (only where the map is: the splats go on past it, thinly and less sure, where nothing else shows the site)
  const ok = valid ? new Uint8Array(w * h) : null;
  if (ok) for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) ok[j * w + i] = valid(bx0 + i * cell, by0 + j * cell) ? 1 : 0;
  if (dsm) {
    const at = dsmSampler(dsm);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const x = bx0 + i * cell, y = by0 + j * cell;
      if (ok && !ok[j * w + i]) continue;
      const v = at(x, y);
      if (v != null && Number.isFinite(v)) z[j * w + i] = v;
    }
  }
  const rgb = new Uint8Array(3 * w * h), cnt = new Uint16Array(w * h);
  if (splats?.n) {
    const { S, n } = splats, top1 = new Float32Array(w * h).fill(-Infinity), top2 = new Float32Array(w * h).fill(-Infinity);
    const acc = new Float32Array(3 * w * h);
    for (let s = 0; s < n; s++) {
      const o = s * SF;
      if (sigmoid(S[o + 3]) < 0.5) continue;
      // (big soft splats: background, sky, blur; not where a surface is)
      if (Math.max(S[o + 4], S[o + 5], S[o + 6]) > Math.log(Math.max(0.5, 3 * cell))) continue;
      const i = Math.round((S[o] - bx0) / cell), j = Math.round((S[o + 1] - by0) / cell);
      if (i < 0 || j < 0 || i >= w || j >= h) continue;
      const k = j * w + i, zz = S[o + 2];
      if (ok && !ok[k]) continue;
      if (zz > top1[k]) { top2[k] = top1[k]; top1[k] = zz; } else if (zz > top2[k]) top2[k] = zz;
      if (cnt[k] < 65535) cnt[k]++;
      acc[3 * k] += S[o + 12]; acc[3 * k + 1] += S[o + 13]; acc[3 * k + 2] += S[o + 14];
    }
    for (let k = 0; k < w * h; k++) {
      if (cnt[k] < 2) continue;
      const v = top2[k];
      // (the splats' top where the map has none, or above it: walls, crowns, poles the map smoothed)
      if (!(z[k] === z[k]) || v > z[k]) z[k] = v;
      for (let c = 0; c < 3; c++) rgb[3 * k + c] = Math.max(0, Math.min(255, Math.round((acc[3 * k + c] / cnt[k]) * 255)));
    }
  }
  return { x0: bx0, y0: by0, cell, w, h, z, rgb, n: cnt };
}

/**
 * The surface from points on it (the splats' centres, or samples of the full 3D model's faces),
 * never the map's height map (which can be far off: spikes where its matching failed, roofs
 * smeared into hills). First the floaters go (points with few others round them in 3D: sky,
 * reflections, strays in the air), then in each cell the top is the 90th percentile of the
 * heights there and the bottom the 10th (one stray point does not make a wall, nor a hole). Cells
 * are sized so each has several points; small gaps are filled from round them. Only where
 * valid(x, y), when given. P: Float32Array x, y, z a point; C: Uint8Array r, g, b a point, or null;
 * m: how many. Returns { x0, y0, cell, w, h, z (the top; NaN: unknown), low (the bottom), rgb (the
 * top's colour), n (points a cell), used, floaters }.
 */
export function pointSurface({ bbox, P, C = null, m = P.length / 3, valid = null, maxCells = 1.5e6, minCell = 0.5, maxCell = 1.5, perCell = 8 }) {
  const [bx0, by0, bx1, by1] = bbox;
  const span = Math.max(1, (bx1 - bx0) * (by1 - by0));
  const keep = new Uint32Array(m);
  let nk = 0, zlo = Infinity, zhi = -Infinity;
  for (let k = 0; k < m; k++) {
    const x = P[3 * k], y = P[3 * k + 1], z = P[3 * k + 2];
    if (!(x >= bx0 && x <= bx1 && y >= by0 && y <= by1 && z === z)) continue;
    keep[nk++] = k; if (z < zlo) zlo = z; if (z > zhi) zhi = z;
  }
  // floaters: few others in the 3 × 3 × 3 voxels round them
  let floaters = 0;
  if (nk) {
    const vol = span * Math.max(1, zhi - zlo), vx = Math.max(0.75, Math.cbrt(vol / 3e7));
    const nx = Math.ceil((bx1 - bx0) / vx) + 1, ny = Math.ceil((by1 - by0) / vx) + 1, nz = Math.ceil((zhi - zlo) / vx) + 1;
    const V = new Uint16Array(nx * ny * nz), vi = new Int32Array(nk);
    for (let q = 0; q < nk; q++) {
      const k = keep[q], v = (Math.floor((P[3 * k + 2] - zlo) / vx) * ny + Math.floor((P[3 * k + 1] - by0) / vx)) * nx + Math.floor((P[3 * k] - bx0) / vx);
      vi[q] = v; if (V[v] < 65535) V[v]++;
    }
    let w2 = 0;
    for (let q = 0; q < nk; q++) {
      const v = vi[q], i = v % nx, j = ((v / nx) | 0) % ny, l = (v / (nx * ny)) | 0;
      let c = 0;
      for (let dl = -1; dl <= 1; dl++) { const ll = l + dl; if (ll < 0 || ll >= nz) continue;
        for (let dj = -1; dj <= 1; dj++) { const jj = j + dj; if (jj < 0 || jj >= ny) continue;
          for (let di = -1; di <= 1; di++) { const ii = i + di; if (ii < 0 || ii >= nx) continue; c += V[(ll * ny + jj) * nx + ii]; } } }
      if (c >= 6) keep[w2++] = keep[q]; else floaters++;
    }
    nk = w2;
  }
  // cells: several points each where the site is
  let nv = 0;
  for (let j = 0; j < 40; j++) for (let i = 0; i < 40; i++) if (!valid || valid(bx0 + ((i + 0.5) * (bx1 - bx0)) / 40, by0 + ((j + 0.5) * (by1 - by0)) / 40)) nv++;
  let cell = Math.max(minCell, Math.sqrt(span / maxCells));
  if (nk) cell = Math.max(cell, Math.min(maxCell, Math.sqrt((perCell * span * Math.max(nv, 1) / 1600) / nk)));
  const w = Math.max(2, Math.ceil((bx1 - bx0) / cell) + 1), h = Math.max(2, Math.ceil((by1 - by0) / cell) + 1), N = w * h;
  const ok = new Uint8Array(N).fill(1);
  if (valid) for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) ok[j * w + i] = valid(bx0 + i * cell, by0 + j * cell) ? 1 : 0;
  // each cell's heights, sorted: its 90th and 10th percentiles
  const cnt = new Uint32Array(N), ci = new Int32Array(nk);
  for (let q = 0; q < nk; q++) {
    const k = keep[q], i = Math.round((P[3 * k] - bx0) / cell), j = Math.round((P[3 * k + 1] - by0) / cell);
    const c = i < 0 || j < 0 || i >= w || j >= h ? -1 : j * w + i;
    ci[q] = c >= 0 && ok[c] ? c : -1;
    if (ci[q] >= 0) cnt[ci[q]]++;
  }
  const start = new Uint32Array(N + 1);
  for (let c = 0; c < N; c++) start[c + 1] = start[c] + cnt[c];
  const zs = new Float32Array(start[N]), at = start.slice(0, N);
  for (let q = 0; q < nk; q++) if (ci[q] >= 0) zs[at[ci[q]]++] = P[3 * keep[q] + 2];
  const z = new Float32Array(N).fill(NaN), low = new Float32Array(N).fill(NaN);
  let used = 0;
  for (let c = 0; c < N; c++) {
    const a = start[c], b = start[c + 1];
    if (b - a < 3) continue;
    const L = zs.subarray(a, b).sort();
    z[c] = L[Math.round(0.9 * (L.length - 1))]; low[c] = L[Math.round(0.1 * (L.length - 1))];
    used += L.length;
  }
  // gaps of a few cells: from round them (only where the site is)
  for (let it = 0; it < Math.max(2, Math.round(2 / cell)); it++) {
    const Z = z.slice(), Lo = low.slice();
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i;
      if (z[k] === z[k] || !ok[k]) continue;
      let sz = 0, sl = 0, c = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = i + di, jj = j + dj; if (ii < 0 || jj < 0 || ii >= w || jj >= h) continue;
        const q = jj * w + ii; if (z[q] === z[q]) { sz += z[q]; sl += low[q]; c++; }
      }
      if (c >= 3) { Z[k] = sz / c; Lo[k] = sl / c; }
    }
    z.set(Z); low.set(Lo);
  }
  // the top's colour: the points within a metre of it
  const rgb = new Uint8Array(3 * N), n = new Uint16Array(N);
  if (C) {
    const acc = new Float32Array(3 * N);
    for (let q = 0; q < nk; q++) {
      const c = ci[q], k = keep[q]; if (c < 0 || P[3 * k + 2] < z[c] - 1) continue;
      acc[3 * c] += C[3 * k]; acc[3 * c + 1] += C[3 * k + 1]; acc[3 * c + 2] += C[3 * k + 2]; if (n[c] < 65535) n[c]++;
    }
    for (let c = 0; c < N; c++) if (n[c]) for (let q = 0; q < 3; q++) rgb[3 * c + q] = Math.round(acc[3 * c + q] / n[c]);
  }
  return { x0: bx0, y0: by0, cell, w, h, z, low, rgb, n, used, floaters };
}

/** The surface from Gaussian splats (S, n: splat.js): their centres, the see-through and the big soft ones left out. */
export function splatSurface({ splats, maxSize = 2, ...o }) {
  const { S, n } = splats, P = new Float32Array(3 * n), C = new Uint8Array(3 * n), big = Math.log(maxSize);
  let m = 0;
  for (let s = 0; s < n; s++) {
    const q = s * SF;
    if (sigmoid(S[q + 3]) < 0.5 || Math.max(S[q + 4], S[q + 5], S[q + 6]) > big) continue;
    P[3 * m] = S[q]; P[3 * m + 1] = S[q + 1]; P[3 * m + 2] = S[q + 2];
    for (let c = 0; c < 3; c++) C[3 * m + c] = Math.max(0, Math.min(255, Math.round(S[q + 12 + c] * 255)));
    m++;
  }
  return pointSurface({ ...o, P, C, m });
}

/**
 * The surface from a mesh (the full 3D model: pos x, y, z, idx, nt, origin [x, y] added to x, y):
 * points spread over its faces, about every `step` metres (walls and roofs alike), at most
 * maxPoints. color(t, u, v) → [r, g, b] (a face, where on it), when there is a texture.
 */
export function meshSurface({ mesh, step = 0.35, maxPoints = 6e6, color = null, ...o }) {
  const { pos, idx } = mesh, nt = mesh.nt ?? idx.length / 3, [ox, oy] = mesh.origin || [0, 0];
  let area = 0;
  const A = new Float32Array(nt);
  for (let t = 0; t < nt; t++) {
    const a = 3 * idx[3 * t], b = 3 * idx[3 * t + 1], c = 3 * idx[3 * t + 2];
    const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1], uz = pos[b + 2] - pos[a + 2], vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1], vz = pos[c + 2] - pos[a + 2];
    A[t] = 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx); area += A[t];
  }
  const st = Math.max(step, Math.sqrt(area / maxPoints)), per = 1 / (st * st);
  let total = 0;
  for (let t = 0; t < nt; t++) total += Math.max(1, Math.round(A[t] * per));
  const P = new Float32Array(3 * total), C = color ? new Uint8Array(3 * total) : null;
  let m = 0, seed = 12345;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let t = 0; t < nt; t++) {
    const a = 3 * idx[3 * t], b = 3 * idx[3 * t + 1], c = 3 * idx[3 * t + 2], k = Math.max(1, Math.round(A[t] * per));
    for (let s = 0; s < k; s++) {
      let u = k === 1 ? 1 / 3 : rnd(), v = k === 1 ? 1 / 3 : rnd();
      if (u + v > 1) { u = 1 - u; v = 1 - v; }
      const wA = 1 - u - v;
      P[3 * m] = ox + wA * pos[a] + u * pos[b] + v * pos[c];
      P[3 * m + 1] = oy + wA * pos[a + 1] + u * pos[b + 1] + v * pos[c + 1];
      P[3 * m + 2] = wA * pos[a + 2] + u * pos[b + 2] + v * pos[c + 2];
      if (C) { const col = color(t, u, v); C[3 * m] = col[0]; C[3 * m + 1] = col[1]; C[3 * m + 2] = col[2]; }
      m++;
    }
  }
  return pointSurface({ ...o, P, C, m });
}

function dsmSampler(S) {
  if (S.plane) return (x, y) => S.plane.a * x + S.plane.b * y + S.plane.c;
  const { x0, y0, cell, w, h, z } = S;
  return (x, y) => {
    const fx = (x - x0) / cell, fy = (y - y0) / cell;
    if (!(fx >= 0 && fy >= 0 && fx <= w - 1 && fy <= h - 1)) return null;
    const ix = Math.min(w - 2, fx | 0), iy = Math.min(h - 2, fy | 0), tx = fx - ix, ty = fy - iy, k = iy * w + ix;
    return (z[k] * (1 - tx) + z[k + 1] * tx) * (1 - ty) + (z[k + w] * (1 - tx) + z[k + w + 1] * tx) * ty;
  };
}

/**
 * The bare ground under the surface G (Float32Array, NaN where G has none): the lowest surface in
 * blocks, opened (min then max) over window metres so things narrower than it come out, spread
 * smoothly between the blocks, then again from the cells within a metre of that.
 */
export function groundOf(G, { window = 30, block = 6 } = {}) {
  const { w, h, cell, z } = G;
  const bs = Math.max(1, Math.round(block / cell)), bw = Math.ceil(w / bs), bh = Math.ceil(h / bs);
  const minB = new Float32Array(bw * bh).fill(Infinity);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const v = z[j * w + i];
    if (v === v) { const k = ((j / bs) | 0) * bw + ((i / bs) | 0); if (v < minB[k]) minB[k] = v; }
  }
  const R = Math.max(1, Math.ceil(window / 2 / (bs * cell)));
  const filt = (src, pick, init) => {
    // (separable: rows then columns; empty blocks are left out)
    const tmp = new Float32Array(bw * bh), out = new Float32Array(bw * bh);
    for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) {
      let m = init;
      for (let d = -R; d <= R; d++) { const ii = i + d; if (ii < 0 || ii >= bw) continue; const v = src[j * bw + ii]; if (Number.isFinite(v)) m = pick(m, v); }
      tmp[j * bw + i] = m;
    }
    for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) {
      let m = init;
      for (let d = -R; d <= R; d++) { const jj = j + d; if (jj < 0 || jj >= bh) continue; const v = tmp[jj * bw + i]; if (Number.isFinite(v)) m = pick(m, v); }
      out[j * bw + i] = m;
    }
    return out;
  };
  const opened = filt(filt(minB, Math.min, Infinity), Math.max, -Infinity);
  for (let k = 0; k < opened.length; k++) if (!Number.isFinite(minB[k])) opened[k] = NaN; else if (!Number.isFinite(opened[k])) opened[k] = minB[k];
  fillHoles(opened, bw, bh);
  let ground = spread(opened, bw, bh, bs, w, h);
  // again from the cells on that ground (the opening cuts the tops of hills; these put them back)
  for (let pass = 0; pass < 2; pass++) {
    const sum = new Float64Array(bw * bh), c = new Uint32Array(bw * bh);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i, v = z[k];
      if (v === v && v - ground[k] < 1.0) { const b = ((j / bs) | 0) * bw + ((i / bs) | 0); sum[b] += v; c[b]++; }
    }
    const B = new Float32Array(bw * bh);
    for (let k = 0; k < B.length; k++) B[k] = c[k] >= 3 ? sum[k] / c[k] : NaN;
    fillHoles(B, bw, bh);
    if (!B.some(Number.isFinite)) break;
    // (never above the surface: the ground under a thing is at most where the thing stands)
    ground = spread(B, bw, bh, bs, w, h);
  }
  for (let k = 0; k < ground.length; k++) if (z[k] === z[k] && ground[k] > z[k]) ground[k] = z[k];
  return ground;
}
// empty blocks: from their neighbours, outwards
function fillHoles(B, bw, bh) {
  for (let it = 0; it < bw + bh; it++) {
    let left = 0;
    const N = B.slice();
    for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) {
      const k = j * bw + i;
      if (Number.isFinite(B[k])) continue;
      let s = 0, c = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = i + di, jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= bw || jj >= bh) continue;
        const v = B[jj * bw + ii]; if (Number.isFinite(v)) { s += v; c++; }
      }
      if (c) N[k] = s / c; else left++;
    }
    B.set(N);
    if (!left) return;
  }
}
// block values (their centres) to every cell, bilinear
function spread(B, bw, bh, bs, w, h) {
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) {
    const fy = Math.max(0, Math.min(bh - 1, (j + 0.5) / bs - 0.5)), j0 = Math.min(bh - 2, Math.floor(fy)), ty = bh > 1 ? fy - Math.max(0, j0) : 0, jA = Math.max(0, j0), jB = Math.min(bh - 1, jA + 1);
    for (let i = 0; i < w; i++) {
      const fx = Math.max(0, Math.min(bw - 1, (i + 0.5) / bs - 0.5)), i0 = Math.min(bw - 2, Math.floor(fx)), tx = bw > 1 ? fx - Math.max(0, i0) : 0, iA = Math.max(0, i0), iB = Math.min(bw - 1, iA + 1);
      out[j * w + i] = (B[jA * bw + iA] * (1 - tx) + B[jA * bw + iB] * tx) * (1 - ty) + (B[jB * bw + iA] * (1 - tx) + B[jB * bw + iB] * tx) * ty;
    }
  }
  return out;
}

// ---------------- the things standing there ----------------

function hull(P) {
  const p = P.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (p.length < 3) return p;
  const cr = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (let k = p.length - 1; k >= 0; k--) { const q = p[k]; while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1)); // counter-clockwise
}
/** The smallest rectangle round a convex outline (counter-clockwise corners), and its area. */
export function minRect(H) {
  if (H.length < 3) return null;
  let best = null;
  for (let k = 0; k < H.length; k++) {
    const a = H[k], b = H[(k + 1) % H.length], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-9) continue;
    const ux = (b[0] - a[0]) / L, uy = (b[1] - a[1]) / L;
    let s0 = Infinity, s1 = -Infinity, t0 = Infinity, t1 = -Infinity;
    for (const q of H) { const s = q[0] * ux + q[1] * uy, t = -q[0] * uy + q[1] * ux; s0 = Math.min(s0, s); s1 = Math.max(s1, s); t0 = Math.min(t0, t); t1 = Math.max(t1, t); }
    const area = (s1 - s0) * (t1 - t0);
    if (!best || area < best.area) best = { area, ux, uy, s0, s1, t0, t1 };
  }
  const { ux, uy, s0, s1, t0, t1 } = best, P = (s, t) => [s * ux - t * uy, s * uy + t * ux];
  return { corners: [P(s0, t0), P(s1, t0), P(s1, t1), P(s0, t1)], area: best.area, size: [s1 - s0, t1 - t0] };
}

/**
 * The things on the surface G above the ground (groundOf): cells more than minHeight above it,
 * joined (8 neighbours), at least minArea m². Returns { hag (height above ground, Float32Array),
 * label (Int32Array: thing number + 1, 0 none), objects: [{ id, kind ('tree' | 'building' | 'object'),
 * sure (0–1), cells, area, height (m above its ground), top, base (heights in the frame), centre
 * [x, y], outline [[x, y]] (counter-clockwise), rect, walls: [{ a, b, length, out [nx, ny] }] }] }.
 */
export function findObjects(G, ground, { minHeight = 2, minArea = 4 } = {}) {
  const { w, h, cell, z, rgb, n } = G, N = w * h, hag = new Float32Array(N), label = new Int32Array(N);
  for (let k = 0; k < N; k++) hag[k] = z[k] === z[k] ? Math.max(0, z[k] - ground[k]) : 0;
  const objects = [], stack = new Int32Array(N);
  for (let s = 0; s < N; s++) {
    if (label[s] || !(hag[s] > minHeight)) continue;
    const id = objects.length + 1;
    let sp = 0, cells = [];
    stack[sp++] = s; label[s] = id;
    while (sp) {
      const k = stack[--sp]; cells.push(k);
      const i = k % w, j = (k / w) | 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const ii = i + di, jj = j + dj;
        if (ii < 0 || jj < 0 || ii >= w || jj >= h) continue;
        const q = jj * w + ii;
        if (!label[q] && hag[q] > minHeight) { label[q] = id; stack[sp++] = q; }
      }
    }
    const area = cells.length * cell * cell;
    if (area < minArea) { for (const k of cells) label[k] = -1; continue; }
    objects.push({ id, cells });
  }
  for (let k = 0; k < N; k++) if (label[k] < 0) label[k] = 0;
  // renumber (the small ones dropped) and describe each
  const out = [], remap = new Int32Array(objects.length + 2);
  for (const o of objects) {
    const { cells } = o, pts = [];
    let top = -Infinity, ht = 0, sx = 0, sy = 0, base = [], green = 0, gn = 0, rough = 0, rn = 0, hi = 0;
    for (const k of cells) {
      const i = k % w, j = (k / w) | 0, x = G.x0 + i * cell, y = G.y0 + j * cell;
      sx += x; sy += y;
      if (z[k] > top) top = z[k];
      if (hag[k] > ht) ht = hag[k];
      base.push(ground[k]);
      // the outline: each cell's corners at the edge of the thing
      const edge = i === 0 || j === 0 || i === w - 1 || j === h - 1 || label[k - 1] !== o.id || label[k + 1] !== o.id || label[k - w] !== o.id || label[k + w] !== o.id;
      if (edge) { const c = cell / 2; pts.push([x - c, y - c], [x + c, y - c], [x + c, y + c], [x - c, y + c]); }
      if (rgb && n && n[k] >= 2) { const r = rgb[3 * k], g = rgb[3 * k + 1], b = rgb[3 * k + 2], s = r + g + b + 1; green += (2 * g - r - b) / s; gn++; }
      // roughness of the top: how far each cell is from its neighbours' mean
      // (inside it only: its edges are steps by nature)
      if (!edge && hag[k] > 0.5 * ht) {
        const m = (z[k - 1] + z[k + 1] + z[k - w] + z[k + w]) / 4;
        if (m === m) { rough += Math.abs(z[k] - m); rn++; }
      }
      if (hag[k] > 0.7 * ht) hi++;
    }
    const outline = hull(pts), rect = minRect(outline), area = cells.length * cell * cell;
    base.sort((a, b) => a - b);
    const baseZ = base[base.length >> 1], fill = rect ? area / Math.max(1e-6, rect.area) : 0;
    const g = gn ? green / gn : null, r = rn ? rough / rn / cell : 0;
    // tree or building: green, rough and round-ish is a tree; flat-topped, filling a rectangle a building
    let tree = 0;
    if (g != null) tree += g > 0.06 ? 1.2 : g < 0 ? -0.8 : 0;
    tree += r > 0.35 ? 0.8 : r < 0.15 ? -0.9 : 0;
    // (a crown fills about 0.8 of its box, a plain building all of it, an L-shaped one less: only the ends count)
    tree += fill < 0.6 ? 0.5 : fill > 0.88 ? -0.6 : 0;
    const kind = area < 6 ? 'object' : tree > 0.4 ? 'tree' : tree < -0.4 ? 'building' : 'object';
    const walls = [];
    if (rect) {
      const C = rect.corners;
      for (let k = 0; k < 4; k++) {
        const a = C[k], b = C[(k + 1) % 4], L = Math.hypot(b[0] - a[0], b[1] - a[1]);
        // (counter-clockwise: outwards is to the right of a → b)
        walls.push({ a, b, length: L, out: [(b[1] - a[1]) / L, -(b[0] - a[0]) / L] });
      }
    }
    const id = out.length + 1;
    remap[o.id] = id;
    out.push({ id, kind, sure: Math.min(1, Math.abs(tree) / 2), cells: cells.length, area, height: ht, top, base: baseZ, centre: [sx / cells.length, sy / cells.length], outline, rect: rect?.corners || null, size: rect?.size || null, walls, green: g, rough: r, fill });
  }
  for (let k = 0; k < N; k++) if (label[k]) label[k] = remap[label[k]];
  return { hag, label, objects: out };
}

/**
 * Everything above, from the surface: { grid, ground, hag, label, objects, at(x, y) → { z, ground,
 * hag, object } | null, objectAt(x, y, r), clear(x, y, z, margin, groundMargin) → null or the nearest
 * too-close spot { x, y, z, d (m away), object } (groundMargin: the margin from open ground, where
 * nothing stands; default the margin), checkPath(points [[x, y, z]], margin, step, groundMargin) → [{ from, to
 * (indices of the path's points), worst: { x, y, z, d, need (height clear above it), object } }] }.
 */
export function siteObstacles(G, opts = {}) {
  // (the ground from the bottom of the splats where there is one: grass under the crowns' edges, the open ground)
  const ground = groundOf(G.low ? { ...G, z: G.low } : G, { window: 40, ...opts });
  if (G.low) for (let k = 0; k < ground.length; k++) if (G.z[k] === G.z[k] && ground[k] > G.z[k]) ground[k] = G.z[k];
  const { hag, label, objects } = findObjects(G, ground, opts);
  const { x0, y0, cell, w, h, z } = G;
  const idx = (x, y) => { const i = Math.round((x - x0) / cell), j = Math.round((y - y0) / cell); return i < 0 || j < 0 || i >= w || j >= h ? -1 : j * w + i; };
  const byId = (id) => (id ? objects[id - 1] : null);
  function at(x, y) { const k = idx(x, y); if (k < 0 || !(z[k] === z[k])) return null; return { z: z[k], ground: ground[k], hag: hag[k], object: byId(label[k]) }; }
  /** The thing at (x, y), or the nearest within r metres. */
  function objectAt(x, y, r = 2) {
    const k = idx(x, y);
    if (k >= 0 && label[k]) return byId(label[k]);
    let best = null, bd = Infinity;
    const R = Math.ceil(r / cell), i0 = Math.round((x - x0) / cell), j0 = Math.round((y - y0) / cell);
    for (let dj = -R; dj <= R; dj++) for (let di = -R; di <= R; di++) {
      const i = i0 + di, j = j0 + dj; if (i < 0 || j < 0 || i >= w || j >= h) continue;
      const q = j * w + i, d = Math.hypot(di, dj) * cell;
      if (label[q] && d <= r && d < bd) { bd = d; best = byId(label[q]); }
    }
    return best;
  }
  // the surface within margin of (x, y, z): any of it higher than z - (what is left of the margin)
  function clear(x, y, zz, margin, groundMargin = margin) {
    const R = Math.ceil(Math.max(margin, groundMargin) / cell), i0 = Math.round((x - x0) / cell), j0 = Math.round((y - y0) / cell);
    let worst = null, wd = Infinity;
    for (let dj = -R; dj <= R; dj++) {
      const j = j0 + dj; if (j < 0 || j >= h) continue;
      for (let di = -R; di <= R; di++) {
        const i = i0 + di; if (i < 0 || i >= w) continue;
        const q = j * w + i, mm = label[q] ? margin : groundMargin;
        const dh = Math.hypot(di, dj) * cell; if (dh > mm) continue;
        const s = z[q]; if (!(s === s)) continue;
        const dz = zz - s, d = dz > 0 ? Math.hypot(dh, dz) : dh;
        if ((dz < 0 || d < mm) && d < wd) { wd = dz < 0 ? 0 : d; worst = { x: x0 + i * cell, y: y0 + j * cell, z: s, d: wd, object: byId(label[q]) }; }
      }
    }
    return worst;
  }
  function checkPath(points, margin, step = Math.max(cell, 0.5), groundMargin = margin) {
    const spans = [];
    let cur = null;
    for (let p = 0; p + 1 < points.length; p++) {
      const a = points[p], b = points[p + 1], L = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), n = Math.max(1, Math.ceil(L / step));
      for (let k = 0; k <= n; k++) {
        if (k === n && p + 2 < points.length) continue;
        const f = k / n, x = a[0] + (b[0] - a[0]) * f, y = a[1] + (b[1] - a[1]) * f, zz = a[2] + (b[2] - a[2]) * f;
        const c = clear(x, y, zz, margin, groundMargin);
        if (c) {
          const worst = { x, y, z: zz, d: c.d, near: [c.x, c.y, c.z], need: c.z + (c.object ? margin : groundMargin), object: c.object };
          if (cur && cur.to >= p) { cur.to = p + 1; if (c.d < cur.worst.d) cur.worst = worst; } else { cur = { from: p, to: p + 1, worst }; spans.push(cur); }
        }
      }
    }
    return spans;
  }
  return { grid: G, ground, hag, label, objects, at, objectAt, clear, checkPath };
}
