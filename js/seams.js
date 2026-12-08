// Seam lines: which photo shows each part of the map. A coarse grid of cells over the map gets one
// photo per cell, chosen to keep each photo near its centre (least lean and relief displacement) and,
// above all, to put the borders between photos where the photos agree. A seam then goes around a
// car that moved between two photos, a tree seen from two sides or a slightly misaligned kerb,
// instead of cutting through it. Solved by alpha-expansion with minimum cuts on the 8-connected grid,
// as in "Interactive digital photomontage" (Agarwala et al. 2004).
import { heightFn } from './surface.js';
import { project, validR2 } from './camera.js';
import { correction, NPHI } from './color.js';
import { MaxFlow } from './maxflow.js';

const NS = 9; // grey samples per cell (3×3)

/**
 * What one photo sees of the seam grid.
 * grid: { x0, y0, cell, w, h } (cell centres at x0 + (i + 0.5) cell, ENU metres)
 * im: { id, K, R, C, rad, penalty, footprint }, grey: match-size grey copy (gw × gh) of the photo
 * Returns { id, idx: Int32Array (cells), cost: Float32Array, samp: Uint8Array (9 per cell) }.
 */
export function seamSamples({ grid, surface, im, beta, grey, gw, gh }) {
  const hf = heightFn(surface);
  const { K, R, C } = im;
  const s = gw / K.w, r2 = validR2(K), taper = Math.max(2, K.w * 0.03);
  const fp = im.footprint || [];
  const xs = fp.map((p) => p[0]), ys = fp.map((p) => p[1]);
  const i0 = Math.max(0, Math.floor((Math.min(...xs) - grid.x0) / grid.cell) - 1), i1 = Math.min(grid.w - 1, Math.ceil((Math.max(...xs) - grid.x0) / grid.cell) + 1);
  const j0 = Math.max(0, Math.floor((Math.min(...ys) - grid.y0) / grid.cell) - 1), j1 = Math.min(grid.h - 1, Math.ceil((Math.max(...ys) - grid.y0) / grid.cell) + 1);
  const idx = [], cost = [], samp = [];
  const f = new Float64Array(NPHI), d = grid.cell / 3, v9 = new Float64Array(NS);
  const g = (u, v) => {
    const x = Math.min(gw - 1.001, Math.max(0, (u + 0.5) * s - 0.5)), y = Math.min(gh - 1.001, Math.max(0, (v + 0.5) * s - 0.5));
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, k = y0 * gw + x0;
    return (grey[k] * (1 - fx) + grey[k + 1] * fx) * (1 - fy) + (grey[k + gw] * (1 - fx) + grey[k + gw + 1] * fx) * fy;
  };
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
    const E = grid.x0 + (i + 0.5) * grid.cell, N = grid.y0 + (j + 0.5) * grid.cell, Z = hf(E, N);
    const pr = project(K, R, C, E, N, Z, r2);
    if (!pr || Math.min(pr[0], K.w - pr[0], pr[1], K.h - pr[1]) < taper) continue;
    let ok = true, k = 0;
    for (let b = -1; b <= 1 && ok; b++) for (let a = -1; a <= 1; a++) {
      const e = E + a * d, n = N + b * d, q = project(K, R, C, e, n, hf(e, n), r2);
      if (!q || q[0] < 0 || q[1] < 0 || q[0] > K.w - 1 || q[1] > K.h - 1) { ok = false; break; }
      v9[k++] = g(q[0], q[1]);
    }
    if (!ok) continue;
    const gain = correction(im.rad, beta, K, C, E, N, Z, pr[0], pr[1], f);
    idx.push(j * grid.w + i);
    // same view-geometry preference as the renderer: horizontal distance / height, plus penalties
    cost.push(Math.hypot(E - C[0], N - C[1]) / Math.max(1, C[2] - Z) + (im.penalty || 0));
    for (let q = 0; q < NS; q++) samp.push(Math.max(0, Math.min(255, Math.round(v9[q] * gain))));
  }
  return { id: im.id, idx: Int32Array.from(idx), cost: Float32Array.from(cost), samp: Uint8Array.from(samp) };
}

/** Disagreement (0 = same picture, 1 = different) between two 3×3 grey samples. */
function disagree(a, oa, b, ob) {
  let ma = 0, mb = 0;
  for (let k = 0; k < NS; k++) { ma += a[oa + k]; mb += b[ob + k]; }
  ma /= NS; mb /= NS;
  let va = 0, vb = 0, cv = 0;
  for (let k = 0; k < NS; k++) { const x = a[oa + k] - ma, y = b[ob + k] - mb; va += x * x; vb += y * y; cv += x * y; }
  const sa = Math.sqrt(va / NS), sb = Math.sqrt(vb / NS);
  const dm = Math.min(1, Math.abs(ma - mb) / 40);
  // structure: correlation where both are textured, else whether one is textured and the other flat
  const ds = sa > 4 && sb > 4 ? (1 - cv / Math.sqrt(va * vb)) / 2 : Math.min(1, Math.abs(sa - sb) / 25);
  return Math.min(1, 0.6 * dm + 0.8 * ds);
}

/**
 * Choose a photo per grid cell. photos: seamSamples() results.
 * Returns Uint16Array of photo ids per cell (65535 where no photo sees the cell).
 * For local edits: init (photo id per cell) is the starting point; pin (photo id per cell, or -1)
 * makes a cell take that photo wherever the photo sees it.
 */
export function solveSeams(grid, photos, { K = 6, lambda = 1.5, eps = 0.04, texture = 0.25, consensus = 0.6, iters = 4, shouldStop, init = null, pin = null } = {}) {
  const n = grid.w * grid.h, w = grid.w;
  const cid = new Int32Array(n * K).fill(-1), cc = new Float32Array(n * K), cs = new Uint8Array(n * K * NS), cnt = new Uint8Array(n);
  // candidates: the K photos with the best view of each cell
  photos.forEach((ph, pi) => {
    for (let t = 0; t < ph.idx.length; t++) {
      const p = ph.idx[t], c = ph.cost[t];
      let slot;
      if (cnt[p] < K) slot = p * K + cnt[p]++;
      else {
        let worst = p * K;
        for (let k = 1; k < K; k++) if (cc[p * K + k] > cc[worst]) worst = p * K + k;
        if (cc[worst] <= c) continue;
        slot = worst;
      }
      cid[slot] = pi; cc[slot] = c;
      cs.set(ph.samp.subarray(t * NS, t * NS + NS), slot * NS);
    }
  });
  // pairwise disagreement per cell (K×K), texture per cell, unary cost
  const D = new Uint8Array(n * K * K), tex = new Float32Array(n), U = new Float32Array(n * K);
  for (let p = 0; p < n; p++) {
    const m = cnt[p];
    if (!m) continue;
    let tmax = 0;
    for (let k = 0; k < m; k++) {
      const o = (p * K + k) * NS;
      let mean = 0, v = 0;
      for (let q = 0; q < NS; q++) mean += cs[o + q];
      mean /= NS;
      for (let q = 0; q < NS; q++) v += (cs[o + q] - mean) ** 2;
      tmax = Math.max(tmax, Math.sqrt(v / NS));
      for (let l = k + 1; l < m; l++) {
        const dv = Math.round(255 * disagree(cs, o, cs, (p * K + l) * NS));
        D[(p * K + k) * K + l] = dv; D[(p * K + l) * K + k] = dv;
      }
    }
    tex[p] = Math.min(1, tmax / 30);
    for (let k = 0; k < m; k++) {
      // a photo that disagrees with most of the others shows something they don't (a passing car)
      let s = 0;
      if (m >= 3) { for (let l = 0; l < m; l++) if (l !== k) s += D[(p * K + k) * K + l]; s /= (m - 1) * 255; }
      U[p * K + k] = cc[p * K + k] + consensus * s;
    }
  }
  // 8 neighbours, so a seam costs close to its true length whatever its direction (with only four
  // a slanted seam costs more than one along the grid, and seams come out in straight, blocky lines);
  // the weights keep the cost of a seam one cell long about what it is with four neighbours
  const H = grid.h, WA = 1 / (1 + Math.SQRT2), WD = WA / Math.SQRT2;
  const DI = [1, 0, 1, -1, -1, 0, -1, 1], DJ = [0, 1, 1, 1, 0, -1, -1, -1]; // the first four are the "forward" half
  const WT = [WA, WA, WD, WD, WA, WA, WD, WD];
  const slot = (p, pi) => { for (let k = 0; k < cnt[p]; k++) if (cid[p * K + k] === pi) return k; return -1; };
  // seam cost between photo a at cell p and photo b at its neighbour q, from how much they disagree at both
  const V = (p, a, q, b, wt) => {
    if (a === b) return 0;
    let ap = -1, bp = -1, aq = -1, bq = -1;
    for (let k = 0, o = p * K; k < cnt[p]; k++) { const c = cid[o + k]; if (c === a) ap = k; else if (c === b) bp = k; }
    for (let k = 0, o = q * K; k < cnt[q]; k++) { const c = cid[o + k]; if (c === a) aq = k; else if (c === b) bq = k; }
    const x = ap >= 0 && bp >= 0 ? D[(p * K + ap) * K + bp] : -1, y = aq >= 0 && bq >= 0 ? D[(q * K + aq) * K + bq] : -1;
    const dd = x >= 0 && y >= 0 ? (x + y) / 510 : x >= 0 ? x / 255 : y >= 0 ? y / 255 : 1;
    return wt * lambda * (eps + texture * (tex[p] + tex[q]) / 2 + dd);
  };
  const Uof = (p, pi) => U[p * K + slot(p, pi)];
  if (pin) {
    // a pinned cell may only take its photo (where that photo is a candidate there)
    const BIG = 1e4;
    for (let p = 0; p < n; p++) {
      if (!(pin[p] >= 0) || !cnt[p]) continue;
      let ok = false;
      for (let k = 0; k < cnt[p]; k++) if (photos[cid[p * K + k]].id === pin[p]) ok = true;
      if (ok) for (let k = 0; k < cnt[p]; k++) if (photos[cid[p * K + k]].id !== pin[p]) U[p * K + k] += BIG;
    }
  }
  // start from the given labels, or each cell's best photo on its own
  const f = new Int32Array(n).fill(-1);
  const index = new Map(photos.map((ph, i) => [ph.id, i]));
  for (let p = 0; p < n; p++) {
    const given = init ? index.get(init[p]) : undefined;
    if (given !== undefined && slot(p, given) >= 0) { f[p] = given; continue; }
    let best = Infinity;
    for (let k = 0; k < cnt[p]; k++) if (U[p * K + k] < best) { best = U[p * K + k]; f[p] = cid[p * K + k]; }
  }
  // the cells where each photo is a candidate
  const start = new Int32Array(photos.length + 1);
  for (let p = 0; p < n; p++) for (let k = 0; k < cnt[p]; k++) start[cid[p * K + k] + 1]++;
  for (let a = 0; a < photos.length; a++) start[a + 1] += start[a];
  const cells = new Int32Array(start[photos.length]), fillAt = start.slice(0, photos.length);
  for (let p = 0; p < n; p++) for (let k = 0; k < cnt[p]; k++) cells[fillAt[cid[p * K + k]]++] = p;
  let most = 0;
  for (let a = 0; a < photos.length; a++) most = Math.max(most, start[a + 1] - start[a]);
  const mf = new MaxFlow(Math.max(1, most), Math.max(1, 4 * most));
  const node = new Int32Array(n).fill(-1), list = new Int32Array(most);
  // energy of the cells in the list and the seams that touch them
  const localEnergy = (m) => {
    let e = 0;
    for (let t = 0; t < m; t++) {
      const p = list[t], i = p % w, j = (p / w) | 0;
      e += Uof(p, f[p]);
      for (let d = 0; d < 8; d++) {
        const ii = i + DI[d], jj = j + DJ[d];
        if (ii < 0 || ii >= w || jj < 0 || jj >= H) continue;
        const q = jj * w + ii;
        if (f[q] < 0) continue;
        // a seam between two cells of the list is met twice: count half each time
        e += V(p, f[p], q, f[q], WT[d]) * (node[q] >= 0 ? 0.5 : 1);
      }
    }
    return e;
  };
  // alpha-expansion (Boykov, Veksler & Zabih 2001): each move lets any cell switch to photo α, solved
  // exactly by a minimum cut; a move that would not lower the energy is not taken
  const prev = new Int32Array(most);
  for (let it = 0; it < iters; it++) {
    let changed = 0;
    for (let al = 0; al < photos.length; al++) {
      if (shouldStop?.()) break;
      let m = 0;
      for (let t = start[al]; t < start[al + 1]; t++) { const p = cells[t]; if (f[p] !== al) { node[p] = m; list[m++] = p; } }
      if (!m) continue;
      mf.reset(m);
      let approx = false;
      for (let t = 0; t < m; t++) {
        const p = list[t], i = p % w, j = (p / w) | 0, fp = f[p];
        // source side: keep the current photo; sink side: switch to α
        let e0 = Uof(p, fp), e1 = Uof(p, al);
        for (let d = 0; d < 8; d++) {
          const ii = i + DI[d], jj = j + DJ[d];
          if (ii < 0 || ii >= w || jj < 0 || jj >= H) continue;
          const q = jj * w + ii, fq = f[q];
          if (fq < 0) continue;
          const nq = node[q];
          if (nq < 0) { e0 += V(p, fp, q, fq, WT[d]); e1 += V(p, al, q, fq, WT[d]); continue; }
          if (d >= 4) continue; // a seam between two free cells is added once, from its first cell
          // E(keep, keep) = A, E(keep, α) = B, E(α, keep) = C, E(α, α) = 0
          let A = V(p, fp, q, fq, WT[d]);
          const B = V(p, fp, q, al, WT[d]), C = V(p, al, q, fq, WT[d]);
          if (A > B + C) { A = B + C; approx = true; } // keep the move solvable by a cut (rare; checked below)
          // A + (C − A)·x_p + (0 − C)·x_q + (B + C − A)·(1 − x_p)·x_q
          e1 += C - A; // x_p = 1 costs C − A more
          mf.addTWeights(nq, 0, -C); // x_q = 1 costs −C
          mf.addEdge(t, nq, B + C - A, 0);
        }
        mf.addTWeights(t, e0, e1);
      }
      // the cut is the best move unless a seam cost had to be lowered to fit it: then check the move helps
      const before = approx ? localEnergy(m) : 0;
      mf.solve();
      let moved = 0;
      for (let t = 0; t < m; t++) { const p = list[t]; prev[t] = f[p]; if (mf.isSink(t)) { f[p] = al; moved++; } }
      if (moved && approx && !(localEnergy(m) < before - 1e-6)) { for (let t = 0; t < m; t++) f[list[t]] = prev[t]; moved = 0; }
      changed += moved; // ties keep their photo (free nodes stay on the source side), so moves are real gains
      for (let t = 0; t < m; t++) node[list[t]] = -1;
    }
    // the first cycle does nearly all of it; stop once a cycle changes hardly anything
    if (changed <= n / 1000) break;
  }
  const labels = new Uint16Array(n).fill(65535);
  for (let p = 0; p < n; p++) if (f[p] >= 0) labels[p] = photos[f[p]].id;
  return labels;
}

/** The part of a seam grid covering an ENU box (with a cell of margin). */
export function subSeams(S, x0, y0, x1, y1) {
  if (!S) return null;
  const i0 = Math.max(0, Math.floor((x0 - S.x0) / S.cell) - 1), j0 = Math.max(0, Math.floor((y0 - S.y0) / S.cell) - 1);
  const i1 = Math.min(S.w - 1, Math.ceil((x1 - S.x0) / S.cell) + 1), j1 = Math.min(S.h - 1, Math.ceil((y1 - S.y0) / S.cell) + 1);
  if (i1 < i0 || j1 < j0) return null;
  const w = i1 - i0 + 1, h = j1 - j0 + 1, ids = new Uint16Array(w * h);
  for (let j = 0; j < h; j++) ids.set(S.ids.subarray((j0 + j) * S.w + i0, (j0 + j) * S.w + i0 + w), j * w);
  return { x0: S.x0 + i0 * S.cell, y0: S.y0 + j0 * S.cell, cell: S.cell, w, h, ids };
}

/**
 * Share of each photo at a point: a Gaussian-weighted vote of the 4×4 nearest cells, so the
 * borders between photos are smooth curves rather than steps along the cell grid. Writes photo ids
 * and shares (summing to 1) into outIds/outW (length ≥ 16) and returns how many photos there are.
 */
export function seamShare(L, E, N, outIds, outW) {
  const fx = (E - L.x0) / L.cell - 0.5, fy = (N - L.y0) / L.cell - 0.5;
  const ix = Math.floor(fx), iy = Math.floor(fy);
  let m = 0, tot = 0;
  for (let b = -1; b <= 2; b++) {
    const y = iy + b;
    if (y < 0 || y >= L.h) continue;
    const dy = fy - y;
    for (let a = -1; a <= 2; a++) {
      const x = ix + a;
      if (x < 0 || x >= L.w) continue;
      const id = L.ids[y * L.w + x];
      if (id === 65535) continue;
      const dx = fx - x, wt = Math.exp(-(dx * dx + dy * dy) / (2 * 0.7 * 0.7));
      tot += wt;
      let k = 0;
      for (; k < m; k++) if (outIds[k] === id) { outW[k] += wt; break; }
      if (k === m) { outIds[m] = id; outW[m] = wt; m++; }
    }
  }
  for (let k = 0; k < m; k++) outW[k] /= tot;
  return m;
}
