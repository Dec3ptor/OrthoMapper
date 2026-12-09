// Pair matching guided by the camera priors: coarse phase correlation, then coarse-to-fine
// NCC template matching that follows a smooth displacement field, ending with sub-pixel
// matches on corner points at the finest matching level.
import { phaseCorrelate } from './fft.js';
import { sampleBilinear, makeTemplate, nccSearchBand, detectCorners } from './imgproc.js';
import { clipConvex, polygonAreaXY } from './geo.js';

/** Values per match in matchPair output. */
export const MSTRIDE = 8;

const toL = (v, L) => (v + 0.5) / (1 << L) - 0.5;
const fromL = (v, L) => (v + 0.5) * (1 << L) - 0.5;

function hann(n) { const w = new Float32Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * (i + 0.5) / n); return w; }
const hannCache = new Map();
function getHann(n) { let h = hannCache.get(n); if (!h) { h = hann(n); hannCache.set(n, h); } return h; }

/** Numeric Jacobian of a 2D map at (x, y). */
function jacobian(f, x, y, h = 2) {
  const a = f(x + h, y), b = f(x - h, y), c = f(x, y + h), d = f(x, y - h);
  if (!a || !b || !c || !d) return null;
  return [(a[0] - b[0]) / (2 * h), (c[0] - d[0]) / (2 * h), (a[1] - b[1]) / (2 * h), (c[1] - d[1]) / (2 * h)];
}
function inv2(A) {
  const det = A[0] * A[3] - A[1] * A[2];
  if (Math.abs(det) < 1e-9) return null;
  return [A[3] / det, -A[1] / det, -A[2] / det, A[0] / det];
}

/** Overlap polygon (in J level-0 coords) of I's frame mapped into J. */
export function overlapInJ(map, wI, hI, wJ, hJ, n = 12) {
  const poly = [];
  const edge = (x0, y0, x1, y1) => { for (let k = 0; k < n; k++) { const t = k / n; const p = map.ij(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t); if (p) poly.push(p); } };
  edge(0, 0, wI - 1, 0); edge(wI - 1, 0, wI - 1, hI - 1); edge(wI - 1, hI - 1, 0, hI - 1); edge(0, hI - 1, 0, 0);
  if (poly.length < 3) return [];
  return clipConvex(poly, [[0, 0], [wJ - 1, 0], [wJ - 1, hJ - 1], [0, hJ - 1]]);
}

/**
 * Phase correlation between J and I warped into J's frame through the prior, at pyramid level L,
 * window n centred at (cx, cy) in J level-0 coords. Returns total shift in level-0 px.
 */
export function coarseShift(pyrI, pyrJ, map, L, n, cx0, cy0) {
  const lI = pyrI[L], lJ = pyrJ[L];
  const cx = toL(cx0, L), cy = toL(cy0, L);
  const a = new Float64Array(n * n), b = new Float64Array(n * n), m = new Uint8Array(n * n);
  let sa = 0, sb = 0, cnt = 0;
  const x0 = Math.round(cx - n / 2), y0 = Math.round(cy - n / 2);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const jx = x0 + x, jy = y0 + y;
    if (jx < 0 || jy < 0 || jx > lJ.w - 1 || jy > lJ.h - 1) continue;
    const p = map.ji(fromL(jx, L), fromL(jy, L));
    if (!p) continue;
    const ix = toL(p[0], L), iy = toL(p[1], L);
    if (ix < 0 || iy < 0 || ix > lI.w - 1 || iy > lI.h - 1) continue;
    const k = y * n + x;
    a[k] = sampleBilinear(lI.data, lI.w, lI.h, ix, iy);
    b[k] = lJ.data[jy * lJ.w + jx];
    m[k] = 1; sa += a[k]; sb += b[k]; cnt++;
  }
  if (cnt < n * n * 0.15) return null;
  sa /= cnt; sb /= cnt;
  const hw = getHann(n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const k = y * n + x;
    if (!m[k]) { a[k] = 0; b[k] = 0; continue; }
    const w = hw[x] * hw[y];
    a[k] = (a[k] - sa) * w; b[k] = (b[k] - sb) * w;
  }
  const r = phaseCorrelate(a, b, n);
  const s = 1 << L;
  return { dx: r.dx * s, dy: r.dy * s, peak: r.peak, ratio: r.ratio, coverage: cnt / (n * n), cx: cx0, cy: cy0 };
}

/** Grid index over 2D points for k-nearest-neighbour queries. */
class Grid2D {
  constructor(xs, ys, cell) {
    this.xs = xs; this.ys = ys; this.cell = cell;
    this.map = new Map();
    for (let i = 0; i < xs.length; i++) {
      const k = this.key(Math.floor(xs[i] / cell), Math.floor(ys[i] / cell));
      let l = this.map.get(k); if (!l) { l = []; this.map.set(k, l); } l.push(i);
    }
  }
  key(cx, cy) { return (cx + 32768) * 65536 + (cy + 32768); }
  /** k nearest indices (excluding `skip`), written to bi/bd (sorted ascending). Returns count. */
  knn(x, y, k, bi, bd, skip = -1) {
    bd.fill(Infinity, 0, k);
    let found = 0;
    const cx = Math.floor(x / this.cell), cy = Math.floor(y / this.cell);
    for (let ring = 0; ring < 64; ring++) {
      for (let dx = -ring; dx <= ring; dx++) for (let dy = -ring; dy <= ring; dy++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== ring) continue;
        const l = this.map.get(this.key(cx + dx, cy + dy));
        if (!l) continue;
        for (const i of l) {
          if (i === skip) continue;
          const d = (this.xs[i] - x) ** 2 + (this.ys[i] - y) ** 2;
          if (d < bd[k - 1]) {
            let p = k - 1;
            while (p > 0 && bd[p - 1] > d) { bd[p] = bd[p - 1]; bi[p] = bi[p - 1]; p--; }
            bd[p] = d; bi[p] = i;
            if (found < k) found++;
          }
        }
      }
      // all points within ring*cell are found; stop once the k-th is closer than that
      if (found >= k && bd[k - 1] <= (ring * this.cell) ** 2) break;
      if (ring > 3 && found >= k) break;
    }
    return found;
  }
}
function gridFor(anchors) {
  const n = anchors.length;
  const xs = new Float64Array(n), ys = new Float64Array(n);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  anchors.forEach((a, i) => { xs[i] = a.x; ys[i] = a.y; x0 = Math.min(x0, a.x); x1 = Math.max(x1, a.x); y0 = Math.min(y0, a.y); y1 = Math.max(y1, a.y); });
  const cell = Math.max(4, Math.sqrt(((x1 - x0) * (y1 - y0) + 1) / n) * 1.5);
  return new Grid2D(xs, ys, cell);
}

/** Inverse-distance interpolation of residual vectors from anchors [{x,y,dx,dy}]. */
function makeField(anchors, fallback, k = 5, soft = 6) {
  if (!anchors.length) return () => fallback;
  const grid = gridFor(anchors);
  const kk = Math.min(k, anchors.length);
  const bd = new Float64Array(kk), bi = new Int32Array(kk);
  return (x, y) => {
    const f = grid.knn(x, y, kk, bi, bd);
    let sw = 0, sx = 0, sy = 0;
    for (let j = 0; j < f; j++) { const w = 1 / (bd[j] + soft * soft); const a = anchors[bi[j]]; sw += w; sx += w * a.dx; sy += w * a.dy; }
    return sw ? [sx / sw, sy / sw] : fallback;
  };
}

/**
 * Reject anchors whose residual disagrees with their neighbours across the epipolar direction
 * (along it, height differences legitimately change the displacement).
 */
function filterAnchors(anchors, tolAcross, tolAlong, k = 8) {
  if (anchors.length < 6) return anchors;
  const grid = gridFor(anchors);
  const kk = Math.min(k, anchors.length - 1);
  const bd = new Float64Array(kk), bi = new Int32Array(kk);
  const acr = new Float64Array(kk), alg = new Float64Array(kk);
  const keep = [];
  anchors.forEach((a, idx) => {
    const f = grid.knn(a.x, a.y, kk, bi, bd, idx);
    const nx = -a.ey, ny = a.ex;
    for (let j = 0; j < f; j++) { const b = anchors[bi[j]]; acr[j] = (b.dx - a.dx) * nx + (b.dy - a.dy) * ny; alg[j] = (b.dx - a.dx) * a.ex + (b.dy - a.dy) * a.ey; }
    const ma = acr.subarray(0, f).sort()[f >> 1], ml = alg.subarray(0, f).sort()[f >> 1];
    if (Math.abs(ma) <= tolAcross && Math.abs(ml) <= tolAlong) keep.push(a);
  });
  return keep;
}

/** Epipolar direction (unit, in J) and the displacement per metre of height at I point (x, y). */
function epipolar(map, x, y, dz) {
  const a = map.ijz(x, y, map.z0), b = map.ijz(x, y, map.z0 + dz);
  if (!a || !b) return null;
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
  if (L < 1e-6) return { ex: 1, ey: 0, perM: 0 };
  return { ex: dx / L, ey: dy / L, perM: L / dz };
}

/**
 * Match image I to image J.
 * pyrI/pyrJ: pyramids (level 0 = matching resolution). kpI: Float32Array [x,y,score]* at level 0.
 * map: pairMap(...) prior (level-0 coordinates).
 * Returns { matches: Float32Array [kpIndex, xi, yi, xj, yj, ncc, meanI, meanJ]*, n, stats } or { n: 0, reason }.
 */
export function matchPair(pyrI, pyrJ, kpI, map, opts = {}) {
  const g = matchSteps(pyrI, pyrJ, kpI, map, opts);
  let r = g.next();
  while (!r.done) r = g.next(searchBatch(r.value));
  return r.value;
}

/**
 * matchPair with the template searches done by search(batch) → Promise of the results (the GPU,
 * see gpumatch.js). opts.chunk: keypoints per batch at the fine level (default: all at once).
 */
export async function matchPairWith(search, pyrI, pyrJ, kpI, map, opts = {}) {
  const g = matchSteps(pyrI, pyrJ, kpI, map, { chunk: Infinity, ...opts });
  let r = g.next();
  while (!r.done) r = g.next(await search(r.value));
  return r.value;
}

/**
 * A batch of template searches on one image: { img: { data, w, h }, half, excl, reqs: [{ t, qx, qy,
 * ex, ey, tmin, tmax, rp }] } → [nccSearchBand result or null] (on the CPU).
 */
export function searchBatch({ img, half, excl, reqs }) {
  return reqs.map((q) => nccSearchBand(img.data, img.w, img.h, q.t, half, q.qx, q.qy, q.ex, q.ey, q.tmin, q.tmax, q.rp, null, excl));
}

/**
 * The matching itself, as a generator: each level's template searches are yielded as one batch
 * (see searchBatch) and their results sent back, so they can run together.
 */
function* matchSteps(pyrI, pyrJ, kpI, map, opts) {
  const {
    priorErrPx = 80, pcSize = 128, fineHalf = 6, minNcc = 0.75, midHalf = 7, midNcc = 0.6,
    maxMatches = 4000, reliefUp = 0.45, reliefDown = 0.2, maxUpM = 30, maxDownM = 12,
  } = opts;
  const I0 = pyrI[0], J0 = pyrJ[0];
  const poly = overlapInJ(map, I0.w, I0.h, J0.w, J0.h);
  if (poly.length < 3) return { n: 0, reason: 'no overlap' };
  const ovArea = polygonAreaXY(poly);
  if (ovArea < 0.02 * J0.w * J0.h) return { n: 0, reason: 'tiny overlap' };
  let pcx = 0, pcy = 0, bx0 = Infinity, bx1 = -Infinity, by0 = Infinity, by1 = -Infinity;
  for (const p of poly) { pcx += p[0]; pcy += p[1]; bx0 = Math.min(bx0, p[0]); bx1 = Math.max(bx1, p[0]); by0 = Math.min(by0, p[1]); by1 = Math.max(by1, p[1]); }
  pcx /= poly.length; pcy /= poly.length;
  const agl = Math.max(2, Math.min(map.aglI, map.aglJ));

  // ---- coarse: global + local phase correlation ----
  const maxL = Math.min(pyrI.length, pyrJ.length) - 1;
  // coarsest usable level: the image must still be at least half a correlation window across
  const Lok = Math.max(0, Math.min(maxL, Math.floor(Math.log2(Math.min(I0.w, I0.h, J0.w, J0.h) / (pcSize / 2)))));
  let Lc = Math.max(0, Math.min(Lok, Math.ceil(Math.log2(Math.max(1, priorErrPx / (pcSize / 6))))));
  let shift = null;
  for (let L = Lc; L <= Lok; L++) {
    const s = coarseShift(pyrI, pyrJ, map, L, pcSize, pcx, pcy);
    if (s && s.ratio > 1.5 && s.peak > 0.012) { shift = s; Lc = L; break; }
    if (s && !shift) shift = { ...s, weak: true, Lw: L };
  }
  if (!shift) return { n: 0, reason: 'phase correlation failed' };
  if (shift.weak) Lc = Math.min(maxL, shift.Lw);
  const s0 = shift.weak ? [0, 0] : [shift.dx, shift.dy];
  let anchors = [];
  const sizeL = pcSize / 2;
  // local windows refine rotation/scale errors of the prior and capture relief
  const scl = 1 << Lc;
  const stepX = Math.max(sizeL * scl * 0.6, (bx1 - bx0) / 3), stepY = Math.max(sizeL * scl * 0.6, (by1 - by0) / 3);
  for (let cy = by0 + stepY / 2; cy < by1; cy += stepY) for (let cx = bx0 + stepX / 2; cx < bx1; cx += stepX) {
    const s = coarseShift(pyrI, pyrJ, map, Lc, sizeL, cx, cy);
    if (!s || s.ratio < 1.6 || s.peak < 0.02 || s.coverage < 0.5) continue;
    if (!shift.weak && Math.hypot(s.dx - s0[0], s.dy - s0[1]) > sizeL * scl / 3) continue;
    const pi = map.ji(cx, cy);
    if (!pi) continue;
    const ep = epipolar(map, pi[0], pi[1], agl * 0.1) || { ex: 1, ey: 0 };
    anchors.push({ x: pi[0], y: pi[1], dx: s.dx, dy: s.dy, ex: ep.ex, ey: ep.ey });
  }
  let field = makeField(anchors, s0);
  const pred = (x, y) => {
    const q = map.ij(x, y);
    if (!q) return null;
    const d = field(x, y);
    return [q[0] + d[0], q[1] + d[1]];
  };

  // ---- middle levels: corners, band search along the epipolar line ----
  // the wide relief search runs at a level where the band is short; finer levels only refine
  const ep0 = epipolar(map, (bx0 + bx1) / 2, (by0 + by1) / 2, agl * 0.1);
  // height range searched around the prediction: a fraction of the flying height, capped in metres
  // (trees and buildings rarely exceed 30 m; a wider band only adds false matches on repetitive ground)
  const upM = Math.min(reliefUp * agl, maxUpM), downM = Math.min(reliefDown * agl, maxDownM);
  const relief0 = ep0 ? ep0.perM * Math.max(upM, downM) : 0;
  let Lr = 1;
  while (Lr < Math.min(maxL, 3) && relief0 / (1 << Lr) > 24) Lr++;
  const firstMid = Math.max(1, Math.min(maxL, Math.max(Lr, Lc - 1)));
  for (let L = firstMid; L >= 1; L--) {
    const lI = pyrI[L], lJ = pyrJ[L];
    const sc = 1 << L;
    const corners = detectCorners(lI.data, lI.w, lI.h, { cell: 12, perCell: 1, border: midHalf + 2, minRel: 0.002 });
    const found = [];
    const first = L === firstMid;
    const rp = shift.weak && first ? Math.max(3, priorErrPx / sc / 2) : first ? 3 : 2;
    const items = [], reqs = [];
    for (let k = 0; k < corners.length; k += 3) {
      const cx = corners[k], cy = corners[k + 1];
      const p0x = fromL(cx, L), p0y = fromL(cy, L);
      const q0 = pred(p0x, p0y);
      if (!q0) continue;
      const ep = epipolar(map, p0x, p0y, agl * 0.1);
      if (!ep) continue;
      // band: on the first level allow the full relief range both ways, later only refinement
      // the prediction may sit on the canopy or on the ground, so cover the whole height range both ways
      const span = first ? Math.max(3, (ep.perM * (upM + downM)) / sc + 3) : 3;
      const qx = toL(q0[0], L), qy = toL(q0[1], L);
      const A = jacobian(map.ij, p0x, p0y);
      const Ai = A && inv2(A);
      if (!Ai) continue;
      const T = makeTemplate(lI.data, lI.w, lI.h, cx, cy, midHalf, Ai);
      if (!T) continue;
      items.push(p0x, p0y, ep.ex, ep.ey);
      reqs.push({ t: T.t, qx, qy, ex: ep.ex, ey: ep.ey, tmin: -span, tmax: span, rp });
    }
    const res = yield { img: lJ, half: midHalf, excl: 3, reqs };
    for (let i = 0; i < reqs.length; i++) {
      const m = res[i];
      if (!m || m.onEdge || m.score < midNcc || m.score - m.second < 0.04) continue;
      const p0x = items[4 * i], p0y = items[4 * i + 1];
      const base = map.ij(p0x, p0y);
      found.push({ x: p0x, y: p0y, dx: fromL(m.x, L) - base[0], dy: fromL(m.y, L) - base[1], ex: items[4 * i + 2], ey: items[4 * i + 3] });
    }
    const kept = filterAnchors(found, 1.5 * sc + 1, first ? Infinity : 6 * sc);
    if (kept.length >= 8) { anchors = kept; field = makeField(anchors, s0); }
    else if (first && kept.length < 4) return { n: 0, reason: 'too few coarse matches', stats: { shift: s0, peak: shift.peak, ratio: shift.ratio, level: Lc } };
  }

  // ---- fine level: keypoints ----
  const out = [];
  const nI = kpI.length / 3;
  const margin = 8 + fineHalf + 2;
  // in batches of `chunk` keypoints (in order), until maxMatches are found
  const chunk = opts.chunk || 256;
  for (let k = 0; k < nI && out.length / MSTRIDE < maxMatches;) {
    const items = [], reqs = [];
    for (; k < nI && reqs.length < chunk; k++) {
      const px = kpI[3 * k], py = kpI[3 * k + 1];
      const q = pred(px, py);
      if (!q || q[0] < margin || q[1] < margin || q[0] > J0.w - margin - 1 || q[1] > J0.h - margin - 1) continue;
      const ep = epipolar(map, px, py, agl * 0.1);
      if (!ep) continue;
      const A = jacobian(map.ij, px, py);
      const Ai = A && inv2(A);
      if (!Ai) continue;
      const T = makeTemplate(I0.data, I0.w, I0.h, px, py, fineHalf, Ai);
      if (!T) continue;
      items.push(k);
      reqs.push({ t: T.t, qx: q[0], qy: q[1], ex: ep.ex, ey: ep.ey, tmin: -5, tmax: 5, rp: 2 });
    }
    if (!reqs.length) continue;
    const res = yield { img: J0, half: fineHalf, excl: 3, reqs };
    for (let i = 0; i < reqs.length && out.length / MSTRIDE < maxMatches; i++) {
      const m = res[i];
      if (!m || m.onEdge || m.score < minNcc || m.score - m.second < 0.03) continue;
      const kk = items[i], px = kpI[3 * kk], py = kpI[3 * kk + 1];
      let sj = 0; const jx = Math.round(m.x), jy = Math.round(m.y);
      for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) sj += J0.data[(jy + b) * J0.w + jx + a];
      let si = 0; const ix = Math.round(px), iy = Math.round(py);
      for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) si += I0.data[(iy + b) * I0.w + ix + a];
      out.push(kk, px, py, m.x, m.y, m.score, si / 25, sj / 25);
    }
  }
  // Low-texture scenes (lawn, crops, canopy): corners at full resolution are noise, but the
  // coarse anchors sit on real larger structures. Refine them at level 0 with bigger patches.
  if (out.length / MSTRIDE < (opts.minFine || 60) && anchors.length) {
    const bigHalf = fineHalf + 4;
    const m2 = bigHalf + 8;
    const items = [], reqs = [];
    for (const a of anchors) {
      const px = a.x, py = a.y;
      if (px < m2 || py < m2 || px > I0.w - m2 - 1 || py > I0.h - m2 - 1) continue;
      const q = pred(px, py);
      if (!q || q[0] < m2 || q[1] < m2 || q[0] > J0.w - m2 - 1 || q[1] > J0.h - m2 - 1) continue;
      const A = jacobian(map.ij, px, py);
      const Ai = A && inv2(A);
      if (!Ai) continue;
      const T = makeTemplate(I0.data, I0.w, I0.h, px, py, bigHalf, Ai);
      if (!T) continue;
      items.push(px, py, T.mean);
      reqs.push({ t: T.t, qx: q[0], qy: q[1], ex: a.ex, ey: a.ey, tmin: -4, tmax: 4, rp: 2 });
    }
    const res = reqs.length ? yield { img: J0, half: bigHalf, excl: 3, reqs } : [];
    for (let i = 0; i < reqs.length; i++) {
      const m = res[i];
      if (!m || m.onEdge || m.score < minNcc - 0.05 || m.score - m.second < 0.03) continue;
      out.push(-1, items[3 * i], items[3 * i + 1], m.x, m.y, m.score, items[3 * i + 2], items[3 * i + 2]);
    }
  }
  const n = out.length / MSTRIDE;
  return {
    n, matches: Float32Array.from(out),
    stats: { shift: s0, peak: shift.peak, ratio: shift.ratio, weak: !!shift.weak, anchors: anchors.length, level: Lc, overlapPx: ovArea },
  };
}

/**
 * Plain image-space phase correlation between two images at level L (no prior warp).
 * Used to estimate flying height when relative altitude is missing. Returns level-0 shift.
 */
export function imageShift(pyrA, pyrB, L, n = 128) {
  const a = pyrA[L], b = pyrB[L];
  const A = new Float64Array(n * n), B = new Float64Array(n * n);
  const hw = getHann(n);
  const ox = Math.round(a.w / 2 - n / 2), oy = Math.round(a.h / 2 - n / 2);
  let sa = 0, sb = 0, c = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const X = Math.min(a.w - 1, Math.max(0, ox + x)), Y = Math.min(a.h - 1, Math.max(0, oy + y));
    A[y * n + x] = a.data[Y * a.w + X]; B[y * n + x] = b.data[Y * b.w + X];
    sa += A[y * n + x]; sb += B[y * n + x]; c++;
  }
  sa /= c; sb /= c;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const w = hw[x] * hw[y]; A[y * n + x] = (A[y * n + x] - sa) * w; B[y * n + x] = (B[y * n + x] - sb) * w; }
  const r = phaseCorrelate(A, B, n);
  return { dx: r.dx * (1 << L), dy: r.dy * (1 << L), peak: r.peak, ratio: r.ratio };
}
