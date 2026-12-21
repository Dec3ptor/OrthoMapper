// Super detail: the site split into areas (tiles) trained one after another, each from the photos
// cropped to it, so each area gets as many photo pixels a metre as the photos hold and its own splat
// budget. How big an area is comes from the device: the detail wanted (down to the photos' own
// pixels) and how many splats one training can hold in memory, so a phone gets more, smaller areas
// rather than less detail. Each area trains with a margin round it (for the splats' reach and the
// photos' context) and keeps only the splats whose middles are its own, so the areas join without
// overlap. Pure functions here; model3d.js trainTiled runs them, viewer3d.js shows the result.
import { SF, HF, eigSym3, quatFromRot, quatRot } from './splat.js';

/** Of the site's points (cloud.xyz, n), the box (x0, y0, z0, x1, y1, z1) holding their 1 to 99 %. */
export function siteBox(cloud) {
  const step = Math.max(1, Math.floor(cloud.n / 200000)), A = [[], [], []];
  for (let i = 0; i < cloud.n; i += step) for (let k = 0; k < 3; k++) A[k].push(cloud.xyz[3 * i + k]);
  const q = (a, t) => a[Math.min(a.length - 1, Math.max(0, Math.floor(t * a.length)))];
  for (const a of A) a.sort((x, y) => x - y);
  return [q(A[0], 0.01), q(A[1], 0.01), q(A[2], 0.01), q(A[0], 0.99), q(A[1], 0.99), q(A[2], 0.99)];
}

/**
 * The photos' own ground detail: metres a full-size pixel where they look at the site (the median,
 * over the photos, of the distance along the view to the site's middle over the focal length).
 * views: [{ K: { f, w, h }, R, C }].
 */
export function photoDetail(views, middle) {
  const g = [];
  for (const v of views) {
    const d = v.R[6] * (middle[0] - v.C[0]) + v.R[7] * (middle[1] - v.C[1]) + v.R[8] * (middle[2] - v.C[2]);
    if (d > 0.5 && v.K.f > 0) g.push(d / v.K.f);
  }
  g.sort((a, b) => a - b);
  return g.length ? g[g.length >> 1] : 0.01;
}

// splats a metre squared at a training pixel size t: about one to 2.5 pixels (as the trained scenes)
const DENSITY = 0.4;
// each area's margin, as a share of its width (trained on, then let go)
export const MARGIN = 0.12;
// the most splats one area trains (a GPU buffer of them stays well inside the usual 128 MB limit)
const MOST = 1.6e6;
// a splat's bytes while training (its numbers, gradients, the optimiser's two moments, the sort)
export const TRAIN_BYTES = 320;

/**
 * How many splats one area can train with memMB of memory to spare for it (a share kept for the
 * photos, the page and the browser), within the quality's own most (`cap`).
 */
export function areaSplats(memMB, cap, small) {
  const share = small ? 0.22 : 0.3;
  return Math.max(1.5e5, Math.min(cap, MOST, Math.floor((memMB * share * 2 ** 20) / TRAIN_BYTES)));
}

/**
 * The plan: the site (box from siteBox) cut into nx × ny areas. detail: 'full' (down to the photos'
 * own pixels), 'x4' or 'x2' (that many times the detail of one training over the whole site);
 * side: the training photo size; g: the photos' own metres a pixel; photoSide: their long side
 * (pixels); maxN: splats one area holds (areaSplats); maxAreas: the most areas (the detail is
 * lowered to keep within it). Returns { nx, ny, W, H, t (metres a training pixel), maxN, areas:
 * [{ id, i, j, own: [x0, y0, x1, y1] (outer ones open to ±Infinity), box (own and its margin) }],
 * normal (metres a pixel of one whole-site training), gain (normal / t), capped }.
 */
export function planTiles(box, { detail = 'full', side, g, photoSide, maxN, maxAreas = 25 }) {
  const [x0, y0, , x1, y1] = box, sw = Math.max(1, x1 - x0), sh = Math.max(1, y1 - y0);
  // one training over the whole site: the photos (or their part showing the site) scaled to `side`
  const normal = Math.max(g, Math.min(g * photoSide, Math.max(sw, sh) * (1 + 2 * MARGIN)) / side);
  const F = detail === 'x2' ? 2 : detail === 'x4' ? 4 : Infinity;
  let t = Math.max(g, normal / F), capped = false;
  for (let tries = 0; ; tries++) {
    // an area (with its margins) no wider than `side` training pixels, and no more splats than maxN
    const wide = Math.min(side, Math.sqrt(maxN / DENSITY)) * t / (1 + 2 * MARGIN);
    const nx = Math.max(1, Math.ceil(sw / wide - 0.05)), ny = Math.max(1, Math.ceil(sh / wide - 0.05));
    // (never coarser than one training over the whole site)
    if (nx * ny <= maxAreas || tries > 40 || t >= normal) {
      const W = sw / nx, H = sh / ny, m = MARGIN * Math.max(W, H), areas = [];
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const own = [i ? x0 + i * W : -Infinity, j ? y0 + j * H : -Infinity, i < nx - 1 ? x0 + (i + 1) * W : Infinity, j < ny - 1 ? y0 + (j + 1) * H : Infinity];
        const bx = [Math.max(own[0], x0 - m) - m, Math.max(own[1], y0 - m) - m, Math.min(own[2], x1 + m) + m, Math.min(own[3], y1 + m) + m];
        areas.push({ id: areas.length, i, j, own, box: bx });
      }
      // (capped: the detail lowered to keep within maxAreas; a site so big that even one generation's
      // detail needs more areas keeps them all)
      return { nx, ny, W, H, t, maxN, areas, normal, gain: normal / t, capped: capped && areas.length <= maxAreas, maxAreas };
    }
    t = Math.min(normal, t * 1.12); capped = true;
  }
}

/** Whether (x, y) is an area's own: [x0, x1) × [y0, y1). */
export const ownsPoint = (own, x, y) => x >= own[0] && x < own[2] && y >= own[1] && y < own[3];

/** The points (cloud: xyz, rgb, nrm, size, n, spacing) within an area's box (with its margin). */
export function areaCloud(cloud, area) {
  const [x0, y0, x1, y1] = area.box, idx = [];
  for (let i = 0; i < cloud.n; i++) { const x = cloud.xyz[3 * i], y = cloud.xyz[3 * i + 1]; if (x >= x0 && x <= x1 && y >= y0 && y <= y1) idx.push(i); }
  const out = { n: idx.length, spacing: cloud.spacing };
  for (const [field, k] of [['xyz', 3], ['rgb', 3], ['nrm', 3], ['size', 1]]) {
    const a = cloud[field]; if (!a) continue;
    const b = out[field] = new a.constructor(k * idx.length);
    for (let j = 0; j < idx.length; j++) for (let c = 0; c < k; c++) b[k * j + c] = a[k * idx[j] + c];
  }
  return out;
}

/**
 * The photos that see an area well: those where at least a quarter of its own points fall inside
 * the frame, in front (else the best eight that see any). views: [{ K, R, C }]. Returns indices.
 */
export function areaViews(views, cloud, area) {
  const step = Math.max(1, Math.floor(cloud.n / 3000)), P = [];
  for (let i = 0; i < cloud.n; i += step) if (ownsPoint(area.own, cloud.xyz[3 * i], cloud.xyz[3 * i + 1])) P.push(i);
  if (!P.length) return [];
  const score = views.map((v) => {
    const { f, cx, cy, w, h } = v.K; let inside = 0;
    for (const i of P) {
      const dx = cloud.xyz[3 * i] - v.C[0], dy = cloud.xyz[3 * i + 1] - v.C[1], dz = cloud.xyz[3 * i + 2] - v.C[2];
      const z = v.R[6] * dx + v.R[7] * dy + v.R[8] * dz;
      if (z <= 0.2) continue;
      const u = (f * (v.R[0] * dx + v.R[1] * dy + v.R[2] * dz)) / z + (cx ?? w / 2), q = (f * (v.R[3] * dx + v.R[4] * dy + v.R[5] * dz)) / z + (cy ?? h / 2);
      if (u >= 0 && q >= 0 && u < w && q < h) inside++;
    }
    return inside / P.length;
  });
  const keep = score.map((s, i) => i).filter((i) => score[i] >= 0.25);
  if (keep.length >= 8) return keep;
  return score.map((s, i) => i).filter((i) => score[i] > 0).sort((a, b) => score[b] - score[a]).slice(0, Math.max(8, keep.length));
}

/** Of trained splats (S, n, H), those whose middles are the area's own: { S, n, H }. */
export function ownSplats(S, n, own, H = null) {
  let m = 0;
  for (let i = 0; i < n; i++) if (ownsPoint(own, S[SF * i], S[SF * i + 1])) m++;
  const T = new Float32Array(SF * m), TH = H ? new Float32Array(HF * m) : null;
  for (let i = 0, j = 0; i < n; i++) {
    if (!ownsPoint(own, S[SF * i], S[SF * i + 1])) continue;
    T.set(S.subarray(SF * i, SF * i + SF), SF * j);
    if (TH) TH.set(H.subarray(HF * i, HF * i + HF), HF * j);
    j++;
  }
  return { S: T, n: m, H: TH };
}

/** Parts ({ S, n, H }) end to end: { S, n, H } (H only if every part has it). */
export function joinParts(parts) {
  const n = parts.reduce((a, p) => a + p.n, 0), S = new Float32Array(SF * n), live = parts.filter((p) => p.n), withH = live.length > 0 && live.every((p) => p.H);
  const H = withH ? new Float32Array(HF * n) : null;
  let k = 0;
  for (const p of live) { S.set(p.S.subarray(0, SF * p.n), SF * k); if (H) H.set(p.H.subarray(0, HF * p.n), HF * k); k += p.n; }
  return { S, n, H };
}

const sig = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => Math.log(p / (1 - p));

/**
 * Fewer splats that look much the same from afar (for showing a big result whole): the splats
 * binned in cubes sized so that about `keep` are filled, each cube's splats merged into one
 * Gaussian (their weighted mean, the spread of their shapes and middles together, colour and angle
 * terms averaged, weights opacity × footprint); its opacity the cover they gave the merged
 * footprint, 1 − Π (1 − αᵢ)^(Aᵢ / A). A cube with one splat keeps it as it is.
 */
export function mergeSplats(S, n, keep, H = null) {
  if (n <= keep) return { S: S.slice(0, SF * n), n, H: H ? H.slice(0, HF * n) : null };
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { const v = S[SF * i + k]; if (v < lo[k]) lo[k] = v; if (v > hi[k]) hi[k] = v; }
  const bin = (c) => {
    const m = new Map(), cell = new Int32Array(n);
    let id = 0;
    for (let i = 0; i < n; i++) {
      const key = Math.floor((S[SF * i] - lo[0]) / c) + 65536 * (Math.floor((S[SF * i + 1] - lo[1]) / c) + 65536 * Math.floor((S[SF * i + 2] - lo[2]) / c));
      let v = m.get(key);
      if (v === undefined) { v = id++; m.set(key, v); }
      cell[i] = v;
    }
    return { cell, cells: id };
  };
  // a surface-like scene: filled cubes go as 1 / c²; two corrections from the area's guess
  const area = Math.max(1e-6, (hi[0] - lo[0]) * (hi[1] - lo[1]));
  let c = Math.max(1e-4, Math.sqrt(area / keep)), B = bin(c);
  for (let t = 0; t < 3 && Math.abs(B.cells / keep - 1) > 0.15; t++) { c *= Math.sqrt(B.cells / keep); c = Math.max(c, 1e-4); B = bin(c); }
  const m = B.cells, acc = new Float64Array(m * 16), heavy = new Int32Array(m).fill(-1), hw = new Float64Array(m), count = new Int32Array(m);
  const R = new Float64Array(9);
  const weight = (o) => { const a = sig(S[o + 3]), e = [Math.exp(S[o + 4]), Math.exp(S[o + 5]), Math.exp(S[o + 6])].sort((x, y) => y - x); return { a, A: e[0] * e[1], w: a * e[0] * e[1] + 1e-12 }; };
  // pass 1: weights, weighted means of middle and colour, the heaviest splat
  for (let i = 0; i < n; i++) {
    const o = SF * i, q = B.cell[i], { w } = weight(o), b = 16 * q;
    acc[b] += w; acc[b + 1] += w * S[o]; acc[b + 2] += w * S[o + 1]; acc[b + 3] += w * S[o + 2];
    acc[b + 4] += w * S[o + 12]; acc[b + 5] += w * S[o + 13]; acc[b + 6] += w * S[o + 14];
    count[q]++;
    if (w > hw[q]) { hw[q] = w; heavy[q] = i; }
  }
  const mu = new Float64Array(3 * m);
  for (let q = 0; q < m; q++) { const b = 16 * q; for (let k = 0; k < 3; k++) mu[3 * q + k] = acc[b + 1 + k] / acc[b]; }
  // pass 2: the spread (each splat's own shape and its middle's offset) and the merged footprint's cover
  const cov = new Float64Array(6 * m), logT = new Float64Array(m), Asum = new Float64Array(m);
  const HS = H ? new Float64Array(HF * m) : null;
  for (let i = 0; i < n; i++) {
    const q = B.cell[i]; if (count[q] < 2) continue;
    const o = SF * i, { a, A, w } = weight(o);
    quatRot(S[o + 8], S[o + 9], S[o + 10], S[o + 11], R);
    const s2 = [Math.exp(2 * S[o + 4]), Math.exp(2 * S[o + 5]), Math.exp(2 * S[o + 6])];
    const d = [S[o] - mu[3 * q], S[o + 1] - mu[3 * q + 1], S[o + 2] - mu[3 * q + 2]];
    let e = 0;
    for (let r = 0; r < 3; r++) for (let s = r; s < 3; s++) {
      const v = R[3 * r] * R[3 * s] * s2[0] + R[3 * r + 1] * R[3 * s + 1] * s2[1] + R[3 * r + 2] * R[3 * s + 2] * s2[2] + d[r] * d[s];
      cov[6 * q + e++] += w * v;
    }
    logT[q] += A * Math.log(Math.max(1e-6, 1 - Math.min(a, 0.999)));
    Asum[q] += A;
    if (HS) for (let k = 0; k < HF; k++) HS[HF * q + k] += w * H[HF * i + k];
  }
  const T = new Float32Array(SF * m), TH = H ? new Float32Array(HF * m) : null, E = new Float64Array(9), lam = new Float64Array(3);
  for (let q = 0; q < m; q++) {
    const o = SF * q, i = heavy[q];
    T.set(S.subarray(SF * i, SF * i + SF), o);
    if (TH) TH.set(H.subarray(HF * i, HF * i + HF), HF * q);
    if (count[q] < 2) continue;
    const b = 16 * q, W = acc[b];
    T[o] = mu[3 * q]; T[o + 1] = mu[3 * q + 1]; T[o + 2] = mu[3 * q + 2];
    T[o + 12] = acc[b + 4] / W; T[o + 13] = acc[b + 5] / W; T[o + 14] = acc[b + 6] / W;
    const C = cov.subarray(6 * q, 6 * q + 6).map((v) => v / W);
    eigSym3(C, E, lam);
    // a proper rotation (its axes E's columns)
    const det = E[0] * (E[4] * E[8] - E[5] * E[7]) - E[1] * (E[3] * E[8] - E[5] * E[6]) + E[2] * (E[3] * E[7] - E[4] * E[6]);
    if (det < 0) { E[2] = -E[2]; E[5] = -E[5]; E[8] = -E[8]; }
    const [qw, qx, qy, qz] = quatFromRot(E), ql = Math.hypot(qw, qx, qy, qz) || 1;
    T[o + 8] = qw / ql; T[o + 9] = qx / ql; T[o + 10] = qy / ql; T[o + 11] = qz / ql;
    const s = [0, 1, 2].map((k) => Math.sqrt(Math.max(lam[k], 1e-10)));
    for (let k = 0; k < 3; k++) T[o + 4 + k] = Math.log(s[k]);
    const two = s.slice().sort((x, y) => y - x), Am = two[0] * two[1];
    const alpha = 1 - Math.exp(logT[q] / Math.max(Am, Asum[q] / count[q]));
    T[o + 3] = logit(Math.min(0.995, Math.max(0.01, alpha)));
    if (TH) for (let k = 0; k < HF; k++) TH[HF * q + k] = HS[HF * q + k] / W;
  }
  return { S: T, n: m, H: TH };
}

/** A short stable hash (FNV-1a, hex) of a string. */
export function hashText(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}
