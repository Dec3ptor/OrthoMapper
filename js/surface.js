// Height surfaces from the sparse/dense point cloud: robust plane, smooth terrain (DTM-like)
// and detailed surface (DSM) grids with outlier removal and hole filling.
import { median, quantile } from './linalg.js';

/** Robust plane z = a x + b y + c (iteratively reweighted). */
export function fitPlane(xyz, n) {
  let a = 0, b = 0, c = median(Array.from({ length: n }, (_, i) => xyz[3 * i + 2]));
  let scale = 5;
  for (let it = 0; it < 8; it++) {
    const A = new Float64Array(9), r = new Float64Array(3);
    for (let i = 0; i < n; i++) {
      const x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
      const e = z - (a * x + b * y + c);
      const w = 1 / (1 + (e / scale) ** 2);
      const v = [x, y, 1];
      for (let p = 0; p < 3; p++) { r[p] += w * v[p] * z; for (let q = 0; q < 3; q++) A[p * 3 + q] += w * v[p] * v[q]; }
    }
    const det = (m) => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    const D = det(A);
    if (Math.abs(D) < 1e-9) break;
    const col = (k) => { const m = A.slice(); for (let p = 0; p < 3; p++) m[p * 3 + k] = r[p]; return det(m) / D; };
    a = col(0); b = col(1); c = col(2);
    const res = [];
    for (let i = 0; i < n; i += Math.max(1, Math.floor(n / 4000))) res.push(Math.abs(xyz[3 * i + 2] - (a * xyz[3 * i] + b * xyz[3 * i + 1] + c)));
    scale = Math.max(0.3, 1.5 * median(res));
  }
  return { a, b, c, f: (x, y) => a * x + b * y + c };
}

/**
 * Height grid from points.
 * mode 'terrain': low percentile + strong smoothing (ground-like, avoids wobbly edges)
 * mode 'surface': median + light smoothing (keeps buildings/trees where points exist)
 */
export function buildSurface(xyz, n, bounds, cell, { mode = 'surface', smooth = 1, minPts = 1 } = {}) {
  const w = Math.max(2, Math.ceil((bounds.x1 - bounds.x0) / cell) + 1);
  const h = Math.max(2, Math.ceil((bounds.y1 - bounds.y0) / cell) + 1);
  const idx = new Int32Array(n), cnt = new Int32Array(w * h);
  for (let i = 0; i < n; i++) {
    const cx = Math.round((xyz[3 * i] - bounds.x0) / cell), cy = Math.round((xyz[3 * i + 1] - bounds.y0) / cell);
    if (cx < 0 || cy < 0 || cx >= w || cy >= h) { idx[i] = -1; continue; }
    idx[i] = cy * w + cx; cnt[idx[i]]++;
  }
  const start = new Int32Array(w * h + 1);
  for (let k = 0; k < w * h; k++) start[k + 1] = start[k] + cnt[k];
  const fill = start.slice(0, w * h), vals = new Float32Array(start[w * h]);
  for (let i = 0; i < n; i++) if (idx[i] >= 0) vals[fill[idx[i]]++] = xyz[3 * i + 2];
  const q = mode === 'terrain' ? 0.2 : 0.5;
  let z = new Float32Array(w * h).fill(NaN);
  for (let k = 0; k < w * h; k++) {
    const c = start[k + 1] - start[k];
    if (c < minPts) continue;
    const a = vals.subarray(start[k], start[k + 1]).sort();
    const p = q * (c - 1), lo = Math.floor(p);
    z[k] = a[lo] + (a[Math.min(c - 1, lo + 1)] - a[lo]) * (p - lo);
  }
  // remove spikes: compare with the median of a 5×5 neighbourhood
  const z2 = z.slice();
  const nb = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = y * w + x;
    if (Number.isNaN(z[k])) continue;
    nb.length = 0;
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const X = x + dx, Y = y + dy;
      if ((dx || dy) && X >= 0 && Y >= 0 && X < w && Y < h && !Number.isNaN(z[Y * w + X])) nb.push(z[Y * w + X]);
    }
    if (nb.length < 3) { if (cnt[k] < 2) z2[k] = NaN; continue; }
    const m = median(nb);
    const mad = median(nb.map((v) => Math.abs(v - m))) * 1.4826 + 0.3;
    if (Math.abs(z[k] - m) > 4 * mad + (mode === 'terrain' ? 0.5 : 2)) z2[k] = NaN;
  }
  z = z2;
  const valid = new Uint8Array(w * h);
  for (let k = 0; k < w * h; k++) valid[k] = Number.isNaN(z[k]) ? 0 : 1;
  z = pushPullFill(z, w, h);
  const sig = mode === 'terrain' ? Math.max(2, smooth * 3) : smooth;
  if (sig > 0) z = gaussBlur(z, w, h, sig);
  let zmin = Infinity, zmax = -Infinity;
  for (let k = 0; k < w * h; k++) { if (z[k] < zmin) zmin = z[k]; if (z[k] > zmax) zmax = z[k]; }
  return { x0: bounds.x0, y0: bounds.y0, cell, w, h, z, valid, zmin, zmax, mode };
}

/** Fill NaN holes by averaging down a pyramid and interpolating back up. */
export function pushPullFill(z, w, h) {
  if (w <= 1 && h <= 1) return z.map((v) => (Number.isNaN(v) ? 0 : v));
  let any = false;
  for (let k = 0; k < z.length; k++) if (Number.isNaN(z[k])) { any = true; break; }
  if (!any) return z;
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
  const c = new Float32Array(W * H);
  for (let Y = 0; Y < H; Y++) for (let X = 0; X < W; X++) {
    let s = 0, n = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const x = 2 * X + dx, y = 2 * Y + dy;
      if (x < w && y < h && !Number.isNaN(z[y * w + x])) { s += z[y * w + x]; n++; }
    }
    c[Y * W + X] = n ? s / n : NaN;
  }
  const cf = pushPullFill(c, W, H);
  const out = z.slice();
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!Number.isNaN(out[y * w + x])) continue;
    const fx = Math.min(W - 1, Math.max(0, (x - 0.5) / 2)), fy = Math.min(H - 1, Math.max(0, (y - 0.5) / 2));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(W - 1, x0 + 1), y1 = Math.min(H - 1, y0 + 1);
    const tx = fx - x0, ty = fy - y0;
    out[y * w + x] = (cf[y0 * W + x0] * (1 - tx) + cf[y0 * W + x1] * tx) * (1 - ty) + (cf[y1 * W + x0] * (1 - tx) + cf[y1 * W + x1] * tx) * ty;
  }
  return out;
}

export function gaussBlur(z, w, h, sigma) {
  const r = Math.max(1, Math.ceil(sigma * 2.5));
  const k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * z[y * w + Math.min(w - 1, Math.max(0, x + i))];
    t[y * w + x] = a;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * t[Math.min(h - 1, Math.max(0, y + i)) * w + x];
    o[y * w + x] = a;
  }
  return o;
}

/** Bilinear height lookup function for a grid (clamped at the borders). */
export function heightFn(S) {
  if (!S) return () => 0;
  if (S.plane) return (x, y) => S.plane.a * x + S.plane.b * y + S.plane.c;
  const { x0, y0, cell, w, h, z } = S;
  return (x, y) => {
    let fx = (x - x0) / cell, fy = (y - y0) / cell;
    if (fx < 0) fx = 0; else if (fx > w - 1) fx = w - 1;
    if (fy < 0) fy = 0; else if (fy > h - 1) fy = h - 1;
    const ix = Math.min(w - 2, fx | 0), iy = Math.min(h - 2, fy | 0);
    const tx = fx - ix, ty = fy - iy, k = iy * w + ix;
    return (z[k] * (1 - tx) + z[k + 1] * tx) * (1 - ty) + (z[k + w] * (1 - tx) + z[k + w + 1] * tx) * ty;
  };
}

/** Extract a sub-grid (for sending a chunk's surface to a worker). */
export function subSurface(S, x0, y0, x1, y1) {
  if (!S || S.plane) return S;
  const ix0 = Math.max(0, Math.floor((x0 - S.x0) / S.cell) - 1), iy0 = Math.max(0, Math.floor((y0 - S.y0) / S.cell) - 1);
  const ix1 = Math.min(S.w - 1, Math.ceil((x1 - S.x0) / S.cell) + 1), iy1 = Math.min(S.h - 1, Math.ceil((y1 - S.y0) / S.cell) + 1);
  const w = Math.max(2, ix1 - ix0 + 1), h = Math.max(2, iy1 - iy0 + 1);
  const z = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) z[y * w + x] = S.z[Math.min(S.h - 1, iy0 + y) * S.w + Math.min(S.w - 1, ix0 + x)];
  return { x0: S.x0 + ix0 * S.cell, y0: S.y0 + iy0 * S.cell, cell: S.cell, w, h, z };
}

export { quantile };
