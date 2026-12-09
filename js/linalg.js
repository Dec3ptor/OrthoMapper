// Small linear algebra: 3x3 rotations, dense Cholesky, homographies, robust fitting.
// Matrices are row-major flat arrays.

export function mat3Mul(a, b) {
  const r = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}
export function mat3T(a) { return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]; }
export function mat3Vec(a, v) {
  return [a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2]];
}
export function mat3Det(m) {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}
export function mat3Inv(m) {
  const d = mat3Det(m);
  if (Math.abs(d) < 1e-300) return null;
  const id = 1 / d;
  return [
    (m[4] * m[8] - m[5] * m[7]) * id, (m[2] * m[7] - m[1] * m[8]) * id, (m[1] * m[5] - m[2] * m[4]) * id,
    (m[5] * m[6] - m[3] * m[8]) * id, (m[0] * m[8] - m[2] * m[6]) * id, (m[2] * m[3] - m[0] * m[5]) * id,
    (m[3] * m[7] - m[4] * m[6]) * id, (m[1] * m[6] - m[0] * m[7]) * id, (m[0] * m[4] - m[1] * m[3]) * id];
}
export function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [1, 0, 0, 0, c, -s, 0, s, c]; }
export function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [c, 0, s, 0, 1, 0, -s, 0, c]; }
export function rotZ(a) { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; }

/** Rodrigues: axis-angle vector -> rotation matrix. */
export function expSO3(w) {
  const th = Math.hypot(w[0], w[1], w[2]);
  if (th < 1e-12) return [1, -w[2], w[1], w[2], 1, -w[0], -w[1], w[0], 1];
  const k = [w[0] / th, w[1] / th, w[2] / th], c = Math.cos(th), s = Math.sin(th), v = 1 - c;
  return [
    c + k[0] * k[0] * v, k[0] * k[1] * v - k[2] * s, k[0] * k[2] * v + k[1] * s,
    k[1] * k[0] * v + k[2] * s, c + k[1] * k[1] * v, k[1] * k[2] * v - k[0] * s,
    k[2] * k[0] * v - k[1] * s, k[2] * k[1] * v + k[0] * s, c + k[2] * k[2] * v];
}
/** Rotation matrix -> axis-angle vector. */
export function logSO3(R) {
  const tr = R[0] + R[4] + R[8];
  const c = Math.max(-1, Math.min(1, (tr - 1) / 2));
  const th = Math.acos(c);
  if (th < 1e-9) return [(R[7] - R[5]) / 2, (R[2] - R[6]) / 2, (R[3] - R[1]) / 2];
  if (Math.PI - th < 1e-6) {
    // near 180°: take the dominant column of R + I
    const i = R[0] > R[4] && R[0] > R[8] ? 0 : R[4] > R[8] ? 1 : 2;
    const col = [R[i] + (i === 0 ? 1 : 0), R[3 + i] + (i === 1 ? 1 : 0), R[6 + i] + (i === 2 ? 1 : 0)];
    const nn = Math.hypot(col[0], col[1], col[2]);
    return [col[0] / nn * th, col[1] / nn * th, col[2] / nn * th];
  }
  const f = th / (2 * Math.sin(th));
  return [(R[7] - R[5]) * f, (R[2] - R[6]) * f, (R[3] - R[1]) * f];
}
/** Re-orthonormalise a rotation (Gram–Schmidt on rows). */
export function orthonormalize(R) {
  const r0 = [R[0], R[1], R[2]], r1 = [R[3], R[4], R[5]];
  const n0 = Math.hypot(...r0); r0[0] /= n0; r0[1] /= n0; r0[2] /= n0;
  const d = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2];
  r1[0] -= d * r0[0]; r1[1] -= d * r0[1]; r1[2] -= d * r0[2];
  const n1 = Math.hypot(...r1); r1[0] /= n1; r1[1] /= n1; r1[2] /= n1;
  const r2 = [r0[1] * r1[2] - r0[2] * r1[1], r0[2] * r1[0] - r0[0] * r1[2], r0[0] * r1[1] - r0[1] * r1[0]];
  return [...r0, ...r1, ...r2];
}

/** In-place Cholesky solve of SPD system A x = b (A n×n row-major Float64Array). Returns x or null. */
export function choleskySolve(Ain, b, n, work = null) {
  const L = work ? (work.set(Ain), work) : new Float64Array(Ain);
  for (let j = 0; j < n; j++) {
    let s = L[j * n + j];
    for (let k = 0; k < j; k++) s -= L[j * n + k] * L[j * n + k];
    if (!(s > 0)) return null;
    const d = Math.sqrt(s);
    L[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = L[i * n + j];
      for (let k = 0; k < j; k++) t -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = t / d;
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let t = b[i]; for (let k = 0; k < i; k++) t -= L[i * n + k] * y[k]; y[i] = t / L[i * n + i]; }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let t = y[i]; for (let k = i + 1; k < n; k++) t -= L[k * n + i] * x[k]; x[i] = t / L[i * n + i]; }
  return x;
}
/** Inverse of small SPD matrix via Cholesky (returns Float64Array or null). */
export function spdInverse(A, n) {
  const inv = new Float64Array(n * n);
  const e = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    e.fill(0); e[c] = 1;
    const x = choleskySolve(A, e, n);
    if (!x) return null;
    for (let r = 0; r < n; r++) inv[r * n + c] = x[r];
  }
  return inv;
}
/** Generic least squares: rows of A (m×n), b → x via normal equations with tiny ridge. */
export function lstsq(Arows, b, n, ridge = 1e-12) {
  const N = new Float64Array(n * n), v = new Float64Array(n);
  for (let r = 0; r < Arows.length; r++) {
    const a = Arows[r];
    for (let i = 0; i < n; i++) {
      v[i] += a[i] * b[r];
      for (let j = 0; j < n; j++) N[i * n + j] += a[i] * a[j];
    }
  }
  let tr = 0; for (let i = 0; i < n; i++) tr += N[i * n + i];
  for (let i = 0; i < n; i++) N[i * n + i] += ridge * (tr / n + 1e-30);
  return choleskySolve(N, v, n);
}

// ---------- 2D transforms ----------
export function applyH(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}
/** Jacobian (2×2 row-major) of homography at (x,y). */
export function jacH(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  const u = (H[0] * x + H[1] * y + H[2]) / w, v = (H[3] * x + H[4] * y + H[5]) / w;
  return [(H[0] - u * H[6]) / w, (H[1] - u * H[7]) / w, (H[3] - v * H[6]) / w, (H[4] - v * H[7]) / w];
}
function normalizePts(pts) {
  let mx = 0, my = 0;
  for (const p of pts) { mx += p[0]; my += p[1]; }
  mx /= pts.length; my /= pts.length;
  let d = 0;
  for (const p of pts) d += Math.hypot(p[0] - mx, p[1] - my);
  d = d / pts.length || 1;
  const s = Math.SQRT2 / d;
  return { T: [s, 0, -s * mx, 0, s, -s * my, 0, 0, 1], s, mx, my };
}
/** DLT homography from ≥4 correspondences src[i] -> dst[i]. */
export function fitHomography(src, dst) {
  const n = src.length;
  if (n < 4) return null;
  const ns = normalizePts(src), nd = normalizePts(dst);
  // Solve with h33 = 1 via least squares (8 unknowns).
  const rows = [], rhs = [];
  for (let i = 0; i < n; i++) {
    const x = (src[i][0] - ns.mx) * ns.s, y = (src[i][1] - ns.my) * ns.s;
    const u = (dst[i][0] - nd.mx) * nd.s, v = (dst[i][1] - nd.my) * nd.s;
    rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.push(u);
    rows.push([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.push(v);
  }
  const h = lstsq(rows, rhs, 8, 1e-10);
  if (!h) return null;
  const Hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
  const TdInv = mat3Inv(nd.T);
  const H = mat3Mul(TdInv, mat3Mul(Hn, ns.T));
  const k = H[8];
  if (!isFinite(k) || Math.abs(k) < 1e-15) return null;
  return H.map((v) => v / k);
}
/** Least-squares affine (6 dof) src -> dst; returns 3×3 matrix. */
export function fitAffine(src, dst) {
  const n = src.length;
  if (n < 3) return null;
  const rows = [], bx = [], by = [];
  for (let i = 0; i < n; i++) { rows.push([src[i][0], src[i][1], 1]); bx.push(dst[i][0]); by.push(dst[i][1]); }
  const a = lstsq(rows, bx, 3, 1e-12), b = lstsq(rows, by, 3, 1e-12);
  if (!a || !b) return null;
  return [a[0], a[1], a[2], b[0], b[1], b[2], 0, 0, 1];
}
/** Similarity (4 dof) least squares src -> dst. */
export function fitSimilarity(src, dst) {
  const n = src.length;
  if (n < 2) return null;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i][0]; sy += src[i][1]; dx += dst[i][0]; dy += dst[i][1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let a = 0, b = 0, d = 0;
  for (let i = 0; i < n; i++) {
    const x = src[i][0] - sx, y = src[i][1] - sy, u = dst[i][0] - dx, v = dst[i][1] - dy;
    a += x * u + y * v; b += x * v - y * u; d += x * x + y * y;
  }
  if (d < 1e-12) return null;
  a /= d; b /= d;
  return [a, -b, dx - a * sx + b * sy, b, a, dy - b * sx - a * sy, 0, 0, 1];
}

/** Deterministic PRNG (mulberry32) so processing is reproducible. */
export function rng(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * RANSAC for a 2D model. fit(srcSubset, dstSubset) → M; err(M, s, d) → px.
 * Returns {M, inliers: boolean[]}.
 */
export function ransac(src, dst, { minN, fit, err, thresh, iters = 300, seed = 7 }) {
  const n = src.length;
  if (n < minN) return null;
  const rand = rng(seed);
  let best = null, bestCount = 0, bestCost = Infinity;
  const t2 = thresh * thresh;
  for (let it = 0; it < iters; it++) {
    const idx = new Set();
    while (idx.size < minN) idx.add(Math.floor(rand() * n));
    const ii = [...idx];
    const M = fit(ii.map((i) => src[i]), ii.map((i) => dst[i]));
    if (!M) continue;
    let count = 0, cost = 0;
    for (let i = 0; i < n; i++) {
      const e = err(M, src[i], dst[i]);
      const e2 = e * e;
      if (e2 < t2) { count++; cost += e2; } else cost += t2;
    }
    if (count > bestCount || (count === bestCount && cost < bestCost)) { best = M; bestCount = count; bestCost = cost; }
    if (bestCount > 0.95 * n) break;
  }
  if (!best) return null;
  // refit on inliers, twice
  let inl = src.map((s, i) => err(best, s, dst[i]) < thresh);
  for (let k = 0; k < 2; k++) {
    const s2 = [], d2 = [];
    inl.forEach((f, i) => { if (f) { s2.push(src[i]); d2.push(dst[i]); } });
    if (s2.length < minN) break;
    const M = fit(s2, d2);
    if (!M) break;
    best = M;
    inl = src.map((s, i) => err(best, s, dst[i]) < thresh);
  }
  return { M: best, inliers: inl, count: inl.filter(Boolean).length };
}
export const errH = (H, s, d) => { const p = applyH(H, s[0], s[1]); return Math.hypot(p[0] - d[0], p[1] - d[1]); };

export function median(arr) {
  if (!arr.length) return NaN;
  const a = Float64Array.from(arr).sort();
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}
export function quantile(arr, q) {
  if (!arr.length) return NaN;
  const a = Float64Array.from(arr).sort();
  const p = Math.min(a.length - 1, Math.max(0, q * (a.length - 1)));
  const lo = Math.floor(p), hi = Math.ceil(p);
  return a[lo] + (a[hi] - a[lo]) * (p - lo);
}
