// Radiometric balancing. Brightness seen by photo i at a ground point is modelled as
//   log L = scene + x_i + b · phi(view)
// where x_i is the photo's exposure gain and phi holds view-geometry terms shared by every photo
// in a flight: the horizontal view direction (sun hotspot / BRDF gradient, first and second order)
// and the radial distance from the image centre (lens vignetting). A per-photo gain alone cannot
// represent a brightness gradient across the frame; it drifts along each flight line instead,
// which is why the gradient terms are solved with it. Gains are anchored to the EXIF exposure.
import { pixelRay } from './camera.js';

export const NPHI = 6;

/** View-geometry features for a pixel (u, v full-res) given the world ray direction. */
export function phi(K, dx, dy, dz, u, v, out = new Float64Array(NPHI)) {
  const n = Math.hypot(dx, dy, dz) || 1;
  const e = dx / n, nn = dy / n;
  const hx = K.w / 2, hy = K.h / 2;
  out[0] = e; out[1] = nn; out[2] = e * e; out[3] = nn * nn; out[4] = e * nn;
  out[5] = ((u - K.cx) ** 2 + (v - K.cy) ** 2) / (hx * hx + hy * hy);
  return out;
}

/** Exposure in log pixel units (JPEG values ~ exposure^(1/2.2)); null when EXIF is incomplete. */
export function exposurePrior(meta) {
  const t = meta?.exposure, N = meta?.fnumber, iso = meta?.iso;
  if (!(t > 0 && N > 0 && iso > 0)) return null;
  return Math.log((t * iso) / (N * N)) / 2.2;
}

/**
 * tracks: { n, start, cam, u, v, lum }
 * images: [{ id, K, R, prior (log, or null), group }]
 * Returns { byId: Map id -> { x, group }, beta: Float64Array(groups*NPHI), groups, stats }
 */
export function solveRadiometry(tracks, images, { huber = 0.08, priorW = 8, priorWNoExif = 1, ridge = 200, iterations = 4, maxRows = Infinity, trace = null } = {}) {
  const idx = new Map(images.map((im, i) => [im.id, i]));
  const n = images.length;
  const groups = Math.max(1, ...images.map((im) => (im.group || 0) + 1));
  const nb = groups * NPHI, N = n + nb;
  // observation differences between consecutive observations of each track. Typed arrays: a big
  // flight has millions of observations. Features are stored once per observation (F, NPHI each);
  // row k joins observations RA[k] (previous) and RB[k] of photos A[k] and B[k].
  // maxRows: use every k-th tie point to stay under it (off by default: fewer comparisons shift the
  // view terms by several per cent on a big flight)
  const obs = tracks.start[tracks.n] || 0;
  const stride = Math.max(1, Math.ceil((obs - tracks.n) / maxRows));
  let cap = 0;
  for (let t = 0; t < tracks.n; t += stride) cap += tracks.start[t + 1] - tracks.start[t];
  const F = new Float64Array(cap * NPHI);
  let nf = 0, m = 0;
  const A = new Int32Array(cap), B = new Int32Array(cap), RA = new Int32Array(cap), RB = new Int32Array(cap), Y = new Float64Array(cap);
  const f = new Float64Array(NPHI);
  for (let t = 0; t < tracks.n; t += stride) {
    const s = tracks.start[t], e = tracks.start[t + 1];
    let prev = -1, pf = -1;
    for (let o = s; o < e; o++) {
      const L = tracks.lum[o];
      if (!idx.has(tracks.cam[o]) || !(L > 12 && L < 243)) continue;
      const im = images[idx.get(tracks.cam[o])];
      const d = pixelRay(im.K, im.R, tracks.u[o], tracks.v[o]);
      F.set(phi(im.K, d[0], d[1], d[2], tracks.u[o], tracks.v[o], f), nf * NPHI);
      const ff = nf++;
      if (prev >= 0 && tracks.cam[prev] !== tracks.cam[o]) {
        A[m] = idx.get(tracks.cam[prev]); B[m] = idx.get(tracks.cam[o]); Y[m] = Math.log(tracks.lum[prev] / L);
        // row: x_a - x_b + beta_ga . f_prev - beta_gb . f_o
        RA[m] = pf * NPHI; RB[m] = ff * NPHI; m++;
      }
      prev = o; pf = ff;
    }
  }
  trace?.(`brightness: ${m.toLocaleString()} comparisons${stride > 1 ? ` (every ${stride} tie points)` : ''}`);
  const GA = new Int32Array(m), GB = new Int32Array(m);
  for (let k = 0; k < m; k++) { GA[k] = (images[A[k]].group || 0) * NPHI; GB[k] = (images[B[k]].group || 0) * NPHI; }
  const prior = new Float64Array(n), pw = new Float64Array(n);
  let pm = 0, pc = 0;
  for (let i = 0; i < n; i++) if (images[i].prior != null) { pm += images[i].prior; pc++; }
  pm = pc ? pm / pc : 0;
  for (let i = 0; i < n; i++) {
    const p = images[i].prior;
    prior[i] = p != null ? p - pm : 0; pw[i] = p != null ? priorW : priorWNoExif;
  }
  const w = new Float64Array(m).fill(1);
  const x = new Float64Array(N);
  for (let i = 0; i < n; i++) x[i] = prior[i];
  const rowDot = (k, v) => {
    const ga = n + GA[k], fa = RA[k], gb = n + GB[k], fb = RB[k];
    let s = v[A[k]] - v[B[k]];
    for (let q = 0; q < NPHI; q++) s += v[ga + q] * F[fa + q] - v[gb + q] * F[fb + q];
    return s;
  };
  const rowAdd = (k, c, out) => {
    const ga = n + GA[k], fa = RA[k], gb = n + GB[k], fb = RB[k];
    out[A[k]] += c; out[B[k]] -= c;
    for (let q = 0; q < NPHI; q++) { out[ga + q] += c * F[fa + q]; out[gb + q] -= c * F[fb + q]; }
  };
  const applyA = (v, out) => {
    out.fill(0);
    for (let k = 0; k < m; k++) rowAdd(k, w[k] * rowDot(k, v), out);
    for (let i = 0; i < n; i++) out[i] += pw[i] * v[i];
    for (let j = n; j < N; j++) out[j] += ridge * v[j];
  };
  let rms = 0;
  for (let it = 0; it < iterations; it++) {
    // rhs and Jacobi preconditioner
    const b = new Float64Array(N), M = new Float64Array(N);
    const e = new Float64Array(N); e.fill(0);
    for (let k = 0; k < m; k++) {
      rowAdd(k, w[k] * Y[k], b);
      const ga = GA[k], fa = RA[k], gb = GB[k], fb = RB[k];
      M[A[k]] += w[k]; M[B[k]] += w[k];
      for (let q = 0; q < NPHI; q++) { M[n + ga + q] += w[k] * F[fa + q] * F[fa + q]; M[n + gb + q] += w[k] * F[fb + q] * F[fb + q]; }
    }
    for (let i = 0; i < n; i++) { b[i] += pw[i] * prior[i]; M[i] += pw[i]; }
    for (let j = n; j < N; j++) M[j] += ridge;
    // PCG from current x
    const r = new Float64Array(N), Ap = new Float64Array(N);
    applyA(x, Ap);
    for (let j = 0; j < N; j++) r[j] = b[j] - Ap[j];
    const z = r.map((v, j) => v / M[j]), p = z.slice();
    let rz = dot(r, z);
    const b2 = dot(b, b) || 1;
    for (let cg = 0; cg < 400 && dot(r, r) > 1e-16 * b2; cg++) {
      applyA(p, Ap);
      const al = rz / (dot(p, Ap) || 1e-300);
      for (let j = 0; j < N; j++) { x[j] += al * p[j]; r[j] -= al * Ap[j]; }
      for (let j = 0; j < N; j++) z[j] = r[j] / M[j];
      const rz2 = dot(r, z);
      const be = rz2 / rz; rz = rz2;
      for (let j = 0; j < N; j++) p[j] = z[j] + be * p[j];
    }
    // Huber reweighting
    let ss = 0;
    for (let k = 0; k < m; k++) {
      const res = Math.abs(rowDot(k, x) - Y[k]);
      ss += res * res;
      w[k] = res <= huber ? 1 : huber / res;
    }
    rms = Math.sqrt(ss / (m || 1));
  }
  // centre: average correction over all photos and a grid of image positions is zero
  let c = 0, cn = 0;
  for (let i = 0; i < n; i++) {
    const im = images[i], g = (im.group || 0) * NPHI;
    for (let gy = 0; gy < 5; gy++) for (let gx = 0; gx < 7; gx++) {
      const u = ((gx + 0.5) / 7) * im.K.w, v = ((gy + 0.5) / 5) * im.K.h;
      const d = pixelRay(im.K, im.R, u, v);
      phi(im.K, d[0], d[1], d[2], u, v, f);
      let s = x[i];
      for (let q = 0; q < NPHI; q++) s += x[n + g + q] * f[q];
      c += s; cn++;
    }
  }
  c /= cn || 1;
  const byId = new Map();
  images.forEach((im, i) => byId.set(im.id, { x: Math.max(-1, Math.min(1, x[i] - c)), group: im.group || 0 }));
  return { byId, beta: Float64Array.from(x.subarray(n)), groups, stats: { observations: m, rms } };
}

/** Correction factor to multiply a photo's pixel by (ground point E,N,Z seen at full-res u,v). */
export function correction(rad, beta, K, C, E, N, Z, u, v, f) {
  if (!rad) return 1;
  phi(K, E - C[0], N - C[1], Z - C[2], u, v, f);
  let s = rad.x;
  const g = rad.group * NPHI;
  for (let q = 0; q < NPHI; q++) s += beta[g + q] * f[q];
  return Math.exp(-s);
}

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
