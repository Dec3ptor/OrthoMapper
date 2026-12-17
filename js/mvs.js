// Full 3D, step 1: a depth map for each photo (multi-view stereo), and their fusion into a 3D point
// cloud. Unlike the dense surface (dense.js), which keeps one height per spot of ground, this sees
// walls, the sides of vehicles and what is under a tree's crown, when photos see them: angled photos,
// an orbit, or the edges of straight-down ones.
//
// Each photo (the reference) is compared with a few neighbours that see the same things from a
// slightly different place (planViews). For each of its pixels the search tries a series of depths:
// the pixel's patch, carried to that depth, is projected into each neighbour, and the normalised
// cross-correlation (NCC) of the patches says how well they agree there; the depth's score is the
// mean of the best few neighbours (one that doesn't see the spot shouldn't spoil it). Coarse to
// fine: at half size every depth in the photo's range is tried, on two families of surfaces (facing
// the camera, and level, which suits ground seen at a slant); at full size a few steps around the
// coarse answer, each patch following the surface found. Depths that don't stand out, or have
// little texture, are dropped. fuseMaps then keeps the points that other photos' depth maps agree
// with, one point per spot.
//
// Patches are compared with box filters: per depth and neighbour, the neighbour's picture is warped
// onto the reference by that depth, and window sums give every pixel's NCC at once.
import { undistortPixel, scaleIntrinsics } from './camera.js';
import { pushPullFill } from './surface.js';

export const HALF = 3; // patch: (2·HALF + 1)² pixels
export const TOPK = 3; // score: mean NCC of the best this many neighbours

/**
 * Neighbours and search ranges for each photo, from the tie points. cams: [{ K, R, C }] (full-size
 * intrinsics); xyz: tie points (n). A pair scores by the points both see, weighted by the angle
 * between the two views of the point (best between about 5° and 25°: too small measures depth
 * poorly, too big and the patches no longer look alike) and how alike their distances are.
 * Returns per photo { nb: [indices, best first], dmin, dmax (depth range), dmed (median depth),
 * zlo, zhi (height range), n (points seen) }.
 */
export function planViews(cams, xyz, n, { maxN = 5, minAngle = 5, maxAngle = 40 } = {}) {
  const m = cams.length;
  const seen = Array.from({ length: m }, () => []), depth = Array.from({ length: m }, () => []);
  for (let c = 0; c < m; c++) {
    const { K, R, C } = cams[c];
    for (let i = 0; i < n; i++) {
      const dx = xyz[3 * i] - C[0], dy = xyz[3 * i + 1] - C[1], dz = xyz[3 * i + 2] - C[2];
      const z = R[6] * dx + R[7] * dy + R[8] * dz;
      if (z <= 0.1) continue;
      const u = K.f * (R[0] * dx + R[1] * dy + R[2] * dz) / z + K.cx, v = K.f * (R[3] * dx + R[4] * dy + R[5] * dz) / z + K.cy;
      if (u < 0 || v < 0 || u > K.w - 1 || v > K.h - 1) continue;
      seen[c].push(i); depth[c].push(z);
    }
  }
  // which photos see each point
  const by = Array.from({ length: n }, () => []);
  for (let c = 0; c < m; c++) for (const i of seen[c]) by[i].push(c);
  const score = new Float64Array(m * m), a0 = (minAngle * Math.PI) / 180, a1 = (25 * Math.PI) / 180, a2 = (maxAngle * Math.PI) / 180;
  for (let i = 0; i < n; i++) {
    const L = by[i];
    if (L.length < 2) continue;
    const X = xyz[3 * i], Y = xyz[3 * i + 1], Z = xyz[3 * i + 2];
    for (let p = 0; p < L.length; p++) for (let q = p + 1; q < L.length; q++) {
      const A = cams[L[p]].C, B = cams[L[q]].C;
      const ax = A[0] - X, ay = A[1] - Y, az = A[2] - Z, bx = B[0] - X, by_ = B[1] - Y, bz = B[2] - Z;
      const ra = Math.hypot(ax, ay, az), rb = Math.hypot(bx, by_, bz);
      const t = Math.acos(Math.max(-1, Math.min(1, (ax * bx + ay * by_ + az * bz) / (ra * rb))));
      let w = t < a0 ? (t / a0) ** 2 : t <= a1 ? 1 : t >= a2 ? 0 : 1 - (t - a1) / (a2 - a1);
      w *= Math.min(ra, rb) / Math.max(ra, rb);
      score[L[p] * m + L[q]] += w; score[L[q] * m + L[p]] += w;
    }
  }
  return cams.map((_, c) => {
    const cand = [];
    for (let j = 0; j < m; j++) if (j !== c && score[c * m + j] > 0) cand.push([j, score[c * m + j]]);
    cand.sort((a, b) => b[1] - a[1]);
    const top = cand.length ? cand[0][1] : 0;
    const nb = cand.filter(([, s]) => s >= Math.max(8, 0.08 * top)).slice(0, maxN).map(([j]) => j);
    const d = depth[c].slice().sort((a, b) => a - b), zs = seen[c].map((i) => xyz[3 * i + 2]).sort((a, b) => a - b);
    const q = (A, f) => A[Math.min(A.length - 1, Math.max(0, Math.round(f * (A.length - 1))))];
    if (d.length < 10) return { nb, dmin: 0, dmax: 0, dmed: 0, zlo: 0, zhi: 0, n: d.length };
    const dmin = Math.max(0.3, q(d, 0.01) * 0.8), dmax = q(d, 0.99) * 1.25;
    const zm = 0.05 * dmax + 1;
    return { nb, dmin, dmax, dmed: q(d, 0.5), zlo: q(zs, 0.01) - zm, zhi: q(zs, 0.99) + zm, n: d.length };
  });
}

/** Half-size copy (2×2 mean; pixel centres as scaleIntrinsics). */
export function half(img, w, h) {
  const W = w >> 1, H = h >> 1, out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = 2 * y * w + 2 * x;
    out[y * W + x] = (img[k] + img[k + 1] + img[k + w] + img[k + w + 1]) * 0.25;
  }
  return out;
}

/** World direction of each pixel's ray, scaled so that its depth along the optical axis is 1. */
export function pixelRays(K, R, w, h) {
  const rx = new Float32Array(w * h), ry = new Float32Array(w * h), rz = new Float32Array(w * h);
  // undistort on a coarse grid and interpolate (the lens model is smooth)
  const S = 8, gw = Math.ceil((w - 1) / S) + 1, gh = Math.ceil((h - 1) / S) + 1;
  const gx = new Float64Array(gw * gh), gy = new Float64Array(gw * gh);
  for (let j = 0; j < gh; j++) for (let i = 0; i < gw; i++) { const p = undistortPixel(K, Math.min(w - 1, i * S), Math.min(h - 1, j * S)); gx[j * gw + i] = p[0]; gy[j * gw + i] = p[1]; }
  for (let y = 0; y < h; y++) {
    const fy = y / S, j = Math.min(gh - 2, Math.floor(fy)), ty = Math.min(1, fy - j);
    for (let x = 0; x < w; x++) {
      const fx = x / S, i = Math.min(gw - 2, Math.floor(fx)), tx = Math.min(1, fx - i), k = j * gw + i;
      const nx = (gx[k] * (1 - tx) + gx[k + 1] * tx) * (1 - ty) + (gx[k + gw] * (1 - tx) + gx[k + gw + 1] * tx) * ty;
      const ny = (gy[k] * (1 - tx) + gy[k + 1] * tx) * (1 - ty) + (gy[k + gw] * (1 - tx) + gy[k + gw + 1] * tx) * ty;
      const p = y * w + x;
      rx[p] = R[0] * nx + R[3] * ny + R[6]; ry[p] = R[1] * nx + R[4] * ny + R[7]; rz[p] = R[2] * nx + R[5] * ny + R[8];
    }
  }
  return { rx, ry, rz };
}

/** Window sums of a, by separable running sums (edges clamped to the image). */
function boxSum(src, w, h, r, tmp, out) {
  // along rows: a running sum, with the clamped ends kept out of the middle stretch
  const x1 = w - r - 1;
  for (let y = 0; y < h; y++) {
    const row = y * w, last = row + w - 1;
    let s = 0;
    for (let x = -r; x <= r; x++) s += src[row + Math.min(w - 1, Math.max(0, x))];
    let x = 0;
    for (; x <= r && x < w; x++) { tmp[row + x] = s; s += src[Math.min(last, row + x + r + 1)] - src[row]; }
    for (; x < x1; x++) { tmp[row + x] = s; s += src[row + x + r + 1] - src[row + x - r]; }
    for (; x < w; x++) { tmp[row + x] = s; s += src[last] - src[row + Math.max(0, x - r)]; }
  }
  // down columns, a row at a time (in order in memory), the running sums in double precision
  const acc = boxSum.acc && boxSum.acc.length >= w ? boxSum.acc : (boxSum.acc = new Float64Array(w));
  acc.fill(0, 0, w);
  for (let y = -r; y <= r; y++) { const o = Math.min(h - 1, Math.max(0, y)) * w; for (let x = 0; x < w; x++) acc[x] += tmp[o + x]; }
  for (let x = 0; x < w; x++) out[x] = acc[x];
  for (let y = 1; y < h; y++) {
    const a = Math.min(h - 1, y + r) * w, b = Math.max(0, y - r - 1) * w, o = y * w;
    for (let x = 0; x < w; x++) out[o + x] = acc[x] += tmp[a + x] - tmp[b + x];
  }
  return out;
}

/**
 * One level of the search: for each hypothesis (hyp(k, p) → depth of pixel p, or 0 when it has
 * none), the NCC of each neighbour's warped picture against the reference, aggregated over
 * neighbours; per pixel the best hypothesis, its score, its neighbours' scores (for the sub-step
 * fit) and the best score away from it (uniqueness). L: { I (reference), w, h, rays, nbs: [{ img,
 * w, h, K, R, C }], C }.
 */
function sweep(L, nh, hyp, onStep) {
  const { I, w, h, rays: { rx, ry, rz }, nbs } = L, N = w * h, r = HALF, np = (2 * r + 1) ** 2;
  const C = L.C, nn = nbs.length, kc = Math.min(TOPK, nn);
  // the reference's window statistics
  const tmp = new Float32Array(N), sI = boxSum(I, w, h, r, tmp, new Float32Array(N));
  const I2 = new Float32Array(N);
  for (let p = 0; p < N; p++) I2[p] = I[p] * I[p];
  const sI2 = boxSum(I2, w, h, r, tmp, new Float32Array(N));
  const mI = new Float32Array(N), dI = new Float32Array(N); // mean and 1 / (n·σ) (0: no texture)
  for (let p = 0; p < N; p++) {
    const m = sI[p] / np, v = sI2[p] / np - m * m;
    mI[p] = m; dI[p] = v > 4 ? 1 / (np * Math.sqrt(v)) : 0;
  }
  const W = new Float32Array(N), V = new Float32Array(N), W2 = I2, IW = new Float32Array(N);
  const sW = sI, sW2 = sI2, sIW = new Float32Array(N), sV = new Float32Array(N);
  const t1 = new Float32Array(N), t2 = new Float32Array(N), t3 = new Float32Array(N);
  const best = new Float32Array(N).fill(-1), bk = new Int32Array(N).fill(-1), sPrev = new Float32Array(N), sNext = new Float32Array(N), last = new Float32Array(N).fill(-1);
  const far = new Float32Array(N).fill(-1);
  const D = new Float32Array(N);
  for (let k = 0; k < nh; k++) {
    hyp(k, D);
    t1.fill(0); t2.fill(0); t3.fill(0);
    for (const B of nbs) {
      const { K, R: Rb, img, w: bw, h: bh } = B;
      const ax = Rb[0] * (C[0] - B.C[0]) + Rb[1] * (C[1] - B.C[1]) + Rb[2] * (C[2] - B.C[2]);
      const ay = Rb[3] * (C[0] - B.C[0]) + Rb[4] * (C[1] - B.C[1]) + Rb[5] * (C[2] - B.C[2]);
      const az = Rb[6] * (C[0] - B.C[0]) + Rb[7] * (C[1] - B.C[1]) + Rb[8] * (C[2] - B.C[2]);
      const { f, cx, cy, k1, k2, k3, p1, p2 } = K, r2max = B.r2;
      // warp the neighbour onto the reference at these depths
      for (let p = 0; p < N; p++) {
        const d = D[p];
        W[p] = 0; V[p] = 0;
        if (!(d > 0)) continue;
        const X = rx[p], Y = ry[p], Z = rz[p];
        const zc = az + d * (Rb[6] * X + Rb[7] * Y + Rb[8] * Z);
        if (zc <= 1e-3) continue;
        const x = (ax + d * (Rb[0] * X + Rb[1] * Y + Rb[2] * Z)) / zc, y = (ay + d * (Rb[3] * X + Rb[4] * Y + Rb[5] * Z)) / zc;
        const q2 = x * x + y * y;
        if (q2 > r2max) continue;
        const rad = 1 + q2 * (k1 + q2 * (k2 + q2 * k3));
        const u = f * (x * rad + 2 * p1 * x * y + p2 * (q2 + 2 * x * x)) + cx, v = f * (y * rad + p1 * (q2 + 2 * y * y) + 2 * p2 * x * y) + cy;
        if (!(u >= 0 && v >= 0 && u < bw - 1 && v < bh - 1)) continue;
        const ix = u | 0, iy = v | 0, fx = u - ix, fy = v - iy, q = iy * bw + ix;
        W[p] = (img[q] * (1 - fx) + img[q + 1] * fx) * (1 - fy) + (img[q + bw] * (1 - fx) + img[q + bw + 1] * fx) * fy;
        V[p] = 1;
      }
      for (let p = 0; p < N; p++) { const x = W[p]; W2[p] = x * x; IW[p] = I[p] * x; }
      boxSum(W, w, h, r, tmp, sW); boxSum(W2, w, h, r, tmp, sW2); boxSum(IW, w, h, r, tmp, sIW); boxSum(V, w, h, r, tmp, sV);
      for (let p = 0; p < N; p++) {
        if (sV[p] < np - 0.5 || dI[p] === 0) continue;
        const m = sW[p] / np, v = sW2[p] / np - m * m;
        if (v <= 1) continue;
        const c = ((sIW[p] - np * mI[p] * m) * dI[p]) / Math.sqrt(v);
        if (c > t1[p]) { t3[p] = t2[p]; t2[p] = t1[p]; t1[p] = c; } else if (c > t2[p]) { t3[p] = t2[p]; t2[p] = c; } else if (c > t3[p]) t3[p] = c;
      }
    }
    // this hypothesis' score; keep the best, its neighbours, and the best of the rest
    for (let p = 0; p < N; p++) {
      const s = D[p] > 0 ? (t1[p] + (kc > 1 ? t2[p] : 0) + (kc > 2 ? t3[p] : 0)) / kc : -1;
      if (s > best[p]) {
        if (bk[p] >= 0 && k - bk[p] > 2 && best[p] > far[p]) far[p] = best[p];
        best[p] = s; bk[p] = k; sPrev[p] = last[p]; sNext[p] = -1;
      } else {
        if (bk[p] === k - 1) sNext[p] = s;
        if (k - bk[p] > 2 && s > far[p]) far[p] = s;
      }
      last[p] = s;
    }
    onStep?.(k + 1, nh);
  }
  return { best, bk, sPrev, sNext, far };
}

/**
 * The depths a sweep tries, as data (the GPU's sweep reads the same): mode 0 one inverse depth for
 * the whole picture (a + k·b), 1 a level plane at height a + k·b (where the ray goes down to it within
 * the depth range), 2 inverse depths stepping around a given one per pixel (base + (k − kf)·fs).
 */
function hypFn(L, H) {
  const N = L.w * L.h, rz = L.rays.rz;
  if (H.mode === 0) return (k, D) => D.fill(1 / (H.a + k * H.b));
  if (H.mode === 1) return (k, D) => {
    const z = H.a + k * H.b;
    for (let p = 0; p < N; p++) { const t = (z - H.cz) / rz[p]; D[p] = rz[p] < -1e-6 && t > H.dmin && t < H.dmax * 1.5 ? t : 0; }
  };
  return (k, D) => { for (let p = 0; p < N; p++) { const v = H.base[p] + (k - H.kf) * H.fs; D[p] = v > 0 ? 1 / v : 0; } };
}

/** Parabola through three scores: the peak's offset (−0.5…0.5) from the middle. */
const peak = (a, b, c) => { const d = a - 2 * b + c; return a > -1 && c > -1 && d < 0 ? Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / d)) : 0; };

/**
 * Depth map of a photo. job: { ref: { K, R, C, img (grey, Float32 or Uint8), w, h }, nbs: [same],
 * dmin, dmax, zlo, zhi (from planViews), minScore, unique }; the intrinsics are the pictures' own
 * (scaled to their size). gpuSweep: the GPU's sweep (gpumvs.js), tried first; on an error the rest is
 * done on the CPU. Returns { depth (Float32, depth along the optical axis; 0 = none), score, w, h,
 * gpu (whether the GPU did it all), gpuError }.
 */
export async function depthMap(job, onProgress, gpuSweep = null) {
  const { ref, nbs, dmin, dmax } = job, minScore = job.minScore ?? 0.45, unique = job.unique ?? 0.04;
  const f32 = (a) => (a instanceof Float32Array ? a : Float32Array.from(a));
  // the two levels: half size and full size
  const lv = (s) => {
    const mk = (v) => {
      let img = f32(v.img), w = v.w, h = v.h;
      if (s < 1) { img = half(img, w, h); w >>= 1; h >>= 1; }
      const K = s < 1 ? { ...scaleIntrinsics(v.K, 0.5), w, h } : v.K;
      return { img, w, h, K, R: v.R, C: v.C, r2: validR2(K) };
    };
    const R0 = mk(ref);
    return { I: R0.img, w: R0.w, h: R0.h, K: R0.K, R: ref.R, C: ref.C, rays: pixelRays(R0.K, ref.R, R0.w, R0.h), nbs: nbs.map(mk) };
  };
  const coarse = lv(0.5), fine = lv(1);
  // coarse: inverse depths, as many as move the picture about a pixel in the farthest neighbour
  const span = (L) => {
    let m = 0;
    const cxp = L.w / 2, cyp = L.h / 2, p = (cyp | 0) * L.w + (cxp | 0);
    for (const B of L.nbs) {
      const pr = (d) => {
        const X = L.C[0] + d * L.rays.rx[p] - B.C[0], Y = L.C[1] + d * L.rays.ry[p] - B.C[1], Z = L.C[2] + d * L.rays.rz[p] - B.C[2];
        const z = B.R[6] * X + B.R[7] * Y + B.R[8] * Z;
        return z > 0 ? [B.K.f * (B.R[0] * X + B.R[1] * Y + B.R[2] * Z) / z, B.K.f * (B.R[3] * X + B.R[4] * Y + B.R[5] * Z) / z] : null;
      };
      const a = pr(dmin), b = pr(dmax);
      if (a && b) m = Math.max(m, Math.hypot(a[0] - b[0], a[1] - b[1]));
    }
    return m;
  };
  const nd = Math.max(24, Math.min(job.maxDepths ?? 128, Math.ceil(span(coarse))));
  const i0 = 1 / dmax, i1 = 1 / dmin, di = (i1 - i0) / (nd - 1);
  const nz = job.zlo < job.zhi ? Math.max(16, Math.min(job.maxDepths ?? 128, nd)) : 0, dzs = nz ? (job.zhi - job.zlo) / (nz - 1) : 0;
  const Nc = coarse.w * coarse.h, Cz = coarse.C[2], rzc = coarse.rays.rz;
  const total = nd + nz + 2 * 4 + 1;
  let done = 0, gpuError = null, gpu = !!gpuSweep && nbs.length > 0;
  const step = () => onProgress?.(Math.min(1, ++done / total));
  const run = async (L, nh, H) => {
    if (gpu) {
      const at = done;
      try { return await gpuSweep(L, nh, H, step); } catch (e) { gpu = false; gpuError = String(e.message || e); done = at; }
    }
    return sweep(L, nh, hypFn(L, H), step);
  };
  const A = await run(coarse, nd, { mode: 0, a: i0, b: di });
  const B = nz ? await run(coarse, nz, { mode: 1, a: job.zlo, b: dzs, cz: Cz, dmin, dmax }) : null;
  // the coarse answer: the better family per pixel, as an inverse depth
  const ic = new Float32Array(Nc).fill(NaN), okc = new Uint8Array(Nc);
  for (let p = 0; p < Nc; p++) {
    const useB = B && B.best[p] > A.best[p], S = useB ? B : A;
    if (S.bk[p] < 0 || S.best[p] < minScore * 0.8 || S.best[p] - S.far[p] < unique) continue;
    const o = peak(S.sPrev[p], S.best[p], S.sNext[p]);
    if (useB) { const z = job.zlo + (S.bk[p] + o) * dzs, t = (z - Cz) / rzc[p]; if (t > 0) ic[p] = 1 / t; } else ic[p] = i0 + (S.bk[p] + o) * di;
    okc[p] = ic[p] === ic[p] ? 1 : 0;
  }
  const icf = pushPullFill(ic, coarse.w, coarse.h);
  // fine: a few steps around the coarse answer (upsampled), each patch following that surface
  const Nf = fine.w * fine.h, iu = new Float32Array(Nf), oku = new Uint8Array(Nf);
  for (let y = 0; y < fine.h; y++) for (let x = 0; x < fine.w; x++) {
    const fx = Math.min(coarse.w - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), fy = Math.min(coarse.h - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
    const X = Math.min(coarse.w - 2, Math.floor(fx)), Y = Math.min(coarse.h - 2, Math.floor(fy)), tx = fx - X, ty = fy - Y, q = Y * coarse.w + X;
    iu[y * fine.w + x] = (icf[q] * (1 - tx) + icf[q + 1] * tx) * (1 - ty) + (icf[q + coarse.w] * (1 - tx) + icf[q + coarse.w + 1] * tx) * ty;
    oku[y * fine.w + x] = okc[Math.round(fy) * coarse.w + Math.round(fx)];
  }
  const KF = 4, fs = di / 2;
  const F = await run(fine, 2 * KF + 1, { mode: 2, base: iu, kf: KF, fs });
  const depth = new Float32Array(Nf), score = new Float32Array(Nf);
  for (let p = 0; p < Nf; p++) {
    const k = F.bk[p];
    if (!oku[p] || k <= 0 || k >= 2 * KF || F.best[p] < minScore) continue;
    const v = iu[p] + (k - KF + peak(F.sPrev[p], F.best[p], F.sNext[p])) * fs;
    if (v > 0) { depth[p] = 1 / v; score[p] = F.best[p]; }
  }
  despeckle(depth, fine.w, fine.h, Math.max(20, Math.round(Nf / 4000)));
  onProgress?.(1);
  return { depth, score, w: fine.w, h: fine.h, gpu, gpuError };
}

/** validR2 of camera.js without importing the whole projection (same formula). */
function validR2(K) {
  const cx = Math.max(K.cx, K.w - K.cx), cy = Math.max(K.cy, K.h - K.cy);
  return ((cx * cx + cy * cy) / (K.f * K.f)) * 1.3;
}

/** Remove small islands of depths (pieces of fewer than minSize pixels that join nothing). */
export function despeckle(depth, w, h, minSize, tol = 0.02) {
  const lab = new Int32Array(w * h).fill(-1), stack = new Int32Array(w * h), members = [];
  let nl = 0;
  for (let s = 0; s < w * h; s++) {
    if (!(depth[s] > 0) || lab[s] >= 0) continue;
    let top = 0; stack[top++] = s; lab[s] = nl; members.length = 0;
    while (top) {
      const p = stack[--top]; members.push(p);
      const x = p % w, y = (p - x) / w, d = depth[p];
      const tryq = (q) => { if (lab[q] < 0 && depth[q] > 0 && Math.abs(depth[q] - d) < tol * d) { lab[q] = nl; stack[top++] = q; } };
      if (x > 0) tryq(p - 1); if (x < w - 1) tryq(p + 1); if (y > 0) tryq(p - w); if (y < h - 1) tryq(p + w);
    }
    if (members.length < minSize) for (const p of members) depth[p] = 0;
    nl++;
  }
}

/**
 * Fusing depth maps into one point cloud, map by map as they are made. A map's depths in turn (those
 * not yet used): the point is looked up in its neighbours' maps (both ways: the maps it chose and
 * those that chose it), and kept when at least minViews of them have a depth within tol (relative)
 * of it there; the agreeing pixels are averaged into it and marked used, so that the spot isn't
 * added again. A map can be fused once it and all its neighbours are in (ready), and dropped once
 * it and every map that needs it are fused (unneeded). inside(x, y, z) can limit where points are
 * kept; a map's maxDepth, how far from its photo.
 * Maps: { K (at the map's size), R, C, w, h, depth, rgb (3 per pixel, optional), maxDepth }.
 */
export class Fusion {
  constructor(nb, { minViews = 2, tol = 0.01, inside = null } = {}) {
    const m = nb.length;
    this.nbs = nb.map((L) => new Set(L));
    nb.forEach((L, i) => { for (const j of L) this.nbs[j]?.add(i); });
    this.maps = new Array(m).fill(null); this.used = new Array(m).fill(null); this.rays = new Array(m).fill(null);
    this.fused = new Uint8Array(m); this.dropped = new Uint8Array(m);
    Object.assign(this, { minViews, tol, inside, cap: 1 << 16, n: 0, foot: [] });
    this.xyz = new Float32Array(3 * this.cap); this.rgb = new Uint8Array(3 * this.cap); this.nrm = new Int8Array(3 * this.cap); this.views = new Uint8Array(this.cap);
    this.size = new Float32Array(this.cap);
  }
  add(i, M) { this.maps[i] = M; this.used[i] = new Uint8Array(M.w * M.h); this.rays[i] = pixelRays(M.K, M.R, M.w, M.h); }
  /** Maps that are in and whose neighbours are all in, not yet fused. */
  ready() { const out = []; for (let i = 0; i < this.maps.length; i++) if (this.maps[i] && !this.fused[i] && [...this.nbs[i]].every((j) => this.maps[j] || this.dropped[j])) out.push(i); return out; }
  /** Drop maps nothing needs any more (returns how many). */
  release() {
    let k = 0;
    for (let j = 0; j < this.maps.length; j++) {
      if (!this.maps[j] || !this.fused[j] || [...this.nbs[j]].some((i) => !this.fused[i])) continue;
      this.maps[j] = this.used[j] = this.rays[j] = null; this.dropped[j] = 1; k++;
    }
    return k;
  }
  grow() {
    this.cap *= 2;
    const a = new Float32Array(3 * this.cap); a.set(this.xyz); this.xyz = a;
    const b = new Uint8Array(3 * this.cap); b.set(this.rgb); this.rgb = b;
    const c = new Int8Array(3 * this.cap); c.set(this.nrm); this.nrm = c;
    const d = new Uint8Array(this.cap); d.set(this.views); this.views = d;
    const e = new Float32Array(this.cap); e.set(this.size); this.size = e;
  }
  /** Fuse map i (its neighbours' maps must be in, or dropped). */
  fuse(i) {
    const { maps, used, rays, tol, minViews, inside } = this, M = maps[i], Ri = rays[i], U = used[i];
    const list = [...this.nbs[i]].filter((j) => maps[j]);
    const hit = [], P = new Float64Array(3), Q = new Float64Array(3), N3 = new Float64Array(3);
    const A = new Float64Array(3), B = new Float64Array(3), Cc = new Float64Array(3), Dd = new Float64Array(3);
    const point = (O, R, p, out) => { const d = O.depth[p]; out[0] = O.C[0] + d * R.rx[p]; out[1] = O.C[1] + d * R.ry[p]; out[2] = O.C[2] + d * R.rz[p]; };
    // a pixel's surface normal, from the depths around it, towards the camera
    const normal = (O, R, p, out) => {
      const w = O.w, x = p % w, y = (p - x) / w, s = 2;
      if (x < s || y < s || x >= w - s || y >= O.h - s) return false;
      const l = p - s, r = p + s, u = p - s * w, b = p + s * w, d = O.depth;
      if (!(d[l] > 0 && d[r] > 0 && d[u] > 0 && d[b] > 0)) return false;
      point(O, R, l, A); point(O, R, r, B); point(O, R, u, Cc); point(O, R, b, Dd);
      const ex = B[0] - A[0], ey = B[1] - A[1], ez = B[2] - A[2], fx = Dd[0] - Cc[0], fy = Dd[1] - Cc[1], fz = Dd[2] - Cc[2];
      let nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
      const L = Math.hypot(nx, ny, nz);
      if (!(L > 0)) return false;
      nx /= L; ny /= L; nz /= L;
      if (nx * R.rx[p] + ny * R.ry[p] + nz * R.rz[p] > 0) { nx = -nx; ny = -ny; nz = -nz; }
      out[0] = nx; out[1] = ny; out[2] = nz;
      return true;
    };
    const maxD = M.maxDepth ?? Infinity, fpx = 1 / M.K.f;
    for (let p = 0; p < M.w * M.h; p++) {
      if (!(M.depth[p] > 0) || U[p] || M.depth[p] > maxD) continue;
      point(M, Ri, p, P);
      if (inside && !inside(P[0], P[1], P[2])) continue;
      let sx = P[0], sy = P[1], sz = P[2], cr = 0, cg = 0, cb = 0, nc = 0, nx = 0, ny = 0, nz = 0;
      if (M.rgb) { cr = M.rgb[3 * p]; cg = M.rgb[3 * p + 1]; cb = M.rgb[3 * p + 2]; nc = 1; }
      if (normal(M, Ri, p, N3)) { nx = N3[0]; ny = N3[1]; nz = N3[2]; }
      hit.length = 0;
      let agree = 0;
      for (const j of list) {
        const O = maps[j], Rb = O.R, K = O.K;
        const dx = P[0] - O.C[0], dy = P[1] - O.C[1], dz = P[2] - O.C[2];
        const zc = Rb[6] * dx + Rb[7] * dy + Rb[8] * dz;
        if (zc <= 0) continue;
        const x = (Rb[0] * dx + Rb[1] * dy + Rb[2] * dz) / zc, y = (Rb[3] * dx + Rb[4] * dy + Rb[5] * dz) / zc, q2 = x * x + y * y;
        const rad = 1 + q2 * (K.k1 + q2 * (K.k2 + q2 * K.k3));
        const u = Math.round(K.f * (x * rad + 2 * K.p1 * x * y + K.p2 * (q2 + 2 * x * x)) + K.cx), v = Math.round(K.f * (y * rad + K.p1 * (q2 + 2 * y * y) + 2 * K.p2 * x * y) + K.cy);
        if (u < 0 || v < 0 || u >= O.w || v >= O.h) continue;
        const q = v * O.w + u, dj = O.depth[q];
        if (!(dj > 0) || Math.abs(dj - zc) > tol * zc) continue;
        agree++;
        if (used[j][q]) continue;
        hit.push(j, q);
        point(O, rays[j], q, Q);
        sx += Q[0]; sy += Q[1]; sz += Q[2];
        if (O.rgb) { cr += O.rgb[3 * q]; cg += O.rgb[3 * q + 1]; cb += O.rgb[3 * q + 2]; nc++; }
        if (normal(O, rays[j], q, N3)) { nx += N3[0]; ny += N3[1]; nz += N3[2]; }
      }
      if (agree < minViews) continue;
      for (let t = 0; t < hit.length; t += 2) used[hit[t]][hit[t + 1]] = 1;
      U[p] = 1;
      const m = 1 + hit.length / 2, n = this.n;
      if (n === this.cap) this.grow();
      const { xyz, rgb, nrm, views, size } = this;
      xyz[3 * n] = sx / m; xyz[3 * n + 1] = sy / m; xyz[3 * n + 2] = sz / m;
      if (nc) { rgb[3 * n] = Math.round(cr / nc); rgb[3 * n + 1] = Math.round(cg / nc); rgb[3 * n + 2] = Math.round(cb / nc); }
      let L = Math.hypot(nx, ny, nz);
      if (!(L > 0)) { nx = -Ri.rx[p]; ny = -Ri.ry[p]; nz = -Ri.rz[p]; L = Math.hypot(nx, ny, nz); }
      nrm[3 * n] = Math.round((127 * nx) / L); nrm[3 * n + 1] = Math.round((127 * ny) / L); nrm[3 * n + 2] = Math.round((127 * nz) / L);
      views[n] = Math.min(255, agree + 1);
      // the ground the pixel covers, the long way: wider where the photo looks across the surface
      // (an angled photo's far ground: its rows of points lie far apart, its points along a row close)
      const rl = Math.hypot(Ri.rx[p], Ri.ry[p], Ri.rz[p]), cos = Math.abs(nx * Ri.rx[p] + ny * Ri.ry[p] + nz * Ri.rz[p]) / (L * rl);
      size[n] = (M.depth[p] * rl * fpx) / Math.max(0.2, cos);
      // the spacing of the points (a pixel's size there), sampled
      if ((n & 63) === 0) this.foot.push(M.depth[p] * fpx);
      this.n++;
    }
    this.fused[i] = 1;
  }
  /**
   * The points: { xyz (Float32), rgb (Uint8), nrm (Int8, ×127, towards the cameras), views (Uint8),
   * size (Float32: the ground its pixel covers, the long way, m), n, spacing (median pixel size, m) }.
   */
  result() {
    const n = this.n, f = this.foot.slice().sort((a, b) => a - b);
    return { xyz: this.xyz.slice(0, 3 * n), rgb: this.rgb.slice(0, 3 * n), nrm: this.nrm.slice(0, 3 * n), views: this.views.slice(0, n), size: this.size.slice(0, n), n, spacing: f.length ? f[f.length >> 1] : 0 };
  }
}

/** All maps at once (see Fusion). maps: [{ ..., nb (neighbour indices) }]. */
export function fuseMaps(maps, opts = {}) {
  const F = new Fusion(maps.map((M) => M.nb), opts);
  maps.forEach((M, i) => F.add(i, M));
  for (let i = 0; i < maps.length; i++) { F.fuse(i); opts.onProgress?.((i + 1) / maps.length); }
  return F.result();
}
