// Sparse bundle adjustment: Levenberg–Marquardt with Schur complement on 3D points,
// Huber-robust reprojection errors, GPS / attitude / intrinsics priors, and either a dense
// Cholesky or block-Jacobi preconditioned CG solve of the reduced camera system.
import { projectJac, newJacOut, triangulate, project, KPARAMS } from './camera.js';
import { expSO3, logSO3, mat3Mul, mat3T, choleskySolve, spdInverse, orthonormalize } from './linalg.js';

const KIDX = Object.fromEntries(KPARAMS.map((k, i) => [k, i]));

// The per-observation working arrays (residuals, Jacobians, weights: 35 numbers per observation,
// hundreds of MB for a big flight) are kept between the adjustments of one alignment instead of
// being made new each time: Safari's JavaScript engine is slow to hand freed arrays back, and three
// adjustments' worth at once is more than a phone allows. releaseScratch() lets them go.
const scratch = new Map();
function work(name, n) {
  let a = scratch.get(name);
  if (!a || a.length < n) { scratch.delete(name); a = new Float64Array(n); scratch.set(name, a); }
  else a.fill(0, 0, n);
  return a.subarray(0, n);
}
/** Let go of the working arrays kept between adjustments (at the end of an alignment). */
export function releaseScratch() { scratch.clear(); }

function inv3(m, out) {
  const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!(Math.abs(det) > 1e-300)) return false;
  const id = 1 / det;
  out[0] = A * id; out[1] = -(b * i - c * h) * id; out[2] = (b * f - c * e) * id;
  out[3] = B * id; out[4] = (a * i - c * g) * id; out[5] = -(a * f - c * d) * id;
  out[6] = C * id; out[7] = -(a * h - b * g) * id; out[8] = (a * e - b * d) * id;
  return true;
}

/**
 * P = {
 *   cams: [{ R, C, k, priorC, sigC:[3], priorR, sigR:[3] (rad), fixed }],
 *   intr: [{ K, free: ['f','k1',...], prior: K0, sigma: { f: px, k1: .. } }],
 *   X: Float64Array(3M), obsCam, obsPt: Int32Array, obsU, obsV: Float64Array, ptStart: Int32Array(M+1)
 *   (observations sorted by point),
 *   ptPrior, ptW: Float64Array(3M), optional: a known position for some points (ground control) and
 *   its weight per axis (1/σ², 0 for free points)
 * }
 */
export function bundleAdjust(P, opts = {}) {
  const { iters = 30, huber = 2, onIter = null, minRelDecrease = 1e-6, shouldStop = null } = opts;
  const N = P.cams.length, NK = P.intr.length, M = P.ptStart.length - 1, O = P.obsCam.length;
  const kFree = P.intr.map((it) => it.free.map((name) => KIDX[name]));
  const G = kFree.map((f) => f.length);
  const NG = N + NK;
  const gSz = new Int32Array(NG);
  for (let g = 0; g < NG; g++) gSz[g] = g < N ? 6 : G[g - N];
  const gOff = new Int32Array(NG + 1);
  for (let g = 0; g < NG; g++) gOff[g + 1] = gOff[g] + gSz[g];
  const dim = gOff[NG];
  const KMAX = Math.max(1, ...G);
  const jo = newJacOut();
  const R2 = work('R2', O * 2), JC = work('JC', O * 12), JK = work('JK', O * 2 * KMAX), JP = work('JP', O * 6), WT = work('WT', O);
  const huber2 = huber * huber;
  const rho = (s) => (s <= huber2 ? s : 2 * huber * Math.sqrt(s) - huber2);
  const camK = Int32Array.from(P.cams, (c) => c.k);

  // ---------- fixed block structure ----------
  const slot = new Map();
  let dataLen = 0;
  const getSlot = (g1, g2) => {
    const key = g1 * NG + g2;
    let s = slot.get(key);
    if (s === undefined) { s = dataLen; slot.set(key, s); dataLen += gSz[g1] * gSz[g2]; }
    return s;
  };
  const diagSlot = new Int32Array(NG);
  for (let g = 0; g < NG; g++) diagSlot[g] = getSlot(g, g);
  const ckSlot = new Int32Array(N);
  for (let c = 0; c < N; c++) ckSlot[c] = G[camK[c]] ? getSlot(c, N + camK[c]) : -1;
  // per point: sorted groups, and slots for each group pair (x <= y)
  const pgStart = new Int32Array(M + 1), ppStart = new Int32Array(M + 1);
  const pgList = [], ppList = [];
  let maxGroups = 0;
  for (let p = 0; p < M; p++) {
    const gs = [];
    for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) { const c = P.obsCam[o]; gs.push(c); if (G[camK[c]]) gs.push(N + camK[c]); }
    const uniq = [...new Set(gs)].sort((a, b) => a - b);
    maxGroups = Math.max(maxGroups, uniq.length);
    for (const g of uniq) pgList.push(g);
    pgStart[p + 1] = pgList.length;
    for (let x = 0; x < uniq.length; x++) for (let y = x; y < uniq.length; y++) ppList.push(getSlot(uniq[x], uniq[y]));
    ppStart[p + 1] = ppList.length;
  }
  const pg = Int32Array.from(pgList), pp = Int32Array.from(ppList);
  const blocks = new Float64Array(dataLen);
  const blockList = [...slot].map(([key, off]) => [Math.floor(key / NG), key % NG, off]);
  const b = new Float64Array(dim);
  const Wbuf = new Float64Array(maxGroups * KMAX * 3 + maxGroups * 18), Ybuf = new Float64Array(maxGroups * Math.max(6, KMAX) * 3);
  const wOff = new Int32Array(maxGroups + 1);
  const Vp = new Float64Array(9), Vi = new Float64Array(M * 9), gp = new Float64Array(M * 3);
  // points with a known position (ground control points)
  const pW = P.ptW || null, pPrior = P.ptPrior || null;
  const priorPts = [];
  if (pW) for (let p = 0; p < M; p++) if (pW[3 * p] > 0 || pW[3 * p + 1] > 0 || pW[3 * p + 2] > 0) priorPts.push(p);

  function priorCost() {
    let c = 0;
    for (const cam of P.cams) {
      if (cam.priorC) for (let a = 0; a < 3; a++) c += ((cam.C[a] - cam.priorC[a]) / cam.sigC[a]) ** 2;
      if (cam.priorR) { const e = logSO3(mat3Mul(cam.R, mat3T(cam.priorR))); for (let a = 0; a < 3; a++) c += (e[a] / cam.sigR[a]) ** 2; }
    }
    P.intr.forEach((it, k) => {
      for (const q of kFree[k]) { const n = KPARAMS[q]; const s = it.sigma?.[n]; if (s) c += ((it.K[n] - it.prior[n]) / s) ** 2; }
    });
    for (const p of priorPts) for (let a = 0; a < 3; a++) c += pW[3 * p + a] * (P.X[3 * p + a] - pPrior[3 * p + a]) ** 2;
    return c;
  }
  const Xt = [0, 0, 0], PR = new Float64Array(3);
  // per-iteration copies, made once (a new copy every iteration is garbage Safari is slow to clear)
  const saveX = new Float64Array(P.X.length), dense = dim <= 1800 ? [new Float64Array(dim * dim), new Float64Array(dim * dim)] : null;
  function evalCost(fill) {
    let cost = 0, sse = 0, n = 0;
    for (let p = 0; p < M; p++) {
      Xt[0] = P.X[3 * p]; Xt[1] = P.X[3 * p + 1]; Xt[2] = P.X[3 * p + 2];
      for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) {
        const c = P.obsCam[o], cam = P.cams[c], it = P.intr[camK[c]];
        if (fill) {
          if (!projectJac(it.K, cam.R, cam.C, Xt, jo)) { WT[o] = 0; R2[2 * o] = R2[2 * o + 1] = 0; continue; }
          const rx = jo.u - P.obsU[o], ry = jo.v - P.obsV[o];
          R2[2 * o] = rx; R2[2 * o + 1] = ry;
          const s = rx * rx + ry * ry;
          WT[o] = s <= huber2 ? 1 : huber / Math.sqrt(s);
          const j = o * 12;
          JC[j] = jo.Jw[0]; JC[j + 1] = jo.Jw[1]; JC[j + 2] = jo.Jw[2]; JC[j + 3] = jo.JC[0]; JC[j + 4] = jo.JC[1]; JC[j + 5] = jo.JC[2];
          JC[j + 6] = jo.Jw[3]; JC[j + 7] = jo.Jw[4]; JC[j + 8] = jo.Jw[5]; JC[j + 9] = jo.JC[3]; JC[j + 10] = jo.JC[4]; JC[j + 11] = jo.JC[5];
          for (let a = 0; a < 6; a++) JP[o * 6 + a] = jo.JX[a];
          const kf = kFree[camK[c]];
          for (let q = 0; q < kf.length; q++) { JK[o * 2 * KMAX + q] = jo.JK[kf[q]]; JK[o * 2 * KMAX + KMAX + q] = jo.JK[8 + kf[q]]; }
          cost += rho(s); sse += s; n++;
        } else {
          const pr = project(it.K, cam.R, cam.C, Xt[0], Xt[1], Xt[2], Infinity, PR);
          if (!pr) continue;
          const s = (pr[0] - P.obsU[o]) ** 2 + (pr[1] - P.obsV[o]) ** 2;
          cost += rho(s); sse += s; n++;
        }
      }
    }
    return { cost: cost + priorCost(), rms: Math.sqrt(sse / Math.max(1, n)), n };
  }
  /** Fill Wbuf with W blocks (group size × 3) for point p, in pg order. Returns group count. */
  function pointW(p) {
    const g0 = pgStart[p], ng = pgStart[p + 1] - g0;
    let off = 0;
    for (let x = 0; x < ng; x++) { wOff[x] = off; off += gSz[pg[g0 + x]] * 3; }
    Wbuf.fill(0, 0, off);
    for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) {
      const w = WT[o]; if (!w) continue;
      const c = P.obsCam[o], j = o * 12, J = o * 6;
      // locate groups (small linear scan; groups sorted)
      let xc = 0; while (pg[g0 + xc] !== c) xc++;
      const Wc = wOff[xc];
      for (let a = 0; a < 6; a++) for (let d = 0; d < 3; d++) Wbuf[Wc + a * 3 + d] += w * (JC[j + a] * JP[J + d] + JC[j + 6 + a] * JP[J + 3 + d]);
      const k = camK[c], Gk = G[k];
      if (Gk) {
        let xk = 0; while (pg[g0 + xk] !== N + k) xk++;
        const Wk = wOff[xk], Jk0 = o * 2 * KMAX, Jk1 = Jk0 + KMAX;
        for (let q = 0; q < Gk; q++) for (let d = 0; d < 3; d++) Wbuf[Wk + q * 3 + d] += w * (JK[Jk0 + q] * JP[J + d] + JK[Jk1 + q] * JP[J + 3 + d]);
      }
    }
    return ng;
  }

  let lambda = opts.lambda ?? 1e-3;
  let cur = evalCost(true);
  const startRms = cur.rms;
  let it = 0;
  for (; it < iters; it++) {
    if (shouldStop && shouldStop()) break;
    blocks.fill(0); b.fill(0);
    for (let o = 0; o < O; o++) {
      const w = WT[o];
      if (!w) continue;
      const c = P.obsCam[o], k = camK[c], gk = N + k, Gk = G[k];
      const rx = R2[2 * o], ry = R2[2 * o + 1], j = o * 12;
      const D = diagSlot[c], bo = gOff[c];
      for (let a = 0; a < 6; a++) {
        const ua = JC[j + a], va = JC[j + 6 + a];
        b[bo + a] -= w * (ua * rx + va * ry);
        for (let d = a; d < 6; d++) blocks[D + a * 6 + d] += w * (ua * JC[j + d] + va * JC[j + 6 + d]);
      }
      if (Gk) {
        const Jk0 = o * 2 * KMAX, Jk1 = Jk0 + KMAX, Dk = diagSlot[gk], Ck = ckSlot[c], bk = gOff[gk];
        for (let q = 0; q < Gk; q++) {
          b[bk + q] -= w * (JK[Jk0 + q] * rx + JK[Jk1 + q] * ry);
          for (let r = q; r < Gk; r++) blocks[Dk + q * Gk + r] += w * (JK[Jk0 + q] * JK[Jk0 + r] + JK[Jk1 + q] * JK[Jk1 + r]);
          for (let a = 0; a < 6; a++) blocks[Ck + a * Gk + q] += w * (JC[j + a] * JK[Jk0 + q] + JC[j + 6 + a] * JK[Jk1 + q]);
        }
      }
    }
    for (let g = 0; g < NG; g++) {
      const s = gSz[g], D = diagSlot[g];
      for (let a = 0; a < s; a++) for (let d = 0; d < a; d++) blocks[D + a * s + d] = blocks[D + d * s + a];
    }
    for (let c = 0; c < N; c++) {
      const cam = P.cams[c], D = diagSlot[c], o = gOff[c];
      if (cam.priorC) for (let a = 0; a < 3; a++) { const s2 = 1 / cam.sigC[a] ** 2; blocks[D + (3 + a) * 6 + 3 + a] += s2; b[o + 3 + a] -= s2 * (cam.C[a] - cam.priorC[a]); }
      if (cam.priorR) { const e = logSO3(mat3Mul(cam.R, mat3T(cam.priorR))); for (let a = 0; a < 3; a++) { const s2 = 1 / cam.sigR[a] ** 2; blocks[D + a * 6 + a] += s2; b[o + a] -= s2 * e[a]; } }
      if (cam.fixed) for (let a = 0; a < 6; a++) blocks[D + a * 6 + a] += 1e12;
    }
    P.intr.forEach((itr, k) => {
      const g = N + k, Gk = G[k]; if (!Gk) return;
      const D = diagSlot[g], o = gOff[g];
      kFree[k].forEach((q, j) => { const n = KPARAMS[q]; const s = itr.sigma?.[n]; if (s) { blocks[D + j * Gk + j] += 1 / s ** 2; b[o + j] -= (itr.K[n] - itr.prior[n]) / s ** 2; } });
    });
    for (let g = 0; g < NG; g++) {
      const s = gSz[g], D = diagSlot[g];
      for (let a = 0; a < s; a++) blocks[D + a * s + a] += lambda * blocks[D + a * s + a] + 1e-9;
    }
    // ---------- Schur complement over points ----------
    for (let p = 0; p < M; p++) {
      Vp.fill(0);
      const g3 = gp.subarray(3 * p, 3 * p + 3); g3.fill(0);
      for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) {
        const w = WT[o]; if (!w) continue;
        const J = o * 6, rx = R2[2 * o], ry = R2[2 * o + 1];
        for (let a = 0; a < 3; a++) {
          g3[a] -= w * (JP[J + a] * rx + JP[J + 3 + a] * ry);
          for (let d = 0; d < 3; d++) Vp[a * 3 + d] += w * (JP[J + a] * JP[J + d] + JP[J + 3 + a] * JP[J + 3 + d]);
        }
      }
      if (pW && (pW[3 * p] > 0 || pW[3 * p + 1] > 0 || pW[3 * p + 2] > 0)) {
        for (let a = 0; a < 3; a++) { const w = pW[3 * p + a]; Vp[a * 4] += w; g3[a] -= w * (P.X[3 * p + a] - pPrior[3 * p + a]); }
      }
      for (let a = 0; a < 3; a++) Vp[a * 4] += lambda * Vp[a * 4] + 1e-9;
      const VI = Vi.subarray(p * 9, p * 9 + 9);
      if (!inv3(Vp, VI)) { VI.fill(0); continue; }
      const ng = pointW(p), g0 = pgStart[p];
      // Y = W Vinv, and b_g -= Y g
      for (let x = 0; x < ng; x++) {
        const g = pg[g0 + x], s = gSz[g], W = wOff[x];
        for (let a = 0; a < s; a++) {
          const w0 = Wbuf[W + a * 3], w1 = Wbuf[W + a * 3 + 1], w2 = Wbuf[W + a * 3 + 2];
          const y0 = w0 * VI[0] + w1 * VI[3] + w2 * VI[6], y1 = w0 * VI[1] + w1 * VI[4] + w2 * VI[7], y2 = w0 * VI[2] + w1 * VI[5] + w2 * VI[8];
          Ybuf[W + a * 3] = y0; Ybuf[W + a * 3 + 1] = y1; Ybuf[W + a * 3 + 2] = y2;
          b[gOff[g] + a] -= y0 * g3[0] + y1 * g3[1] + y2 * g3[2];
        }
      }
      let si = ppStart[p];
      for (let x = 0; x < ng; x++) {
        const sa = gSz[pg[g0 + x]], Ya = wOff[x];
        for (let y = x; y < ng; y++) {
          const sb = gSz[pg[g0 + y]], Wb = wOff[y], S = pp[si++];
          for (let a = 0; a < sa; a++) {
            const y0 = Ybuf[Ya + a * 3], y1 = Ybuf[Ya + a * 3 + 1], y2 = Ybuf[Ya + a * 3 + 2];
            for (let d = 0; d < sb; d++) blocks[S + a * sb + d] -= y0 * Wbuf[Wb + d * 3] + y1 * Wbuf[Wb + d * 3 + 1] + y2 * Wbuf[Wb + d * 3 + 2];
          }
        }
      }
    }
    const dx = solveBlocks(blocks, blockList, diagSlot, b, NG, gOff, gSz, dim, dense);
    if (!dx) { lambda *= 10; continue; }
    const saveCams = P.cams.map((c) => ({ R: c.R.slice(), C: c.C.slice() }));
    const saveK = P.intr.map((itr) => ({ ...itr.K }));
    saveX.set(P.X);
    for (let p = 0; p < M; p++) {
      const ng = pointW(p), g0 = pgStart[p];
      let r0 = gp[3 * p], r1 = gp[3 * p + 1], r2 = gp[3 * p + 2];
      for (let x = 0; x < ng; x++) {
        const g = pg[g0 + x], s = gSz[g], o = gOff[g], W = wOff[x];
        for (let a = 0; a < s; a++) { const v = dx[o + a]; r0 -= Wbuf[W + a * 3] * v; r1 -= Wbuf[W + a * 3 + 1] * v; r2 -= Wbuf[W + a * 3 + 2] * v; }
      }
      const VI = Vi.subarray(p * 9, p * 9 + 9);
      P.X[3 * p] += VI[0] * r0 + VI[1] * r1 + VI[2] * r2;
      P.X[3 * p + 1] += VI[3] * r0 + VI[4] * r1 + VI[5] * r2;
      P.X[3 * p + 2] += VI[6] * r0 + VI[7] * r1 + VI[8] * r2;
    }
    for (let c = 0; c < N; c++) {
      const o = gOff[c], cam = P.cams[c];
      cam.R = orthonormalize(mat3Mul(expSO3([dx[o], dx[o + 1], dx[o + 2]]), cam.R));
      cam.C = [cam.C[0] + dx[o + 3], cam.C[1] + dx[o + 4], cam.C[2] + dx[o + 5]];
    }
    P.intr.forEach((itr, k) => { kFree[k].forEach((q, j) => { itr.K[KPARAMS[q]] += dx[gOff[N + k] + j]; }); });
    const trial = evalCost(false);
    if (trial.cost < cur.cost) {
      const rel = (cur.cost - trial.cost) / cur.cost;
      cur = evalCost(true);
      lambda = Math.max(1e-7, lambda / 3);
      if (onIter) onIter({ iter: it, cost: cur.cost, rms: cur.rms, lambda });
      if (rel < minRelDecrease) { it++; break; }
    } else {
      P.cams.forEach((c, i) => { c.R = saveCams[i].R; c.C = saveCams[i].C; });
      P.intr.forEach((itr, k) => { itr.K = saveK[k]; });
      P.X.set(saveX);
      lambda *= 4;
      if (lambda > 1e8) break;
    }
  }
  return { iterations: it, rms: cur.rms, startRms, cost: cur.cost, observations: cur.n };
}

/** Solve the reduced camera system: dense Cholesky when small, otherwise block-Jacobi PCG. */
function solveBlocks(data, list, diagSlot, b, NG, gOff, gSz, dim, dense = null) {
  if (dim <= 1800) {
    const A = dense ? dense[0].fill(0) : new Float64Array(dim * dim);
    for (const [g1, g2, off] of list) {
      const s1 = gSz[g1], s2 = gSz[g2], o1 = gOff[g1], o2 = gOff[g2];
      for (let a = 0; a < s1; a++) for (let d = 0; d < s2; d++) {
        const v = data[off + a * s2 + d];
        A[(o1 + a) * dim + o2 + d] = v;
        A[(o2 + d) * dim + o1 + a] = v;
      }
    }
    const x = choleskySolve(A, b, dim, dense && dense[1]);
    if (x) return x;
  }
  const pre = new Array(NG);
  for (let g = 0; g < NG; g++) { const s = gSz[g]; pre[g] = spdInverse(data.subarray(diagSlot[g], diagSlot[g] + s * s), s); }
  const mul = (x, y) => {
    y.fill(0);
    for (const [g1, g2, off] of list) {
      const s1 = gSz[g1], s2 = gSz[g2], o1 = gOff[g1], o2 = gOff[g2];
      for (let a = 0; a < s1; a++) {
        let acc = 0;
        for (let d = 0; d < s2; d++) acc += data[off + a * s2 + d] * x[o2 + d];
        y[o1 + a] += acc;
      }
      if (g1 !== g2) for (let d = 0; d < s2; d++) {
        let acc = 0;
        for (let a = 0; a < s1; a++) acc += data[off + a * s2 + d] * x[o1 + a];
        y[o2 + d] += acc;
      }
    }
  };
  const precond = (r, z) => {
    for (let g = 0; g < NG; g++) {
      const s = gSz[g], o = gOff[g], P = pre[g];
      for (let a = 0; a < s; a++) {
        if (!P) { z[o + a] = r[o + a]; continue; }
        let acc = 0;
        for (let d = 0; d < s; d++) acc += P[a * s + d] * r[o + d];
        z[o + a] = acc;
      }
    }
  };
  const x = new Float64Array(dim), r = Float64Array.from(b), z = new Float64Array(dim), p = new Float64Array(dim), q = new Float64Array(dim);
  precond(r, z); p.set(z);
  let rz = 0; for (let i = 0; i < dim; i++) rz += r[i] * z[i];
  const r0 = Math.sqrt(Math.abs(rz));
  for (let k = 0; k < 800; k++) {
    mul(p, q);
    let pq = 0; for (let i = 0; i < dim; i++) pq += p[i] * q[i];
    if (!(pq > 0)) break;
    const a = rz / pq;
    for (let i = 0; i < dim; i++) { x[i] += a * p[i]; r[i] -= a * q[i]; }
    precond(r, z);
    let rz2 = 0; for (let i = 0; i < dim; i++) rz2 += r[i] * z[i];
    if (Math.sqrt(Math.abs(rz2)) < 1e-9 * r0) break;
    const beta = rz2 / rz; rz = rz2;
    for (let i = 0; i < dim; i++) p[i] = z[i] + beta * p[i];
  }
  return x;
}

/**
 * Build a BA problem from tracks. cams: array indexed by local camera index with {R,C,K-index,...};
 * camOf: Map imageId -> local camera index. Points are triangulated from the current poses.
 * Returns { P, trackIds } (tracks that triangulated).
 */
export function problemFromTracks(tracks, camOf, cams, intr, { maxTracks = Infinity, minAngleDeg = 0.5 } = {}) {
  // typed arrays sized for every track (a big flight has millions of observations), trimmed at the end
  const capPts = Math.min(tracks.n, maxTracks), capObs = tracks.start[tracks.n] || 0;
  const X = new Float64Array(3 * capPts), obsCam = new Int32Array(capObs), obsU = new Float64Array(capObs), obsV = new Float64Array(capObs);
  const ptStart = new Int32Array(capPts + 1), trackIds = [];
  let M = 0, O = 0;
  const minCos = Math.cos(minAngleDeg * Math.PI / 180);
  for (let t = 0; t < tracks.n && trackIds.length < maxTracks; t++) {
    const s = tracks.start[t], e = tracks.start[t + 1];
    const obs = [];
    for (let o = s; o < e; o++) {
      const ci = camOf.get(tracks.cam[o]);
      if (ci == null) continue;
      const cam = cams[ci];
      obs.push({ ci, K: intr[cam.k].K, R: cam.R, C: cam.C, u: tracks.u[o], v: tracks.v[o] });
    }
    if (obs.length < 2) continue;
    const Xp = triangulate(obs);
    if (!Xp) continue;
    // reject degenerate (tiny parallax) and points behind cameras
    let ok = true, maxAng = 0;
    const dirs = obs.map((o) => { const d = [Xp[0] - o.C[0], Xp[1] - o.C[1], Xp[2] - o.C[2]]; const n = Math.hypot(...d); return [d[0] / n, d[1] / n, d[2] / n]; });
    for (const o of obs) { const pr = project(o.K, o.R, o.C, Xp[0], Xp[1], Xp[2]); if (!pr) { ok = false; break; } }
    if (!ok) continue;
    for (let a = 0; a < dirs.length; a++) for (let c = a + 1; c < dirs.length; c++) maxAng = Math.max(maxAng, 1 - (dirs[a][0] * dirs[c][0] + dirs[a][1] * dirs[c][1] + dirs[a][2] * dirs[c][2]));
    if (1 - maxAng > minCos) continue;
    X[3 * M] = Xp[0]; X[3 * M + 1] = Xp[1]; X[3 * M + 2] = Xp[2];
    for (const o of obs) { obsCam[O] = o.ci; obsU[O] = o.u; obsV[O] = o.v; O++; }
    ptStart[++M] = O;
    trackIds.push(t);
  }
  return {
    P: { cams, intr, X: X.slice(0, 3 * M), obsCam: obsCam.slice(0, O), obsU: obsU.slice(0, O), obsV: obsV.slice(0, O), ptStart: ptStart.slice(0, M + 1) },
    trackIds,
  };
}

/** Remove observations with reprojection error above thresh px; drop points left with < 2 obs. */
export function pruneOutliers(P, thresh) {
  const keepCam = [], keepU = [], keepV = [], start = [0], X = [], kept = [];
  let removed = 0;
  const M = P.ptStart.length - 1;
  for (let p = 0; p < M; p++) {
    const rows = [];
    for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) {
      const cam = P.cams[P.obsCam[o]], K = P.intr[cam.k].K;
      const pr = project(K, cam.R, cam.C, P.X[3 * p], P.X[3 * p + 1], P.X[3 * p + 2]);
      if (pr && Math.hypot(pr[0] - P.obsU[o], pr[1] - P.obsV[o]) <= thresh) rows.push(o); else removed++;
    }
    if (rows.length < 2) { removed += rows.length; continue; }
    for (const o of rows) { keepCam.push(P.obsCam[o]); keepU.push(P.obsU[o]); keepV.push(P.obsV[o]); }
    start.push(keepCam.length);
    X.push(P.X[3 * p], P.X[3 * p + 1], P.X[3 * p + 2]);
    kept.push(p);
  }
  P.obsCam = Int32Array.from(keepCam); P.obsU = Float64Array.from(keepU); P.obsV = Float64Array.from(keepV);
  P.ptStart = Int32Array.from(start); P.X = Float64Array.from(X);
  return { removed, kept };
}

/** Per-camera RMS reprojection error and observation count. */
export function cameraResiduals(P) {
  const N = P.cams.length, s = new Float64Array(N), n = new Int32Array(N);
  const M = P.ptStart.length - 1;
  for (let p = 0; p < M; p++) for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) {
    const c = P.obsCam[o], cam = P.cams[c], K = P.intr[cam.k].K;
    const pr = project(K, cam.R, cam.C, P.X[3 * p], P.X[3 * p + 1], P.X[3 * p + 2]);
    if (!pr) continue;
    s[c] += (pr[0] - P.obsU[o]) ** 2 + (pr[1] - P.obsV[o]) ** 2; n[c]++;
  }
  return Array.from({ length: N }, (_, c) => ({ rms: n[c] ? Math.sqrt(s[c] / n[c]) : NaN, n: n[c] }));
}
