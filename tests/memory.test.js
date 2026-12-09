// The memory-lean versions of the track builder, the corner detector and the multi-band blend give
// exactly what the straightforward versions gave (kept here as references), and the worker pool
// keeps big jobs within its memory budget.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildTracks } from '../js/tracks.js';
import { detectCorners } from '../js/imgproc.js';
import { MSTRIDE } from '../js/match.js';
import { Pool } from '../js/pool.js';
import { rng } from '../js/linalg.js';
import { multibandBlend, fillInvalid, renderChunk, renderSteps } from '../js/render.js';
import { lonLatToPx } from '../js/geo.js';
import { project, makeIntrinsics, rotationFromYPR, validR2 } from '../js/camera.js';
import { correction, NPHI } from '../js/color.js';

// ---------- references: the earlier implementations, written with Maps and plain arrays ----------

function refTracks(kps, pairs, { mergeTol = 0.8, maxSpread = 1.5 } = {}) {
  const ids = [...kps.keys()].sort((a, b) => a - b);
  const off = new Map();
  let total = 0;
  for (const id of ids) { off.set(id, total); total += kps.get(id).kp.length / 3; }
  let extra = 0;
  for (const p of pairs) extra += 2 * p.matches.length / MSTRIDE;
  const N = total + extra;
  const par = new Int32Array(N);
  for (let i = 0; i < N; i++) par[i] = i;
  const find = (a) => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
  const union = (a, b) => { a = find(a); b = find(b); if (a !== b) { if (a < b) par[b] = a; else par[a] = b; } };
  const nImg = new Int32Array(N), nX = new Float32Array(N), nY = new Float32Array(N), nL = new Float32Array(N), nC = new Float32Array(N);
  const used = new Uint8Array(N);
  for (const id of ids) {
    const o = off.get(id), kp = kps.get(id).kp;
    for (let k = 0; k < kp.length / 3; k++) { nImg[o + k] = id; nX[o + k] = kp[3 * k]; nY[o + k] = kp[3 * k + 1]; nC[o + k] = 1; }
  }
  const hash = new Map(), cell = 2;
  for (const id of ids) {
    const m = new Map(), kp = kps.get(id).kp, o = off.get(id);
    for (let k = 0; k < kp.length / 3; k++) {
      const key = Math.floor(kp[3 * k] / cell) * 65536 + Math.floor(kp[3 * k + 1] / cell);
      if (!m.has(key)) m.set(key, []);
      m.get(key).push(o + k);
    }
    hash.set(id, m);
  }
  const nearestKp = (id, x, y) => {
    const m = hash.get(id), cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    let best = -1, bd = mergeTol * mergeTol;
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      const list = m.get((cx + dx) * 65536 + cy + dy);
      if (!list) continue;
      for (const n of list) { const d = (nX[n] - x) ** 2 + (nY[n] - y) ** 2; if (d < bd) { bd = d; best = n; } }
    }
    return best;
  };
  let next = total;
  for (const p of pairs) {
    const M = p.matches, oi = off.get(p.i);
    if (oi == null || !kps.has(p.j)) continue;
    for (let r = 0; r < M.length; r += MSTRIDE) {
      let a;
      if (M[r] >= 0) a = oi + M[r];
      else { a = next++; nImg[a] = p.i; nX[a] = M[r + 1]; nY[a] = M[r + 2]; nC[a] = 1; const ka = nearestKp(p.i, nX[a], nY[a]); if (ka >= 0) union(a, ka); }
      used[a] = 1;
      if (!nL[a]) nL[a] = M[r + 6];
      const b = next++;
      nImg[b] = p.j; nX[b] = M[r + 3]; nY[b] = M[r + 4]; nL[b] = M[r + 7]; nC[b] = M[r + 5]; used[b] = 1;
      union(a, b);
      const kb = nearestKp(p.j, M[r + 3], M[r + 4]);
      if (kb >= 0) union(b, kb);
    }
  }
  const groups = new Map();
  for (let n = 0; n < next; n++) { if (!used[n]) continue; const r = find(n); if (!groups.has(r)) groups.set(r, []); groups.get(r).push(n); }
  const start = [0], cam = [], u = [], v = [], lum = [], ncc = [];
  let dropped = 0;
  for (const [, g] of groups) {
    const per = new Map();
    for (const n of g) { const id = nImg[n]; if (!per.has(id)) per.set(id, []); per.get(id).push(n); }
    if (per.size < 2) continue;
    let ok = true;
    const rows = [];
    for (const [id, list] of per) {
      let sx = 0, sy = 0, sl = 0, nl = 0, sc = 0;
      for (const n of list) { sx += nX[n]; sy += nY[n]; if (nL[n]) { sl += nL[n]; nl++; } sc += nC[n]; }
      sx /= list.length; sy /= list.length;
      for (const n of list) if (Math.hypot(nX[n] - sx, nY[n] - sy) > maxSpread) ok = false;
      if (!ok) break;
      const s = kps.get(id).s;
      rows.push([id, (sx + 0.5) / s - 0.5, (sy + 0.5) / s - 0.5, nl ? sl / nl : 0, sc / list.length]);
    }
    if (!ok) { dropped++; continue; }
    for (const r of rows) { cam.push(r[0]); u.push(r[1]); v.push(r[2]); lum.push(r[3]); ncc.push(r[4]); }
    start.push(cam.length);
  }
  return { n: start.length - 1, start: Int32Array.from(start), cam: Int32Array.from(cam), u: Float64Array.from(u), v: Float64Array.from(v), lum: Float32Array.from(lum), ncc: Float32Array.from(ncc), dropped };
}

function refCorners(img, w, h, { cell = 32, perCell = 3, border = 12, minRel = 0.01, max = 8000 } = {}) {
  const gx = new Float32Array(w * h), gy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; gx[i] = (img[i + 1] - img[i - 1]) * 0.5; gy[i] = (img[i + w] - img[i - w]) * 0.5; }
  const R = new Float32Array(w * h), sxx = new Float32Array(w * h), syy = new Float32Array(w * h), sxy = new Float32Array(w * h);
  const rad = 2;
  for (let y = 0; y < h; y++) {
    let a = 0, b = 0, c = 0;
    for (let x = -rad; x < w; x++) {
      const xi = x + rad;
      if (xi < w) { const i = y * w + xi; a += gx[i] * gx[i]; b += gy[i] * gy[i]; c += gx[i] * gy[i]; }
      const xo = x - rad - 1;
      if (xo >= 0) { const i = y * w + xo; a -= gx[i] * gx[i]; b -= gy[i] * gy[i]; c -= gx[i] * gy[i]; }
      if (x >= 0) { const i = y * w + x; sxx[i] = a; syy[i] = b; sxy[i] = c; }
    }
  }
  let maxR = 0;
  for (let x = 0; x < w; x++) {
    let a = 0, b = 0, c = 0;
    for (let y = -rad; y < h; y++) {
      const yi = y + rad;
      if (yi < h) { const i = yi * w + x; a += sxx[i]; b += syy[i]; c += sxy[i]; }
      const yo = y - rad - 1;
      if (yo >= 0) { const i = yo * w + x; a -= sxx[i]; b -= syy[i]; c -= sxy[i]; }
      if (y >= 0) { const tr = a + b, det = a * b - c * c, v = tr / 2 - Math.sqrt(Math.max(0, tr * tr / 4 - det)); R[y * w + x] = v; if (v > maxR) maxR = v; }
    }
  }
  const thr = maxR * minRel, out = [];
  for (let cy = 0; cy < Math.ceil(h / cell); cy++) for (let cx = 0; cx < Math.ceil(w / cell); cx++) {
    const cand = [];
    const x0 = Math.max(border, cx * cell), x1 = Math.min(w - border, (cx + 1) * cell), y0 = Math.max(border, cy * cell), y1 = Math.min(h - border, (cy + 1) * cell);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = y * w + x, v = R[i];
      if (v < thr) continue;
      if (v < R[i - 1] || v < R[i + 1] || v < R[i - w] || v < R[i + w] || v < R[i - w - 1] || v < R[i - w + 1] || v < R[i + w - 1] || v < R[i + w + 1]) continue;
      cand.push([x, y, v]);
    }
    cand.sort((a, b) => b[2] - a[2]);
    const kept = [];
    for (const c of cand) { if (kept.length >= perCell) break; if (kept.every((k) => Math.abs(k[0] - c[0]) + Math.abs(k[1] - c[1]) > cell / 3)) kept.push(c); }
    out.push(...kept);
  }
  out.sort((a, b) => b[2] - a[2]);
  const n = Math.min(out.length, max), res = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) { res[i * 3] = out[i][0]; res[i * 3 + 1] = out[i][1]; res[i * 3 + 2] = out[i][2]; }
  return res;
}

// ---------- synthetic data ----------

/** Photos with keypoints and pairwise matches of shared ground points, with noise and some bad matches. */
function synthMatches(seed) {
  const r = rng(seed);
  const nImg = 7, W = 600, H = 400, pts = [];
  for (let k = 0; k < 900; k++) pts.push([r() * 1400, r() * 500]);
  const view = (i, p) => [p[0] - i * 130 + (r() - 0.5) * 0.6, p[1] + (i % 2) * 9 + (r() - 0.5) * 0.6];
  const inside = (q) => q[0] >= 2 && q[1] >= 2 && q[0] < W - 2 && q[1] < H - 2;
  const kps = new Map(), kpOf = [];
  for (let i = 0; i < nImg; i++) {
    const list = [], at = new Map();
    pts.forEach((p, k) => { const q = view(i, p); if (inside(q) && r() < 0.7) { at.set(k, list.length / 3); list.push(q[0], q[1], r()); } });
    for (let e = 0; e < 40; e++) list.push(r() * W, r() * H, r()); // keypoints nothing matches
    kps.set(i, { kp: Float32Array.from(list), s: 0.5 + 0.1 * (i % 3), w: W, h: H });
    kpOf.push(at);
  }
  const pairs = [];
  for (let i = 0; i < nImg; i++) for (let j = i + 1; j < Math.min(nImg, i + 3); j++) {
    const m = [];
    pts.forEach((p, k) => {
      const qi = view(i, p), qj = view(j, p);
      if (!inside(qi) || !inside(qj) || r() < 0.2) return;
      const ki = kpOf[i].get(k);
      // anchored at a keypoint, or at a point of its own (index -1)
      const a = ki != null && r() < 0.8 ? [ki, kps.get(i).kp[3 * ki], kps.get(i).kp[3 * ki + 1]] : [-1, qi[0], qi[1]];
      const bad = r() < 0.03 ? 25 : 0; // a wrong match now and then
      m.push(a[0], a[1], a[2], qj[0] + bad, qj[1], 0.6 + 0.4 * r(), 20 + r() * 200, 20 + r() * 200);
    });
    pairs.push({ i, j, matches: Float32Array.from(m) });
  }
  return { kps, pairs };
}

const same = (a, b) => a.length === b.length && a.every((v, k) => Object.is(v, b[k]));

test('tracks: the typed-array builder gives exactly the reference tracks', () => {
  for (const seed of [1, 2, 3, 4]) {
    const { kps, pairs } = synthMatches(seed);
    const a = refTracks(kps, pairs), b = buildTracks(kps, pairs);
    assert.ok(a.n > 300, `enough tracks (${a.n})`);
    assert.equal(b.n, a.n);
    assert.equal(b.dropped, a.dropped);
    for (const k of ['start', 'cam', 'u', 'v', 'lum', 'ncc']) assert.ok(same(a[k], b[k]), `${k} differs (seed ${seed})`);
  }
});

test('corners: the rolling-window detector gives exactly the reference corners', () => {
  const r = rng(5);
  for (const [w, h] of [[320, 240], [257, 129], [30, 25], [999, 501]]) {
    const img = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) img[y * w + x] = Math.max(0, Math.min(255, 120 + 70 * Math.sin(x / 11) * Math.cos(y / 7) + (((x >> 4) + (y >> 4)) % 2) * 50 + r() * 25));
    for (const o of [{}, { cell: 32, perCell: 2 }, { cell: 48, perCell: 2, max: 50 }]) assert.ok(same(refCorners(img, w, h, o), detectCorners(img, w, h, o)), `${w}×${h} ${JSON.stringify(o)}`);
  }
});

// ---------- multi-band blend: a new set of buffers for every photo (the earlier version) ----------

function refReduce(src, w, h) {
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
  const t = new Float32Array(W * h), o = new Float32Array(W * H);
  for (let y = 0; y < h; y++) for (let X = 0; X < W; X++) {
    const x = 2 * X, r = y * w;
    t[y * W + X] = (src[r + Math.max(0, x - 2)] + 4 * src[r + Math.max(0, x - 1)] + 6 * src[r + x] + 4 * src[r + Math.min(w - 1, x + 1)] + src[r + Math.min(w - 1, x + 2)]) / 16;
  }
  for (let Y = 0; Y < H; Y++) for (let X = 0; X < W; X++) {
    const y = 2 * Y;
    o[Y * W + X] = (t[Math.max(0, y - 2) * W + X] + 4 * t[Math.max(0, y - 1) * W + X] + 6 * t[y * W + X] + 4 * t[Math.min(h - 1, y + 1) * W + X] + t[Math.min(h - 1, y + 2) * W + X]) / 16;
  }
  return o;
}
function refExpand(src, W, H, w, h) {
  // upsample to w×h (w ≈ 2W) with the same 5-tap kernel
  const t = new Float32Array(W * h), o = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const yy = y / 2, y0 = Math.floor(yy);
    for (let X = 0; X < W; X++) {
      if (y % 2 === 0) {
        const a = src[Math.max(0, y0 - 1) * W + X], b = src[Math.min(H - 1, y0) * W + X], c = src[Math.min(H - 1, y0 + 1) * W + X];
        t[y * W + X] = (a + 6 * b + c) / 8;
      } else {
        const b = src[Math.min(H - 1, y0) * W + X], c = src[Math.min(H - 1, y0 + 1) * W + X];
        t[y * W + X] = (b + c) / 2;
      }
    }
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const x0 = Math.floor(x / 2), r = y * W;
    if (x % 2 === 0) o[y * w + x] = (t[r + Math.max(0, x0 - 1)] + 6 * t[r + Math.min(W - 1, x0)] + t[r + Math.min(W - 1, x0 + 1)]) / 8;
    else o[y * w + x] = (t[r + Math.min(W - 1, x0)] + t[r + Math.min(W - 1, x0 + 1)]) / 2;
  }
  return o;
}
function refFill(ch, mask, w, h) {
  let any = false;
  for (let i = 0; i < w * h; i++) if (!mask[i]) { any = true; break; }
  if (!any || w * h <= 1) return;
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
  const c = new Float32Array(W * H), m = new Uint8Array(W * H);
  for (let Y = 0; Y < H; Y++) for (let X = 0; X < W; X++) {
    let s = 0, k = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const x = 2 * X + dx, y = 2 * Y + dy;
      if (x < w && y < h && mask[y * w + x]) { s += ch[y * w + x]; k++; }
    }
    if (k) { c[Y * W + X] = s / k; m[Y * W + X] = 1; }
  }
  let anyValid = false;
  for (let i = 0; i < W * H; i++) if (m[i]) { anyValid = true; break; }
  if (!anyValid) return;
  refFill(c, m, W, H);
  // bilinear upsampling, so the fill is smooth rather than made of blocks
  for (let y = 0; y < h; y++) {
    const v = Math.min(H - 1, Math.max(0, (y + 0.5) / 2 - 0.5)), v0 = Math.min(H - 2, v | 0), fv = v - Math.max(0, v0);
    const r0 = Math.max(0, v0) * W, r1 = Math.min(H - 1, v0 + 1) * W;
    for (let x = 0; x < w; x++) {
      if (mask[y * w + x]) continue;
      const u = Math.min(W - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), u0 = Math.max(0, Math.min(W - 2, u | 0)), u1 = Math.min(W - 1, u0 + 1), fu = u - u0;
      ch[y * w + x] = (c[r0 + u0] * (1 - fu) + c[r0 + u1] * fu) * (1 - fv) + (c[r1 + u0] * (1 - fu) + c[r1 + u1] * fu) * fv;
    }
  }
}

function refMultiband(imgs, bestIdx, PE, PN, PZ, beta, W, H, w, h, margin, levels, sample) {
  const used = new Set();
  for (let i = 0; i < W * H; i++) if (bestIdx[i] !== 255) used.add(bestIdx[i]);
  const sizes = [[W, H]];
  for (let l = 1; l <= levels; l++) { const [a, b] = sizes[l - 1]; sizes.push([Math.ceil(a / 2), Math.ceil(b / 2)]); }
  // accumulators per level per channel
  const accum = sizes.map(([a, b]) => [new Float32Array(a * b), new Float32Array(a * b), new Float32Array(a * b)]);
  const wsum = sizes.map(([a, b]) => new Float32Array(a * b));
  const rgb = new Float64Array(3), f = new Float64Array(NPHI);
  for (const i of used) {
    const im = imgs[i];
    const mask = new Uint8Array(W * H), wt = new Float32Array(W * H);
    const ch = [new Float32Array(W * H), new Float32Array(W * H), new Float32Array(W * H)];
    for (let p = 0; p < W * H; p++) {
      if (bestIdx[p] === 255) continue;
      const pr = project(im.K, im.R, im.C, PE[p], PN[p], PZ[p], im.r2);
      if (!pr) continue;
      const us = (pr[0] - im.ox + 0.5) * im.s - 0.5, vs = (pr[1] - im.oy + 0.5) * im.s - 0.5;
      if (us < 0 || vs < 0 || us > im.pw - 1 || vs > im.ph - 1) continue;
      sample(im.d, im.pw, im.ph, us, vs, rgb);
      const g = correction(im.rad, beta, im.K, im.C, PE[p], PN[p], PZ[p], pr[0], pr[1], f) * (im.gain || 1);
      ch[0][p] = rgb[0] * g; ch[1][p] = rgb[1] * g; ch[2][p] = rgb[2] * g;
      mask[p] = 1;
      if (bestIdx[p] === i) wt[p] = 1;
    }
    for (const c of ch) refFill(c, mask, W, H);
    // Gaussian pyramid of weights; Laplacian of colours
    let gw = wt;
    const gws = [gw];
    for (let l = 1; l <= levels; l++) { gw = refReduce(gw, sizes[l - 1][0], sizes[l - 1][1]); gws.push(gw); }
    for (let c = 0; c < 3; c++) {
      let cur = ch[c];
      for (let l = 0; l <= levels; l++) {
        const [a, b] = sizes[l];
        let lap;
        if (l < levels) {
          const nxt = refReduce(cur, a, b);
          const up = refExpand(nxt, sizes[l + 1][0], sizes[l + 1][1], a, b);
          lap = new Float32Array(a * b);
          for (let p = 0; p < a * b; p++) lap[p] = cur[p] - up[p];
          cur = nxt;
        } else lap = cur;
        const A = accum[l][c], Wl = gws[l];
        for (let p = 0; p < a * b; p++) A[p] += lap[p] * Wl[p];
        if (c === 0) { const S = wsum[l]; for (let p = 0; p < a * b; p++) S[p] += Wl[p]; }
      }
    }
  }
  // normalise and collapse
  const res = [];
  for (let c = 0; c < 3; c++) {
    let cur = null;
    for (let l = levels; l >= 0; l--) {
      const [a, b] = sizes[l];
      const A = accum[l][c], S = wsum[l];
      const lvl = new Float32Array(a * b);
      for (let p = 0; p < a * b; p++) lvl[p] = S[p] > 1e-6 ? A[p] / S[p] : 0;
      if (cur) { const up = refExpand(cur, sizes[l + 1][0], sizes[l + 1][1], a, b); for (let p = 0; p < a * b; p++) lvl[p] += up[p]; }
      cur = lvl;
    }
    res.push(cur);
  }
  const out = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = (y + margin) * W + (x + margin);
    if (bestIdx[p] === 255) continue;
    const o = (y * w + x) * 4;
    out[o] = res[0][p]; out[o + 1] = res[1][p]; out[o + 2] = res[2][p]; out[o + 3] = 255;
  }
  return out;
}

const sampleNearest = (d, w, h, x, y, out) => { const o = (Math.round(y) * w + Math.round(x)) * 4; out[0] = d[o]; out[1] = d[o + 1]; out[2] = d[o + 2]; };

test('multi-band: blending with reused buffers gives exactly the reference pixels', () => {
  const r = rng(9);
  for (const [W, H, levels] of [[200, 160, 5], [131, 97, 4]]) {
    const imgs = [];
    for (let i = 0; i < 4; i++) {
      const K = makeIntrinsics(300, 220, 260), pw = 300, ph = 220, d = new Uint8ClampedArray(pw * ph * 4);
      for (let k = 0; k < d.length; k++) d[k] = 60 + 120 * r() + 40 * Math.sin(k / 97 + i);
      imgs.push({ id: i, K, R: rotationFromYPR(r() * 10, -90 + r() * 4, 0), C: [(i % 2) * 6 - 3, (i >> 1) * 6 - 3, 30], r2: validR2(K), d, pw, ph, s: 1, ox: 0, oy: 0, gain: 1 + 0.05 * i });
    }
    const N = W * H, PE = new Float64Array(N), PN = new Float64Array(N), PZ = new Float32Array(N), best = new Uint8Array(N).fill(255);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const p = y * W + x;
      PE[p] = (x - W / 2) * 0.08; PN[p] = (H / 2 - y) * 0.08; PZ[p] = 0.2 * Math.sin(x / 9);
      if ((x - 40) ** 2 + (y - 50) ** 2 < 300) continue; // a hole no photo fills
      best[p] = (x < W / 2 ? 0 : 1) + (y < H / 2 ? 0 : 2);
    }
    const beta = new Float64Array(NPHI * 8);
    const a = refMultiband(imgs, best, PE, PN, PZ, beta, W, H, W - 20, H - 20, 10, levels, sampleNearest);
    const b = multibandBlend(imgs, best, PE, PN, PZ, beta, W, H, W - 20, H - 20, 10, levels, sampleNearest);
    let opaque = 0, lo = 255, hi = 0;
    for (let k = 0; k < b.length; k += 4) if (b[k + 3]) { opaque++; lo = Math.min(lo, b[k]); hi = Math.max(hi, b[k]); }
    assert.ok(opaque > (W - 20) * (H - 20) / 2 && hi - lo > 50, 'a real picture');
    assert.ok(same(a, b), `${W}×${H}`);
  }
  // push-pull fill with kept buffers, twice in a row
  const w = 77, h = 53, kept = [];
  for (let t = 0; t < 2; t++) {
    const ch = Float32Array.from({ length: w * h }, () => r() * 255), mask = Uint8Array.from(ch, () => (r() < 0.3 ? 1 : 0));
    const c1 = ch.slice(), c2 = ch.slice();
    refFill(c1, mask, w, h); fillInvalid(c2, mask, w, h, kept);
    assert.ok(same(c1, c2));
  }
});

test('render steps: photos are loaded only when needed, with the same pixels', () => {
  const r = rng(11), lat0 = 46.84, lon0 = -92, z = 21, [cx, cy] = lonLatToPx(lon0, lat0, z);
  const images = [], pixels = new Map();
  for (let i = 0; i < 7; i++) {
    const K = makeIntrinsics(400, 300, 350), d = new Uint8ClampedArray(400 * 300 * 4);
    for (let k = 0; k < d.length; k++) d[k] = 80 + 100 * r() + 50 * Math.sin(k / 211 + i);
    // six photos around the window, one far off to the side (it never reaches the window)
    const C = i < 6 ? [(i % 3 - 1) * 9, ((i / 3) | 0) * 9 - 4.5, 35] : [400, 0, 35];
    images.push({ id: i, K, R: rotationFromYPR(r() * 6, -90 + r() * 3, 0), C, penalty: 0.02 * i });
    pixels.set(i, { data: d, w: 400, h: 300, ox: 0, oy: 0, s: 1 });
  }
  for (const blend of ['multiband', 'feather']) {
    const n = 192, job = {
      z, px0: Math.round(cx) - n / 2, py0: Math.round(cy) - n / 2, w: n, h: n, frame: { lat0, lon0, h0: 0 },
      surface: { plane: { a: 0, b: 0, c: 0 } }, images, opts: { blend, interp: 'bicubic', margin: blend === 'multiband' ? 32 : 0, levels: 4 },
    };
    const want = renderChunk(job, pixels);
    const where = new Map([...pixels].map(([id, p]) => [id, { ...p, data: undefined }]));
    const asked = [], g = renderSteps(job, where);
    let st = g.next();
    while (!st.done) { asked.push(st.value); st = g.next(pixels.get(st.value).data); }
    assert.ok(same(want, st.value), blend);
    assert.equal(new Set(asked).size, asked.length, 'each photo once');
    assert.ok(!asked.includes(6), 'a photo that does not reach the window is not loaded');
    assert.ok(asked.length >= 2 && asked.length <= 6, `${blend}: ${asked}`);
  }
});

// ---------- pool: memory budget and retiring workers ----------

class FakeWorker {
  static all = [];
  constructor() { this.alive = true; this.jobs = 0; FakeWorker.all.push(this); }
  postMessage(msg) { this.jobs++; this.last = msg; FakeWorker.running.push(this); }
  finish() { FakeWorker.running.splice(FakeWorker.running.indexOf(this), 1); this.onmessage({ data: { seq: this.last.seq, result: this.last.payload } }); }
  terminate() { this.alive = false; }
  static running = [];
}

test('pool: jobs start only while they fit the memory budget, one always runs, and workers retire', async () => {
  globalThis.Worker = FakeWorker;
  FakeWorker.all = []; FakeWorker.running = [];
  const pool = new Pool('w.js', 4);
  pool.memBudget = 500;
  pool.retire.set('big', 2);
  const out = [];
  const jobs = [300, 150, 100, 900, 50].map((mem, k) => pool.run('big', k, [], null, mem).then((r) => out.push(r)));
  // 300 + 150 fit; 100 would make 550 > 500 and waits, as does 900; the 50 behind them fits (500)
  const kinds = () => FakeWorker.running.map((w) => w.last.payload).sort();
  assert.deepEqual(kinds(), [0, 1, 4]);
  assert.equal(pool.memUsed, 500);
  FakeWorker.running[0].finish(); // the 300 MB job ends: 100 starts (150 + 50 + 100 = 300); 900 still waits
  assert.deepEqual(kinds(), [1, 2, 4]);
  while (FakeWorker.running.length) { FakeWorker.running[0].finish(); await Promise.resolve(); }
  await Promise.all(jobs);
  assert.deepEqual(out.slice().sort(), [0, 1, 2, 3, 4]);
  assert.equal(pool.memUsed, 0);
  // the 900 MB job ran alone, and no worker ran more than two big jobs
  assert.ok(FakeWorker.all.every((w) => w.jobs <= 2));
  assert.ok(FakeWorker.all.filter((w) => w.jobs === 2).every((w) => !w.alive), 'workers that ran two big jobs were ended');
  // an exclusive job (Infinity) runs alone
  const p = pool.run('x', 'solo', [], null, Infinity), q = pool.run('y', 'small', [], null, 1);
  assert.equal(FakeWorker.running.length, 1);
  FakeWorker.running[0].finish(); await p; await Promise.resolve();
  assert.equal(FakeWorker.running.length, 1);
  FakeWorker.running[0].finish(); await q;
  delete globalThis.Worker;
});
