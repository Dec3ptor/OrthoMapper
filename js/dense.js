// Dense surface (multi-view stereo, 2.5D): for each cell of a ground grid, the height at which the
// photos that see it agree best. A small patch of ground around the cell is projected into each
// photo at a series of trial heights; the most vertical photo is the reference, and the score at a
// height is the mean normalised cross-correlation (NCC) of the best-agreeing other photos with it.
// Coarse to fine: the coarsest level searches the whole height range around the tie-point surface,
// each finer level only a few steps around the level above. The result is a height grid at the
// chosen cell size (the surface the map is drawn on) and a coloured point per cell that was measured
// (the dense point cloud). The search of one level runs on the GPU when there is one (gpudense.js).

import { project, validR2 } from './camera.js';
import { heightFn, pushPullFill, gaussBlur } from './surface.js';
import { rgbaToGray, downsample2 } from './imgproc.js';

export const MAXV = 16; // photos per tile (the nearest to it that see it)
export const MAXC = 6; // photos per cell (the nearest to it that see it)
export const MAXZ = 256; // trial heights per cell and level
export const UNIQUE = 0.05; // how far the best height's score must beat the others' (2+ steps away)
export let SOFT = 4; // m: smoothing of the surface where the heights are unreliable
export const HALF = 3; // patch: (2·HALF + 1)² cells

/**
 * The tile's levels, coarsest first: cell size and grid. Level l has cells 2^l times the tile's,
 * over the same extent (node (i, j) at x0 + i·cell_l, y0 + j·cell_l).
 */
export function denseLevels(job) {
  const { cell, w, h } = job;
  const out = [];
  for (let l = job.levels - 1; l >= 0; l--) {
    const f = 1 << l;
    out.push({ l, cell: cell * f, w: Math.ceil((w - 1) / f) + 1, h: Math.ceil((h - 1) / f) + 1 });
  }
  return out;
}

/**
 * How many levels a search needs: the coarsest should cover the height range in at most ~48 steps
 * of its cell size, and its cells stay under about a metre.
 */
export function levelsFor(cell, range) {
  let l = 1;
  while (l < 5 && range / (cell * (1 << (l - 1))) > 48 && cell * (1 << l) < 1.2) l++;
  return l;
}

/**
 * A photo as the search sees it at level l: its crop's grey pyramid level, and the mapping from
 * full-resolution photo pixels (stored = (full + 0.5 − o)·s − 0.5).
 */
function viewAt(v, l) {
  const p = v.pyr[Math.min(l, v.pyr.length - 1)];
  const f = v.pw / p.w;
  return { K: v.K, R: v.R, C: v.C, r2: v.r2, img: p.data, pw: p.w, ph: p.h, s: v.s / f, ox: v.ox, oy: v.oy };
}

/**
 * The search at one level (the CPU version; gpudense.js does the same on the GPU).
 * g: { x0, y0, cell, w, h, unique (by how much the best height must beat any other, default
 * UNIQUE), minViews (photos that must see a cell, at least 2) }; zc: centre heights (w·h); lo, hi: search from zc + lo to zc + hi in steps of dz; views:
 * viewAt(...) of the tile's photos. Returns { z, score }: the best height and its score per cell
 * (score −2 where fewer than two photos see the cell or the ground has no texture, −1 not unique).
 */
export function denseLevel(g, zc, lo, hi, dz, views, half = HALF) {
  const { x0, y0, cell, w, h } = g, unique = g.unique ?? UNIQUE, minViews = Math.max(2, g.minViews ?? 2);
  const nv = views.length, np = (2 * half + 1) ** 2;
  const nz = Math.floor((hi - lo) / dz + 1e-9) + 1;
  const z = new Float32Array(w * h), score = new Float32Array(w * h);
  const pr = new Float64Array(3);
  const Jxu = new Float64Array(nv), Jxv = new Float64Array(nv), Jyu = new Float64Array(nv), Jyv = new Float64Array(nv), Eu = new Float64Array(nv), Ev = new Float64Array(nv);
  const use = new Int32Array(nv), dist = new Float64Array(nv), ref = new Float64Array(np), sc = new Float64Array(nz);
  // the position in a view's stored pixels of ground point (E, N, Z), or false
  const at = (v, E, N, Z) => {
    if (!project(v.K, v.R, v.C, E, N, Z, v.r2, pr)) return false;
    pr[0] = (pr[0] - v.ox + 0.5) * v.s - 0.5; pr[1] = (pr[1] - v.oy + 0.5) * v.s - 0.5;
    return true;
  };
  // ... and whether the patch around it lies inside the view
  const inside = (k, E, N, Z) => at(views[k], E, N, Z) && pr[0] - Eu[k] >= 0 && pr[1] - Ev[k] >= 0 && pr[0] + Eu[k] <= views[k].pw - 2 && pr[1] + Ev[k] <= views[k].ph - 2;
  const sample = (img, pw, u, v) => {
    const x = Math.floor(u), y = Math.floor(v), fx = u - x, fy = v - y, k = y * pw + x;
    return (img[k] * (1 - fx) + img[k + 1] * fx) * (1 - fy) + (img[k + pw] * (1 - fx) + img[k + pw + 1] * fx) * fy;
  };
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const c = j * w + i, E = x0 + i * cell, N = y0 + j * cell, Zc = zc[c];
    z[c] = Zc; score[c] = -2;
    // the photos that see the patch at the centre height, nearest (most vertical) first
    let nu = 0;
    for (let k = 0; k < nv; k++) {
      const v = views[k];
      if (!at(v, E, N, Zc)) continue;
      const u0 = pr[0], v0 = pr[1];
      if (!at(v, E + cell, N, Zc)) continue;
      const ju = pr[0] - u0, jv = pr[1] - v0;
      if (!at(v, E, N + cell, Zc)) continue;
      const ku = pr[0] - u0, kv = pr[1] - v0;
      Jxu[k] = ju; Jxv[k] = jv; Jyu[k] = ku; Jyv[k] = kv;
      Eu[k] = half * (Math.abs(ju) + Math.abs(ku)) + 1; Ev[k] = half * (Math.abs(jv) + Math.abs(kv)) + 1;
      if (!inside(k, E, N, Zc)) continue;
      const d = (v.C[0] - E) ** 2 + (v.C[1] - N) ** 2;
      let q = nu++;
      while (q > 0 && dist[q - 1] > d) { use[q] = use[q - 1]; dist[q] = dist[q - 1]; q--; }
      use[q] = k; dist[q] = d;
    }
    if (nu < minViews) continue;
    if (nu > MAXC) nu = MAXC;
    const r = use[0], kc = Math.min(3, nu - 1);
    let best = -2, bk = -1;
    for (let q = 0; q < nz; q++) {
      const Z = Zc + lo + q * dz;
      sc[q] = -2;
      // the reference patch, zero mean and unit norm
      if (!inside(r, E, N, Z)) continue;
      const V = views[r];
      let s = 0, s2 = 0, m = 0;
      for (let b = -half; b <= half; b++) for (let a = -half; a <= half; a++) {
        const x = sample(V.img, V.pw, pr[0] + a * Jxu[r] + b * Jyu[r], pr[1] + a * Jxv[r] + b * Jyv[r]);
        ref[m++] = x; s += x; s2 += x * x;
      }
      const mean = s / np, vr = s2 - s * mean;
      if (vr < np * 4) continue; // no texture
      const inv = 1 / Math.sqrt(vr);
      for (let t = 0; t < np; t++) ref[t] = (ref[t] - mean) * inv;
      // NCC of the other photos that see it at this height; the score is the mean of the best three
      let t1 = -2, t2 = -2, t3 = -2, n = 0;
      for (let u = 1; u < nu; u++) {
        const k = use[u];
        if (!inside(k, E, N, Z)) continue;
        const W = views[k];
        let ps = 0, ps2 = 0, pc = 0, t = 0;
        for (let b = -half; b <= half; b++) for (let a = -half; a <= half; a++, t++) {
          const x = sample(W.img, W.pw, pr[0] + a * Jxu[k] + b * Jyu[k], pr[1] + a * Jxv[k] + b * Jyv[k]);
          ps += x; ps2 += x * x; pc += x * ref[t];
        }
        const pv = ps2 - ps * ps / np;
        const nc = pv > 1e-6 ? pc / Math.sqrt(pv) : 0;
        n++;
        if (nc > t1) { t3 = t2; t2 = t1; t1 = nc; } else if (nc > t2) { t3 = t2; t2 = nc; } else if (nc > t3) t3 = nc;
      }
      if (!n) continue;
      // photos that see the cell but not the patch at this height count as disagreeing (else
      // heights that fewer photos see would win)
      const v = (t1 + (kc > 1 && n > 1 ? t2 : 0) + (kc > 2 && n > 2 ? t3 : 0)) / kc;
      sc[q] = v;
      if (v > best) { best = v; bk = q; }
    }
    if (bk < 0) continue;
    // the best must stand out from any other peak at another height (along a straight edge
    // parallel to the flight line every height looks alike)
    let far = -2;
    for (let q = 0; q < nz; q++) {
      if (q >= bk - 2 && q <= bk + 2) continue;
      const v = sc[q];
      if (v > far && (q === 0 || v >= sc[q - 1]) && (q === nz - 1 || v >= sc[q + 1])) far = v;
    }
    // sub-step: parabola through the best and its neighbours
    let off = 0;
    if (bk > 0 && bk < nz - 1 && sc[bk - 1] > -2 && sc[bk + 1] > -2) {
      const d = sc[bk - 1] - 2 * best + sc[bk + 1];
      if (d < 0) off = Math.max(-0.5, Math.min(0.5, 0.5 * (sc[bk - 1] - sc[bk + 1]) / d));
    }
    z[c] = Zc + lo + (bk + off) * dz;
    score[c] = best - far < unique ? -1 : best;
  }
  return { z, score };
}

/** 3×3 median of the measured cells (score ≥ min); cells far from it, or unmeasured, take fallback. */
export function cleanLevel(z, score, w, h, min, tol, fallback) {
  const out = new Float32Array(w * h), ok = new Uint8Array(w * h);
  const nb = new Float64Array(9);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const c = j * w + i;
    let n = 0;
    for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
      const x = i + a, y = j + b;
      if (x < 0 || y < 0 || x >= w || y >= h) continue;
      const k = y * w + x;
      if (score[k] >= min) nb[n++] = z[k];
    }
    if (score[c] < min || n < 4) { out[c] = fallback[c]; continue; }
    const m = nb.subarray(0, n).sort()[n >> 1];
    if (Math.abs(z[c] - m) > tol) { out[c] = m; continue; }
    out[c] = z[c]; ok[c] = 1;
  }
  return { z: out, ok };
}

/** Bilinear upsampling of a level's heights to the next finer level (half the cell). */
function upsample(zc, cw, ch, w, h) {
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const fx = Math.min(cw - 1, i / 2), fy = Math.min(ch - 1, j / 2);
    const x = Math.min(cw - 2, Math.floor(fx)), y = Math.min(ch - 2, Math.floor(fy)), tx = fx - x, ty = fy - y, k = y * cw + x;
    out[j * w + i] = (zc[k] * (1 - tx) + zc[k + 1] * tx) * (1 - ty) + (zc[k + cw] * (1 - tx) + zc[k + cw + 1] * tx) * ty;
  }
  return out;
}

/**
 * The dense surface of one tile, as steps: yields each level's search ({ g, zc, lo, hi, dz, views,
 * l }) and takes { z, score } back (from denseLevel, or the GPU). job: { x0, y0, cell, w, h,
 * levels, down, up, surface (tie-point surface around the tile), and the filter: minScore, unique,
 * minViews (see denseLevel), agree (steps a height may be off its neighbours' median) }; views: [{ id, K, R, C,
 * rgba, pw, ph, ox, oy, s }] (crops as for drawing, at about a pixel per cell).
 * Returns { z (w·h heights), score (Uint8, 0 = not measured, else 1 + 254·NCC), rgb (3 per cell) }.
 */
export function* denseSteps(job, views) {
  const { x0, y0, cell, w, h } = job;
  const minScore = job.minScore ?? 0.5, agree = job.agree ?? 2;
  const hf = heightFn(job.surface);
  const vs = views.map((v) => {
    const grey = rgbaToGray(v.rgba, v.pw, v.ph);
    const pyr = [{ data: grey, w: v.pw, h: v.ph }];
    for (let l = 1; l < job.levels; l++) { const p = pyr[l - 1]; if (Math.min(p.w, p.h) < 16) break; pyr.push(downsample2(p.data, p.w, p.h)); }
    return { ...v, r2: validR2(v.K), pyr };
  });
  let prev = null, res = null, clean = null;
  for (const L of denseLevels(job)) {
    const g = { x0, y0, cell: L.cell, w: L.w, h: L.h, unique: job.unique ?? UNIQUE, minViews: job.minViews ?? 3 };
    let zc, lo, hi;
    if (!prev) {
      zc = new Float32Array(L.w * L.h);
      for (let j = 0; j < L.h; j++) for (let i = 0; i < L.w; i++) zc[j * L.w + i] = hf(x0 + i * L.cell, y0 + j * L.cell);
      lo = -job.down; hi = job.up;
    } else {
      zc = upsample(prev.z, prev.w, prev.h, L.w, L.h);
      lo = -2 * prev.cell; hi = 2 * prev.cell;
    }
    const dz = Math.max(L.cell, (hi - lo) / (MAXZ - 1));
    res = yield { g, zc, lo, hi, dz, l: L.l, views: vs.map((v) => viewAt(v, L.l)) };
    clean = cleanLevel(res.z, res.score, L.w, L.h, minScore, agree * dz, zc);
    prev = { z: clean.z, w: L.w, h: L.h, cell: L.cell };
  }
  // colour of each measured cell: from the most vertical photo that sees it
  const z = clean.z, score = new Uint8Array(w * h), rgb = new Uint8Array(w * h * 3);
  const pr = new Float64Array(3);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const c = j * w + i;
    if (!clean.ok[c]) continue;
    score[c] = 1 + Math.round(254 * Math.max(0, Math.min(1, res.score[c])));
    const E = x0 + i * cell, N = y0 + j * cell;
    let best = null, bd = Infinity;
    for (const v of vs) {
      if (!project(v.K, v.R, v.C, E, N, z[c], v.r2, pr)) continue;
      const u = (pr[0] - v.ox + 0.5) * v.s - 0.5, q = (pr[1] - v.oy + 0.5) * v.s - 0.5;
      if (u < 0 || q < 0 || u > v.pw - 1 || q > v.ph - 1) continue;
      const d = (v.C[0] - E) ** 2 + (v.C[1] - N) ** 2;
      if (d < bd) { bd = d; best = [v, Math.round(u), Math.round(q)]; }
    }
    if (best) { const [v, u, q] = best, k = (q * v.pw + u) * 4; rgb[3 * c] = v.rgba[k]; rgb[3 * c + 1] = v.rgba[k + 1]; rgb[3 * c + 2] = v.rgba[k + 2]; }
  }
  const d = drawSurface(z, clean.ok, w, h, cell, z, smoothCells(cell));
  return { z, zs: d.z, rel: d.rel, score, rgb };
}

/**
 * The surface to draw the map on, from the measured heights: a 5×5 median of the measured cells,
 * holes filled smoothly from around them, then smoothed: lightly where neighbouring measurements
 * agree (ground, roofs, kerbs keep their shape), strongly where they scatter (tree crowns, where
 * height noise would otherwise turn into swirls in the map). sigma: the strong smoothing, in cells.
 */
export function drawSurface(z, ok, w, h, cell, fallback, sigma) {
  // reliability: the share of measured cells within about 0.3 m, mapped to 0..1 and smoothed
  const rad = Math.max(2, Math.round(0.3 / cell));
  const box = (src, r) => {
    const I = new Float64Array((w + 1) * (h + 1)), o = new Float32Array(w * h);
    for (let j = 0; j < h; j++) { let row = 0; for (let i = 0; i < w; i++) { row += src[j * w + i]; I[(j + 1) * (w + 1) + i + 1] = I[j * (w + 1) + i + 1] + row; } }
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const xa = Math.max(0, i - r), xb = Math.min(w, i + r + 1), ya = Math.max(0, j - r), yb = Math.min(h, j + r + 1);
      o[j * w + i] = (I[yb * (w + 1) + xb] - I[ya * (w + 1) + xb] - I[yb * (w + 1) + xa] + I[ya * (w + 1) + xa]) / ((xb - xa) * (yb - ya));
    }
    return o;
  };
  const rho = box(ok, rad);
  // (smooth ground, grass, is often only measured in every second or third cell, and is reliable)
  for (let k = 0; k < w * h; k++) rho[k] = Math.max(0, Math.min(1, (rho[k] - 0.15) / 0.25));
  const zm = new Float32Array(w * h).fill(NaN), nb = new Float64Array(25);
  let n = 0;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    let m = 0;
    for (let b = -2; b <= 2; b++) for (let a = -2; a <= 2; a++) {
      const x = i + a, y = j + b;
      if (x < 0 || y < 0 || x >= w || y >= h || !ok[y * w + x]) continue;
      nb[m++] = z[y * w + x];
    }
    if (m >= 6) { zm[j * w + i] = nb.subarray(0, m).sort()[m >> 1]; n++; }
  }
  const zf = n > 0.01 * w * h ? pushPullFill(zm, w, h) : fallback;
  const g1 = gaussBlur(zf, w, h, 1), g2 = gaussBlur(zf, w, h, sigma);
  // roughness: mean of |zf − g1| (capped, so that a clean step contributes little) over 9×9
  const cap = 3 * cell, I = new Float64Array((w + 1) * (h + 1));
  for (let j = 0; j < h; j++) {
    let row = 0;
    for (let i = 0; i < w; i++) { row += Math.min(cap, Math.abs(zf[j * w + i] - g1[j * w + i])); I[(j + 1) * (w + 1) + i + 1] = I[j * (w + 1) + i + 1] + row; }
  }
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const xa = Math.max(0, i - 4), xb = Math.min(w, i + 5), ya = Math.max(0, j - 4), yb = Math.min(h, j + 5);
    const R = (I[yb * (w + 1) + xb] - I[ya * (w + 1) + xb] - I[yb * (w + 1) + xa] + I[ya * (w + 1) + xa]) / ((xb - xa) * (yb - ya));
    const t = Math.max(0, Math.min(1, (R / cell - 0.5) / 1.5));
    out[j * w + i] = g1[j * w + i] * (1 - t) + g2[j * w + i] * t;
    // where neighbouring heights scatter, the measurements don't count as reliable either
    rho[j * w + i] *= 1 - t;
  }
  // only reliable areas at least about a metre across count (an opening): a patch of ground seen
  // through a gap in a tree would make a steep pit, which the photos see as treetops
  const re = Math.max(2, Math.round(0.5 / cell));
  const relF = box(minMax(minMax(rho, w, h, re, Math.min), w, h, re, Math.max), rad), rel = new Uint8Array(w * h);
  for (let k = 0; k < w * h; k++) rel[k] = Math.round(255 * relF[k]);
  return { z: out, rel };
}

/** Minimum or maximum (f) over a square of radius r (separable). */
function minMax(src, w, h, r, f) {
  const t = new Float32Array(w * h), o = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    let m = src[j * w + i];
    for (let a = Math.max(0, i - r); a <= Math.min(w - 1, i + r); a++) m = f(m, src[j * w + a]);
    t[j * w + i] = m;
  }
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    let m = t[j * w + i];
    for (let b = Math.max(0, j - r); b <= Math.min(h - 1, j + r); b++) m = f(m, t[b * w + i]);
    o[j * w + i] = m;
  }
  return o;
}

/**
 * The surface the map is drawn on, for the whole grid: the fine surface of drawSurface where the
 * measurements are reliable (rel), elsewhere a gentle one through the measured heights (their
 * median per block of about 25 cm, smoothed over about SOFT metres), as the tie-point surface is:
 * in tree crowns the scattered heights would otherwise smear the map. With base(i, j) (the
 * tie-point surface at a cell), the gentle surface is base plus the smoothed difference of the
 * measurements from it, which fades to base where few blocks around were measured (map edges,
 * water, dense trees): a few stray heights there are not spread across the gap. Where the
 * measurements aren't reliable it doesn't go below base: what the photos can't measure is mostly
 * tree crowns, which the tie points partly have.
 */
export function blendSurface(S, zfine, rel, zmeas, ok, fallback, base = null) {
  const { w, h, cell } = S;
  const k = Math.max(1, Math.round(0.25 / cell)), cw = Math.ceil(w / k), ch = Math.ceil(h / k);
  const cz = new Float32Array(cw * ch).fill(NaN), buf = [];
  for (let J = 0; J < ch; J++) for (let I = 0; I < cw; I++) {
    buf.length = 0;
    for (let j = J * k; j < Math.min(h, J * k + k); j++) for (let i = I * k; i < Math.min(w, I * k + k); i++) if (ok[j * w + i]) buf.push(zmeas[j * w + i]);
    // (an eighth of the block measured, at least two cells unless the block is a single cell)
    if (buf.length && buf.length >= Math.min(2, k * k) && buf.length >= (k * k) / 8) cz[J * cw + I] = buf.sort((a, b) => a - b)[buf.length >> 1];
  }
  let any = false;
  for (let q = 0; q < cw * ch; q++) if (cz[q] === cz[q]) { any = true; break; }
  if (!any) return fallback;
  const sig = Math.max(1, SOFT / (k * cell));
  let sm;
  if (base) {
    // the measurements' difference from the tie points, averaged with weight, shrunk where sparse
    const r = new Float32Array(cw * ch), m = new Float32Array(cw * ch);
    for (let J = 0; J < ch; J++) for (let I = 0; I < cw; I++) {
      const q = J * cw + I;
      if (cz[q] === cz[q]) { r[q] = cz[q] - base(Math.min(w - 1, I * k + (k >> 1)), Math.min(h - 1, J * k + (k >> 1))); m[q] = 1; }
    }
    const br = gaussBlur(r, cw, ch, sig), bm = gaussBlur(m, cw, ch, sig);
    sm = new Float32Array(cw * ch);
    for (let q = 0; q < cw * ch; q++) sm[q] = br[q] / (bm[q] + SPARSE);
  } else sm = gaussBlur(pushPullFill(cz, cw, ch), cw, ch, sig);
  const out = new Float32Array(w * h);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const fx = Math.min(cw - 1, Math.max(0, (i + 0.5) / k - 0.5)), fy = Math.min(ch - 1, Math.max(0, (j + 0.5) / k - 0.5));
    const x = Math.min(cw - 2, Math.floor(fx)), y = Math.min(ch - 2, Math.floor(fy));
    let g;
    if (cw < 2 || ch < 2) g = sm[0];
    else { const tx = fx - x, ty = fy - y, q = y * cw + x; g = (sm[q] * (1 - tx) + sm[q + 1] * tx) * (1 - ty) + (sm[q + cw] * (1 - tx) + sm[q + cw + 1] * tx) * ty; }
    const t = rel[j * w + i] / 255;
    if (!base) { out[j * w + i] = zfine[j * w + i] * t + g * (1 - t); continue; }
    // tree crowns the photos can't measure get the ground around them (or seen through gaps) from
    // the fill: unless the measurements are reliable, never lower than the tie points, which sit on
    // the treetops as well as the ground (by up to 10 m × rel below them as they become reliable)
    const b = base(i, j);
    out[j * w + i] = Math.max(zfine[j * w + i] * t + (g + b) * (1 - t), b - 10 * t);
  }
  return out;
}
/** blendSurface: where the measured share of blocks nearby falls below about this, follow the tie points. */
const SPARSE = 0.15;

/** The strong smoothing of drawSurface, in cells: about 0.6 m. */
export const smoothCells = (cell) => Math.max(3, Math.min(24, 0.6 / cell));

/** denseSteps on the CPU. */
export function denseTile(job, views) {
  const g = denseSteps(job, views);
  let r = g.next();
  while (!r.done) { const q = r.value; r = g.next(denseLevel(q.g, q.zc, q.lo, q.hi, q.dz, q.views)); }
  return r.value;
}
