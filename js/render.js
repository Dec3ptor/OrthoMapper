// Orthorectification and mosaicking of one output chunk (Web Mercator pixel grid).
// Each output pixel -> lat/lon -> local ENU -> surface height -> projected into every candidate
// photo (with lens distortion). The most vertical view wins (least relief lean); seams are blended
// either by a narrow soft-min feather or by multi-band (Laplacian pyramid) blending.
import { pxToLonLat, LocalFrame, insideFn } from './geo.js';
import { project, validR2 } from './camera.js';
import { heightFn } from './surface.js';
import { seamShare } from './seams.js';
import { correction, NPHI } from './color.js';

function sampleBilinearRGB(d, w, h, x, y, out) {
  const x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0;
  const x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1);
  const a = (y0 * w + x0) * 4, b = (y0 * w + x1) * 4, c = (y1 * w + x0) * 4, e = (y1 * w + x1) * 4;
  const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
  out[0] = d[a] * w00 + d[b] * w10 + d[c] * w01 + d[e] * w11;
  out[1] = d[a + 1] * w00 + d[b + 1] * w10 + d[c + 1] * w01 + d[e + 1] * w11;
  out[2] = d[a + 2] * w00 + d[b + 2] * w10 + d[c + 2] * w01 + d[e + 2] * w11;
}
function cubicW(t, o) {
  // Catmull-Rom (a = -0.5)
  const t2 = t * t, t3 = t2 * t;
  o[0] = -0.5 * t3 + t2 - 0.5 * t;
  o[1] = 1.5 * t3 - 2.5 * t2 + 1;
  o[2] = -1.5 * t3 + 2 * t2 + 0.5 * t;
  o[3] = 0.5 * t3 - 0.5 * t2;
}
const wx = new Float64Array(4), wy = new Float64Array(4);
function sampleBicubicRGB(d, w, h, x, y, out) {
  const x0 = Math.floor(x), y0 = Math.floor(y);
  if (x0 < 1 || y0 < 1 || x0 > w - 3 || y0 > h - 3) return sampleBilinearRGB(d, w, h, Math.min(w - 1, Math.max(0, x)), Math.min(h - 1, Math.max(0, y)), out);
  cubicW(x - x0, wx); cubicW(y - y0, wy);
  let r = 0, g = 0, b = 0;
  for (let j = 0; j < 4; j++) {
    const row = (y0 - 1 + j) * w;
    let rr = 0, gg = 0, bb = 0;
    for (let i = 0; i < 4; i++) { const k = (row + x0 - 1 + i) * 4; rr += d[k] * wx[i]; gg += d[k + 1] * wx[i]; bb += d[k + 2] * wx[i]; }
    r += rr * wy[j]; g += gg * wy[j]; b += bb * wy[j];
  }
  out[0] = r; out[1] = g; out[2] = b;
}

/**
 * What drawing a chunk starts from, the same for the CPU and the GPU (see gpurender.js): the
 * chunk with its margin (W × H), ENU on a coarse node grid (bilinear in between: the error is
 * micrometres at this spacing), the height and mask lookups, and the photos that see part of it.
 */
export function chunkSetup(job, pixels) {
  const { z, px0, py0, w, h, opts = {} } = job;
  const multiband = opts.blend === 'multiband';
  const margin = multiband ? (opts.margin ?? 64) : 0;
  const W = w + 2 * margin, H = h + 2 * margin;
  const frame = new LocalFrame(job.frame.lat0, job.frame.lon0, job.frame.h0);
  const hf = heightFn(job.surface);
  const maskF = job.mask ? heightFn(job.mask) : null;
  const inArea = job.area ? insideFn(job.area) : null;
  const G = 16, gw = Math.ceil(W / G) + 1, gh = Math.ceil(H / G) + 1;
  const nE = new Float64Array(gw * gh), nN = new Float64Array(gw * gh);
  for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
    const ll = pxToLonLat(px0 - margin + gx * G + 0.5, py0 - margin + gy * G + 0.5, z);
    const e = frame.toENU(ll[1], ll[0], frame.h0);
    nE[gy * gw + gx] = e[0]; nN[gy * gw + gx] = e[1];
  }
  // keep only photos that see part of this chunk
  const imgs = [];
  for (const im of job.images) {
    const px = pixels.get(im.id);
    if (!px) continue;
    const r2 = validR2(im.K), s = px.s ?? px.w / im.K.w, ox = px.ox || 0, oy = px.oy || 0;
    const x0 = ox, y0 = oy, x1 = ox + px.w / s, y1 = oy + px.h / s;
    // node projections; a photo touching the chunk only between nodes is caught by padding the
    // test with the node spacing measured in photo pixels
    let hit = false, step = 32, pu = NaN, pv = NaN;
    for (let k = 0; k < gw * gh && !hit; k++) {
      const pr = project(im.K, im.R, im.C, nE[k], nN[k], hf(nE[k], nN[k]), r2);
      if (!pr) { pu = NaN; continue; }
      if (k % gw && pu === pu) step = Math.max(step, Math.abs(pr[0] - pu) + Math.abs(pr[1] - pv));
      pu = pr[0]; pv = pr[1];
      if (pr[0] > x0 - step && pr[1] > y0 - step && pr[0] < x1 + step && pr[1] < y1 + step) hit = true;
    }
    if (hit) imgs.push({ ...im, d: px.data, pw: px.w, ph: px.h, s, ox, oy, r2, taper: Math.max(2, im.K.w * (opts.edgeTaper ?? 0.03)) });
  }
  // true ortho: where each photo sees the ground (see seenGrid)
  let vis = null;
  if (job.occl) {
    let e0 = Infinity, n0 = Infinity, e1 = -Infinity, n1 = -Infinity;
    for (let k = 0; k < gw * gh; k++) { e0 = Math.min(e0, nE[k]); e1 = Math.max(e1, nE[k]); n0 = Math.min(n0, nN[k]); n1 = Math.max(n1, nN[k]); }
    vis = seenFrame(job.occl, e0, n0, e1, n1);
    if (vis) for (const im of imgs) im.seen = seenGrid(im, job.occl, vis);
  }
  return { multiband, margin, W, H, G, gw, gh, nE, nN, hf, maskF, inArea, imgs, vis };
}

/** Depth that stands for "nothing in front" (finite: the GPU has no infinities). */
export const FAR = 3.0e38;

/**
 * The part of the occluder grid S over a chunk (ENU bounds, plus a cell): { i0, j0, w, h, x0, y0,
 * cell } for the visibility grids of seenGrid, or null when S doesn't reach it.
 */
export function seenFrame(S, e0, n0, e1, n1) {
  const i0 = Math.max(0, Math.floor((e0 - S.x0) / S.cell) - 1), j0 = Math.max(0, Math.floor((n0 - S.y0) / S.cell) - 1);
  const i1 = Math.min(S.w - 1, Math.ceil((e1 - S.x0) / S.cell) + 1), j1 = Math.min(S.h - 1, Math.ceil((n1 - S.y0) / S.cell) + 1);
  if (i1 - i0 < 1 || j1 - j0 < 1) return null;
  return { i0, j0, w: i1 - i0 + 1, h: j1 - j0 + 1, x0: S.x0 + i0 * S.cell, y0: S.y0 + j0 * S.cell, cell: S.cell };
}

/**
 * True ortho: where a photo sees the ground, on the cells of frame F (see seenFrame) of the
 * occluder grid S (with zref, about the ground's height): 1 seen, 0 hidden behind something more
 * than a metre nearer (a tree, a building). The photo's depth buffer over S (nearest surface point
 * per bucket of about two cells) decides it, then specks under five cells across are dropped
 * either way, as the surface's own noise makes them.
 * Returns a Uint8Array of F.w × F.h, or null when the photo sees all of it.
 */
export function seenGrid(im, S, F) {
  const { x0, y0, cell, w, h, z } = S;
  // the depth buffer, in buckets of about two cells (full photo pixels, so that every block of the
  // map buckets a photo the same way), over the photo's crop
  const zref = S.zref ?? 0;
  const bs = Math.max(1, (2 * im.K.f * cell) / Math.max(1, im.C[2] - zref));
  const bu0 = Math.floor(im.ox / bs), bv0 = Math.floor(im.oy / bs);
  const bw = Math.floor((im.ox + im.pw / im.s) / bs) - bu0 + 1, bh = Math.floor((im.oy + im.ph / im.s) / bs) - bv0 + 1;
  const d = new Float32Array(bw * bh).fill(FAR), pr = new Float64Array(3);
  const bucket = (i, j) => {
    if (!project(im.K, im.R, im.C, x0 + i * cell, y0 + j * cell, z[j * w + i], im.r2, pr)) return -1;
    const bu = Math.floor(pr[0] / bs) - bu0, bv = Math.floor(pr[1] / bs) - bv0;
    return bu < 0 || bv < 0 || bu >= bw || bv >= bh ? -1 : bv * bw + bu;
  };
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const q = bucket(i, j);
    if (q >= 0 && pr[2] < d[q]) d[q] = pr[2];
  }
  // seen or not, cell by cell; things under tol tall hide nothing that matters
  const tol = Math.max(1, 0.3 + 3 * cell);
  const n = F.w * F.h, v = new Uint8Array(n).fill(1);
  let hidden = 0;
  for (let j = 0; j < F.h; j++) for (let i = 0; i < F.w; i++) {
    const q = bucket(F.i0 + i, F.j0 + j);
    if (q >= 0 && pr[2] > d[q] + tol) { v[j * F.w + i] = 0; hidden++; }
  }
  if (!hidden) return null;
  // drop specks: open then close the hidden part with 5 × 5 cells
  const t = new Uint8Array(n);
  const pass = (src, dst, val) => {
    // dst = 1 - val where any 5 × 5 neighbour of a cell is 1 - val, else val
    for (let j = 0; j < F.h; j++) for (let i = 0; i < F.w; i++) {
      let o = val;
      for (let b = Math.max(0, j - 2); b <= Math.min(F.h - 1, j + 2) && o === val; b++)
        for (let a = Math.max(0, i - 2); a <= Math.min(F.w - 1, i + 2); a++) if (src[b * F.w + a] !== val) { o = 1 - val; break; }
      dst[j * F.w + i] = o;
    }
  };
  pass(v, t, 0); pass(t, v, 1); // opening of the hidden (0) cells: erode them, then grow them back
  pass(v, t, 1); pass(t, v, 0); // closing: seen specks inside hidden areas go
  for (let q = 0; q < n; q++) if (!v[q]) return v;
  return null;
}

/** How much a photo sees the ground at (E, N): its seenGrid g on frame F, bilinear (0..1). */
export function seenAt(g, F, E, N) {
  const fx = Math.min(F.w - 1.001, Math.max(0, (E - F.x0) / F.cell)), fy = Math.min(F.h - 1.001, Math.max(0, (N - F.y0) / F.cell));
  const i = Math.floor(fx), j = Math.floor(fy), tx = fx - i, ty = fy - j, k = j * F.w + i;
  return (g[k] * (1 - tx) + g[k + 1] * tx) * (1 - ty) + (g[k + F.w] * (1 - tx) + g[k + F.w + 1] * tx) * ty;
}

/**
 * job: { z, px0, py0, w, h, frame:{lat0,lon0,h0}, surface, beta, images:[{id,K,R,C,rad,penalty}], opts }
 *   rad: { x, group } from solveRadiometry; beta: its shared view-geometry coefficients.
 * pixels: Map id -> { data: RGBA (Uint8ClampedArray), w, h, ox, oy, s }: a (possibly cropped and
 *   scaled) copy of the photo: stored pixel = (full-res pixel - (ox, oy) + 0.5) * s - 0.5.
 * job.area: the area to map ([[E, N], ...]): pixels outside it stay empty.
 * job.mask: coverage grid (see coverageMask); opts.trim keeps only the inside, and pixels inside
 *   that no photo sees are gaps: filled with opts.gapColor [r,g,b] when given, else left transparent.
 * Returns Uint8ClampedArray RGBA of w×h (alpha 0 where no photo covers the ground), with
 *   .gapFlags (Uint8Array w×h, 1 = gap) when there are gaps.
 */
/**
 * Render one chunk. pixels: Map id -> { data (RGBA), w, h, ox, oy, s } with the photo crops.
 * Returns RGBA (w × h), with .gapFlags when there are gaps.
 */
export function renderChunk(job, pixels) {
  const g = renderSteps(job, pixels);
  let r = g.next();
  while (!r.done) r = g.next(pixels.get(r.value).data);
  return r.value;
}

/**
 * renderChunk as steps, for photo crops loaded only when needed: pixels may give just where each
 * crop lies (w, h, ox, oy, s, no data). The generator then yields a photo's id when it needs its
 * pixels and takes them as the reply. Photos that turn out not to be needed are never asked for,
 * and the multi-band blend asks for one photo at a time and lets go of it once added.
 */
export function* renderSteps(job, pixels) {
  const { w, h, opts = {} } = job;
  const { multiband, margin, W, H, G, gw, gh, nE, nN, hf, maskF, inArea, imgs, vis: VF } = chunkSetup(job, pixels);
  // seam lines: which photo each part of the map comes from (see seams.js)
  const lab = job.labels || null, soft = opts.seamSoft ?? 0.5;
  const LI = new Int32Array(16), LW = new Float64Array(16);
  const trim = !!opts.trim && !!maskF;
  let gapFlags = null;
  const beta = job.beta || new Float64Array(NPHI * 8);
  const n = imgs.length;
  let out = new Uint8ClampedArray(w * h * 4);
  if (!n) return out;
  // feathering samples every photo at every pixel: all of them now (multi-band: one by one, later)
  if (!multiband) for (const im of imgs) if (!im.d) im.d = yield im.id;
  const tau = opts.sharp ?? 0.03;
  const sample = opts.interp === 'bicubic' ? sampleBicubicRGB : sampleBilinearRGB;
  const U = new Float64Array(n), V = new Float64Array(n), FU = new Float64Array(n), FV = new Float64Array(n);
  const Cst = new Float64Array(n), Tp = new Float64Array(n), Sh = new Float64Array(n);
  const CR = new Float64Array(n), CG = new Float64Array(n), CB = new Float64Array(n), WB = new Float64Array(n);
  // colour agreement between two samples: 1 when equal, falling off over ~opts.agree grey levels
  const s2 = 2 * (opts.agree ?? 24) ** 2;
  const agree = (dr, dg, db) => Math.exp(-(dr * dr + dg * dg + db * db) / (3 * s2));
  const rgb = new Float64Array(3), f = new Float64Array(NPHI);
  // per-pixel ground coordinates (kept for the multi-band pass)
  const PE = multiband ? new Float64Array(W * H) : null, PN = multiband ? new Float64Array(W * H) : null, PZ = multiband ? new Float32Array(W * H) : null;
  const bestIdx = multiband ? new Uint8Array(W * H).fill(255) : null;

  for (let y = 0; y < H; y++) {
    const gyf = y / G, gy0 = Math.min(gh - 2, Math.floor(gyf)), ty = gyf - gy0;
    for (let x = 0; x < W; x++) {
      const gxf = x / G, gx0 = Math.min(gw - 2, Math.floor(gxf)), tx = gxf - gx0;
      const k = gy0 * gw + gx0;
      const E = (nE[k] * (1 - tx) + nE[k + 1] * tx) * (1 - ty) + (nE[k + gw] * (1 - tx) + nE[k + gw + 1] * tx) * ty;
      const N = (nN[k] * (1 - tx) + nN[k + 1] * tx) * (1 - ty) + (nN[k + gw] * (1 - tx) + nN[k + gw + 1] * tx) * ty;
      if (inArea && !inArea(E, N)) continue;
      const inside = maskF ? maskF(E, N) >= 0.5 : true;
      if (trim && !inside) continue;
      const Z = hf(E, N);
      let cmin = Infinity, cnt = 0, best = -1;
      // true ortho: photos that see this spot of ground (when none do, all that look this way)
      for (let vis = !!VF; ; vis = false) {
        for (let i = 0; i < n; i++) {
          const im = imgs[i];
          Tp[i] = 0;
          const pr = project(im.K, im.R, im.C, E, N, Z, im.r2);
          if (!pr) continue;
          const us = (pr[0] - im.ox + 0.5) * im.s - 0.5, vs = (pr[1] - im.oy + 0.5) * im.s - 0.5;
          if (us < 0 || vs < 0 || us > im.pw - 1 || vs > im.ph - 1) continue;
          if (vis && im.seen && seenAt(im.seen, VF, E, N) < 0.5) continue;
          const edge = Math.min(pr[0], im.K.w - pr[0], pr[1], im.K.h - pr[1]) / im.taper;
          if (edge <= 0) continue;
          const t = edge >= 1 ? 1 : edge * edge * (3 - 2 * edge);
          const c = Math.hypot(E - im.C[0], N - im.C[1]) / Math.max(1, im.C[2] - Z) + (im.penalty || 0) + (1 - t) * 0.5;
          U[i] = us; V[i] = vs; FU[i] = pr[0]; FV[i] = pr[1]; Cst[i] = c; Tp[i] = Math.max(t, 1e-4); cnt++;
          if (c < cmin) { cmin = c; best = i; }
        }
        if (cnt || !vis) break;
      }
      if (!cnt) {
        // inside the mapped area but no photo sees it: a gap
        if (maskF && inside && x >= margin && y >= margin && x < margin + w && y < margin + h) (gapFlags ??= new Uint8Array(w * h))[(y - margin) * w + (x - margin)] = 1;
        continue;
      }
      // the photos' shares here from the seam map, sharpened so the hand-over is `soft` cells wide
      let useLab = false;
      if (lab) {
        const nl = seamShare(lab, E, N, LI, LW);
        let shMax = 0;
        for (let i = 0; i < n; i++) {
          Sh[i] = 0;
          if (!(Tp[i] > 0)) continue;
          for (let q = 0; q < nl; q++) if (LI[q] === imgs[i].id) { Sh[i] = Math.min(1, Math.max(0, 0.5 + (LW[q] - 0.5) / soft)); break; }
          if (Sh[i] > shMax) { shMax = Sh[i]; if (multiband) best = i; }
        }
        // the chosen photo doesn't reach this pixel (edge of its view): fall back to the geometry
        useLab = shMax > 0;
      }
      if (multiband) {
        const pidx = y * W + x;
        bestIdx[pidx] = best; PE[pidx] = E; PN[pidx] = N; PZ[pidx] = Z;
        continue;
      }
      // candidate colours (radiometrically corrected) and their seam weights
      let m = 0;
      for (let i = 0; i < n; i++) {
        if (!(Tp[i] > 0)) continue;
        const dc = Cst[i] - cmin;
        if (useLab ? !(Sh[i] > 0) : dc > 12 * tau) continue;
        const im = imgs[i];
        sample(im.d, im.pw, im.ph, U[i], V[i], rgb);
        const g = correction(im.rad, beta, im.K, im.C, E, N, Z, FU[i], FV[i], f) * (im.gain || 1);
        CR[m] = rgb[0] * g; CG[m] = rgb[1] * g; CB[m] = rgb[2] * g; WB[m] = Tp[i] * (useLab ? Sh[i] : Math.exp(-dc / tau)); m++;
      }
      // Photos are averaged only where they agree. Where they show different things (parallax at
      // trees and buildings the surface model doesn't capture, moving objects), averaging would leave
      // translucent ghosts: the colour backed by the most weight wins and the others fade out.
      let ref = 0;
      if (m > 1) {
        let bestS = -1;
        for (let a = 0; a < m; a++) {
          let s = 0;
          for (let b = 0; b < m; b++) s += WB[b] * agree(CR[a] - CR[b], CG[a] - CG[b], CB[a] - CB[b]);
          if (s > bestS) { bestS = s; ref = a; }
        }
      }
      let sr = 0, sg = 0, sb = 0, sw = 0;
      for (let b = 0; b < m; b++) {
        const wgt = WB[b] * (b === ref ? 1 : agree(CR[ref] - CR[b], CG[ref] - CG[b], CB[ref] - CB[b]));
        sr += wgt * CR[b]; sg += wgt * CG[b]; sb += wgt * CB[b]; sw += wgt;
      }
      const o = ((y - margin) * w + (x - margin)) * 4;
      out[o] = sr / sw; out[o + 1] = sg / sw; out[o + 2] = sb / sw; out[o + 3] = 255;
    }
  }
  if (multiband) out = yield* multibandSteps(imgs, bestIdx, PE, PN, PZ, beta, W, H, w, h, margin, opts.levels ?? 5, sample);
  if (gapFlags) {
    const c = opts.gapColor;
    if (c) for (let i = 0; i < w * h; i++) if (gapFlags[i]) { out[4 * i] = c[0]; out[4 * i + 1] = c[1]; out[4 * i + 2] = c[2]; out[4 * i + 3] = 255; }
    out.gapFlags = gapFlags;
  }
  return out;
}

// ---------- multi-band blending ----------
// The pyramid helpers write into buffers they are given (t: scratch of at least ⌈w/2⌉·h, o: the
// result), so a block reuses the same few buffers for every photo instead of allocating new ones:
// the garbage would otherwise pile up between collections, several times the block's own size.
function reduce(src, w, h, t = new Float32Array(Math.ceil(w / 2) * h), o = new Float32Array(Math.ceil(w / 2) * Math.ceil(h / 2))) {
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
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
function expand(src, W, H, w, h, t = new Float32Array(W * h), o = new Float32Array(w * h)) {
  // upsample to w×h (w ≈ 2W) with the same 5-tap kernel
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
/**
 * Fill pixels where mask=0 with a smooth extension of the valid ones (push-pull).
 * scratch: optional array the coarser levels' buffers are kept in, for calls of the same size.
 */
export function fillInvalid(ch, mask, w, h, scratch = null, depth = 0) {
  let any = false;
  for (let i = 0; i < w * h; i++) if (!mask[i]) { any = true; break; }
  if (!any || w * h <= 1) return;
  const W = Math.ceil(w / 2), H = Math.ceil(h / 2);
  let lv = scratch?.[depth];
  if (!lv || lv.c.length !== W * H) {
    lv = { c: new Float32Array(W * H), m: new Uint8Array(W * H) };
    if (scratch) scratch[depth] = lv;
  }
  const { c, m } = lv;
  for (let Y = 0; Y < H; Y++) for (let X = 0; X < W; X++) {
    let s = 0, k = 0;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      const x = 2 * X + dx, y = 2 * Y + dy;
      if (x < w && y < h && mask[y * w + x]) { s += ch[y * w + x]; k++; }
    }
    c[Y * W + X] = k ? s / k : 0; m[Y * W + X] = k ? 1 : 0;
  }
  let anyValid = false;
  for (let i = 0; i < W * H; i++) if (m[i]) { anyValid = true; break; }
  if (!anyValid) return;
  fillInvalid(c, m, W, H, scratch, depth + 1);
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

/** Multi-band blend of the photos chosen per pixel (bestIdx); imgs must carry their pixels (d). */
export function multibandBlend(...args) {
  const r = multibandSteps(...args).next();
  if (!r.done) throw new Error('multibandBlend: a photo has no pixels');
  return r.value;
}

function* multibandSteps(imgs, bestIdx, PE, PN, PZ, beta, W, H, w, h, margin, levels, sample) {
  const used = new Set();
  for (let i = 0; i < W * H; i++) if (bestIdx[i] !== 255) used.add(bestIdx[i]);
  const sizes = [[W, H]];
  for (let l = 1; l <= levels; l++) { const [a, b] = sizes[l - 1]; sizes.push([Math.ceil(a / 2), Math.ceil(b / 2)]); }
  // accumulators per level per channel
  const accum = sizes.map(([a, b]) => [new Float32Array(a * b), new Float32Array(a * b), new Float32Array(a * b)]);
  const wsum = sizes.map(([a, b]) => new Float32Array(a * b));
  const rgb = new Float64Array(3), f = new Float64Array(NPHI);
  // working buffers, the same for every photo: its colours and weights, their pyramids, scratch
  const N = W * H, mask = new Uint8Array(N), wt = new Float32Array(N);
  const ch = [new Float32Array(N), new Float32Array(N), new Float32Array(N)];
  const gws = sizes.map(([a, b], l) => (l ? new Float32Array(a * b) : wt));
  const pyr = sizes.map(([a, b], l) => (l ? new Float32Array(a * b) : null));
  const tmp = new Float32Array(Math.ceil(W / 2) * H), up = new Float32Array(N), fill = [];
  for (const i of used) {
    const im = imgs[i], lazy = !im.d;
    if (lazy) im.d = yield im.id;
    mask.fill(0); wt.fill(0);
    for (const c of ch) c.fill(0);
    for (let p = 0; p < N; p++) {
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
    if (lazy) im.d = null; // its pixels are all sampled: let them go before the next photo is loaded
    for (const c of ch) fillInvalid(c, mask, W, H, fill);
    // Gaussian pyramid of weights; Laplacian of colours
    for (let l = 1; l <= levels; l++) reduce(gws[l - 1], sizes[l - 1][0], sizes[l - 1][1], tmp, gws[l]);
    for (let c = 0; c < 3; c++) {
      let cur = ch[c];
      for (let l = 0; l <= levels; l++) {
        const [a, b] = sizes[l];
        let lap;
        if (l < levels) {
          const nxt = reduce(cur, a, b, tmp, pyr[l + 1]);
          lap = expand(nxt, sizes[l + 1][0], sizes[l + 1][1], a, b, tmp, up);
          for (let p = 0; p < a * b; p++) lap[p] = cur[p] - lap[p];
          cur = nxt;
        } else lap = cur;
        const A = accum[l][c], Wl = gws[l];
        for (let p = 0; p < a * b; p++) A[p] += lap[p] * Wl[p];
        if (c === 0) { const S = wsum[l]; for (let p = 0; p < a * b; p++) S[p] += Wl[p]; }
      }
    }
  }
  // normalise and collapse (into the working buffers, free now)
  const res = [];
  for (let c = 0; c < 3; c++) {
    let cur = null;
    for (let l = levels; l >= 0; l--) {
      const [a, b] = sizes[l];
      const A = accum[l][c], S = wsum[l];
      const lvl = l ? pyr[l] : ch[c];
      for (let p = 0; p < a * b; p++) lvl[p] = S[p] > 1e-6 ? A[p] / S[p] : 0;
      if (cur) { expand(cur, sizes[l + 1][0], sizes[l + 1][1], a, b, tmp, up); for (let p = 0; p < a * b; p++) lvl[p] += up[p]; }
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
