// Worker entry point: heavy jobs run here so the page stays responsive.
import { rgbaToGray, buildPyramid, detectCorners, sharpnessScore, exposureStats } from './imgproc.js';
import { matchPair, matchPairWith, searchBatch, imageShift } from './match.js';
import { reconstruct } from './recon.js';
import { releaseScratch } from './ba.js';
import { finishAlignment } from './finish.js';
import { computeFootprints, enabledImages, pairMap } from './dataset.js';
import { buildSurface, fitPlane, coverageMask, heightFn } from './surface.js';
import { solveRadiometry, exposurePrior } from './color.js';
import { renderSteps, fillInvalid } from './render.js';
import { renderGPU } from './gpurender.js';
import { searchBatchGPU } from './gpumatch.js';
import { denseSteps, denseLevel, denseTile } from './dense.js';
import { denseLevelGPU } from './gpudense.js';
import { sweepGPU } from './gpumvs.js';
import { gpuStatus, freeGPUCaches } from './gpu.js';
import { LocalFrame, pxToLonLat, insideFn } from './geo.js';
import { project, validR2 } from './camera.js';
import { seamSamples, solveSeams } from './seams.js';
import { downsampleRGBA, encodeTile, decodeTile, freeCanvas } from './tiles.js';
import { deflateTile } from './tiff.js';
import { writeScratch, readScratch, fileScratch } from './scratch.js';
import { surfaceMesh } from './mesh.js';
import { depthMap, half } from './mvs.js';
import { pointsMesh } from './mesh3d.js';
import { faceViews, mergeViews, faceNeighbours, chooseLabels, atlasPlan } from './texture3d.js';
import { scaleIntrinsics } from './camera.js';
import { samplePreview, previewData, adaptFootprints, initSplats, prepareView, depthGuide, cropWindow } from './splat.js';
import { TrainingPages, pageAllowance } from './trainingPages.js';
import { surfaceGuide } from './splatSurface.js';
import { trainSplats, PRUNE, SURFACE_TRAINING } from './gpusplat.js';
import { mapLimit } from './pool.js';

const handlers = {
  gpuStatus: async () => ({ result: await gpuStatus() }),
  prep, match, shift, recon, reconFinish: finishAlignment, render, preview, pyramid, tiffTile, fillGaps, crop, dense,
  seamSamples: async (a) => {
    const grey = await greyOf({ grey: a.grey, ref: a.ref, file: a.file, w: a.gw, h: a.gh });
    const r = seamSamples({ ...a, grey });
    return { result: r, transfer: [r.idx.buffer, r.cost.buffer, r.samp.buffer] };
  },
  seams: ({ grid, photos, opts }) => { const ids = solveSeams(grid, photos, opts); return { result: ids, transfer: [ids.buffer] }; },
  // the 3D model's mesh, trimmed to the mapped ground (coverage ≥ 0.5) and the area to map
  mesh: ({ S, cov, area, bounds, maxCells, maxTris }, progress) => {
    const cf = cov ? heightFn(cov) : null, inA = area ? insideFn(area) : null;
    const inside = cf || inA ? (x, y) => (!cf || cf(x, y) >= 0.5) && (!inA || inA(x, y)) : null;
    let last = 0;
    const M = surfaceMesh(S, { bounds, inside, maxCells, maxTris, onProgress: (p) => { if (p - last >= 0.02 || p === 1) { last = p; progress(p); } } });
    return { result: M, transfer: [M.pos.buffer, M.idx.buffer] };
  },
  // full 3D (see model3d.js): a photo's depth map, the mesh of the fused points, which photos see
  // each triangle (a share of the photos), and the texture atlas's plan
  depth3d,
  mesh3d: ({ P, voxel, maxTris, closed }, progress) => {
    const M = pointsMesh(P, { voxel, maxTris, closed: !!closed, onProgress: throttle(progress) });
    return { result: M, transfer: [M.pos.buffer, M.idx.buffer] };
  },
  faceViews: ({ M, cams, raster }) => { const V = faceViews(M, cams, { raster }); return { result: V, transfer: [V.cam.buffer, V.score.buffer] }; },
  splat,
  atlas3d: ({ M, parts, cams, side }) => {
    const nt = M.idx.length / 3, V = mergeViews(parts, nt), nb = faceNeighbours(M.idx), lab = chooseLabels(V, nb, nt);
    const A = atlasPlan(M, lab, nb, cams, { side });
    A.draws = [...A.draws];
    return { result: A, transfer: [A.pos.buffer, A.idx.buffer, A.uv.buffer, A.labels.buffer] };
  },
};

/** progress(p), at most every 2% (and at the end). */
function throttle(progress) {
  let last = 0;
  return (p) => { if (p - last >= 0.02 || p === 1) { last = p; progress(p); } };
}

/**
 * A photo's depth map (mvs.js) from the match-size grey copies (halved halve times), with the
 * photo's colours at the map's size. ref, nbs: { grey (greyArg), K (full size), R, C }, ref.file.
 */
async function depth3d({ ref, nbs, halve = 0, dmin, dmax, zlo, zhi, minScore, maxDepths, gpu = false }, progress) {
  const load = async (v) => {
    let img = await greyOf(v.grey), w = v.grey.w, h = v.grey.h, K = { ...scaleIntrinsics(v.K, w / v.K.w), w, h };
    for (let k = 0; k < halve; k++) { img = half(img, w, h); w >>= 1; h >>= 1; K = { ...scaleIntrinsics(K, 0.5), w, h }; }
    return { img, w, h, K, R: v.R, C: v.C };
  };
  const R0 = await load(ref), N = [];
  for (const v of nbs) N.push(await load(v));
  const r = await depthMap({ ref: R0, nbs: N, dmin, dmax, zlo, zhi, minScore, maxDepths }, throttle(progress), gpu ? sweepGPU : null);
  const bmp = await createImageBitmap(ref.file, { resizeWidth: r.w, resizeHeight: r.h, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const [c, ctx] = canvas2d(r.w, r.h);
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const px = ctx.getImageData(0, 0, r.w, r.h).data, rgb = new Uint8Array(3 * r.w * r.h);
  freeCanvas(c);
  for (let p = 0; p < r.w * r.h; p++) { rgb[3 * p] = px[4 * p]; rgb[3 * p + 1] = px[4 * p + 1]; rgb[3 * p + 2] = px[4 * p + 2]; }
  return { result: { depth: r.depth, rgb, w: r.w, h: r.h, K: R0.K, gpu: r.gpu, gpuError: r.gpuError }, transfer: [r.depth.buffer, rgb.buffer] };
}

/**
 * Gaussian splats (splat.js, gpusplat.js): each photo scaled to at most `side` pixels, undistorted
 * and masked to where the points are, the first splats from the points, then training on the GPU.
 */
async function splat({ plus = false, pageSession = null, previewLimit = 0, views, pts, init, side, steps, maxN, extent, box, budget = Infinity, decodedBudget = budget, adaptive = false, surface = false, meshReady = false, prune = false, errGrow = false, depth = 0, sh = false, crop = true, shorten = null, poses = false }, progress) {
  // the photos as they are while all fit the budget; else each kept as a JPEG and its mask, made
  // whole when its turn comes (the last ones used kept, up to the budget)
  // (each photo cropped to the area's window, splat.js cropWindow, then scaled to the size: the
  // window's position taken off the principal point, the lens's distortion the same)
  const onPreview = !previewLimit ? null : (sample, total, step) => {
    const D = previewData(sample, total);
    progress({ preview: { D, total, step, steps }, f: step ? 0.03 + 0.97 * step / steps : 0 }, [D.buffer]);
  };
  function initialise() {
    const data = initSplats(init, init.n);
    if (adaptive) adaptFootprints(data.S, data.n, init.spacing, init.sampleRatio);
    return data;
  }
  // Without previews defer allocation until the photo decoders have finished.
  const seed = onPreview ? initialise() : null;
  if (seed?.n) onPreview(samplePreview(seed.S, seed.n, previewLimit), seed.n, 0);
  const wins = views.map((v) => (crop ? cropWindow(v.K, v.R, v.C, pts) : null));
  const originals = views.length;
  if (adaptive && crop && steps >= 300 && originals >= 4) {
    views = views.slice();
    // Spread detail crops across the flight. Never replace an original view.
    const stride = Math.max(4, Math.ceil(originals / 24));
    for (let i = Math.floor(stride / 2); i < originals; i += stride) {
      const v = views[i], win = cropWindow(v.K, v.R, v.C, pts, { detailSide: side });
      if (win) { views.push(v); wins.push(win); }
    }
  }
  const Ks = views.map((v, i) => {
    const c = wins[i];
    if (!c) return scaleIntrinsics(v.K, Math.min(1, side / Math.max(v.K.w, v.K.h)));
    return scaleIntrinsics({ ...v.K, w: c.cw, h: c.ch, cx: v.K.cx - c.sx, cy: v.K.cy - c.sy }, Math.min(1, side / Math.max(c.cw, c.ch)));
  });
  const overflow = Ks.reduce((a, K) => a + K.w * K.h * 4, 0) > decodedBudget;
  const pages = overflow && plus ? new TrainingPages(pageSession, decodedBudget, await pageAllowance()) : null;
  const store = overflow && !plus ? new PhotoStore(decodedBudget) : null;
  if (plus) freeGPUCaches();
  // (three photos decoded at a time where memory allows: a drone photo takes a while to decode)
  const t0 = performance.now();
  let ready = 0;
  const prepared = await mapLimit(views, decodedBudget >= 512e6 ? 3 : 1, async (v, i) => {
    const K = Ks[i], w = K.w, h = K.h;
    const win = wins[i], o = { resizeWidth: w, resizeHeight: h, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' };
    const decode = async () => {
      const bmp = await (win ? createImageBitmap(v.file, win.sx, win.sy, win.cw, win.ch, o) : createImageBitmap(v.file, o));
      let canvas, rgba;
      try {
        const [c, ctx] = canvas2d(w, h);
        canvas = c;
        ctx.drawImage(bmp, 0, 0);
        rgba = ctx.getImageData(0, 0, w, h).data;
      } finally {
        bmp.close();
        if (canvas) freeCanvas(canvas);
      }
      return prepareView(rgba, w, h, K, v.R, v.C, pts);
    };
    const view = { detail: i >= originals, cam: { f: K.f, cx: K.cx, cy: K.cy, w, h, R: v.R, C: v.C }, img: null };
    if (pages) pages.attach(view, i, decode);
    else view.img = await decode();
    if (store) await store.pack(view);
    progress((0.03 * ++ready) / views.length);
    return view;
  });
  const { S, n } = seed || initialise();
  // Duplicate crops are not independent camera votes.
  const guide3d = (surface || adaptive) && originals >= 3
    ? surfaceGuide(init, prepared.slice(0, originals).map(v => v.cam), { plus }) : null;
  const prep = performance.now() - t0;
  let last = 0;
  freeGPUCaches(); // (what earlier jobs here kept on the GPU)
  // (the depth guide: each photo's targets from the points, depth its weight; splat.js depthGuide)
  const guide = depth > 0 ? depthGuide(init.xyz, init.n, prepared.map((v) => v.cam), { spacing: init.spacing || 0.05, weight: depth }) : null;
  if (guide && plus) guide.paged = true;
  let r;
  try {
    r = await trainSplats(prepared, S, n, { onPreview, previewLimit, steps, maxN, extent, box, adaptive, surface: guide3d, meshReady: meshReady ? SURFACE_TRAINING : null, prune: prune ? PRUNE : null, errGrow, depth: guide, sh, shorten, poses, onProgress: (f) => { if (f - last >= 0.01 || f === 1) { last = f; progress(0.03 + 0.97 * f); } } });
  } finally {
    if (pages) await pages.release();
  }
  if (pages) r.pages = pages.stats;
  if (surface && guide3d) {
    const data = guide3d.finish(r.S, r.n);
    r.surface = { ...data, removed: r.timing.removed || 0, flattened: r.timing.flattened || 0 };
  }
  r.detailCrops = views.length - originals;
  r.side = Math.max(...Ks.map((K) => Math.max(K.w, K.h)));
  // (how much more detail the crops gave: the photos' pixels a metre against the whole frames scaled)
  const gain = views.map((v, i) => Ks[i].f / (v.K.f * Math.min(1, side / Math.max(v.K.w, v.K.h))));
  r.cropGain = wins.some(Boolean) ? gain.reduce((a, b) => a + b, 0) / gain.length : 1;
  if (r.timing) r.timing.prep = prep;
  return { result: r, transfer: [r.S.buffer, ...(r.surface ? [r.surface.confidence.buffer, r.surface.fill.buffer] : []), ...(r.H ? [r.H.buffer] : [])] };
}

/**
 * Photos for the splats kept small: each as a JPEG (the colour) and a bit a pixel (where the scene
 * is), made whole (view.img) by view.load(), the last ones used kept up to `budget` bytes.
 */
class PhotoStore {
  constructor(budget) { this.budget = budget; this.used = 0; this.live = []; }

  async pack(view) {
    const { w, h } = view.cam, img = view.img, N = w * h, mask = new Uint8Array((N + 7) >> 3);
    for (let q = 0; q < N; q++) { if (img[q] >>> 24) mask[q >> 3] |= 1 << (q & 7); img[q] |= 0xff000000; }
    const [c, ctx] = canvas2d(w, h);
    try {
      ctx.putImageData(new ImageData(new Uint8ClampedArray(img.buffer, img.byteOffset, N * 4), w, h), 0, 0);
      view.jpeg = await c.convertToBlob({ type: 'image/jpeg', quality: 0.92 });
    } catch {
      // (no JPEG here: kept as it is)
      for (let q = 0; q < N; q++) if (!(mask[q >> 3] & (1 << (q & 7)))) img[q] &= 0x00ffffff;
      return;
    } finally { freeCanvas(c); }
    view.mask = mask; view.img = null;
    view.load = () => this.load(view);
  }

  async load(view) {
    if (view.img) { const i = this.live.indexOf(view); if (i >= 0) { this.live.splice(i, 1); this.live.push(view); } return; }
    view.loading ||= (async () => {
      const { w, h } = view.cam, N = w * h, m = view.mask;
      const bmp = await createImageBitmap(view.jpeg, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const [c, ctx] = canvas2d(w, h);
      ctx.drawImage(bmp, 0, 0);
      bmp.close();
      const img = new Uint32Array(ctx.getImageData(0, 0, w, h).data.buffer);
      freeCanvas(c);
      for (let q = 0; q < N; q++) if (!(m[q >> 3] & (1 << (q & 7)))) img[q] &= 0x00ffffff;
      view.img = img; this.used += N * 4; this.live.push(view);
      // (the oldest let go; never the last two, one of which may be on its way to the GPU)
      while (this.used > this.budget && this.live.length > 2) { const o = this.live.shift(); this.used -= o.cam.w * o.cam.h * 4; o.img = null; }
    })().finally(() => { view.loading = null; });
    return view.loading;
  }
}

self.onmessage = async (e) => {
  const { seq, type, payload } = e.data;
  const progress = (p, transfer) => self.postMessage({ seq, progress: p }, p?.preview ? transfer : []);
  try {
    const h = handlers[type];
    if (!h) throw new Error('Unknown job ' + type);
    const { result, transfer = [] } = await h(payload, progress);
    self.postMessage({ seq, result }, transfer);
  } catch (err) {
    self.postMessage({ seq, error: String(err && err.message || err), stack: err && err.stack });
  }
};

/**
 * A finished tile. keep (a scratch session name): write it to the device's storage and return the
 * file there, which the page uses like the blob but which does not take memory (a Max map of a big
 * flight is gigabytes of lossless tiles). Without keep, or if writing fails, the blob itself.
 */
const workerTag = Math.random().toString(36).slice(2, 7);
let tileSeq = 0;
async function keepTile(blob, keep, z, x, y) {
  if (!keep || !blob) return blob;
  const ext = blob.type === 'image/webp' ? 'webp' : blob.type === 'image/jpeg' ? 'jpg' : 'png';
  const name = `${z}-${x}-${y}-${workerTag}${(tileSeq++).toString(36)}.${ext}`;
  if (!(await writeScratch(keep, name, new Uint8Array(await blob.arrayBuffer())))) return blob;
  try { return await fileScratch(keep, name); } catch { return blob; }
}

function canvas2d(w, h) {
  const c = new OffscreenCanvas(w, h);
  return [c, c.getContext('2d', { willReadFrequently: true })];
}

const decodePhoto = (file) => createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });

/** The match-size copy of a decoded photo: canvas, RGBA and grey. */
function matchCopy(bmp, mw, mh) {
  const [c, ctx] = canvas2d(mw, mh);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, mw, mh);
  const rgba = ctx.getImageData(0, 0, mw, mh).data;
  return { c, rgba, grey: rgbaToGray(rgba, mw, mh) };
}

/**
 * A photo's match-size grey copy for a job: sent with the job, or read from the scratch file it was
 * kept in, or (if that file has gone) made again from the photo exactly as it was first made.
 * x: { grey } | { ref: { session, name }, file, w, h }
 */
async function greyOf(x) {
  if (x.grey) return x.grey;
  if (x.ref) {
    try { const g = await readScratch(x.ref.session, x.ref.name); if (g.length === x.w * x.h) return g; } catch { /* gone: decode again */ }
  }
  const bmp = await decodePhoto(x.file);
  try { const m = matchCopy(bmp, x.w, x.h); freeCanvas(m.c); return m.grey; } finally { bmp.close(); }
}

/**
 * Decode a photo once: a match-size grey copy, keypoints, sharpness (full-res crops), exposure, thumbnail.
 * scratch: { session, name } to keep the grey copy on disk (returned as ref) rather than in memory.
 */
async function prep({ file, mw, mh, kpCell = 40, perCell = 2, thumb = 200, scratch = null }) {
  const bmp = await decodePhoto(file);
  const W = bmp.width, H = bmp.height;
  // match-size copy (two-step resize keeps it sharp but alias-free)
  let { c, rgba, grey } = matchCopy(bmp, mw, mh);
  // thumbnail from it, then its canvas and colour copy go before the heavier steps (phones)
  const ts = thumb / Math.max(W, H);
  const [tc, tctx] = canvas2d(Math.round(W * ts), Math.round(H * ts));
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(c, 0, 0, tc.width, tc.height);
  freeCanvas(c); c = null;
  const thumbBlob = await tc.convertToBlob({ type: 'image/jpeg', quality: 0.8 });
  freeCanvas(tc);
  const expo = exposureStats(rgba, mw, mh, 2);
  rgba = null;
  // sharpness on full-resolution crops (5 places) — blur is invisible at match size
  const cs = Math.min(384, Math.floor(Math.min(W, H) / 4));
  const spots = [[0.5, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
  const [cc, cctx] = canvas2d(cs, cs);
  const scores = [];
  for (const [fx, fy] of spots) {
    cctx.drawImage(bmp, Math.round(fx * W - cs / 2), Math.round(fy * H - cs / 2), cs, cs, 0, 0, cs, cs);
    const g = rgbaToGray(cctx.getImageData(0, 0, cs, cs).data, cs, cs);
    const s = sharpnessScore(g, cs, cs);
    scores.push({ ...s, fx, fy });
  }
  freeCanvas(cc);
  bmp.close(); // the whole decoded photo goes before the corner detector needs its memory
  const kp = detectCorners(grey, mw, mh, { cell: kpCell, perCell });
  // textured crops speak for the photo; flat grass or water says little about focus
  const tex = scores.slice().sort((a, b) => b.energy - a.energy).slice(0, 3);
  const sharp = tex.reduce((s, x) => s + x.score, 0) / tex.length;
  const energy = tex.reduce((s, x) => s + x.energy, 0) / tex.length;
  const base = { w: mw, h: mh, kp, expo, sharp, energy, decodedW: W, decodedH: H, thumb: thumbBlob };
  if (scratch && await writeScratch(scratch.session, scratch.name, grey)) return { result: { ...base, ref: scratch } };
  return { result: { ...base, grey, scratchFailed: !!scratch }, transfer: [grey.buffer] };
}

/** Plain image-to-image shift of two photos (phase correlation at a few coarse levels; best peak wins). */
async function shift({ I, J }) {
  const pI = buildPyramid(await greyOf(I), I.w, I.h), pJ = buildPyramid(await greyOf(J), J.w, J.h);
  let best = null;
  for (const L of [2, 3, 4]) {
    if (L >= pI.length || L >= pJ.length) break;
    const m = imageShift(pI, pJ, L);
    if (!best || m.ratio > best.ratio) best = { dx: m.dx, dy: m.dy, ratio: m.ratio, peak: m.peak, L };
  }
  return { result: best };
}

async function match({ I, J, cam, opts, gpu = false }) {
  const map = pairMap(cam.KI, cam.RI, cam.CI, cam.sI, cam.KJ, cam.RJ, cam.CJ, cam.sJ, cam.groundZ);
  const pI = buildPyramid(await greyOf(I), I.w, I.h), pJ = buildPyramid(await greyOf(J), J.w, J.h);
  let r, gpuError;
  if (gpu) {
    // the template searches on the GPU; if it can't, that batch and the rest of the pair on the CPU
    r = await matchPairWith(async (b) => {
      if (!gpuError) try { return await searchBatchGPU(b); } catch (e) { gpuError = String(e.message || e); }
      return searchBatch(b);
    }, pI, pJ, I.kp, map, opts);
  } else r = matchPair(pI, pJ, I.kp, map, opts);
  return { result: { n: r.n, matches: r.matches, info: r.info, gpuError }, transfer: r.matches ? [r.matches.buffer] : [] };
}

/** Bundle adjustment, then surface and radiometry. ds arrives as plain data. */
/**
 * Align the photos (tracks, bundle adjustment, sparse cloud). Returns the dataset as aligned, the
 * cloud and the tracks (handed over, not copied); reconFinish does the rest in a fresh worker, so
 * that what the adjustment used is gone first (Safari is slow to give a worker's freed memory back).
 */
function recon({ ds, kps, pairs, opts }, progress) {
  const kmap = new Map(kps);
  let r;
  try { r = reconstruct(ds, kmap, pairs, { ...opts, log: (m) => progress({ log: m }), progress: (f) => progress({ f }), cams: (a) => progress({ cams: a }) }); }
  finally { releaseScratch(); }
  if (!r.ok) return { result: { ok: false, reason: r.reason } };
  const P = r.points, T = r.trackData;
  const transfer = new Set([P.xyz, P.err, ...Object.values(T)].filter((a) => ArrayBuffer.isView(a)).map((a) => a.buffer));
  return {
    result: {
      ok: true, rms: r.rms, aligned: r.aligned, unconnected: r.unconnected, tracks: r.tracks, gpsResidualMedian: r.gpsResidualMedian,
      intrinsics: r.intrinsics, gcp: r.gcp, ds, points: { n: P.n, xyz: P.xyz, err: P.err || null }, trackData: T,
    },
    transfer: [...transfer],
  };
}


/**
 * The dense surface of one tile (see dense.js): job (denseSteps job, with images [{ id, K, R, C }]),
 * sources: the photo crops, as for drawing. Returns { z, score, rgb } for the tile's cells.
 */
async function dense({ job, sources, gpu = false }) {
  const views = [];
  for (let i = 0; i < sources.length; i++) {
    const s = sources[i], im = job.images[i];
    views.push({ id: s.id, K: im.K, R: im.R, C: im.C, rgba: await loadSource(s), pw: s.dw, ph: s.dh, ox: s.sx, oy: s.sy, s: s.dw / s.sw });
  }
  let r, gpuError;
  if (gpu) {
    // each level's search on the GPU; if it can't, that level and the rest of the tile on the CPU
    const g = denseSteps(job, views);
    let q = g.next();
    while (!q.done) {
      const L = q.value;
      let res = null;
      if (!gpuError) try { res = await denseLevelGPU(L.g, L.zc, L.lo, L.hi, L.dz, L.views); } catch (e) { gpuError = String(e.message || e); }
      q = g.next(res || denseLevel(L.g, L.zc, L.lo, L.hi, L.dz, L.views));
    }
    r = q.value;
  } else r = denseTile(job, views);
  return { result: { ...r, gpuError }, transfer: [r.z.buffer, r.zs.buffer, r.rel.buffer, r.score.buffer, r.rgb.buffer] };
}

/** sees(E, N): whether a ground point (on the surface) falls inside any of the photos. */

/** A photo crop for rendering: full-resolution rectangle sx, sy, sw, sh of the photo, scaled to dw × dh, as RGBA. */
async function loadSource(s) {
  const bmp = await createImageBitmap(s.file, s.sx, s.sy, s.sw, s.sh, {
    resizeWidth: s.dw, resizeHeight: s.dh, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none',
  });
  const [c, ctx] = canvas2d(s.dw, s.dh);
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  try { return ctx.getImageData(0, 0, s.dw, s.dh).data; } finally { freeCanvas(c); }
}

/**
 * Render a window of the map (see renderSteps), loading each photo crop only when the renderer
 * asks for it: photos that add nothing are never decoded, and multi-band blending holds one at a time.
 */
async function renderWindow(job, sources, gpu = false, note = null) {
  const byId = new Map(sources.map((s) => [s.id, s]));
  const where = () => new Map(sources.map((s) => [s.id, { w: s.dw, h: s.dh, ox: s.sx, oy: s.sy, s: s.dw / s.sw }]));
  if (gpu) {
    // on the GPU; if it can't (too many photos here, out of GPU memory, the GPU lost), on the CPU
    try { return await renderGPU(job, where(), (id) => loadSource(byId.get(id))); } catch (e) { if (note) note.gpuError = String(e.message || e); }
  }
  const g = renderSteps(job, where());
  let r = g.next();
  while (!r.done) r = g.next(await loadSource(byId.get(r.value)));
  return r.value;
}

/** A crop of a photo (full-resolution rectangle sx, sy, sw, sh) scaled to dw × dh, as a JPEG. */
async function crop({ file, sx, sy, sw, sh, dw, dh }) {
  const bmp = await createImageBitmap(file, sx, sy, sw, sh);
  const [c, ctx] = canvas2d(dw, dh);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, dw, dh);
  bmp.close();
  try { return { result: await c.convertToBlob({ type: 'image/jpeg', quality: 0.9 }) }; } finally { freeCanvas(c); }
}

/** Render a small window of the map (job.w × job.h) to a PNG, for previews. */
async function preview({ job, sources }) {
  const rgba = await renderWindow(job, sources);
  const px = rgba instanceof Uint8ClampedArray ? rgba : new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, job.w * job.h * 4);
  return { result: await encodeTile(px, 'image/png', 1, job.w, job.h) };
}

/**
 * Render one block of the map and cut it into tiles.
 * payload: { job (renderChunk job without pixels), sources: [{ id, file, sx, sy, sw, sh, dw, dh }],
 *            z, tx0, ty0, nx, ny, down (extra levels to produce from this block), format, quality }
 */
async function render({ job, sources, z, tx0, ty0, nx, ny, down = 2, format, quality, keep = null, gpu = false }) {
  const note = {};
  let rgba = await renderWindow(job, sources, gpu, note);
  const gapFlags = rgba.gapFlags || null;
  let W = job.w, H = job.h;
  const tiles = [];
  let lz = z, ltx = tx0, lty = ty0, lnx = nx, lny = ny;
  for (let level = 0; level <= down; level++) {
    for (let ty = 0; ty < lny; ty++) for (let tx = 0; tx < lnx; tx++) {
      const t = new Uint8ClampedArray(256 * 256 * 4);
      let any = false;
      for (let y = 0; y < 256; y++) {
        const sy = ty * 256 + y;
        if (sy >= H) break;
        const row = rgba.subarray((sy * W + tx * 256) * 4, (sy * W + Math.min(W, tx * 256 + 256)) * 4);
        t.set(row, y * 256 * 4);
      }
      for (let i = 3; i < t.length; i += 4) if (t[i]) { any = true; break; }
      // native tiles that contain gaps (inside the mapped area, no photo) are reported for filling
      let gap = false;
      if (level === 0 && gapFlags) {
        for (let y = 0; y < 256 && !gap; y++) {
          const sy = ty * 256 + y;
          if (sy >= H) break;
          for (let x = 0; x < 256; x++) { const sx = tx * 256 + x; if (sx < W && gapFlags[sy * W + sx]) { gap = true; break; } }
        }
      }
      if (any) tiles.push({ z: lz, x: ltx + tx, y: lty + ty, blob: await keepTile(await encodeTile(t, format, quality), keep, lz, ltx + tx, lty + ty), gap });
      else if (gap) tiles.push({ z: lz, x: ltx + tx, y: lty + ty, blob: null, gap });
    }
    if (level === down) break;
    // next level: halve (block origin is aligned to 2^down tiles)
    const d = downsampleRGBA(rgba, W, H);
    rgba = d.data; W = d.w; H = d.h;
    lz--; ltx = ltx / 2; lty = lty / 2; lnx = Math.max(1, Math.ceil(lnx / 2)); lny = Math.max(1, Math.ceil(lny / 2));
  }
  return { result: { tiles, gpuError: note.gpuError } };
}

/**
 * Fill the transparent pixels of a tile that lie inside the mapped area: from the parent tile
 * (bilinear, already filled) or, at the top level, by push-pull within the tile. Returns the new
 * tile, or null when nothing changed.
 */
async function fillGaps({ blob, parent, z, x, y, frame, mask, area = null, format, quality, keep = null }) {
  const cur = blob ? await decodeTile(blob) : new Uint8ClampedArray(256 * 256 * 4);
  const F = new LocalFrame(frame.lat0, frame.lon0, frame.h0), mf = heightFn(mask), inArea = area ? insideFn(area) : null;
  const G = 16, n = 17, nE = new Float64Array(n * n), nN = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const g = pxToLonLat(x * 256 + i * G, y * 256 + j * G, z), e = F.toENU(g[1], g[0], frame.h0);
    nE[j * n + i] = e[0]; nN[j * n + i] = e[1];
  }
  const inside = new Uint8Array(256 * 256);
  let todo = 0;
  for (let py = 0; py < 256; py++) {
    const fy = (py + 0.5) / G, j0 = Math.min(n - 2, fy | 0), ty = fy - j0;
    for (let px = 0; px < 256; px++) {
      if (cur[(py * 256 + px) * 4 + 3] === 255) continue;
      const fx = (px + 0.5) / G, i0 = Math.min(n - 2, fx | 0), tx = fx - i0, k = j0 * n + i0;
      const E = (nE[k] * (1 - tx) + nE[k + 1] * tx) * (1 - ty) + (nE[k + n] * (1 - tx) + nE[k + n + 1] * tx) * ty;
      const N = (nN[k] * (1 - tx) + nN[k + 1] * tx) * (1 - ty) + (nN[k + n] * (1 - tx) + nN[k + n + 1] * tx) * ty;
      if (mf(E, N) >= 0.5 && (!inArea || inArea(E, N))) { inside[py * 256 + px] = 1; todo++; }
    }
  }
  if (!todo) return { result: null };
  let changed = false;
  if (parent) {
    const par = await decodeTile(parent);
    const qx = (x & 1) * 128, qy = (y & 1) * 128;
    for (let py = 0; py < 256; py++) for (let px = 0; px < 256; px++) {
      const i = py * 256 + px;
      if (!inside[i]) continue;
      // parent pixel position of this pixel's centre, bilinear on premultiplied colour
      const u = Math.min(255, Math.max(0, qx + (px + 0.5) / 2 - 0.5)), v = Math.min(255, Math.max(0, qy + (py + 0.5) / 2 - 0.5));
      const u0 = Math.min(254, u | 0), v0 = Math.min(254, v | 0), fu = u - u0, fv = v - v0;
      let r = 0, g = 0, b = 0, a = 0;
      for (const [du, dv, wgt] of [[0, 0, (1 - fu) * (1 - fv)], [1, 0, fu * (1 - fv)], [0, 1, (1 - fu) * fv], [1, 1, fu * fv]]) {
        const s = ((v0 + dv) * 256 + u0 + du) * 4, al = par[s + 3] * wgt;
        r += par[s] * al; g += par[s + 1] * al; b += par[s + 2] * al; a += al;
      }
      if (a < 1) continue;
      const o = i * 4, ca = cur[o + 3] / 255;
      cur[o] = cur[o] * ca + (r / a) * (1 - ca); cur[o + 1] = cur[o + 1] * ca + (g / a) * (1 - ca); cur[o + 2] = cur[o + 2] * ca + (b / a) * (1 - ca);
      cur[o + 3] = 255;
      changed = true;
    }
  } else {
    // top of the pyramid: smooth extension of the tile's own pixels
    const valid = new Uint8Array(256 * 256);
    for (let i = 0; i < 256 * 256; i++) valid[i] = cur[i * 4 + 3] > 0 ? 1 : 0;
    for (let c = 0; c < 3; c++) {
      const ch = new Float32Array(256 * 256);
      for (let i = 0; i < 256 * 256; i++) ch[i] = cur[i * 4 + c];
      fillInvalid(ch, valid, 256, 256);
      for (let i = 0; i < 256 * 256; i++) if (inside[i] && !valid[i]) cur[i * 4 + c] = ch[i];
    }
    for (let i = 0; i < 256 * 256; i++) if (inside[i] && !valid[i]) { cur[i * 4 + 3] = 255; changed = true; }
  }
  return { result: changed ? await keepTile(await encodeTile(cur, format, quality), keep, z, x, y) : null };
}

/** Build a parent tile from up to four children (blobs or null; order TL, TR, BL, BR). */
async function pyramid({ children, format, quality, keep = null, z = 0, x = 0, y = 0 }) {
  const big = new Uint8ClampedArray(512 * 512 * 4);
  let any = false;
  for (let k = 0; k < 4; k++) {
    if (!children[k]) continue;
    const d = await decodeTile(children[k]);
    const ox = (k % 2) * 256, oy = (k >> 1) * 256;
    for (let y = 0; y < 256; y++) big.set(d.subarray(y * 1024, y * 1024 + 1024), ((oy + y) * 512 + ox) * 4);
    any = true;
  }
  if (!any) return { result: null };
  const half = downsampleRGBA(big, 512, 512).data;
  return { result: await keepTile(await encodeTile(half, format, quality), keep, z, x, y) };
}

/** Decode a tile and deflate it for a GeoTIFF strip/tile (horizontal predictor). */
async function tiffTile({ blob, channels = 4 }) {
  const rgba = blob ? await decodeTile(blob) : new Uint8ClampedArray(256 * 256 * 4);
  const out = await deflateTile(rgba, 256, 256, channels);
  return { result: out, transfer: [out.buffer] };
}
