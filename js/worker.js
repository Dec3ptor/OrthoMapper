// Worker entry point: heavy jobs run here so the page stays responsive.
import { rgbaToGray, buildPyramid, detectCorners, sharpnessScore, exposureStats } from './imgproc.js';
import { matchPair, imageShift } from './match.js';
import { reconstruct } from './recon.js';
import { releaseScratch } from './ba.js';
import { computeFootprints, enabledImages, pairMap } from './dataset.js';
import { buildSurface, fitPlane, coverageMask, heightFn } from './surface.js';
import { solveRadiometry, exposurePrior } from './color.js';
import { renderSteps, fillInvalid } from './render.js';
import { LocalFrame, pxToLonLat, insideFn } from './geo.js';
import { project, validR2 } from './camera.js';
import { seamSamples, solveSeams } from './seams.js';
import { downsampleRGBA, encodeTile, decodeTile, freeCanvas } from './tiles.js';
import { deflateTile } from './tiff.js';
import { writeScratch, readScratch, fileScratch } from './scratch.js';

const handlers = {
  prep, match, shift, recon, reconFinish, render, preview, pyramid, tiffTile, fillGaps, crop,
  seamSamples: async (a) => {
    const grey = await greyOf({ grey: a.grey, ref: a.ref, file: a.file, w: a.gw, h: a.gh });
    const r = seamSamples({ ...a, grey });
    return { result: r, transfer: [r.idx.buffer, r.cost.buffer, r.samp.buffer] };
  },
  seams: ({ grid, photos, opts }) => { const ids = solveSeams(grid, photos, opts); return { result: ids, transfer: [ids.buffer] }; },
};

self.onmessage = async (e) => {
  const { seq, type, payload } = e.data;
  const progress = (p) => self.postMessage({ seq, progress: p });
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

async function match({ I, J, cam, opts }) {
  const map = pairMap(cam.KI, cam.RI, cam.CI, cam.sI, cam.KJ, cam.RJ, cam.CJ, cam.sJ, cam.groundZ);
  const pI = buildPyramid(await greyOf(I), I.w, I.h), pJ = buildPyramid(await greyOf(J), J.w, J.h);
  const r = matchPair(pI, pJ, I.kp, map, opts);
  return { result: { n: r.n, matches: r.matches, info: r.info }, transfer: r.matches ? [r.matches.buffer] : [] };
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

/** After recon: footprints, surface, coverage mask and brightness balance; the result the page keeps. */
function reconFinish({ ds, points: P, trackData, surfaceMode = 'surface', surfaceCell }, progress) {
  // ground height for footprints: low percentile of the cloud
  const zs = Array.from({ length: P.n }, (_, i) => P.xyz[3 * i + 2]).sort((a, b) => a - b);
  const groundZ = zs.length ? zs[Math.floor(zs.length * 0.1)] : ds.groundZ;
  ds.groundZ = groundZ;
  computeFootprints(ds, groundZ);
  const ims = enabledImages(ds);
  const xs = [], ys = [];
  for (const im of ims) for (const p of im.footprint || []) { xs.push(p[0]); ys.push(p[1]); }
  const bounds = { x0: Math.min(...xs) - 10, y0: Math.min(...ys) - 10, x1: Math.max(...xs) + 10, y1: Math.max(...ys) + 10 };
  let surface;
  if (surfaceMode === 'plane' || P.n < 50) surface = { plane: (({ a, b, c }) => ({ a, b, c }))(fitPlane(P.xyz, P.n)), zmin: groundZ, zmax: groundZ };
  else {
    // cell from point density: ~3 points per cell, between 0.5 and 5 m
    const area = (bounds.x1 - bounds.x0) * (bounds.y1 - bounds.y0);
    const cell = surfaceCell || Math.max(0.5, Math.min(5, Math.sqrt((3 * area) / Math.max(1, P.n))));
    surface = buildSurface(P.xyz, P.n, bounds, cell, { mode: surfaceMode });
  }
  const coverage = P.n >= 30 ? coverageMask(P.xyz, P.n, bounds, { sees: seenBy(ims.filter((im) => im.aligned), ds.cameras, surface) }) : null;
  progress({ log: 'Balancing brightness between photos…' });
  const radio = solveRadiometry(trackData, ims.filter((im) => im.aligned).map((im) => ({ id: im.id, K: ds.cameras[im.cam].K, R: im.R, prior: exposurePrior(im.meta), group: im.flight || 0 })));
  const images = ds.images.map((im) => ({
    id: im.id, R: im.R, C: im.C, aligned: !!im.aligned, reproj: im.reproj, tieObs: im.tieObs, gpsShift: im.gpsShift, gpsShiftZ: im.gpsShiftZ,
    footprint: im.footprint, gsd: im.gsd, rad: radio.byId.get(im.id) || null,
  }));
  const cameras = Object.fromEntries(Object.entries(ds.cameras).map(([k, c]) => [k, c.K]));
  // a light copy of the cloud for display/export
  const pts = { n: P.n, xyz: Float32Array.from(P.xyz), err: P.err ? Float32Array.from(P.err) : null };
  return {
    result: { images, cameras, groundZ, bounds, surface, coverage, beta: radio.beta, radioStats: radio.stats, points: pts },
    transfer: [pts.xyz.buffer],
  };
}

/** sees(E, N): whether a ground point (on the surface) falls inside any of the photos. */
function seenBy(ims, cameras, surface) {
  const hf = heightFn(surface);
  const cams = ims.map((im) => {
    const K = cameras[im.cam].K, fp = im.footprint || [];
    const xs = fp.map((p) => p[0]), ys = fp.map((p) => p[1]), pad = 0.5 * Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) || Infinity;
    return { K, R: im.R, C: im.C, r2: validR2(K), inset: 0.005 * K.w, bb: fp.length ? [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad] : null };
  });
  return (E, N) => {
    const Z = hf(E, N);
    for (const c of cams) {
      if (c.bb && (E < c.bb[0] || N < c.bb[1] || E > c.bb[2] || N > c.bb[3])) continue;
      const p = project(c.K, c.R, c.C, E, N, Z, c.r2);
      if (p && p[0] > c.inset && p[1] > c.inset && p[0] < c.K.w - c.inset && p[1] < c.K.h - c.inset) return true;
    }
    return false;
  };
}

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
async function renderWindow(job, sources) {
  const byId = new Map(sources.map((s) => [s.id, s]));
  const where = new Map(sources.map((s) => [s.id, { w: s.dw, h: s.dh, ox: s.sx, oy: s.sy, s: s.dw / s.sw }]));
  const g = renderSteps(job, where);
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
async function render({ job, sources, z, tx0, ty0, nx, ny, down = 2, format, quality, keep = null }) {
  let rgba = await renderWindow(job, sources);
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
  return { result: { tiles } };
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
