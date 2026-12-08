// Worker entry point: heavy jobs run here so the page stays responsive.
import { rgbaToGray, buildPyramid, detectCorners, sharpnessScore, exposureStats } from './imgproc.js';
import { matchPair, imageShift } from './match.js';
import { reconstruct } from './recon.js';
import { computeFootprints, enabledImages, pairMap } from './dataset.js';
import { buildSurface, fitPlane } from './surface.js';
import { solveRadiometry, exposurePrior } from './color.js';
import { renderChunk } from './render.js';
import { downsampleRGBA, encodeTile, decodeTile } from './tiles.js';
import { deflateTile } from './tiff.js';

const handlers = {
  prep, match, shift, recon, render, pyramid, tiffTile,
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

function canvas2d(w, h) {
  const c = new OffscreenCanvas(w, h);
  return [c, c.getContext('2d', { willReadFrequently: true })];
}

/** Decode a photo once: a match-size grey copy, keypoints, sharpness (full-res crops), exposure, thumbnail. */
async function prep({ file, mw, mh, kpCell = 40, perCell = 2, thumb = 200 }) {
  const bmp = await createImageBitmap(file, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const W = bmp.width, H = bmp.height;
  // match-size copy (two-step resize keeps it sharp but alias-free)
  const [c, ctx] = canvas2d(mw, mh);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, mw, mh);
  const rgba = ctx.getImageData(0, 0, mw, mh).data;
  const grey = rgbaToGray(rgba, mw, mh);
  const kp = detectCorners(grey, mw, mh, { cell: kpCell, perCell });
  const expo = exposureStats(rgba, mw, mh, 2);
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
  // textured crops speak for the photo; flat grass or water says little about focus
  const tex = scores.slice().sort((a, b) => b.energy - a.energy).slice(0, 3);
  const sharp = tex.reduce((s, x) => s + x.score, 0) / tex.length;
  const energy = tex.reduce((s, x) => s + x.energy, 0) / tex.length;
  // thumbnail
  const ts = thumb / Math.max(W, H);
  const [tc, tctx] = canvas2d(Math.round(W * ts), Math.round(H * ts));
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(c, 0, 0, tc.width, tc.height);
  const thumbBlob = await tc.convertToBlob({ type: 'image/jpeg', quality: 0.8 });
  bmp.close();
  return { result: { grey, w: mw, h: mh, kp, expo, sharp, energy, decodedW: W, decodedH: H, thumb: thumbBlob }, transfer: [grey.buffer] };
}

/** Plain image-to-image shift of two photos (phase correlation at a few coarse levels; best peak wins). */
function shift({ I, J }) {
  const pI = buildPyramid(I.grey, I.w, I.h), pJ = buildPyramid(J.grey, J.w, J.h);
  let best = null;
  for (const L of [2, 3, 4]) {
    if (L >= pI.length || L >= pJ.length) break;
    const m = imageShift(pI, pJ, L);
    if (!best || m.ratio > best.ratio) best = { dx: m.dx, dy: m.dy, ratio: m.ratio, peak: m.peak, L };
  }
  return { result: best };
}

function match({ I, J, cam, opts }) {
  const map = pairMap(cam.KI, cam.RI, cam.CI, cam.sI, cam.KJ, cam.RJ, cam.CJ, cam.sJ, cam.groundZ);
  const pI = buildPyramid(I.grey, I.w, I.h), pJ = buildPyramid(J.grey, J.w, J.h);
  const r = matchPair(pI, pJ, I.kp, map, opts);
  return { result: { n: r.n, matches: r.matches, info: r.info }, transfer: r.matches ? [r.matches.buffer] : [] };
}

/** Bundle adjustment, then surface and radiometry. ds arrives as plain data. */
function recon({ ds, kps, pairs, opts, surfaceMode = 'surface', surfaceCell }, progress) {
  const kmap = new Map(kps);
  const r = reconstruct(ds, kmap, pairs, { ...opts, log: (m) => progress({ log: m }), progress: (f) => progress({ f }) });
  if (!r.ok) return { result: { ok: false, reason: r.reason } };
  const P = r.points;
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
  progress({ log: 'Balancing brightness between photos…' });
  const radio = solveRadiometry(r.trackData, ims.filter((im) => im.aligned).map((im) => ({ id: im.id, K: ds.cameras[im.cam].K, R: im.R, prior: exposurePrior(im.meta), group: im.flight || 0 })));
  const images = ds.images.map((im) => ({
    id: im.id, R: im.R, C: im.C, aligned: !!im.aligned, reproj: im.reproj, tieObs: im.tieObs, gpsShift: im.gpsShift, gpsShiftZ: im.gpsShiftZ,
    footprint: im.footprint, gsd: im.gsd, rad: radio.byId.get(im.id) || null,
  }));
  const cameras = Object.fromEntries(Object.entries(ds.cameras).map(([k, c]) => [k, c.K]));
  // a light copy of the cloud for display/export
  const pts = { n: P.n, xyz: Float32Array.from(P.xyz), err: P.err ? Float32Array.from(P.err) : null };
  return {
    result: {
      ok: true, rms: r.rms, aligned: r.aligned, unconnected: r.unconnected, tracks: r.tracks, gpsResidualMedian: r.gpsResidualMedian,
      intrinsics: r.intrinsics, images, cameras, groundZ, bounds, surface, beta: radio.beta, radioStats: radio.stats, points: pts,
    },
    transfer: [pts.xyz.buffer],
  };
}

/**
 * Render one block of the map and cut it into tiles.
 * payload: { job (renderChunk job without pixels), sources: [{ id, file, sx, sy, sw, sh, dw, dh }],
 *            z, tx0, ty0, nx, ny, down (extra levels to produce from this block), format, quality }
 */
async function render({ job, sources, z, tx0, ty0, nx, ny, down = 2, format, quality }) {
  const pixels = new Map();
  for (const s of sources) {
    const bmp = await createImageBitmap(s.file, s.sx, s.sy, s.sw, s.sh, {
      resizeWidth: s.dw, resizeHeight: s.dh, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none',
    });
    const [, ctx] = canvas2d(s.dw, s.dh);
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    pixels.set(s.id, { data: ctx.getImageData(0, 0, s.dw, s.dh).data, w: s.dw, h: s.dh, ox: s.sx, oy: s.sy, s: s.dw / s.sw });
  }
  let rgba = renderChunk(job, pixels);
  pixels.clear();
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
      if (any) tiles.push({ z: lz, x: ltx + tx, y: lty + ty, blob: await encodeTile(t, format, quality) });
    }
    if (level === down) break;
    // next level: halve (block origin is aligned to 2^down tiles)
    const d = downsampleRGBA(rgba, W, H);
    rgba = d.data; W = d.w; H = d.h;
    lz--; ltx = ltx / 2; lty = lty / 2; lnx = Math.max(1, Math.ceil(lnx / 2)); lny = Math.max(1, Math.ceil(lny / 2));
  }
  return { result: { tiles } };
}

/** Build a parent tile from up to four children (blobs or null; order TL, TR, BL, BR). */
async function pyramid({ children, format, quality }) {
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
  return { result: await encodeTile(half, format, quality) };
}

/** Decode a tile and deflate it for a GeoTIFF strip/tile (horizontal predictor). */
async function tiffTile({ blob, channels = 4 }) {
  const rgba = blob ? await decodeTile(blob) : new Uint8ClampedArray(256 * 256 * 4);
  const out = await deflateTile(rgba, 256, 256, channels);
  return { result: out, transfer: [out.buffer] };
}
