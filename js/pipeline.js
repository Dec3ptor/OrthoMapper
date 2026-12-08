// Processing pipeline (main thread): ingest -> metadata -> photo prep & quality -> matching ->
// bundle adjustment -> map rendering -> tile pyramid. Heavy work runs in the worker pool.
import { parseJpegMeta, normalizeMeta } from './exif.js';
import { parseLog } from './logs.js';
import { buildDataset, computeFootprints, findPairs, enabledImages } from './dataset.js';
import { Pool, mapLimit } from './pool.js';
import { TileStore } from './tiles.js';
import { LocalFrame, zoomForGsd, lonLatToPx, pxToLonLat, mercPixelSize, clipConvex, polygonAreaXY } from './geo.js';
import { project, validR2 } from './camera.js';
import { heightFn, subSurface } from './surface.js';
import { analyse } from './analysis.js';
import { median } from './linalg.js';

export const PRESETS = {
  draft: {
    label: 'Draft', note: 'Fast preview at ¼ resolution.',
    matchSize: 1000, kpCell: 48, zoom: -2, blend: 'feather', interp: 'bilinear', surface: 'plane', format: 'image/webp', quality: 0.85, sharp: 0.05,
  },
  standard: {
    label: 'Standard', note: 'Half resolution, smooth terrain model.',
    matchSize: 1400, kpCell: 40, zoom: -1, blend: 'feather', interp: 'bicubic', surface: 'terrain', format: 'image/webp', quality: 0.9, sharp: 0.03,
  },
  high: {
    label: 'High', note: 'Full resolution, surface model, sharp seams.',
    matchSize: 1800, kpCell: 36, zoom: 0, blend: 'feather', interp: 'bicubic', surface: 'surface', format: 'image/webp', quality: 0.95, sharp: 0.02,
  },
  max: {
    label: 'Max', note: 'Every pixel the photos hold, multi-band seams, lossless tiles. Slowest.',
    matchSize: 2400, kpCell: 32, zoom: 0, finer: true, blend: 'multiband', interp: 'bicubic', surface: 'surface', format: 'image/png', quality: 1, sharp: 0.02,
  },
};

const IMG_RE = /\.(jpe?g)$/i;
const LOG_RE = /\.(mrk|csv|gpx|kml|srt|txt|nav|obs)$/i;

export class Project {
  constructor({ log = () => {}, progress = () => {}, poolSize } = {}) {
    this.log = log;
    this.progress = progress;
    const hc = navigator.hardwareConcurrency || 4;
    this.poolSize = poolSize || Math.max(2, Math.min(8, hc - 1));
    this.pool = new Pool(new URL('./worker.js', import.meta.url), this.poolSize);
    this.memMB = (navigator.deviceMemory || 4) * 1024;
    this.reset();
  }

  reset() {
    this.files = new Map(); // id -> File
    this.photoFiles = [];
    this.logFiles = [];
    this.ds = null;
    this.prep = new Map();
    this.analysis = null;
    this.recon = null;
    this.store = new TileStore();
    this.map = null; // { z, minZ, bounds }
    this.stage = 'empty';
  }

  destroy() { this.pool.destroy(); }
  cancel() { this.cancelled = true; this.pool.cancel(); }
  checkCancel() { if (this.cancelled) throw Object.assign(new Error('Cancelled'), { cancelled: true }); }

  /** Add File objects (from an input, a folder or drag and drop). Paths come from webkitRelativePath. */
  addFiles(list) {
    let photos = 0, logs = 0, skipped = 0;
    const seen = new Set(this.photoFiles.map((f) => pathOf(f)).concat(this.logFiles.map((f) => pathOf(f))));
    for (const f of list) {
      const p = pathOf(f);
      if (seen.has(p)) continue;
      seen.add(p);
      if (IMG_RE.test(f.name)) { this.photoFiles.push(f); photos++; }
      else if (LOG_RE.test(f.name)) { this.logFiles.push(f); logs++; }
      else skipped++;
    }
    this.stage = 'files';
    return { photos, logs, skipped };
  }

  /** Read photo metadata and flight logs; builds the dataset. */
  async readMetadata() {
    this.cancelled = false;
    const files = this.photoFiles.slice().sort((a, b) => pathOf(a).localeCompare(pathOf(b), undefined, { numeric: true }));
    let done = 0;
    const images = await mapLimit(files, 8, async (f) => {
      const buf = await f.slice(0, 512 * 1024).arrayBuffer();
      let meta;
      try { meta = normalizeMeta(parseJpegMeta(buf)); } catch (e) { meta = { width: 0, height: 0, error: String(e.message || e) }; }
      if (++done % 10 === 0) this.progress({ stage: 'metadata', f: done / files.length });
      return { name: f.name, path: pathOf(f), size: f.size, meta };
    });
    const logs = [];
    for (const f of this.logFiles) {
      try {
        const isText = !/\.txt$/i.test(f.name);
        const data = isText ? await f.text() : await f.arrayBuffer();
        const lg = parseLog(f.name, data);
        if (lg) { lg.path = pathOf(f); logs.push(lg); }
        if (lg?.message) this.log(lg.message, lg.level || 'info');
      } catch (e) { this.log(`${f.name}: could not read (${e.message || e}).`, 'warn'); }
    }
    this.ds = buildDataset(images, logs);
    files.forEach((f, i) => this.files.set(i, f));
    for (const w of this.ds.warnings) this.log(w.text, w.level);
    this.logs = logs;
    this.stage = 'metadata';
    return this.ds;
  }

  /** Decode every photo once: match-size copy, keypoints, sharpness, exposure, thumbnail. Then analyse. */
  async preparePhotos(preset) {
    this.cancelled = false;
    const P = PRESETS[preset];
    const ims = enabledImages(this.ds);
    const todo = ims.filter((im) => { const p = this.prep.get(im.id); return !p || p.matchSize !== P.matchSize; });
    const mp = Math.max(1, median(ims.map((im) => im.meta.width * im.meta.height)) / 1e6);
    this.pool.limit('prep', Math.max(1, Math.min(this.poolSize, Math.floor((this.memMB * 0.3) / (mp * 10)))));
    let done = 0;
    await Promise.all(todo.map(async (im) => {
      const W = im.meta.width, H = im.meta.height;
      const s = Math.min(1, P.matchSize / Math.max(W, H));
      const mw = Math.round(W * s), mh = Math.round(H * s);
      const r = await this.pool.run('prep', { file: this.files.get(im.id), mw, mh, kpCell: P.kpCell, perCell: 2 });
      if (r.decodedW !== W || r.decodedH !== H) this.log(`${im.name}: decoded size ${r.decodedW}×${r.decodedH} differs from metadata ${W}×${H}.`, 'warn');
      const old = this.prep.get(im.id);
      if (old?.thumbURL) URL.revokeObjectURL(old.thumbURL);
      this.prep.set(im.id, { ...r, s: mw / W, matchSize: P.matchSize, thumbURL: URL.createObjectURL(r.thumb) });
      this.progress({ stage: 'prep', f: ++done / todo.length, id: im.id });
    }));
    this.analysis = analyse(this.ds, this.prep);
    this.stage = 'analysed';
    return this.analysis;
  }

  /** Match overlapping photos and run the bundle adjustment. */
  async align(preset) {
    this.cancelled = false;
    const ds = this.ds;
    computeFootprints(ds, ds.groundZ);
    const pairs = findPairs(ds, {});
    const ims = enabledImages(ds);
    this.log(`Matching ${pairs.length} overlapping photo pairs…`);
    const t0 = performance.now();
    let done = 0;
    const results = [];
    await Promise.all(pairs.map(async (p) => {
      const a = ds.images[p.i], b = ds.images[p.j];
      const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
      if (!pa || !pb) return;
      const cam = { KI: ds.cameras[a.cam].K, RI: a.R, CI: a.C, sI: pa.s, KJ: ds.cameras[b.cam].K, RJ: b.R, CJ: b.C, sJ: pb.s, groundZ: ds.groundZ };
      const r = await this.pool.run('match', {
        I: { grey: pa.grey, w: pa.w, h: pa.h, kp: pa.kp }, J: { grey: pb.grey, w: pb.w, h: pb.h }, cam,
        opts: { priorErrPx: 4 / (a.gsd / pa.s) },
      });
      if (r.n) results.push({ i: p.i, j: p.j, matches: r.matches });
      this.progress({ stage: 'match', f: ++done / pairs.length });
    }));
    this.checkCancel();
    results.sort((x, y) => x.i - y.i || x.j - y.j);
    const nMatch = results.reduce((s, r) => s + r.matches.length / 8, 0);
    this.log(`Matched ${results.length}/${pairs.length} pairs, ${Math.round(nMatch).toLocaleString()} tie points in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
    const kps = ims.filter((im) => this.prep.has(im.id)).map((im) => { const p = this.prep.get(im.id); return [im.id, { kp: p.kp, s: p.s, w: p.w, h: p.h }]; });
    const s = median(ims.map((im) => this.prep.get(im.id)?.s || 1));
    const dsPlain = plainDataset(ds);
    const P = PRESETS[preset];
    const r = await this.pool.run('recon', {
      ds: dsPlain, kps, pairs: results, surfaceMode: P.surface,
      opts: { freeIntrinsics: ['f', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2'], huber: 1.5 / s },
    }, [], (msg) => {
      if (msg.log) this.log(msg.log);
      if (msg.f != null) this.progress({ stage: 'adjust', f: msg.f });
    });
    if (!r.ok) throw new Error(r.reason || 'Alignment failed.');
    // apply results
    for (const u of r.images) {
      const im = ds.images[u.id];
      Object.assign(im, { R: u.R, C: u.C, aligned: u.aligned, reproj: u.reproj, tieObs: u.tieObs, gpsShift: u.gpsShift, gpsShiftZ: u.gpsShiftZ, footprint: u.footprint, gsd: u.gsd, rad: u.rad });
    }
    for (const [k, K] of Object.entries(r.cameras)) ds.cameras[k].K = K;
    ds.groundZ = r.groundZ;
    this.recon = r;
    this.log(`Aligned ${r.aligned} of ${ims.length} photos, reprojection error ${r.rms.toFixed(2)} px; GPS corrections median ${r.gpsResidualMedian.toFixed(1)} m.`, r.unconnected ? 'warn' : 'ok');
    this.stage = 'aligned';
    return r;
  }

  /** Output zoom for a preset (or an explicit zoom). */
  zoomFor(preset, zOverride) {
    const ims = enabledImages(this.ds).filter((im) => im.gsd > 0);
    const gsd = median(ims.map((im) => im.gsd));
    const lat = this.ds.frame.lat0;
    const zf = Math.log2((2 * Math.PI * 6378137 * Math.cos(lat * Math.PI / 180)) / (256 * gsd));
    const P = PRESETS[preset];
    const z = zOverride ?? (P.finer ? zoomForGsd(gsd, lat, true) : Math.round(zf) + P.zoom);
    return { z: Math.max(10, Math.min(24, z)), gsd, pixel: mercPixelSize(z, lat) };
  }

  /** Render the map into tiles at zoom z plus a full pyramid. */
  async render(preset, zOverride) {
    this.cancelled = false;
    const P = PRESETS[preset];
    const ds = this.ds, r = this.recon;
    const frame = new LocalFrame(ds.frame.lat0, ds.frame.lon0, ds.frame.h0);
    const { z, pixel } = this.zoomFor(preset, zOverride);
    this.store.clear();
    const ims = enabledImages(ds).filter((im) => im.footprint);
    // area in tile coordinates
    const ll = ims.flatMap((im) => im.footprint.map((p) => { const g = frame.toGeodetic(p[0], p[1], 0); return lonLatToPx(g[1], g[0], z); }));
    const BT = 4; // block = 4×4 tiles, aligned so that z-1 and z-2 tiles are complete
    const bx0 = Math.floor(Math.min(...ll.map((p) => p[0])) / 256 / BT), by0 = Math.floor(Math.min(...ll.map((p) => p[1])) / 256 / BT);
    const bx1 = Math.floor(Math.max(...ll.map((p) => p[0])) / 256 / BT), by1 = Math.floor(Math.max(...ll.map((p) => p[1])) / 256 / BT);
    const hf = heightFn(r.surface);
    const zmin = r.surface.zmin ?? r.groundZ, zmax = r.surface.zmax ?? r.groundZ;
    const margin = P.blend === 'multiband' ? 64 : 0;
    // per-image data
    const info = ims.map((im) => {
      const K = ds.cameras[im.cam].K;
      return { im, K, r2: validR2(K), penalty: (im.aligned ? 0 : 0.6) + (im.ypr0.pitch > -75 ? 0.3 : 0) };
    });
    const blocks = [];
    for (let by = by0; by <= by1; by++) for (let bx = bx0; bx <= bx1; bx++) {
      const px0 = bx * BT * 256, py0 = by * BT * 256, size = BT * 256;
      // block outline in ENU (with margin)
      const corners = [[px0 - margin, py0 - margin], [px0 + size + margin, py0 - margin], [px0 + size + margin, py0 + size + margin], [px0 - margin, py0 + size + margin]]
        .map(([x, y]) => { const g = pxToLonLat(x, y, z); return frame.toENU(g[1], g[0], frame.h0).slice(0, 2); });
      const cand = info.filter((d) => { const inter = clipConvex(d.im.footprint, corners); return inter.length >= 3 && polygonAreaXY(inter) > 0.01; });
      if (!cand.length) continue;
      blocks.push({ bx, by, px0, py0, size, corners, cand });
    }
    // render memory: crops plus a full decode per source
    const mp = median(ims.map((im) => im.meta.width * im.meta.height)) / 1e6;
    this.pool.limit('render', Math.max(1, Math.min(this.poolSize, Math.floor((this.memMB * 0.35) / (mp * 6 + 150)))));
    this.map = { z, minZ: z, pixel, preset, blocks: blocks.length, bounds: [bx0 * BT, by0 * BT, (bx1 + 1) * BT - 1, (by1 + 1) * BT - 1] };
    this.log(`Rendering ${blocks.length} blocks at zoom ${z} (${(pixel * 100).toFixed(1)} cm/px)…`);
    const t0 = performance.now();
    let done = 0;
    const surfBounds = (cs) => { const xs = cs.map((c) => c[0]), ys = cs.map((c) => c[1]); return [Math.min(...xs) - 5, Math.min(...ys) - 5, Math.max(...xs) + 5, Math.max(...ys) + 5]; };
    await Promise.all(blocks.map(async (b) => {
      const sources = [];
      const images = [];
      for (const d of b.cand) {
        const crop = cropFor(d, b.corners, hf, zmin, zmax);
        if (!crop) continue;
        const gsdImg = Math.max(1e-3, (d.im.C[2] - r.groundZ) / d.K.f);
        const sc = Math.min(1, (gsdImg / pixel) * 1.25);
        sources.push({ id: d.im.id, file: this.files.get(d.im.id), sx: crop[0], sy: crop[1], sw: crop[2], sh: crop[3], dw: Math.max(2, Math.round(crop[2] * sc)), dh: Math.max(2, Math.round(crop[3] * sc)) });
        images.push({ id: d.im.id, K: d.K, R: d.im.R, C: d.im.C, rad: d.im.rad, penalty: d.penalty });
      }
      if (!images.length) return;
      const sb = surfBounds(b.corners);
      const job = {
        z, px0: b.px0, py0: b.py0, w: b.size, h: b.size, frame: { lat0: frame.lat0, lon0: frame.lon0, h0: frame.h0 },
        surface: subSurface(r.surface, sb[0], sb[1], sb[2], sb[3]), beta: r.beta, images,
        opts: { blend: P.blend, sharp: P.sharp, interp: P.interp, margin, levels: 5 },
      };
      const res = await this.pool.run('render', { job, sources, z, tx0: b.bx * BT, ty0: b.by * BT, nx: BT, ny: BT, down: 2, format: P.format, quality: P.quality });
      for (const t of res.tiles) this.store.set(t.z, t.x, t.y, t.blob);
      this.progress({ stage: 'render', f: ++done / blocks.length });
    }));
    this.checkCancel();
    this.log(`Rendered ${this.store.count.toLocaleString()} tiles in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
    await this.buildPyramid(z - 2, P);
    this.stage = 'rendered';
    return this.map;
  }

  /** Overviews below the block levels, down to where the map fits in one or two tiles. */
  async buildPyramid(fromZ, P) {
    let z = fromZ;
    while (z > 0) {
      const keys = this.store.keysAt(z);
      const xs = keys.map((k) => k[0]), ys = keys.map((k) => k[1]);
      if (!keys.length || (Math.max(...xs) - Math.min(...xs) <= 1 && Math.max(...ys) - Math.min(...ys) <= 1 && z <= this.map.z - 4)) break;
      const parents = new Map();
      for (const [x, y] of keys) parents.set((x >> 1) + ',' + (y >> 1), [x >> 1, y >> 1]);
      await Promise.all([...parents.values()].map(async ([px, py]) => {
        const children = [[0, 0], [1, 0], [0, 1], [1, 1]].map(([dx, dy]) => this.store.get(z, 2 * px + dx, 2 * py + dy));
        const blob = await this.pool.run('pyramid', { children, format: P.format, quality: P.quality });
        if (blob) this.store.set(z - 1, px, py, blob);
      }));
      z--;
      this.map.minZ = z;
    }
    this.map.minZ = Math.min(this.map.minZ, z);
  }

  /** Lat/lon bounds of the rendered map. */
  mapBounds() {
    if (!this.map) return null;
    const [x0, y0, x1, y1] = this.map.bounds;
    const a = pxToLonLat(x0 * 256, y0 * 256, this.map.z), b = pxToLonLat((x1 + 1) * 256, (y1 + 1) * 256, this.map.z);
    return [[b[1], a[0]], [a[1], b[0]]];
  }
}

function pathOf(f) { return f.webkitRelativePath || f.relPath || f.name; }

/** Strip everything that isn't plain data before posting the dataset to a worker. */
function plainDataset(ds) {
  return {
    images: ds.images.map((im) => ({ ...im, footprint: im.footprint || null })),
    cameras: ds.cameras, frame: { lat0: ds.frame.lat0, lon0: ds.frame.lon0, h0: ds.frame.h0 }, groundZ: ds.groundZ,
  };
}

/** Full-res pixel rectangle of a photo needed for a block (projected corners/edges at min and max height). */
function cropFor(d, corners, hf, zmin, zmax) {
  const { im, K, r2 } = d;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, n = 0;
  const N = 6;
  for (let i = 0; i <= N; i++) for (let j = 0; j <= N; j++) {
    const u = i / N, v = j / N;
    const E = (corners[0][0] * (1 - u) + corners[1][0] * u) * (1 - v) + (corners[3][0] * (1 - u) + corners[2][0] * u) * v;
    const Nn = (corners[0][1] * (1 - u) + corners[1][1] * u) * (1 - v) + (corners[3][1] * (1 - u) + corners[2][1] * u) * v;
    for (const Z of [hf(E, Nn), zmin, zmax]) {
      const p = project(K, im.R, im.C, E, Nn, Z, r2 * 1.5);
      if (!p) continue;
      n++;
      if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0]; if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
    }
  }
  if (!n) return null;
  const pad = 24;
  x0 = Math.max(0, Math.floor(x0 - pad)); y0 = Math.max(0, Math.floor(y0 - pad));
  x1 = Math.min(K.w, Math.ceil(x1 + pad)); y1 = Math.min(K.h, Math.ceil(y1 + pad));
  if (x1 - x0 < 4 || y1 - y0 < 4) return null;
  return [x0, y0, x1 - x0, y1 - y0];
}
