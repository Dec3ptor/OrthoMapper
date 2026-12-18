// Processing pipeline (main thread): ingest -> metadata -> photo prep & quality -> matching ->
// bundle adjustment -> map rendering -> tile pyramid. Heavy work runs in the worker pool.
import { parseJpegMeta, normalizeMeta } from './exif.js';
import { parseLog } from './logs.js';
import { buildDataset, computeFootprints, findPairs, enabledImages, inUse, pairMap, aglOf } from './dataset.js';
import { photoFootprints, photosForArea, clipGrid, areaGrid } from './aoi.js';
import { Pool, mapLimit } from './pool.js';
import { TileStore } from './tiles.js';
import { LocalFrame, zoomForGsd, lonLatToPx, pxToLonLat, mercPixelSize, clipConvex, polygonAreaXY, haversine, utmZone } from './geo.js';
import { project, validR2, triangulate, pixelToSurface } from './camera.js';
import { parseGcpFile, resolveGcps, writeOdmGcpList, gcpAgreement } from './gcp.js';
import { gcpBrief } from './brief.js';
import { heightFn, subSurface } from './surface.js';
import { subSeams, seamShare } from './seams.js';
import { analyse } from './analysis.js';
import { median } from './linalg.js';
import { newScratchSession, sweepScratch, removeScratch } from './scratch.js';
import { finishAlignment } from './finish.js';
import { levelsFor, smoothCells, blendSurface, MAXV, HALF } from './dense.js';

const DEG = Math.PI / 180;
const MB = 1048576;

// Peak memory of a worker job in MB (what it holds at once; see worker.js), for the pool's budget.
// prep: the decoded photo (as much again while it is scaled), its match-size canvas, RGBA
// copy and grey, and the corner score image. match/shift: both grey copies and their pyramids.
const memPrep = (W, H, mw, mh) => (W * H * 8 + mw * mh * 14) / MB + 24;
const memPair = (a, b) => ((a.w * a.h + b.w * b.h) * 6) / MB + 24;

/**
 * Dense point filtering: which measured heights are kept. minScore: the photos' agreement (mean
 * NCC), unique: how far the best height must beat any other, agree: how many height steps a point
 * may be off its neighbours, minViews: how many photos must see it (two can agree on a wrong height
 * along an edge). Mild keeps the most (trees, grass, some noise); aggressive the fewest.
 */
export const FILTER = {
  mild: { minScore: 0.3, unique: 0.02, agree: 4, minViews: 2 },
  moderate: { minScore: 0.5, unique: 0.05, agree: 2, minViews: 3 },
  aggressive: { minScore: 0.65, unique: 0.08, agree: 1.5, minViews: 3 },
};
/** Grey-scale opening of a height grid (lowest, then highest, over squares of 2r + 1): peaks narrower than that go. */
function greyOpen(z, w, h, r) {
  const run = (src, max) => {
    const t = new Float32Array(w * h), o = new Float32Array(w * h), pick = max ? Math.max : Math.min;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = src[y * w + x];
      for (let i = Math.max(0, x - r); i <= Math.min(w - 1, x + r); i++) v = pick(v, src[y * w + i]);
      t[y * w + x] = v;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = t[y * w + x];
      for (let j = Math.max(0, y - r); j <= Math.min(h - 1, y + r); j++) v = pick(v, t[j * w + x]);
      o[y * w + x] = v;
    }
    return o;
  };
  return run(run(z, false), true);
}
/** True ortho: the finest cell (m) of the surface photos are checked against for what hides what. */
const OCCL_CELL = 0.15;
/** Dense surface densities: cell size in photo pixels. */
export const DENSITY = {
  low: { px: 8, label: 'Low' },
  medium: { px: 4, label: 'Medium' },
  high: { px: 2, label: 'High' },
  ultra: { px: 1, label: 'Ultra' },
};
const fmtCm = (m) => (m < 1 ? `${(m * 100).toFixed(m < 0.1 ? 1 : 0)} cm` : `${m.toFixed(2)} m`);
const fmtM = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)} million` : Math.round(n).toLocaleString());

export const PRESETS = {
  draft: {
    label: 'Draft', note: 'Fast preview at ¼ resolution.',
    matchSize: 1000, kpCell: 48, zoom: -2, blend: 'feather', interp: 'bilinear', surface: 'plane', format: 'image/webp', quality: 0.85, sharp: 0.05,
  },
  standard: {
    label: 'Standard', note: 'Half resolution, smooth terrain model.',
    matchSize: 1400, kpCell: 40, zoom: -1, blend: 'feather', interp: 'bicubic', surface: 'terrain', seams: true, seamSoft: 0.8, format: 'image/webp', quality: 0.9, sharp: 0.03,
  },
  high: {
    label: 'High', note: 'Full resolution, surface model, sharp seams.',
    matchSize: 1800, kpCell: 36, zoom: 0, blend: 'feather', interp: 'bicubic', surface: 'surface', seams: true, seamSoft: 0.4, format: 'image/webp', quality: 0.95, sharp: 0.02,
  },
  max: {
    label: 'Max', note: 'Every pixel the photos hold, multi-band seams, lossless tiles. Slowest.',
    matchSize: 2400, kpCell: 32, zoom: 0, finer: true, blend: 'multiband', interp: 'bicubic', surface: 'surface', seams: true, format: 'image/png', quality: 1, sharp: 0.02,
  },
};

const IMG_RE = /\.(jpe?g)$/i;
const LOG_RE = /\.(mrk|csv|gpx|kml|srt|txt|nav|obs)$/i;

export class Project {
  constructor({ log = () => {}, progress = () => {}, event = () => {}, poolSize } = {}) {
    this.log = log;
    this.progress = progress;
    // what is happening, for drawing it live on the map: event(type, data)
    this.event = event;
    // Phones: the page and all its workers share what the browser allows one tab (about 1.5–3 GB,
    // less than the phone's RAM), and Safari does not report the device memory at all.
    const ua = navigator.userAgent || '';
    const iOS = /iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1);
    this.mobile = iOS || /Android|Mobile/.test(ua);
    this.memMB = navigator.deviceMemory ? navigator.deviceMemory * 1024 : iOS ? 2048 : 4096;
    if (this.mobile) this.memMB = Math.min(this.memMB, 3072);
    const hc = navigator.hardwareConcurrency || 4;
    this.poolSize = poolSize || Math.max(2, Math.min(this.mobile ? 3 : 8, hc - 1));
    this.pool = new Pool(new URL('./worker.js', import.meta.url), this.poolSize);
    this.setLowMemory(false);
    // grey photo copies go to the device's storage when there would be too many to hold
    this.scratchOK = !!globalThis.navigator?.storage?.getDirectory;
    this.scratch = null;
    this.processing = 'auto'; // 'auto' | 'gpu' | 'cpu' (see chooseGPU)
    // the longest side the photos are used at (px; 0: as taken): caps the map's detail, the matching,
    // the 3D model's texture and the splats (each step otherwise takes what it needs, up to full size)
    this.photoCap = 0;
    this.reset();
  }

  reset() {
    this.files = new Map(); // id -> File
    this.photoFiles = [];
    this.logFiles = [];
    this.ds = null;
    this.prep = new Map();
    this.seamEdits = []; // photos chosen by hand for spots of the map: { E, N, R, id }
    // ground control: [{ id, name, lat, lon, h, check, marks: Map(imageId → [u, v]) }]
    this.gcps = [];
    this.gcpFiles = [];
    this.gcpParsed = null;
    this.gcpCrs = null;
    this.gcpOverride = null;
    this.gcpAccuracy = 0.02; // m, horizontal (vertical 1.5×)
    this.seamUndo = [];
    this.area = null; // the area to map, [[lat, lon], ...], or null for everything
    this.analysis = null;
    this.recon = null;
    this.scan = null; // a phone scan (scanio.js): its frames, poses and LiDAR points
    this.spill = false; // whether new grey copies go to scratch files
    this.gpu = null;
    if (this.scratch) { const old = this.scratch; old.release(); removeScratch(old.name); }
    this.scratch = this.scratchOK ? newScratchSession() : null;
    if (this.scratch) sweepScratch([this.scratch.name]);
    this.store = new TileStore();
    // a tile kept on storage is deleted once replaced (a little later: the map may still be drawing it)
    const session = this.scratch?.name;
    this.store.release = (b) => { if (session && b instanceof File && b.name) setTimeout(() => removeScratch(session, b.name), 30000); };
    this.map = null; // { z, minZ, bounds }
    this.stage = 'empty';
    this.opened = null; // { name, saved } when opened from a project file (projectfile.js)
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
      else if (/gcp|control/i.test(f.name) && /\.(txt|csv|tsv)$/i.test(f.name)) { this.gcpFiles.push(f); logs++; }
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
      done++;
      this.progress({ stage: 'metadata', f: done / files.length, done, total: files.length });
      if (meta.lat != null) this.event('photoRead', { lat: meta.lat, lon: meta.lon });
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
    // GCP marks belong to photos by name: ids change when photos are added
    const markNames = this.ds ? this.gcps.map((g) => [...g.marks].map(([id, uv]) => [this.ds.images[id]?.name, uv])) : null;
    this.ds = buildDataset(images, logs);
    files.forEach((f, i) => this.files.set(i, f));
    if (markNames) {
      const byName = new Map(this.ds.images.map((im) => [im.name, im.id]));
      this.gcps.forEach((g, k) => { g.marks = new Map(markNames[k].map(([n, uv]) => [byName.get(n), uv]).filter(([id]) => id != null)); });
    }
    for (const w of this.ds.warnings) this.log(w.text, w.level);
    if (this.area) this.applyArea();
    this.logs = logs;
    for (const f of this.gcpFiles.splice(0)) {
      try { await this.loadGcps(f); } catch (e) { this.log(`${f.name}: ${e.message || e}`, 'warn'); }
    }
    this.stage = 'metadata';
    return this.ds;
  }

  /** Decode every photo once: match-size copy, keypoints, sharpness, exposure, thumbnail. Then analyse. */
  async preparePhotos(preset) {
    this.cancelled = false;
    const P = this.capped(PRESETS[preset]);
    const ims = enabledImages(this.ds);
    const need = () => enabledImages(this.ds).filter((im) => { const p = this.prep.get(im.id); return !p || p.matchSize !== P.matchSize; });
    // grey copies of every photo at match size: kept on the device's storage instead of in memory
    // on a phone, or on a computer when there are enough of them to matter
    const greyMB = ims.reduce((t, im) => { const s = Math.min(1, P.matchSize / Math.max(im.meta.width, im.meta.height)); return t + (im.meta.width * im.meta.height * s * s) / MB; }, 0);
    this.spill = !!this.scratch && (this.mobile || greyMB > this.memMB * 0.15);
    await this.prepList(need(), P);
    this.pool.recycle();
    await this.settle();
    if (this.ds.frame.groundGuess != null) {
      await this.estimateGround();
      // the measured flying height changes the footprints, so the area may take in other photos
      if (this.area) {
        const before = enabledImages(this.ds).length, sel = this.applyArea();
        if (sel.used !== before) this.log(`With the measured flying height, the area to map takes ${sel.used} of ${sel.ticked} photos.`);
        const more = need();
        if (more.length) { await this.prepList(more, P); this.pool.recycle(); }
      }
    }
    this.analysis = analyse(this.ds, this.prep);
    this.stage = 'analysed';
    return this.analysis;
  }

  async prepList(todo, P, onEach = null) {
    this.event('prepStart', { ids: todo.map((im) => im.id) });
    let done = 0;
    await Promise.all(todo.map(async (im) => {
      const W = im.meta.width, H = im.meta.height;
      const s = Math.min(1, P.matchSize / Math.max(W, H));
      const mw = Math.round(W * s), mh = Math.round(H * s);
      const scratch = this.spill ? { session: this.scratch.name, name: `${im.id}-${mw}x${mh}.grey` } : null;
      const r = await this.pool.run('prep', { file: this.files.get(im.id), mw, mh, kpCell: P.kpCell, perCell: 2, scratch }, [], null, memPrep(W, H, mw, mh));
      if (r.decodedW !== W || r.decodedH !== H) this.log(`${im.name}: decoded size ${r.decodedW}×${r.decodedH} differs from metadata ${W}×${H}.`, 'warn');
      if (r.scratchFailed && this.spill) { this.spill = false; this.log('Could not keep the photo copies on this device\'s storage, so they stay in memory (private browsing, or the storage is full).', 'warn'); }
      const old = this.prep.get(im.id);
      if (old?.thumbURL) URL.revokeObjectURL(old.thumbURL);
      if (old?.ref && old.ref.name !== r.ref?.name) removeScratch(old.ref.session, old.ref.name);
      this.prep.set(im.id, { ...r, s: mw / W, matchSize: P.matchSize, thumbURL: URL.createObjectURL(r.thumb) });
      done++;
      this.progress({ stage: 'prep', f: done / todo.length, done, total: todo.length, id: im.id });
      onEach?.(done, todo.length);
      this.event('prepDone', { id: im.id });
    }));
    this.checkCancel();
  }

  /** Match overlapping photos and run the bundle adjustment. */
  async align(preset) {
    this.cancelled = false;
    const ds = this.ds;
    await this.checkHeadings();
    computeFootprints(ds, ds.groundZ);
    const pairs = findPairs(ds, {});
    const ims = enabledImages(ds);
    this.log(`Matching ${pairs.length} overlapping photo pairs${(await this.chooseGPU()) ? ` on the GPU (${this.gpu.name})` : ''}…`);
    this.event('pairs', { n: pairs.length });
    const t0 = performance.now();
    let done = 0;
    const results = [];
    const matchOne = async (p) => {
      const a = ds.images[p.i], b = ds.images[p.j];
      const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
      if (!pa || !pb) return null;
      const cam = { KI: ds.cameras[a.cam].K, RI: a.R, CI: a.C, sI: pa.s, KJ: ds.cameras[b.cam].K, RJ: b.R, CJ: b.C, sJ: pb.s, groundZ: ds.groundZ };
      const r = await this.pool.run('match', {
        I: { ...this.greyArg(a.id), kp: pa.kp }, J: this.greyArg(b.id), cam,
        // search radius: what the GPS may be off by (standard GPS: several metres, worse with lag on older drones)
        opts: { priorErrPx: Math.max(1, 5 * Math.max(a.sigmaXY ?? 3, b.sigmaXY ?? 3)) / (a.gsd / pa.s) },
        gpu: !!this.gpu?.match,
      }, [], null, memPair(pa, pb));
      if (r.gpuError) this.gpuFailed('matching', r.gpuError);
      return r.n ? { i: p.i, j: p.j, matches: r.matches } : null;
    };
    await Promise.all(pairs.map(async (p) => {
      const r = await matchOne(p);
      if (r) results.push(r);
      done++;
      this.progress({ stage: 'match', f: done / pairs.length, done, total: pairs.length });
      this.event('pairDone', { i: p.i, j: p.j, n: r ? r.matches.length / 8 : 0 });
    }));
    this.checkCancel();
    this.pool.recycle(); // hand back the matching workers' memory before the adjustment
    await this.settle();
    results.sort((x, y) => x.i - y.i || x.j - y.j);
    const nMatch = results.reduce((s, r) => s + r.matches.length / 8, 0);
    this.log(`Matched ${results.length}/${pairs.length} pairs, ${Math.round(nMatch).toLocaleString()} tie points in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
    const kps = ims.filter((im) => this.prep.has(im.id)).map((im) => { const p = this.prep.get(im.id); return [im.id, { kp: p.kp, s: p.s, w: p.w, h: p.h }]; });
    const s = median(ims.map((im) => this.prep.get(im.id)?.s || 1));
    const dsPlain = plainDataset(ds);
    const P = PRESETS[preset];
    // the matches are handed over, not copied (the page has no further use for them), and the
    // adjustment runs on its own: nothing else starts while it holds the tie points
    const onMsg = (msg) => {
      if (msg.trace) this.event('trace', { text: msg.trace });
      if (msg.log) this.log(msg.log);
      if (msg.f != null) this.progress({ stage: 'adjust', f: msg.f });
      if (msg.cams) this.event('cams', { cams: msg.cams });
    };
    const a = await this.pool.run('recon', {
      ds: dsPlain, kps, pairs: results,
      opts: { freeIntrinsics: ['f', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2'], huber: 1.5 / s, gcps: this.gcpInput(), releasePairs: true },
    }, results.map((x) => x.matches.buffer), onMsg, Infinity);
    results.length = 0;
    this.event('trace', { text: 'alignment received' });
    // end the alignment worker before the rest: Safari gives a worker's memory back only when it ends
    this.pool.recycle();
    if (!a.ok) throw new Error(a.reason || 'Alignment failed.');
    await this.settle();
    const T = a.trackData, tf = new Set([a.points.xyz, a.points.err, ...Object.values(T)].filter((x) => ArrayBuffer.isView(x)).map((x) => x.buffer));
    const job = { ds: a.ds, points: a.points, trackData: T, surfaceMode: P.surface };
    let fin;
    if (this.lowMem) {
      // low-memory mode: on the page itself (no worker, nothing copied); the screen waits a moment
      this.event('trace', { text: 'brightness on the page' });
      await new Promise((r) => setTimeout(r, 50));
      fin = finishAlignment(job, onMsg).result;
      this.event('trace', { text: 'results ready' });
    } else {
      this.event('trace', { text: 'starting the brightness worker' });
      fin = await this.pool.run('reconFinish', job, [...tf], onMsg, Infinity);
      this.event('trace', { text: 'results received' });
      this.pool.recycle();
      this.event('trace', { text: 'worker ended' });
    }
    await this.settle();
    this.event('trace', { text: 'applying the alignment' });
    const r = { ok: true, rms: a.rms, aligned: a.aligned, unconnected: a.unconnected, tracks: a.tracks, gpsResidualMedian: a.gpsResidualMedian, intrinsics: a.intrinsics, gcp: a.gcp, ...fin };
    // apply results
    for (const u of r.images) {
      const im = ds.images[u.id];
      Object.assign(im, { R: u.R, C: u.C, aligned: u.aligned, reproj: u.reproj, tieObs: u.tieObs, gpsShift: u.gpsShift, gpsShiftZ: u.gpsShiftZ, footprint: u.footprint, gsd: u.gsd, rad: u.rad });
    }
    for (const [k, K] of Object.entries(r.cameras)) ds.cameras[k].K = K;
    ds.groundZ = r.groundZ;
    this.recon = r;
    this.log(`Aligned ${r.aligned} of ${ims.length} photos, reprojection error ${r.rms.toFixed(2)} px; GPS corrections median ${r.gpsResidualMedian.toFixed(1)} m.`, r.unconnected ? 'warn' : 'ok');
    const A = r.gcp && gcpAgreement(r.gcp.before, this.rtkShare(), r.gcp.geom);
    if (A) for (const n of A.notes) this.log(`Ground control check: ${n.text}`, n.level === 'warn' ? 'warn' : n.level === 'good' ? 'ok' : 'info');
    this.event('aligned', { points: r.points });
    this.stage = 'aligned';
    return r;
  }

  /**
   * Dense surface and point cloud (see dense.js), after the alignment: density 'low' | 'medium' |
   * 'high' | 'ultra' (cells of 8, 4, 2 or 1 photo pixels), or null for the tie points only; filter
   * 'mild' | 'moderate' | 'aggressive' (see FILTER). The map is then drawn on it (r.surface; the
   * tie-point surface is kept as r.surfaceSparse), or with drawOn 'sparse' still on the tie-point
   * surface (the dense one is then only for heights and exports). Kept between builds while the
   * alignment, the density and the filter stay the same.
   */
  async densify(density, filter = 'moderate', drawOn = 'dense') {
    this.cancelled = false;
    const r = this.recon, ds = this.ds;
    if (!r.surfaceSparse) r.surfaceSparse = r.surface;
    const area = this.areaENU();
    const flt = FILTER[filter] || FILTER.moderate;
    const key = density + '|' + filter + '|' + JSON.stringify(area);
    if (!density) { r.surface = r.surfaceSparse; r.dense = null; return null; }
    const onDense = drawOn !== 'sparse';
    if (r.dense?.key === key) {
      r.surface = onDense ? r.dense.surface : r.surfaceSparse;
      this.log(`Using the dense surface already made (${r.dense.label})${onDense ? '' : '; the map is drawn on the tie-point surface'}.`);
      return r.dense;
    }
    r.surface = r.surfaceSparse; r.dense = null;
    const sparse = r.surfaceSparse;
    const ims = enabledImages(ds).filter((im) => im.aligned && im.footprint);
    const gsd = median(ims.map((im) => im.gsd).filter((g) => g > 0)) || 0.03;
    const f = DENSITY[density].px;
    // the area: what the photos cover, cut to the area to map
    const fp = ims.flatMap((im) => im.footprint);
    let bx0 = Math.min(...fp.map((p) => p[0])), by0 = Math.min(...fp.map((p) => p[1])), bx1 = Math.max(...fp.map((p) => p[0])), by1 = Math.max(...fp.map((p) => p[1]));
    if (area) {
      bx0 = Math.max(bx0, Math.min(...area.map((p) => p[0])) - 2); by0 = Math.max(by0, Math.min(...area.map((p) => p[1])) - 2);
      bx1 = Math.min(bx1, Math.max(...area.map((p) => p[0])) + 2); by1 = Math.min(by1, Math.max(...area.map((p) => p[1])) + 2);
    }
    let cell = gsd * f;
    // a grid the device can hold (heights, scores and colours: 8 bytes a cell)
    const maxCells = (this.mobile || this.lowMem ? 0.04 : 0.1) * this.memMB * MB / 8;
    const cells0 = ((bx1 - bx0) / cell) * ((by1 - by0) / cell);
    if (cells0 > maxCells) {
      cell *= Math.sqrt(cells0 / maxCells);
      this.log(`The dense surface would have ${fmtM(cells0)} cells, more than this device can hold: made with ${fmtCm(cell)} cells instead of ${fmtCm(gsd * f)}.`, 'warn');
    }
    const W = Math.ceil((bx1 - bx0) / cell) + 1, H = Math.ceil((by1 - by0) / cell) + 1;
    const agl = median(ims.map((im) => im.C[2] - r.groundZ));
    const up = Math.min(0.3 * agl, 25) + 2, down = Math.min(0.15 * agl, 8) + 2;
    const levels = levelsFor(cell, up + down);
    const B = Math.max((HALF + 2) << (levels - 1), Math.ceil(3 * smoothCells(cell)) + 6); // border cells around each tile
    const T = this.mobile || this.lowMem ? 384 : 768; // tile, in cells
    const nx = Math.ceil(W / T), ny = Math.ceil(H / T);
    const hf = heightFn(sparse);
    const zmin = (sparse.zmin ?? r.groundZ) - down, zmax = (sparse.zmax ?? r.groundZ) + up;
    const info = ims.map((im) => ({ im, K: ds.cameras[im.cam].K }));
    const gpu = await this.chooseGPU();
    this.log(`Making the dense surface (${DENSITY[density].label}, ${filter} filtering): ${W.toLocaleString()} × ${H.toLocaleString()} cells of ${fmtCm(cell)}, ${nx * ny} tiles${gpu ? ` on the GPU (${gpu.name})` : ''}…`);
    const t0 = performance.now();
    // measured heights (the point cloud), the surface the map is drawn on, scores and colours
    const z = new Float32Array(W * H), zs = new Float32Array(W * H), rel = new Uint8Array(W * H), score = new Uint8Array(W * H), rgb = new Uint8Array(W * H * 3);
    const tiles = [];
    for (let ty = 0; ty < ny; ty++) for (let tx = 0; tx < nx; tx++) tiles.push([tx, ty]);
    let done = 0;
    this.progress({ stage: 'dense', f: 0, done: 0, total: tiles.length });
    await mapLimit(tiles, this.poolSize, async ([tx, ty]) => {
      this.checkCancel();
      const i0 = tx * T, j0 = ty * T, iw = Math.min(T, W - i0), jh = Math.min(T, H - j0);
      const x0 = bx0 + (i0 - B) * cell, y0 = by0 + (j0 - B) * cell, w = iw + 2 * B, h = jh + 2 * B;
      const corners = [[x0, y0], [x0 + (w - 1) * cell, y0], [x0 + (w - 1) * cell, y0 + (h - 1) * cell], [x0, y0 + (h - 1) * cell]];
      const cx = x0 + (w - 1) * cell / 2, cy = y0 + (h - 1) * cell / 2;
      // the photos nearest the tile that see it, at about a pixel per cell
      const cand = [];
      for (const d of info) {
        const crop = cropFor({ ...d, r2: validR2(d.K) }, corners, hf, zmin, zmax);
        if (!crop || crop[2] * crop[3] < 0.05 * w * h * (cell / d.im.gsd) ** 2) continue;
        cand.push({ d, crop, dist: Math.hypot(d.im.C[0] - cx, d.im.C[1] - cy) });
      }
      cand.sort((a, b) => a.dist - b.dist);
      const use = cand.slice(0, MAXV);
      if (use.length >= 2) {
        const sources = [], images = [];
        for (const { d, crop } of use) {
          const sc = Math.min(1, d.im.gsd / cell);
          sources.push({ id: d.im.id, file: this.files.get(d.im.id), sx: crop[0], sy: crop[1], sw: crop[2], sh: crop[3], dw: Math.max(8, Math.round(crop[2] * sc)), dh: Math.max(8, Math.round(crop[3] * sc)), fw: d.K.w, fh: d.K.h });
          images.push({ id: d.im.id, K: d.K, R: d.im.R, C: d.im.C });
        }
        const job = { x0, y0, cell, w, h, levels, up, down, ...flt, surface: subSurface(sparse, x0 - 5, y0 - 5, x0 + w * cell + 5, y0 + h * cell + 5), images };
        const mem = (sources.reduce((a, s) => a + s.dw * s.dh * 6 + s.fw * s.fh * 4, 0) + w * h * 40) / MB + 24;
        const res = await this.pool.run('dense', { job, sources, gpu: !!this.gpu?.dense }, [], null, mem);
        if (res.gpuError) this.gpuFailed('the dense surface', res.gpuError);
        for (let j = 0; j < jh; j++) {
          const src = (j + B) * w + B, dst = (j0 + j) * W + i0;
          z.set(res.z.subarray(src, src + iw), dst);
          zs.set(res.zs.subarray(src, src + iw), dst);
          rel.set(res.rel.subarray(src, src + iw), dst);
          score.set(res.score.subarray(src, src + iw), dst);
          rgb.set(res.rgb.subarray(3 * src, 3 * (src + iw)), 3 * dst);
        }
      } else {
        for (let j = 0; j < jh; j++) for (let i = 0; i < iw; i++) zs[(j0 + j) * W + i0 + i] = z[(j0 + j) * W + i0 + i] = hf(bx0 + (i0 + i) * cell, by0 + (j0 + j) * cell);
      }
      done++;
      this.progress({ stage: 'dense', f: done / tiles.length, done, total: tiles.length });
      this.event('denseTile', { x0: bx0 + i0 * cell, y0: by0 + j0 * cell, x1: bx0 + (i0 + iw) * cell, y1: by0 + (j0 + jh) * cell });
    });
    this.checkCancel();
    const zd = blendSurface({ w: W, h: H, cell }, zs, rel, z, score, zs, (i, j) => hf(bx0 + i * cell, by0 + j * cell));
    zs.set(zd);
    let n = 0, zlo = Infinity, zhi = -Infinity;
    for (let k = 0; k < W * H; k++) { if (score[k]) n++; if (zs[k] < zlo) zlo = zs[k]; if (zs[k] > zhi) zhi = zs[k]; }
    // how much of the mapped ground (the tie points' coverage) was measured
    let seen = 0, hit = 0;
    const cov = r.coverage ? heightFn(r.coverage) : null;
    for (let j = 0; j < H; j += 2) for (let i = 0; i < W; i += 2) {
      if (cov && cov(bx0 + i * cell, by0 + j * cell) < 0.5) continue;
      seen++; if (score[j * W + i]) hit++;
    }
    const surface = { x0: bx0, y0: by0, cell, w: W, h: H, z: zs, zmin: zlo, zmax: zhi, mode: 'dense' };
    r.dense = { key, density, filter, label: DENSITY[density].label, surface, z, score, rgb, rel, n, cell };
    r.surface = onDense ? surface : r.surfaceSparse;
    this.log(`Dense surface: ${n.toLocaleString()} points, measured on ${Math.round((100 * hit) / Math.max(1, seen))}% of the mapped ground (the rest is filled in), in ${((performance.now() - t0) / 1000).toFixed(0)} s.`, 'ok');
    this.event('dense', { n });
    return r.dense;
  }

  /** Whether a photo's grey copy is at hand (a project opened from a file has only the photo check's numbers). */
  hasGrey(id) { const p = this.prep.get(id); return !!(p && (p.grey || p.ref)); }

  /**
   * Make sure the photos ims can be used for `what` (a project opened from a file has no photos
   * until they are added again): their files, and unless grey is false their grey copies (made
   * again here, at the size they were made for the alignment).
   */
  async readyPhotos(ims, what = 'This', { grey = true, onProgress = null } = {}) {
    const miss = ims.filter((im) => !this.files.get(im.id));
    if (miss.length) {
      throw Object.assign(new Error(`${what} needs the photos, and this project was opened from a project file, which keeps the results but not the photos (${miss.length} of ${ims.length} missing). Add the photo folder again (Choose folder, or drop it here), then try again`), { needPhotos: true });
    }
    if (!grey) return;
    const todo = ims.filter((im) => !this.hasGrey(im.id));
    if (!todo.length) return;
    const P0 = this.capped(PRESETS[(this.alignKey || '').split(':')[0]] || PRESETS.high);
    const size = this.prep.get(todo[0].id)?.size;
    this.spill = !!this.scratch && this.mobile;
    this.cancelled = false;
    // (a project opened from a file keeps no working copies of the photos: they are read again, a
    // minute or more for many large photos; the caller's progress says so)
    this.log(`${what}: reading ${todo.length} photo(s) again first (a project file keeps the results, not the photos' working copies).`);
    const tell = (k, n) => onProgress?.(`Reading the photos: ${k} of ${n}`, k / n);
    tell(0, todo.length);
    await this.prepList(todo, size ? { ...P0, matchSize: size } : P0, tell);
    this.pool.recycle();
  }

  /**
   * Photos added to a project opened from a project file: matched to its photos by name and size
   * (or path), so the results stay and processing can carry on. Returns { matched, total, other }.
   */
  relinkPhotos(list) {
    const ims = this.ds?.images || [];
    const byPath = new Map(ims.map((im) => [im.path, im])), byName = new Map();
    for (const im of ims) { const k = im.name + '|' + im.size; if (!byName.has(k)) byName.set(k, im); }
    let matched = 0, other = 0;
    for (const f of list) {
      if (!IMG_RE.test(f.name)) continue;
      const im = byName.get(f.name + '|' + f.size) || byPath.get(pathOf(f));
      if (!im) { other++; continue; }
      if (!this.files.get(im.id)) matched++;
      this.files.set(im.id, f);
      if (!this.photoFiles.includes(f)) this.photoFiles.push(f);
    }
    return { matched, total: ims.length, other, have: ims.filter((im) => this.files.get(im.id)).length };
  }

  /** A photo's grey copy for a worker job: the copy itself, or where it is kept and how to remake it. */
  greyArg(id) {
    const p = this.prep.get(id);
    return p.grey ? { grey: p.grey, w: p.w, h: p.h } : { ref: p.ref, file: this.files.get(id), w: p.w, h: p.h };
  }
  seamGrey(id) {
    const g = this.greyArg(id);
    return { grey: g.grey, ref: g.ref, file: g.file, gw: g.w, gh: g.h };
  }

  /**
   * Whether this build uses the GPU (see gpu.js): processing 'auto' (when the browser offers one),
   * 'gpu' or 'cpu'. Asked of a worker, where the work runs. Sets this.gpu = { name, draw, match } or null.
   */
  async chooseGPU() {
    this.gpu = null;
    // low-memory mode (after the browser ended a build) keeps to the CPU, unless the GPU is asked for
    if (this.processing === 'cpu' || (this.processing === 'auto' && this.lowMem)) return null;
    const st = await this.gpuStatus();
    if (!st.ok) {
      if (this.processing === 'gpu') this.log(`No GPU to use (${st.why}): working on the CPU.`, 'warn');
      return null;
    }
    // a software stand-in for a GPU is slower than the CPU code: only when asked for
    if (st.software && this.processing === 'auto') return null;
    this.gpu = { name: st.name, draw: true, match: true, dense: true };
    // (once a build: the built-in graphics, when the computer may have a faster card)
    if (st.fix && !this.gpuWarned) { this.gpuWarned = true; this.log(`Using the processor's built-in graphics (${st.name}). ${st.fix}`, 'warn'); }
    return this.gpu;
  }

  /** The GPU a worker sees: { ok, name, software } or { ok: false, why } (asked once). */
  gpuStatus() {
    return (this.gpuStatusP ??= this.pool.run('gpuStatus', {}).catch((e) => ({ ok: false, why: String(e.message || e) })));
  }

  /** The GPU failed at a step: that piece was done on the CPU, and so is the rest of the build. */
  gpuFailed(step, why) {
    if (!this.gpu) return;
    this.gpu = null;
    this.log(`The GPU couldn't carry on ${step} (${why}); the rest is done on the CPU.`, 'warn');
  }

  /**
   * Memory settings. Normal: jobs run side by side within a budget, generously on a computer and
   * carefully on a phone (the tab is ended, not slowed, when it takes too much), and on a phone the
   * workers that decode whole photos are replaced every few photos (see Pool.retire).
   * Low-memory mode (after the browser ended a build): one job at a time in a small budget, workers
   * replaced after each heavy job, and pauses between stages for the browser to take memory back.
   * Slower; the result is the same.
   */
  setLowMemory(on) {
    this.lowMem = !!on;
    const P = this.pool;
    P.size = on ? 1 : this.poolSize;
    P.memBudget = this.memMB * (on ? 0.2 : this.mobile ? 0.3 : 0.45);
    P.retire.clear();
    if (on || this.mobile) P.retire.set('splat', 1);
    const retire = on ? [['prep', 1], ['render', 1], ['crop', 1], ['preview', 2], ['match', 8], ['shift', 8], ['seamSamples', 8], ['fillGaps', 16], ['pyramid', 32]]
      : this.mobile ? [['prep', 4], ['render', 3], ['crop', 4]] : [];
    for (const [t, n] of retire) P.retire.set(t, n);
  }

  /** After a stage's workers are ended: a moment for the browser to take their memory back (phones). */
  settle() {
    const ms = this.lowMem ? 1500 : this.mobile ? 300 : 0;
    return ms ? new Promise((r) => setTimeout(r, ms)) : Promise.resolve();
  }

  /** Scratch session for finished tiles: on a phone (or a very big job) they go to storage too. */
  get tileKeep() { return this.spill ? this.scratch.name : null; }

  /** Image shift between two prepared photos (cached per match size). */
  async shift(a, b) {
    const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
    if (!pa || !pb) return null;
    this.shifts ??= new Map();
    const key = a.id + '-' + b.id + '-' + pa.w;
    if (!this.shifts.has(key)) this.shifts.set(key, this.pool.run('shift', { I: this.greyArg(a.id), J: this.greyArg(b.id) }, [], null, memPair(pa, pb)));
    return this.shifts.get(key);
  }

  /**
   * Photos without relative altitude only have GPS altitude, so the ground height is unknown.
   * Estimate the flying height from consecutive photos: height ≈ focal length × GPS distance /
   * image shift (nadir photos). The median over many pairs is robust to trees and turns.
   */
  async estimateGround() {
    const ds = this.ds;
    const ims = enabledImages(ds).filter((im) => this.prep.has(im.id) && im.C0);
    ims.sort((a, b) => (a.meta?.time ?? 0) - (b.meta?.time ?? 0) || a.name.localeCompare(b.name, undefined, { numeric: true }));
    const step = Math.max(1, Math.floor((ims.length - 1) / 40));
    const ks = [];
    for (let k = 0; k + 1 < ims.length; k += step) ks.push(k);
    const est = (await mapLimit(ks, 4, async (k) => {
      const a = ims[k], b = ims[k + 1];
      if (a.ypr0.pitch > -75 || b.ypr0.pitch > -75) return null;
      const B = Math.hypot(b.C0[0] - a.C0[0], b.C0[1] - a.C0[1]);
      if (B < 1) return null;
      const m = await this.shift(a, b);
      const d = m && Math.hypot(m.dx, m.dy);
      if (!m || !(m.ratio >= 2) || d < 8) return null;
      const f = ds.cameras[a.cam].K.f * this.prep.get(a.id).s;
      return (a.C0[2] + b.C0[2]) / 2 - (f * B) / d;
    })).filter((v) => v != null && isFinite(v));
    if (est.length < 3) { this.log('Could not measure the flying height from the photos; assuming about 60 m.', 'warn'); return; }
    const g = median(est);
    ds.groundZ = g; ds.frame.groundGuess = g; ds.groundMeasured = true;
    const agl = median(enabledImages(ds).filter((im) => im.C0).map((im) => im.C0[2])) - g;
    this.log(`Flying height measured from the photo overlap: about ${Math.round(agl)} m above the ground (${est.length} photo pairs).`);
  }

  /**
   * Check each flight line's heading against the photos. Consecutive photos on a line overlap, and
   * the direction the picture moves between them, compared with the GPS track, gives the camera's
   * heading. Some drones record a heading that is wrong by up to 180° (a line flown backwards, the
   * gimbal yaw of an older aircraft, a missing value); the guided matcher would then look in the
   * wrong place. Lines whose heading is off by more than 15° are turned to match the photos.
   */
  async checkHeadings() {
    const ds = this.ds;
    const ims = enabledImages(ds).filter((im) => this.prep.has(im.id) && im.C && im.R);
    ims.sort((a, b) => (a.meta?.time ?? 0) - (b.meta?.time ?? 0) || a.name.localeCompare(b.name, undefined, { numeric: true }));
    const N = ims.length;
    if (N < 3) return;
    const ad = (x) => { x %= 2 * Math.PI; return x > Math.PI ? x - 2 * Math.PI : x < -Math.PI ? x + 2 * Math.PI : x; };
    const course = [];
    for (let k = 0; k + 1 < N; k++) course.push(Math.atan2(ims[k + 1].C[1] - ims[k].C[1], ims[k + 1].C[0] - ims[k].C[0]));
    // pair k links photos k and k+1 into one line: headings agree and the track runs straight on
    const link = course.map((c, k) => {
      const a = ims[k], b = ims[k + 1];
      if (a.yawKnown && b.yawKnown && Math.abs(ad((a.ypr0.yaw - b.ypr0.yaw) * DEG)) > 20 * DEG) return false;
      if (Math.hypot(b.C[0] - a.C[0], b.C[1] - a.C[1]) < 0.5) return false;
      return (k > 0 && Math.abs(ad(c - course[k - 1])) < 30 * DEG) || (k + 1 < course.length && Math.abs(ad(c - course[k + 1])) < 30 * DEG);
    });
    const K = (im) => ds.cameras[im.cam].K;
    const predShift = (a, b, Ra, Rb) => {
      const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
      const map = pairMap(K(a), Ra, a.C, pa.s, K(b), Rb, b.C, pb.s, ds.groundZ);
      const cx = pa.w / 2, cy = pa.h / 2, q = map.ij(cx, cy);
      return q ? [q[0] - cx, q[1] - cy] : null;
    };
    const meas = await mapLimit(course.map((_, k) => k), 4, async (k) => {
      if (!link[k]) return null;
      const a = ims[k], b = ims[k + 1], pa = this.prep.get(a.id), pb = this.prep.get(b.id);
      // only straight-down photos: in a tilted one the picture's shift mixes near ground and far
      // horizon, and an orbit turns the camera with the track (their gimbal heading is the one to trust)
      if (a.ypr0.pitch > -75 || b.ypr0.pitch > -75) return null;
      const m = await this.shift(a, b);
      if (!m || !(m.ratio >= 1.6)) return null;
      const p = predShift(a, b, a.R, b.R);
      if (!p) return null;
      const lp = Math.hypot(p[0], p[1]), lm = Math.hypot(m.dx, m.dy);
      if (lp < 8 || lm < 8 || lm / lp > 3 || lm / lp < 1 / 3) return null;
      return { k, d: ad(Math.atan2(m.dy, m.dx) - Math.atan2(p[1], p[0])), w: m.ratio, m };
    });
    this.checkCancel();
    // which way yawRotate turns the picture (fixed by the conventions; find it on the strongest pair)
    const strong = meas.filter(Boolean).sort((x, y) => y.w - x.w)[0];
    if (!strong) return;
    const sgn = (() => {
      const a = ims[strong.k], b = ims[strong.k + 1], deg = (strong.d * 180) / Math.PI;
      const err = (s) => { const p = predShift(a, b, yawRotate(a.R, s * deg), yawRotate(b.R, s * deg)); return p ? Math.abs(ad(Math.atan2(strong.m.dy, strong.m.dx) - Math.atan2(p[1], p[0]))) : Infinity; };
      return err(1) <= err(-1) ? 1 : -1;
    })();
    // lines = runs of linked photos; each gets the weighted circular median of its pairs
    let fixed = 0, lines = 0;
    const offs = [];
    for (let k0 = 0; k0 < N;) {
      let k1 = k0;
      while (k1 < N - 1 && link[k1]) k1++;
      const ms = meas.slice(k0, k1).filter(Boolean);
      const wsum = ms.reduce((s2, m) => s2 + m.w, 0);
      if (ms.length && (wsum >= 3 || ms.length >= 2)) {
        let best = 0, bestC = Infinity;
        for (const c of ms) { const cost = ms.reduce((s2, m) => s2 + m.w * Math.abs(ad(m.d - c.d)), 0); if (cost < bestC) { bestC = cost; best = c.d; } }
        const deg = (best * 180) / Math.PI;
        if (Math.abs(deg) > 15) {
          for (let k = k0; k <= k1; k++) {
            const im = ims[k];
            im.R = yawRotate(im.R, sgn * deg); im.R0 = im.R.slice();
            im.sigmaRot = { ...im.sigmaRot, yaw: 8 }; im.yawKnown = true; im.headingFix = deg;
            fixed++;
          }
          lines++; offs.push(Math.round(deg));
        }
      }
      k0 = k1 + 1;
    }
    if (fixed) this.log(`Heading check: turned ${fixed} photo(s) on ${lines} flight line(s) by ${[...new Set(offs)].map((d) => (d > 0 ? '+' : '') + d + '°').join(', ')} to match the photos (the recorded heading was wrong).`, 'warn');
  }

  /** The photos' scale under the photo size cap (photoCap) for a w × h photo: 1 when not capped. */
  capScale(w, h) { return this.photoCap > 0 ? Math.min(1, this.photoCap / Math.max(w, h)) : 1; }

  /** A preset with its matching size under the photo size cap. */
  capped(P) { return this.photoCap > 0 && P.matchSize > this.photoCap ? { ...P, matchSize: this.photoCap } : P; }

  /** Output zoom for a preset (or an explicit zoom). */
  zoomFor(preset, zOverride) {
    const ims = enabledImages(this.ds);
    // photo GSD: from the footprints once computed, else from the height above the estimated ground;
    // coarser by the photo size cap, when the photos are used smaller
    const sz = median(ims.map((im) => this.capScale(im.meta.width || 0, im.meta.height || 0)).filter((k) => k > 0)) || 1;
    const gsd = median(ims.map((im) => (im.gsd > 0 ? im.gsd : aglOf(im, this.ds.groundZ ?? 0) / this.ds.cameras[im.cam].K.f)).filter((g) => g > 0)) / sz;
    if (!(gsd > 0)) return { z: NaN, gsd: NaN, pixel: NaN };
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
    if (await this.chooseGPU()) this.log(`Drawing the map on the GPU (${this.gpu.name}).`);
    const ims = enabledImages(ds).filter((im) => im.footprint);
    // area in tile coordinates
    const toPx = (p) => { const g = frame.toGeodetic(p[0], p[1], 0); return lonLatToPx(g[1], g[0], z); };
    const ll = ims.flatMap((im) => im.footprint.map(toPx));
    // the area to map: blocks and pixels outside it are left out, and the edge mask is cut to it
    // (the alignment's own mask is kept, for building again with another area)
    const area = this.areaENU();
    if (!('coverageAll' in r)) r.coverageAll = r.coverage;
    r.coverage = !area ? r.coverageAll : r.coverageAll ? clipGrid(r.coverageAll, area) : areaGrid(area, Math.max(0.2, Math.sqrt(polygonAreaXY(area)) / 400));
    const BT = 4; // block = 4×4 tiles, aligned so that z-1 and z-2 tiles are complete
    const blockRange = (pts) => [Math.floor(Math.min(...pts.map((p) => p[0])) / 256 / BT), Math.floor(Math.min(...pts.map((p) => p[1])) / 256 / BT),
      Math.floor(Math.max(...pts.map((p) => p[0])) / 256 / BT), Math.floor(Math.max(...pts.map((p) => p[1])) / 256 / BT)];
    let [bx0, by0, bx1, by1] = blockRange(ll);
    if (area) {
      const a = blockRange(area.map(toPx));
      bx0 = Math.max(bx0, a[0]); by0 = Math.max(by0, a[1]); bx1 = Math.min(bx1, a[2]); by1 = Math.min(by1, a[3]);
      if (bx1 < bx0 || by1 < by0) throw new Error('The area to map is outside what the photos cover.');
    }
    const hf = heightFn(r.surface);
    const zmin = r.surface.zmin ?? r.groundZ, zmax = r.surface.zmax ?? r.groundZ;
    const margin = P.blend === 'multiband' ? 64 : 0;
    const RO = { edges: 'trim', gaps: 'transparent', gapColor: '#ffffff', ...(this.renderOpts || {}) };
    const gapTiles = new Set();
    // per-image data
    const info = ims.map((im) => {
      const K = ds.cameras[im.cam].K;
      return { im, K, r2: validR2(K), penalty: (im.aligned ? 0 : 0.6) + (im.ypr0.pitch > -75 ? 0.3 : 0) };
    });
    const ctx = { P, RO, z, pixel, margin, BT, frame, hf, zmin, zmax, info, area, blocks: [] };
    this.rctx = ctx;
    this.seamUndo = [];
    this.seams = P.seams && RO.seams !== false ? await this.computeSeams(info, RO.edges !== 'all') : null;
    // photos chosen by hand for earlier builds of this map
    if (this.seams && this.seamEdits.length) {
      let n = 0;
      for (const e of this.seamEdits) if ((await this.applySeamEdit(e, { render: false, record: false, undo: true })).changed) n++;
      if (n) this.log(`Kept ${n} photo choice(s) made by hand.`);
    }
    this.pool.recycle(); // the seam workers held grey photo copies
    await this.settle();
    const blocks = ctx.blocks;
    for (let by = by0; by <= by1; by++) for (let bx = bx0; bx <= bx1; bx++) {
      const px0 = bx * BT * 256, py0 = by * BT * 256, size = BT * 256;
      // block outline in ENU (with margin)
      const corners = [[px0 - margin, py0 - margin], [px0 + size + margin, py0 - margin], [px0 + size + margin, py0 + size + margin], [px0 - margin, py0 + size + margin]]
        .map(([x, y]) => { const g = pxToLonLat(x, y, z); return frame.toENU(g[1], g[0], frame.h0).slice(0, 2); });
      if (area) {
        const inner = [[px0, py0], [px0 + size, py0], [px0 + size, py0 + size], [px0, py0 + size]].map(([x, y]) => { const g = pxToLonLat(x, y, z); return frame.toENU(g[1], g[0], frame.h0).slice(0, 2); });
        const part = clipConvex(area, inner);
        if (part.length < 3 || polygonAreaXY(part) < 1e-4) continue;
      }
      const cand = info.filter((d) => { const inter = clipConvex(d.im.footprint, corners); return inter.length >= 3 && polygonAreaXY(inter) > 0.01; });
      if (!cand.length) continue;
      blocks.push({ bx, by, px0, py0, size, corners, cand });
    }
    this.map = { z, minZ: z, pixel, preset, blocks: blocks.length, bounds: [bx0 * BT, by0 * BT, (bx1 + 1) * BT - 1, (by1 + 1) * BT - 1] };
    this.log(`Rendering ${blocks.length} blocks at zoom ${z} (${(pixel * 100).toFixed(1)} cm/px)…`);
    this.event('blocks', { z, size: BT * 256, blocks: blocks.map((b) => [b.bx, b.by]) });
    const t0 = performance.now();
    let done = 0;
    await Promise.all(blocks.map(async (b, k) => {
      // the pool runs a few at a time; the others wait in its queue
      const job = this.renderBlock(ctx, b, () => this.event('block', { k, state: 'start' }));
      for (const g of await job) gapTiles.add(g);
      done++;
      this.event('block', { k, state: 'done' });
      this.progress({ stage: 'render', f: done / blocks.length, done, total: blocks.length });
    }));
    this.checkCancel();
    this.log(`Rendered ${this.store.count.toLocaleString()} tiles in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
    this.pool.recycle();
    await this.settle();
    await this.buildPyramid(z - 2, P);
    if (gapTiles.size) {
      if (RO.gaps === 'fill') await this.fillGaps(gapTiles, P);
      else this.log(`${gapTiles.size} map tile(s) have gaps no photo covers${RO.gaps === 'color' ? ' (filled with the gap colour)' : ''}.`);
    }
    this.pool.recycle();
    this.stage = 'rendered';
    return this.map;
  }

  /**
   * Photo crops and render job for a window of the map: px0, py0, w, h in pixels at zoom z, corners
   * its outline in ENU (with any blending margin). only: just this photo, as it alone shows the window.
   */
  windowJob(ctx, { corners, px0, py0, w, h, z, pixel }, cand, { only = null, opts = {} } = {}) {
    const r = this.recon, { P, RO, frame, hf, zmin, zmax } = ctx;
    const sources = [], images = [];
    for (const d of cand) {
      if (only != null && d.im.id !== only) continue;
      const crop = cropFor(d, corners, hf, zmin, zmax);
      if (!crop) continue;
      const gsdImg = Math.max(1e-3, (d.im.C[2] - r.groundZ) / d.K.f);
      const sc = Math.min(1, (gsdImg / pixel) * 1.25);
      sources.push({ id: d.im.id, file: this.files.get(d.im.id), sx: crop[0], sy: crop[1], sw: crop[2], sh: crop[3], dw: Math.max(2, Math.round(crop[2] * sc)), dh: Math.max(2, Math.round(crop[3] * sc)), fw: d.K.w, fh: d.K.h });
      images.push({ id: d.im.id, K: d.K, R: d.im.R, C: d.im.C, rad: d.im.rad, penalty: d.penalty });
    }
    if (!images.length) return null;
    const sb = surfBounds(corners);
    const job = {
      z, px0, py0, w, h, frame: { lat0: frame.lat0, lon0: frame.lon0, h0: frame.h0 },
      surface: subSurface(r.surface, sb[0], sb[1], sb[2], sb[3]), beta: r.beta, images,
      mask: r.coverage ? subSurface(r.coverage, sb[0], sb[1], sb[2], sb[3]) : null,
      occl: this.occluders(sb),
      area: ctx.area || null,
      labels: only == null ? subSeams(this.seams, sb[0], sb[1], sb[2], sb[3]) : null,
      opts: { blend: P.blend, sharp: P.sharp, interp: P.interp, margin: ctx.margin, levels: 5, trim: RO.edges !== 'all', gapColor: RO.gaps === 'color' ? hexRGB(RO.gapColor) : null, seamSoft: P.seamSoft, ...opts },
    };
    return { job, sources };
  }

  /**
   * True ortho: the dense surface around a block (bounds sb), out as far as anything standing on it
   * could hide the block from a photo, at no finer than OCCL_CELL. null without a dense surface or
   * when the map options turn it off.
   */
  occluders(sb) {
    const r = this.recon, S = r.dense?.surface;
    if (!S || S !== r.surface || this.renderOpts?.trueOrtho === false) return null;
    // how far a tall thing's shadow (in a photo's view) reaches: its height × the widest view angle
    const reach = Math.min(30, (S.zmax - S.zmin) * 0.9 + 2);
    const ix0 = Math.max(0, Math.floor((sb[0] - reach - S.x0) / S.cell)), iy0 = Math.max(0, Math.floor((sb[1] - reach - S.y0) / S.cell));
    const ix1 = Math.min(S.w, Math.ceil((sb[2] + reach - S.x0) / S.cell) + 1), iy1 = Math.min(S.h, Math.ceil((sb[3] + reach - S.y0) / S.cell) + 1);
    if (ix1 - ix0 < 2 || iy1 - iy0 < 2) return null;
    // coarser cells keep the highest point in each (the tops are what hide things), counting only
    // heights the photos agree on (rel): elsewhere the tie-point surface, so that the dense surface's
    // guesses (filled-in gaps, tree crowns it couldn't measure) never hide the ground
    const f = Math.max(1, Math.round(OCCL_CELL / S.cell)), rel = r.dense.rel, base = heightFn(r.surfaceSparse);
    const w = Math.ceil((ix1 - ix0) / f), h = Math.ceil((iy1 - iy0) / f), z = new Float32Array(w * h);
    const x0 = S.x0 + (ix0 + (f - 1) / 2) * S.cell, y0 = S.y0 + (iy0 + (f - 1) / 2) * S.cell, cell = f * S.cell;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) z[j * w + i] = base(x0 + i * cell, y0 + j * cell);
    for (let y = iy0; y < iy1; y++) {
      const row = Math.floor((y - iy0) / f) * w;
      for (let x = ix0; x < ix1; x++) {
        const c = y * S.w + x;
        if (rel[c] < 128) continue;
        const k = row + Math.floor((x - ix0) / f);
        if (S.z[c] > z[k]) z[k] = S.z[c];
      }
    }
    // and narrow spikes (noise, poles, wires) go: a grey opening over about a metre
    return { x0, y0, cell, w, h, z: greyOpen(z, w, h, Math.max(1, Math.round(0.45 / cell))), zref: r.groundZ };
  }

  /** Render one block into tiles at the map zoom and two levels below; returns tiles with gaps ("x,y"). */
  async renderBlock(ctx, b, onStart) {
    const wj = this.windowJob(ctx, { corners: b.corners, px0: b.px0, py0: b.py0, w: b.size, h: b.size, z: ctx.z, pixel: ctx.pixel }, b.cand);
    if (!wj) return [];
    // the pool reports progress { started } when a worker takes the job
    const res = await this.pool.run('render', { ...wj, z: ctx.z, tx0: b.bx * ctx.BT, ty0: b.by * ctx.BT, nx: ctx.BT, ny: ctx.BT, down: 2, format: ctx.P.format, quality: ctx.P.quality, keep: this.tileKeep, gpu: !!this.gpu?.draw }, [], onStart && ((m) => { if (m.started) onStart(); }), renderMem(wj));
    if (res.gpuError) this.gpuFailed('drawing', res.gpuError);
    const gaps = [];
    for (const t of res.tiles) {
      if (t.blob) this.store.set(t.z, t.x, t.y, t.blob);
      if (t.gap) gaps.push(t.x + ',' + t.y);
    }
    return gaps;
  }

  // ---------------- choosing the photo for a spot by hand ----------------

  /** Whether the map can be edited by hand: it has placed seams and is still in memory. */
  get canEditSeams() { return !!(this.seams && this.rctx && this.map && this.stage === 'rendered'); }

  /** Photos that see the ground at (E, N), best view first, and the one the map uses there now. */
  spotCandidates(E, N) {
    const ctx = this.rctx, Z = ctx.hf(E, N);
    const out = [];
    for (const d of ctx.info) {
      const { im, K } = d;
      if (!im.C || !im.R) continue;
      const p = project(K, im.R, im.C, E, N, Z, d.r2);
      const inset = Math.max(2, K.w * 0.03);
      if (!p || Math.min(p[0], K.w - p[0], p[1], K.h - p[1]) < inset) continue;
      out.push({ id: im.id, name: im.name, cost: Math.hypot(E - im.C[0], N - im.C[1]) / Math.max(1, im.C[2] - Z) + d.penalty });
    }
    out.sort((a, b) => a.cost - b.cost);
    const ids = new Int32Array(16), w = new Float64Array(16);
    let current = null, best = 0;
    const m = this.seams ? seamShare(this.seams, E, N, ids, w) : 0;
    for (let k = 0; k < m; k++) if (w[k] > best) { best = w[k]; current = ids[k]; }
    return { photos: out.slice(0, 8), current };
  }

  /**
   * Previews of the spot: the map as it is ('now') and each candidate photo on its own, size×size
   * pixels covering about 5R metres. onEach(id | 'now', blob) is called as each one is ready.
   */
  async spotPreviews(E, N, R, ids, onEach, size = 192) {
    const ctx = this.rctx, F = ctx.frame;
    const g = F.toGeodetic(E, N, F.h0);
    const mpp0 = 156543.03392 * Math.cos((g[0] * Math.PI) / 180);
    const zp = Math.min(ctx.z, Math.max(ctx.z - 6, Math.round(Math.log2((mpp0 * size) / (5 * R)))));
    const [cx, cy] = lonLatToPx(g[1], g[0], zp);
    const px0 = Math.round(cx - size / 2), py0 = Math.round(cy - size / 2), pixel = mpp0 / 2 ** zp;
    const win = (margin) => ({ corners: winCorners(px0, py0, size, zp, margin, F), px0, py0, w: size, h: size, z: zp, pixel });
    const cand = ctx.info.filter((d) => d.im.footprint);
    this.pool.limit('preview', this.mobile ? 1 : 3);
    const jobs = [['now', this.windowJob(ctx, win(ctx.margin), cand)]];
    for (const id of ids) jobs.push([id, this.windowJob(ctx, win(0), cand, { only: id, opts: { blend: 'feather', trim: false, gapColor: null, margin: 0 } })]);
    await Promise.all(jobs.map(async ([key, wj]) => {
      if (!wj) { onEach(key, null); return; }
      try { onEach(key, await this.pool.run('preview', wj, [], null, renderMem(wj))); } catch { onEach(key, null); }
    }));
    return { z: zp, px0, py0, pixel };
  }

  /**
   * Use photo `id` within R metres of (E, N). The cells there are pinned to the photo; around them,
   * a ring as wide again is solved afresh so the new border also runs where the photos agree.
   * Returns { changed } (cells that changed). The edit is kept for later builds of the same map.
   */
  async applySeamEdit(edit, { render = true, record = true, undo = record } = {}) {
    const S = this.seams, ctx = this.rctx, r = this.recon;
    const { E, N, R, id } = edit;
    const d0 = ctx.info.find((d) => d.im.id === id);
    if (!S || !d0) return { changed: 0 };
    const cell = S.cell, outer = R + Math.max(R, 6 * cell);
    const i0 = Math.max(0, Math.floor((E - outer - S.x0) / cell) - 1), i1 = Math.min(S.w - 1, Math.ceil((E + outer - S.x0) / cell) + 1);
    const j0 = Math.max(0, Math.floor((N - outer - S.y0) / cell) - 1), j1 = Math.min(S.h - 1, Math.ceil((N + outer - S.y0) / cell) + 1);
    if (i1 < i0 || j1 < j0) return { changed: 0 };
    const w = i1 - i0 + 1, h = j1 - j0 + 1;
    const grid = { x0: S.x0 + i0 * cell, y0: S.y0 + j0 * cell, cell, w, h };
    const before = new Uint16Array(w * h);
    for (let j = 0; j < h; j++) before.set(S.ids.subarray((j0 + j) * S.w + i0, (j0 + j) * S.w + i0 + w), j * w);
    // inside R: the chosen photo; beyond the ring and on the border: as now; in between: free
    const pin = new Int32Array(w * h).fill(-1);
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i, dist = Math.hypot(grid.x0 + (i + 0.5) * cell - E, grid.y0 + (j + 0.5) * cell - N);
      if (dist <= R) pin[k] = id;
      else if ((dist > outer || i === 0 || j === 0 || i === w - 1 || j === h - 1) && before[k] !== 65535) pin[k] = before[k];
    }
    const ids = new Set(before); ids.delete(65535); ids.add(id);
    const infoById = new Map(ctx.info.map((d) => [d.im.id, d]));
    const sub = subSurface(r.surface, grid.x0 - 5, grid.y0 - 5, grid.x0 + w * cell + 5, grid.y0 + h * cell + 5);
    const photos = (await Promise.all([...ids].map(async (pid) => {
      const d = infoById.get(pid), pr = this.prep.get(pid);
      if (!d || !pr || !d.im.footprint) return null;
      const res = await this.pool.run('seamSamples', {
        grid, surface: sub, im: { id: pid, K: d.K, R: d.im.R, C: d.im.C, rad: d.im.rad, penalty: d.penalty, footprint: d.im.footprint },
        beta: r.beta, ...this.seamGrey(pid),
      }, [], null, (pr.w * pr.h * 2) / MB + 16);
      return res.idx.length ? res : null;
    }))).filter(Boolean);
    if (!photos.some((ph) => ph.id === id)) return { changed: 0 };
    const transfer = photos.flatMap((ph) => [ph.idx.buffer, ph.cost.buffer, ph.samp.buffer]);
    const after = await this.pool.run('seams', { grid, photos, opts: { K: Math.min(16, photos.length), init: before, pin } }, transfer);
    let changed = 0, bi0 = Infinity, bj0 = Infinity, bi1 = -Infinity, bj1 = -Infinity;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i;
      if (after[k] === 65535 || after[k] === before[k]) continue;
      S.ids[(j0 + j) * S.w + i0 + i] = after[k];
      changed++;
      bi0 = Math.min(bi0, i0 + i); bi1 = Math.max(bi1, i0 + i); bj0 = Math.min(bj0, j0 + j); bj1 = Math.max(bj1, j0 + j);
    }
    if (!changed) return { changed: 0 };
    if (undo) this.seamUndo.push({ i0, j0, w, h, before, edit });
    if (record) {
      this.seamEdits.push(edit);
      this.log(`Used ${d0.im.name} within ${Math.round(R * 2)} m of the chosen spot (${changed.toLocaleString()} cells changed).`);
    }
    if (render) await this.rerenderCells(bi0, bj0, bi1, bj1);
    return { changed };
  }

  /** Undo the last photo choice. */
  async undoSeamEdit() {
    const u = this.seamUndo.pop();
    if (!u || !this.seams) return false;
    const S = this.seams;
    let bi0 = Infinity, bj0 = Infinity, bi1 = -Infinity, bj1 = -Infinity;
    for (let j = 0; j < u.h; j++) for (let i = 0; i < u.w; i++) {
      const k = (u.j0 + j) * S.w + u.i0 + i, v = u.before[j * u.w + i];
      if (S.ids[k] === v) continue;
      S.ids[k] = v;
      bi0 = Math.min(bi0, u.i0 + i); bi1 = Math.max(bi1, u.i0 + i); bj0 = Math.min(bj0, u.j0 + j); bj1 = Math.max(bj1, u.j0 + j);
    }
    const at = this.seamEdits.lastIndexOf(u.edit);
    if (at >= 0) this.seamEdits.splice(at, 1);
    if (bi1 >= bi0) await this.rerenderCells(bi0, bj0, bi1, bj1);
    return true;
  }

  /** Render again the blocks that seam cells i0..i1 × j0..j1 reach, then the levels below them. */
  async rerenderCells(i0, j0, i1, j1) {
    const S = this.seams, ctx = this.rctx, F = ctx.frame, { z, BT, P, RO } = ctx;
    // a cell's photo reaches two cells further (the vote that smooths the borders)
    const xs = [S.x0 + (i0 - 2) * S.cell, S.x0 + (i1 + 3) * S.cell], ys = [S.y0 + (j0 - 2) * S.cell, S.y0 + (j1 + 3) * S.cell];
    let px0 = Infinity, py0 = Infinity, px1 = -Infinity, py1 = -Infinity;
    for (const x of xs) for (const y of ys) {
      const g = F.toGeodetic(x, y, F.h0), [px, py] = lonLatToPx(g[1], g[0], z);
      px0 = Math.min(px0, px); px1 = Math.max(px1, px); py0 = Math.min(py0, py); py1 = Math.max(py1, py);
    }
    const m = ctx.margin + 1, size = BT * 256;
    const bx0 = Math.floor((px0 - m) / size), bx1 = Math.floor((px1 + m) / size), by0 = Math.floor((py0 - m) / size), by1 = Math.floor((py1 + m) / size);
    const blocks = ctx.blocks.filter((b) => b.bx >= bx0 && b.bx <= bx1 && b.by >= by0 && b.by <= by1);
    const gaps = new Set();
    this.stage = 'editing';
    try {
      await Promise.all(blocks.map(async (b) => { for (const g of await this.renderBlock(ctx, b)) gaps.add(g); }));
      // the overview tiles above them
      let keys = new Map(blocks.map((b) => [b.bx + ',' + b.by, [b.bx, b.by]]));
      for (let L = z - 2; L > this.map.minZ; L--) {
        const parents = new Map();
        for (const [x, y] of keys.values()) parents.set((x >> 1) + ',' + (y >> 1), [x >> 1, y >> 1]);
        await Promise.all([...parents.values()].map(async ([px, py]) => {
          const children = [[0, 0], [1, 0], [0, 1], [1, 1]].map(([dx, dy]) => this.store.get(L, 2 * px + dx, 2 * py + dy));
          const blob = await this.pool.run('pyramid', { children, format: P.format, quality: P.quality, keep: this.tileKeep, z: L - 1, x: px, y: py });
          if (blob) this.store.set(L - 1, px, py, blob);
        }));
        keys = parents;
      }
      if (gaps.size && RO.gaps === 'fill') await this.fillGaps(gaps, P);
    } finally { this.stage = 'rendered'; }
    return blocks.length;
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
        const blob = await this.pool.run('pyramid', { children, format: P.format, quality: P.quality, keep: this.tileKeep, z: z - 1, x: px, y: py });
        if (blob) this.store.set(z - 1, px, py, blob);
      }));
      z--;
      this.map.minZ = z;
    }
    this.map.minZ = Math.min(this.map.minZ, z);
  }

  /**
   * Fill gaps from their surroundings (push-pull across the tile pyramid): the overviews already
   * average the pixels around a hole, so going from the coarsest level up, each tile takes the
   * missing pixels from its (already filled) parent, smoothly interpolated. Only pixels inside the
   * mapped area are touched, so the map's outline stays as it is.
   */
  async fillGaps(gapTiles, P) {
    const { z, minZ } = this.map;
    const frame = { lat0: this.ds.frame.lat0, lon0: this.ds.frame.lon0, h0: this.ds.frame.h0 };
    const F = new LocalFrame(frame.lat0, frame.lon0, frame.h0);
    const cov = this.recon.coverage;
    if (!cov) return;
    // candidate tiles per level: the gap tiles and all their ancestors
    const levels = new Map([[z, new Set(gapTiles)]]);
    for (let L = z - 1; L >= minZ; L--) levels.set(L, new Set([...levels.get(L + 1)].map((k) => { const [x, y] = k.split(',').map(Number); return (x >> 1) + ',' + (y >> 1); })));
    let filled = 0;
    for (let L = minZ; L <= z; L++) {
      await Promise.all([...levels.get(L)].map(async (k) => {
        const [x, y] = k.split(',').map(Number);
        const cs = [[0, 0], [256, 0], [256, 256], [0, 256]].map(([dx, dy]) => { const g = pxToLonLat(x * 256 + dx, y * 256 + dy, L); return F.toENU(g[1], g[0], frame.h0); });
        const xs = cs.map((c) => c[0]), ys = cs.map((c) => c[1]);
        const mask = subSurface(cov, Math.min(...xs) - 2, Math.min(...ys) - 2, Math.max(...xs) + 2, Math.max(...ys) + 2);
        const blob = await this.pool.run('fillGaps', {
          blob: this.store.get(L, x, y), parent: L > minZ ? this.store.get(L - 1, x >> 1, y >> 1) : null,
          z: L, x, y, frame, mask, area: this.rctx?.area || null, format: P.format, quality: P.quality, keep: this.tileKeep,
        });
        if (blob) { this.store.set(L, x, y, blob); if (L === z) filled++; }
      }));
      this.checkCancel();
    }
    this.log(`Filled gaps in ${filled} map tile(s) from their surroundings.`);
  }

  /**
   * Seam lines for the whole map: a grid of cells (about 12 photo pixels each) with the photo each
   * cell comes from, placed where the photos agree (see seams.js). Uses the match-size photo copies.
   */
  async computeSeams(info, trim) {
    const r = this.recon, cov = trim ? r.coverage : null;
    // the mapped area (inside the coverage mask, plus a few metres) when trimmed, else all the photos see
    let b = r.bounds;
    if (cov) {
      let i0 = Infinity, j0 = Infinity, i1 = -Infinity, j1 = -Infinity;
      for (let j = 0; j < cov.h; j++) for (let i = 0; i < cov.w; i++) if (cov.z[j * cov.w + i] >= 0.5) { i0 = Math.min(i0, i); i1 = Math.max(i1, i); j0 = Math.min(j0, j); j1 = Math.max(j1, j); }
      if (i1 >= i0) b = { x0: cov.x0 + i0 * cov.cell - 3, y0: cov.y0 + j0 * cov.cell - 3, x1: cov.x0 + i1 * cov.cell + 3, y1: cov.y0 + j1 * cov.cell + 3 };
    }
    const area = this.rctx?.area;
    if (area) {
      const xs = area.map((p) => p[0]), ys = area.map((p) => p[1]);
      b = { x0: Math.max(b.x0, Math.min(...xs) - 5), y0: Math.max(b.y0, Math.min(...ys) - 5), x1: Math.min(b.x1, Math.max(...xs) + 5), y1: Math.min(b.y1, Math.max(...ys) + 5) };
    }
    const gsd = median(info.map((d) => d.im.gsd).filter((g) => g > 0)) || 0.02;
    let cell = 12 * gsd;
    const cap = this.mobile ? 150000 : 400000;
    while (((b.x1 - b.x0) / cell) * ((b.y1 - b.y0) / cell) > cap) cell *= 1.2;
    const grid = { x0: b.x0, y0: b.y0, cell, w: Math.ceil((b.x1 - b.x0) / cell), h: Math.ceil((b.y1 - b.y0) / cell) };
    const t0 = performance.now();
    this.event('trace', { text: `seam grid ${grid.w} × ${grid.h} cells of ${cell.toFixed(2)} m` });
    let done = 0;
    const photos = (await Promise.all(info.map(async (d) => {
      const pr = this.prep.get(d.im.id);
      if (!pr || !d.im.footprint) return null;
      const xs = d.im.footprint.map((p) => p[0]), ys = d.im.footprint.map((p) => p[1]);
      const res = await this.pool.run('seamSamples', {
        grid, surface: subSurface(r.surface, Math.min(...xs) - 5, Math.min(...ys) - 5, Math.max(...xs) + 5, Math.max(...ys) + 5),
        im: { id: d.im.id, K: d.K, R: d.im.R, C: d.im.C, rad: d.im.rad, penalty: d.penalty, footprint: d.im.footprint },
        beta: r.beta, ...this.seamGrey(d.im.id),
      }, [], null, (pr.w * pr.h * 2) / MB + 16);
      this.progress({ stage: 'seams', f: 0.8 * (++done / info.length) });
      return res.idx.length ? res : null;
    }))).filter(Boolean);
    this.checkCancel();
    if (photos.length < 2) return null;
    this.event('trace', { text: `seam samples: ${photos.reduce((t, ph) => t + ph.idx.length, 0).toLocaleString()} from ${photos.length} photos` });
    const transfer = photos.flatMap((ph) => [ph.idx.buffer, ph.cost.buffer, ph.samp.buffer]);
    const ids = await this.pool.run('seams', { grid, photos, opts: {} }, transfer);
    this.event('trace', { text: 'seams placed' });
    this.progress({ stage: 'seams', f: 1 });
    this.log(`Placed seams between photos (${(cell * 100).toFixed(0)} cm cells) in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    return { ...grid, ids };
  }

  // ---------------- ground control points ----------------

  /** Read a GCP file (the photos must be loaded). Marks already made for points of the same name are kept. */
  async loadGcps(file) { return this.loadGcpText(await file.text(), file.name); }

  /** GCPs from the text of a GCP file (loaded, or pasted from an AI chat). Marks are kept by point name. */
  loadGcpText(text, name = 'GCP file') {
    const parsed = parseGcpFile(text);
    if (!parsed.points.length) throw new Error(parsed.warnings[0] || 'No points found in the GCP file.');
    this.gcpParsed = parsed;
    this.gcpFileName = name;
    this.gcpText = String(text).slice(0, 200000);
    this.gcpOverride = null;
    this.resolveGcps(null, true);
    for (const w of parsed.warnings.slice(0, 3)) this.log(`${name}: ${w}`, 'warn');
    return this.gcps;
  }

  /** Work out (or set: override { epsg, order }) the GCP file's coordinate system. fresh: a new file,
   *  whose control/check column (if any) wins over the choices made for the last one. */
  resolveGcps(override = this.gcpOverride, fresh = false) {
    if (!this.gcpParsed || !this.ds) return;
    const ims = this.ds.images.filter((im) => im.meta.lat != null);
    const near = [median(ims.map((im) => im.meta.lat)), median(ims.map((im) => im.meta.lon))];
    const r = resolveGcps(this.gcpParsed, near, override);
    if (!r) throw new Error(override ? 'The points cannot be read in that coordinate system.' : 'Could not work out the coordinate system of the GCP file.');
    this.gcpOverride = override;
    const old = new Map(this.gcps.map((g) => [g.name, g]));
    const byName = new Map(this.ds.images.map((im) => [im.name.toLowerCase(), im.id]));
    let marks = 0, unknown = 0;
    this.gcps = r.points.map((p, k) => {
      const prev = old.get(p.name);
      const m = prev ? prev.marks : new Map();
      for (const mk of p.marks) {
        const id = byName.get(mk.image.split(/[\\/]/).pop().toLowerCase());
        if (id == null) { unknown++; continue; }
        m.set(id, [mk.u, mk.v]); marks++;
      }
      const check = fresh && p.check != null ? p.check : prev?.check ?? p.check ?? false;
      return { id: k, name: p.name, lat: p.lat, lon: p.lon, h: p.h, a: p.a, b: p.b, c: p.c, check, marks: m };
    });
    this.gcpCrs = { name: r.crs.name, epsg: r.crs.epsg, order: r.order, guessed: r.guessed, distance: r.distance };
    const axes = { latlon: 'latitude, longitude', lonlat: 'longitude, latitude', en: 'easting, northing', ne: 'northing, easting' }[r.order];
    this.log(`Ground control: ${this.gcps.length} point(s) in ${r.crs.name} (${axes}${r.guessed ? ', worked out from where the photos are' : ''}), median ${r.distance < 1000 ? Math.round(r.distance) + ' m' : (r.distance / 1000).toFixed(1) + ' km'} from the photos` +
      (marks ? `; ${marks} mark(s) in the photos read from the file` : '') + (unknown ? `; ${unknown} mark(s) name photos that are not loaded` : '') + '.', r.distance > 3000 ? 'warn' : 'info');
    if (r.distance > 3000) this.log('The control points are far from the photos: check the coordinate system.', 'warn');
  }

  // ---------------- the area to map ----------------

  /** The area to map in the local frame (metres east, north), or null. */
  areaENU(ll = this.area) {
    if (!ll || ll.length < 3 || !this.ds?.frame) return null;
    const f = this.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0);
    return ll.map(([la, lo]) => { const e = F.toENU(la, lo, f.h0); return [e[0], e[1]]; });
  }

  /**
   * The photos an area would use, without applying it: { ids, used, ticked, areaM2 } (ticked:
   * photos with a position that are ticked; used: those of them the area takes).
   */
  areaSelection(ll = this.area) {
    const ds = this.ds;
    if (!ds?.ok) return null;
    const ticked = ds.images.filter((im) => im.enabled && im.C0);
    const area = this.areaENU(ll);
    if (!area) return { ids: new Set(ticked.map((im) => im.id)), used: ticked.length, ticked: ticked.length, areaM2: 0 };
    const { ids } = photosForArea(photoFootprints(ds), area);
    return { ids, used: ticked.filter((im) => ids.has(im.id)).length, ticked: ticked.length, areaM2: polygonAreaXY(area) };
  }

  /** Set the area to map ([[lat, lon], ...], or null for everything) and mark the photos outside it. */
  setArea(ll) {
    this.area = ll && ll.length >= 3 ? ll.map(([la, lo]) => [la, lo]) : null;
    return this.applyArea();
  }

  applyArea() {
    const sel = this.areaSelection();
    if (!sel) return null;
    for (const im of this.ds.images) im.outside = !!this.area && !sel.ids.has(im.id);
    if (this.stage === 'aligned' || this.stage === 'rendered') this.stage = 'analysed';
    return sel;
  }

  /** The quality check again for the photos now in use (after the area or the ticks changed). */
  reanalyse() { if (this.analysis) this.analysis = analyse(this.ds, this.prep); return this.analysis; }

  /** Share of the usable photos that are RTK-fixed. */
  rtkShare() {
    const ims = (this.ds?.images || []).filter(inUse);
    return ims.length ? ims.filter((im) => im.rtk === 'fixed').length / ims.length : 0;
  }

  /** Whether the last build used the current GCPs and marks. */
  gcpResultCurrent() { return !!(this.recon?.gcp && this.alignKey && this.alignKey.endsWith('|' + this.gcpKey())); }

  /** How the photos' own positions agreed with the GCPs in the last build (see gcpAgreement), or null. */
  gcpAgreement() { return this.gcpResultCurrent() ? gcpAgreement(this.recon.gcp.before, this.rtkShare(), this.recon.gcp.geom) : null; }

  /** A brief for an AI assistant about the GCPs' coordinates (Markdown). */
  aiBrief(now = new Date()) {
    const ds = this.ds, ims = ds.images.filter((im) => im.enabled !== false);
    const pos = (im) => (im.mrk ? { lat: im.mrk.lat, lon: im.mrk.lon, alt: im.mrk.h } : { lat: im.meta.lat, lon: im.meta.lon, alt: im.meta.absAlt });
    const located = ims.filter((im) => pos(im).lat != null);
    const F = new LocalFrame(ds.frame.lat0, ds.frame.lon0, 0);
    const en = located.map((im) => F.toENU(pos(im).lat, pos(im).lon, 0));
    const ext = (a) => (a.length ? Math.max(...a) - Math.min(...a) : 0);
    const times = ims.map((im) => im.meta.time).filter(Number.isFinite);
    const q = (im) => (im.mrk ? im.mrk.q : im.meta.rtkFlag);
    const rtk = { fixed: 0, float: 0, single: 0, none: 0, unknown: 0 };
    for (const im of located) { const k = q(im); if (k === 50) rtk.fixed++; else if (k === 34) rtk.float++; else if (k === 16) rtk.single++; else if (k === 0) rtk.none++; else rtk.unknown++; }
    const fixed = located.filter((im) => q(im) === 50);
    const stdOf = (im) => (im.mrk?.std || im.meta.rtkStd || []);
    const zone = utmZone(ds.frame.lat0, ds.frame.lon0);
    const c = this.gcpCrs;
    const info = {
      now,
      site: {
        lat: ds.frame.lat0, lon: ds.frame.lon0, width: ext(en.map((p) => p[0])), height: ext(en.map((p) => p[1])),
        utm: `${zone}${ds.frame.lat0 < 0 ? 'S' : 'N'} (EPSG:${ds.frame.lat0 < 0 ? 32700 + zone : 32600 + zone})`,
        date: times.length ? new Date(Math.min(...times)).toISOString().slice(0, 10) : null,
        cameras: [...new Set(Object.values(ds.cameras).map((cm) => cm.info?.name || cm.model).filter(Boolean))],
        drones: [...new Set(ims.map((im) => im.meta.droneModel).filter(Boolean))],
        photos: ims.length, located: located.length, flights: new Set(ims.map((im) => im.flight)).size,
      },
      positioning: {
        mrk: located.filter((im) => im.mrk).length, xmp: located.filter((im) => !im.mrk).length, rtk,
        std: [0, 1, 2].map((a) => median(fixed.map((im) => stdOf(im)[a]).filter(Number.isFinite))),
        absAlt: median(located.map((im) => pos(im).alt).filter(Number.isFinite)),
        relAlt: median(located.map((im) => im.meta.relAlt).filter(Number.isFinite)),
        logs: (this.logs || []).map((l) => l.path || l.name).filter(Boolean),
      },
      photos: ims.slice().sort((a, b) => (a.meta.time || 0) - (b.meta.time || 0)).map((im) => ({ name: im.name, time: im.meta.time, lat: pos(im).lat, lon: pos(im).lon, absAlt: pos(im).alt, relAlt: im.meta.relAlt, rtk: q(im) })),
      gcp: this.gcps.length && c ? {
        fileName: this.gcpFileName, text: this.gcpText || '', format: this.gcpParsed?.format, order: c.order, override: !!this.gcpOverride,
        crs: c, warnings: this.gcpParsed?.warnings || [],
        points: this.gcps.map((g) => ({ name: g.name, a: g.a, b: g.b, c: g.c, lat: g.lat, lon: g.lon, h: g.h, check: g.check, marks: g.marks.size,
          nearest: Math.min(...located.map((im) => haversine(g.lat, g.lon, pos(im).lat, pos(im).lon))) })),
      } : null,
      result: this.recon?.gcp ? { stale: !this.gcpResultCurrent(), rtkShare: this.rtkShare(), gcp: this.recon.gcp } : null,
    };
    return gcpBrief(info);
  }

  /** A GCP's surveyed position in the local frame. */
  gcpENU(g) {
    const f = this.ds.frame, F = new LocalFrame(f.lat0, f.lon0, f.h0);
    return F.toENU(g.lat, g.lon, g.h);
  }

  /** Control and check points marked in two or more photos, for the alignment. */
  gcpInput() {
    const ok = new Set(enabledImages(this.ds).map((im) => im.id));
    const s = this.gcpAccuracy;
    return this.gcps.map((g) => ({
      name: g.name, X: this.gcpENU(g), sigma: [s, s, 1.5 * s], check: !!g.check,
      obs: [...g.marks].filter(([id]) => ok.has(id)).map(([id, [u, v]]) => ({ id, u, v })),
    })).filter((g) => g.obs.length >= 2);
  }

  /** Changes to marks or settings that need the photos aligned again. */
  gcpKey() {
    const g = this.gcpInput();
    return g.length ? JSON.stringify([this.gcpAccuracy, g.map((x) => [x.name, x.check, x.X.map((v) => +v.toFixed(3)), x.obs.map((o) => [o.id, +o.u.toFixed(1), +o.v.toFixed(1)])])]) : '';
  }

  /**
   * Where GCP g should be in each photo: the photos that see it, best first (nearest the middle),
   * with the predicted pixel. From the marks once there are any (two: triangulated; one: that ray
   * meets the surface), else from the surveyed position moved by the offset the other marked points
   * show (the GPS offset) and put on the surface.
   * Returns { source: 'marks' | 'mark' | 'survey', photos: [{ id, name, u, v, w, h, marked }] }.
   */
  gcpPredict(g) {
    const ds = this.ds, r = this.recon;
    const hf = r?.surface ? heightFn(r.surface) : () => ds.groundZ ?? 0;
    const K = (im) => ds.cameras[im.cam].K;
    const marked = [...g.marks].map(([id, uv]) => [ds.images[id], uv]).filter(([im]) => im?.R && im.C && inUse(im));
    let X = null, source = 'survey';
    if (marked.length >= 2) {
      X = triangulate(marked.map(([im, [u, v]]) => ({ K: K(im), R: im.R, C: im.C, u, v })));
      source = 'marks';
    }
    if (!X && marked.length >= 1) {
      const [im, [u, v]] = marked[0];
      X = pixelToSurface(K(im), im.R, im.C, u, v, hf, ds.groundZ ?? 0);
      source = 'mark';
    }
    if (!X) {
      const e = this.gcpENU(g), off = this.gcpOffset(g);
      X = [e[0] + off[0], e[1] + off[1], 0];
      X[2] = hf(X[0], X[1]);
    }
    const photos = [];
    for (const im of enabledImages(ds)) {
      if (!im.R || !im.C) continue;
      const k = K(im), p = project(k, im.R, im.C, X[0], X[1], X[2], validR2(k));
      const has = g.marks.has(im.id);
      if (!has && (!p || p[0] < 0 || p[1] < 0 || p[0] > k.w || p[1] > k.h)) continue;
      photos.push({ id: im.id, name: im.name, u: p ? p[0] : k.w / 2, v: p ? p[1] : k.h / 2, w: k.w, h: k.h, marked: has, d: p ? Math.hypot(p[0] - k.w / 2, p[1] - k.h / 2) / k.w : 1 });
    }
    photos.sort((a, b) => b.marked - a.marked || a.d - b.d);
    return { source, X, photos };
  }

  /** The horizontal offset between where the marked GCPs are in the photos and where they were surveyed. */
  gcpOffset(except) {
    const ds = this.ds, K = (im) => ds.cameras[im.cam].K;
    const offs = [];
    for (const g of this.gcps) {
      if (g === except) continue;
      const obs = [...g.marks].map(([id, [u, v]]) => { const im = ds.images[id]; return im?.R && im.C && inUse(im) ? { K: K(im), R: im.R, C: im.C, u, v } : null; }).filter(Boolean);
      if (obs.length < 2) continue;
      const X = triangulate(obs);
      if (!X) continue;
      const e = this.gcpENU(g);
      offs.push([X[0] - e[0], X[1] - e[1]]);
    }
    return offs.length ? [median(offs.map((o) => o[0])), median(offs.map((o) => o[1]))] : [0, 0];
  }

  /** A square crop of a photo, size×size full-resolution pixels centred on (cx, cy), scaled to out×out. */
  async photoCrop(id, cx, cy, size, out) {
    size = Math.max(16, Math.round(size));
    const sx = Math.round(cx - size / 2), sy = Math.round(cy - size / 2);
    this.pool.limit('crop', this.mobile ? 1 : 3);
    const im = this.ds.images[id];
    const blob = await this.pool.run('crop', { file: this.files.get(id), sx, sy, sw: size, sh: size, dw: out, dh: out }, [], null, (im.meta.width * im.meta.height * 4 + out * out * 8) / MB + 10);
    return { blob, sx, sy, size, out };
  }

  /** The marks as an OpenDroneMap gcp_list.txt. */
  gcpMarksFile() {
    return writeOdmGcpList(this.gcps.filter((g) => g.marks.size), (id) => this.ds.images[id].name);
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
const surfBounds = (cs) => { const xs = cs.map((c) => c[0]), ys = cs.map((c) => c[1]); return [Math.min(...xs) - 5, Math.min(...ys) - 5, Math.max(...xs) + 5, Math.max(...ys) + 5]; };

/** Outline in ENU of a size×size pixel window at zoom z, widened by margin pixels. */
function winCorners(px0, py0, size, z, margin, frame) {
  return [[px0 - margin, py0 - margin], [px0 + size + margin, py0 - margin], [px0 + size + margin, py0 + size + margin], [px0 - margin, py0 + size + margin]]
    .map(([x, y]) => { const g = pxToLonLat(x, y, z); return frame.toENU(g[1], g[0], frame.h0).slice(0, 2); });
}

/**
 * Peak memory of a render or preview job (MB): the photo crops it holds, one photo decoded whole
 * while a crop is cut, and the window's working images (more for multi-band blending). Feathering
 * holds the crops of all the photos that reach the window; multi-band blending takes them one at a
 * time (counted twice: the last one may not be collected yet).
 */
function renderMem({ job, sources }) {
  const m = job.opts?.margin || 0, px = (job.w + 2 * m) * (job.h + 2 * m), multiband = job.opts?.blend === 'multiband';
  let crops = 0, big = 0, decode = 0;
  for (const s of sources) { crops += s.dw * s.dh * 4; big = Math.max(big, s.dw * s.dh * 4); decode = Math.max(decode, (s.fw || s.sw) * (s.fh || s.sh) * 4); }
  return ((multiband ? Math.min(crops, 2 * big) : crops) + decode + px * (multiband ? 90 : 30)) / MB + 20;
}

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

function hexRGB(h) { const v = parseInt(String(h || '#ffffff').slice(1), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }

/** Turn a camera (R: world→camera, row-major) about the vertical axis by `deg` degrees. */
export function yawRotate(R, deg) {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const M = [c, -s, 0, s, c, 0, 0, 0, 1];
  const out = new Array(9);
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) out[r * 3 + k] = R[r * 3] * M[k] + R[r * 3 + 1] * M[3 + k] + R[r * 3 + 2] * M[6 + k];
  return out;
}
