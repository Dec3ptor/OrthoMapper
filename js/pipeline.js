// Processing pipeline (main thread): ingest -> metadata -> photo prep & quality -> matching ->
// bundle adjustment -> map rendering -> tile pyramid. Heavy work runs in the worker pool.
import { parseJpegMeta, normalizeMeta } from './exif.js';
import { parseLog } from './logs.js';
import { buildDataset, computeFootprints, findPairs, enabledImages, pairMap, aglOf } from './dataset.js';
import { Pool, mapLimit } from './pool.js';
import { TileStore } from './tiles.js';
import { LocalFrame, zoomForGsd, lonLatToPx, pxToLonLat, mercPixelSize, clipConvex, polygonAreaXY } from './geo.js';
import { project, validR2 } from './camera.js';
import { heightFn, subSurface } from './surface.js';
import { subSeams } from './seams.js';
import { analyse } from './analysis.js';
import { median } from './linalg.js';

const DEG = Math.PI / 180;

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
  constructor({ log = () => {}, progress = () => {}, poolSize } = {}) {
    this.log = log;
    this.progress = progress;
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
    this.pool.recycle();
    if (this.ds.frame.groundGuess != null) await this.estimateGround();
    this.analysis = analyse(this.ds, this.prep);
    this.stage = 'analysed';
    return this.analysis;
  }

  /** Match overlapping photos and run the bundle adjustment. */
  async align(preset) {
    this.cancelled = false;
    const ds = this.ds;
    await this.checkHeadings();
    computeFootprints(ds, ds.groundZ);
    const pairs = findPairs(ds, {});
    const ims = enabledImages(ds);
    this.log(`Matching ${pairs.length} overlapping photo pairs…`);
    // a match job holds two match-size photos, their pyramids and working buffers
    const matchMP = median(ims.map((im) => { const p = this.prep.get(im.id); return p ? (p.w * p.h) / 1e6 : 0; })) || 2;
    this.pool.limit('match', Math.max(1, Math.min(this.poolSize, Math.floor((this.memMB * 0.3) / (matchMP * 40 + 30)))));
    const t0 = performance.now();
    let done = 0;
    const results = [];
    const matchOne = async (p) => {
      const a = ds.images[p.i], b = ds.images[p.j];
      const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
      if (!pa || !pb) return null;
      const cam = { KI: ds.cameras[a.cam].K, RI: a.R, CI: a.C, sI: pa.s, KJ: ds.cameras[b.cam].K, RJ: b.R, CJ: b.C, sJ: pb.s, groundZ: ds.groundZ };
      const r = await this.pool.run('match', {
        I: { grey: pa.grey, w: pa.w, h: pa.h, kp: pa.kp }, J: { grey: pb.grey, w: pb.w, h: pb.h }, cam,
        // search radius: what the GPS may be off by (standard GPS: several metres, worse with lag on older drones)
        opts: { priorErrPx: Math.max(1, 5 * Math.max(a.sigmaXY ?? 3, b.sigmaXY ?? 3)) / (a.gsd / pa.s) },
      });
      return r.n ? { i: p.i, j: p.j, matches: r.matches } : null;
    };
    await Promise.all(pairs.map(async (p) => {
      const r = await matchOne(p);
      if (r) results.push(r);
      this.progress({ stage: 'match', f: ++done / pairs.length });
    }));
    this.checkCancel();
    this.pool.recycle(); // hand back the matching workers' memory before the adjustment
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
    this.pool.recycle();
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

  /** Image shift between two prepared photos (cached per match size). */
  async shift(a, b) {
    const pa = this.prep.get(a.id), pb = this.prep.get(b.id);
    if (!pa || !pb) return null;
    this.shifts ??= new Map();
    const key = a.id + '-' + b.id + '-' + pa.w;
    if (!this.shifts.has(key)) this.shifts.set(key, this.pool.run('shift', { I: { grey: pa.grey, w: pa.w, h: pa.h }, J: { grey: pb.grey, w: pb.w, h: pb.h } }));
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
    ds.groundZ = g; ds.frame.groundGuess = g;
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

  /** Output zoom for a preset (or an explicit zoom). */
  zoomFor(preset, zOverride) {
    const ims = enabledImages(this.ds);
    // photo GSD: from the footprints once computed, else from the height above the estimated ground
    const gsd = median(ims.map((im) => (im.gsd > 0 ? im.gsd : aglOf(im, this.ds.groundZ ?? 0) / this.ds.cameras[im.cam].K.f)).filter((g) => g > 0));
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
    const ims = enabledImages(ds).filter((im) => im.footprint);
    // area in tile coordinates
    const ll = ims.flatMap((im) => im.footprint.map((p) => { const g = frame.toGeodetic(p[0], p[1], 0); return lonLatToPx(g[1], g[0], z); }));
    const BT = 4; // block = 4×4 tiles, aligned so that z-1 and z-2 tiles are complete
    const bx0 = Math.floor(Math.min(...ll.map((p) => p[0])) / 256 / BT), by0 = Math.floor(Math.min(...ll.map((p) => p[1])) / 256 / BT);
    const bx1 = Math.floor(Math.max(...ll.map((p) => p[0])) / 256 / BT), by1 = Math.floor(Math.max(...ll.map((p) => p[1])) / 256 / BT);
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
    this.seams = P.seams && RO.seams !== false ? await this.computeSeams(info, RO.edges !== 'all') : null;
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
        mask: r.coverage ? subSurface(r.coverage, sb[0], sb[1], sb[2], sb[3]) : null,
        labels: subSeams(this.seams, sb[0], sb[1], sb[2], sb[3]),
        opts: { blend: P.blend, sharp: P.sharp, interp: P.interp, margin, levels: 5, trim: RO.edges !== 'all', gapColor: RO.gaps === 'color' ? hexRGB(RO.gapColor) : null, seamSoft: P.seamSoft },
      };
      const res = await this.pool.run('render', { job, sources, z, tx0: b.bx * BT, ty0: b.by * BT, nx: BT, ny: BT, down: 2, format: P.format, quality: P.quality });
      for (const t of res.tiles) {
        if (t.blob) this.store.set(t.z, t.x, t.y, t.blob);
        if (t.gap) gapTiles.add(t.x + ',' + t.y);
      }
      this.progress({ stage: 'render', f: ++done / blocks.length });
    }));
    this.checkCancel();
    this.log(`Rendered ${this.store.count.toLocaleString()} tiles in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
    this.pool.recycle();
    await this.buildPyramid(z - 2, P);
    if (gapTiles.size) {
      if (RO.gaps === 'fill') await this.fillGaps(gapTiles, P);
      else this.log(`${gapTiles.size} map tile(s) have gaps no photo covers${RO.gaps === 'color' ? ' (filled with the gap colour)' : ''}.`);
    }
    this.pool.recycle();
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
          z: L, x, y, frame, mask, format: P.format, quality: P.quality,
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
    const gsd = median(info.map((d) => d.im.gsd).filter((g) => g > 0)) || 0.02;
    let cell = 12 * gsd;
    const cap = this.mobile ? 150000 : 400000;
    while (((b.x1 - b.x0) / cell) * ((b.y1 - b.y0) / cell) > cap) cell *= 1.2;
    const grid = { x0: b.x0, y0: b.y0, cell, w: Math.ceil((b.x1 - b.x0) / cell), h: Math.ceil((b.y1 - b.y0) / cell) };
    const t0 = performance.now();
    let done = 0;
    const photos = (await Promise.all(info.map(async (d) => {
      const pr = this.prep.get(d.im.id);
      if (!pr || !d.im.footprint) return null;
      const xs = d.im.footprint.map((p) => p[0]), ys = d.im.footprint.map((p) => p[1]);
      const res = await this.pool.run('seamSamples', {
        grid, surface: subSurface(r.surface, Math.min(...xs) - 5, Math.min(...ys) - 5, Math.max(...xs) + 5, Math.max(...ys) + 5),
        im: { id: d.im.id, K: d.K, R: d.im.R, C: d.im.C, rad: d.im.rad, penalty: d.penalty, footprint: d.im.footprint },
        beta: r.beta, grey: pr.grey, gw: pr.w, gh: pr.h,
      });
      this.progress({ stage: 'seams', f: 0.8 * (++done / info.length) });
      return res.idx.length ? res : null;
    }))).filter(Boolean);
    this.checkCancel();
    if (photos.length < 2) return null;
    const transfer = photos.flatMap((ph) => [ph.idx.buffer, ph.cost.buffer, ph.samp.buffer]);
    const ids = await this.pool.run('seams', { grid, photos, opts: {} }, transfer);
    this.progress({ stage: 'seams', f: 1 });
    this.log(`Placed seams between photos (${(cell * 100).toFixed(0)} cm cells) in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    return { ...grid, ids };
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

function hexRGB(h) { const v = parseInt(String(h || '#ffffff').slice(1), 16); return [(v >> 16) & 255, (v >> 8) & 255, v & 255]; }

/** Turn a camera (R: world→camera, row-major) about the vertical axis by `deg` degrees. */
export function yawRotate(R, deg) {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const M = [c, -s, 0, s, c, 0, 0, 0, 1];
  const out = new Array(9);
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) out[r * 3 + k] = R[r * 3] * M[k] + R[r * 3 + 1] * M[3 + k] + R[r * 3 + 2] * M[6 + k];
  return out;
}
