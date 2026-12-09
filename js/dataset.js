// Builds the photo set: positions and attitudes in a local ENU frame, prior accuracies,
// footprints on the ground and the list of overlapping pairs to match.
import { LocalFrame, polygonAreaXY, clipConvex, convexHull } from './geo.js';
import { rotationFromYPR, footprint, makeIntrinsics, project, pixelToPlane } from './camera.js';
import { intrinsicsFromMeta, cameraKey, cameraInfo } from './cameras.js';
import { median } from './linalg.js';
import { RTK_QUALITY, mrkCameraPosition, alignTrack, trackAt } from './logs.js';

/**
 * images: [{ name, path, size, meta(normalised) }]
 * logs: parsed logs (mrk/track)
 * Returns dataset { frame, images[], cameras{}, warnings[] }
 */
export function buildDataset(images, logs = [], opts = {}) {
  const warnings = [];
  const imgs = images.map((im, i) => ({ ...im, id: i, enabled: true }));

  // ---- MRK (RTK/PPK) positions: match by sequence number within the same folder ----
  const mrks = logs.filter((l) => l && l.type === 'mrk');
  for (const mrk of mrks) {
    const dir = (mrk.path || mrk.name).replace(/[^/]*$/, '');
    const inDir = imgs.filter((im) => (im.path || im.name).replace(/[^/]*$/, '') === dir);
    const pool = inDir.length ? inDir : imgs;
    const byIdx = new Map();
    for (const im of pool) {
      const m = /_(\d{3,5})(?:_[A-Z])?\.jpe?g$/i.exec(im.name) || /(\d{3,5})\.jpe?g$/i.exec(im.name);
      if (m) byIdx.set(+m[1], im);
    }
    let used = 0;
    for (const e of mrk.entries) {
      const im = byIdx.get(e.index);
      if (!im || im.meta.lat == null) continue;
      const p = mrkCameraPosition(e);
      const d = Math.hypot((p.lat - im.meta.lat) * 111320, (p.lon - im.meta.lon) * 111320 * Math.cos(p.lat * Math.PI / 180));
      if (d > 30) continue; // wrong pairing
      im.mrk = { ...p, q: e.q, std: e.std };
      used++;
    }
    if (used) warnings.push({ level: 'info', text: `${mrk.name}: RTK/PPK positions applied to ${used} photos.` });
    else warnings.push({ level: 'warn', text: `${mrk.name}: could not pair entries with photos (check it is in the same folder as its photos).` });
  }

  // ---- track logs: fill missing GPS, add speed ----
  const tracks = logs.filter((l) => l && l.type === 'track');
  for (const tr of tracks) {
    const al = alignTrack(tr, imgs.map((im) => ({ time: im.meta.time, lat: im.meta.lat, lon: im.meta.lon })));
    tr.alignment = al;
    if (!al) continue;
    let filled = 0;
    for (const im of imgs) {
      if (!isFinite(im.meta.time)) continue;
      const s = trackAt(tr, im.meta.time, al.offset);
      if (!s) continue;
      if (im.meta.lat == null) { im.meta.lat = s.lat; im.meta.lon = s.lon; if (s.hRel != null) im.meta.relAlt = s.hRel; im.posFromLog = true; filled++; }
      if (im.meta.speed == null && s.speed != null) im.meta.speed = s.speed;
      if (im.meta.gimbalPitch == null && s.gimbalPitch != null) im.meta.gimbalPitch = s.gimbalPitch;
    }
    warnings.push({ level: 'info', text: `${tr.name}: matched to photo times (median ${al.medianErr.toFixed(1)} m)${filled ? `, filled GPS for ${filled} photos` : ''}.` });
  }

  const usable = imgs.filter((im) => im.meta.lat != null && im.meta.width > 0);
  const noGps = imgs.length - usable.length;
  if (noGps) warnings.push({ level: 'warn', text: `${noGps} photo(s) have no GPS position and were left out.` });
  imgs.forEach((im) => { if (im.meta.lat == null) im.enabled = false; });
  if (usable.length < 2) return { images: imgs, cameras: {}, warnings, frame: null, ok: false };

  // ---- cameras ----
  const cameras = {};
  for (const im of usable) {
    const key = cameraKey(im.meta);
    if (!cameras[key]) {
      const intr = intrinsicsFromMeta(im.meta);
      const info = cameraInfo(im.meta.model);
      cameras[key] = { key, K: intr.K, K0: { ...intr.K }, source: intr.source, calibrated: intr.calibrated, info, model: im.meta.model, count: 0 };
    }
    cameras[key].count++;
    im.cam = key;
  }

  // ---- local frame ----
  const lat0 = median(usable.map((im) => im.mrk ? im.mrk.lat : im.meta.lat));
  const lon0 = median(usable.map((im) => im.mrk ? im.mrk.lon : im.meta.lon));
  const frame = new LocalFrame(lat0, lon0, 0);

  // ---- heights: put the take-off ground near z = 0 ----
  const sorted = usable.slice().sort((a, b) => (a.meta.time || 0) - (b.meta.time || 0));
  let flight = 0, prevT = null;
  for (const im of sorted) {
    if (prevT != null && isFinite(im.meta.time) && im.meta.time - prevT > 180000) flight++;
    im.flight = flight; if (isFinite(im.meta.time)) prevT = im.meta.time;
  }
  const haveRel = usable.filter((im) => im.meta.relAlt != null).length > usable.length * 0.8;
  const rtkFixed = usable.filter((im) => (im.mrk && im.mrk.q === 50) || im.meta.rtkFlag === 50).length;
  let heightNote;
  const absOf = (im) => im.mrk ? im.mrk.h : im.meta.absAlt;
  if (haveRel) {
    const offs = usable.filter((im) => absOf(im) != null && im.meta.relAlt != null).map((im) => absOf(im) - im.meta.relAlt);
    const globalOff = offs.length ? median(offs) : 0;
    const flights = new Map();
    for (const im of usable) {
      if (absOf(im) == null || im.meta.relAlt == null) continue;
      if (!flights.has(im.flight)) flights.set(im.flight, []);
      flights.get(im.flight).push(absOf(im) - im.meta.relAlt);
    }
    const fOff = new Map([...flights].map(([k, v]) => [k, median(v)]));
    for (const im of usable) {
      if (rtkFixed > usable.length * 0.5 && absOf(im) != null) im.z0 = absOf(im) - globalOff;
      else if (im.meta.relAlt != null) im.z0 = im.meta.relAlt + ((fOff.get(im.flight) ?? globalOff) - globalOff);
      else im.z0 = (absOf(im) ?? globalOff) - globalOff;
    }
    frame.h0 = globalOff; // approx. ellipsoid/MSL height of z=0 (take-off point)
    heightNote = 'relative altitude (take-off = 0)';
    if (flights.size > 1) warnings.push({ level: 'info', text: `${flights.size} flights detected; heights aligned between them using GPS altitude.` });
  } else {
    const abs = usable.map((im) => absOf(im) ?? 0);
    for (const im of usable) im.z0 = absOf(im) ?? 0;
    frame.h0 = 0;
    heightNote = 'GPS altitude (ground height estimated from the photos)';
    warnings.push({ level: 'warn', text: 'Photos have no relative altitude (older firmware): flying height will be estimated from image overlap.' });
    frame.groundGuess = Math.min(...abs) - 60;
  }
  frame.heightNote = heightNote;

  // ---- positions, attitudes, priors ----
  let noYaw = 0;
  for (const im of usable) {
    const lat = im.mrk ? im.mrk.lat : im.meta.lat, lon = im.mrk ? im.mrk.lon : im.meta.lon;
    const e = frame.toENU(lat, lon, frame.h0);
    im.C0 = [e[0], e[1], im.z0];
    const q = im.mrk ? im.mrk.q : im.meta.rtkFlag;
    im.rtk = q != null ? (RTK_QUALITY[q] || String(q)) : null;
    if (q === 50) { im.sigmaXY = 0.05; im.sigmaZ = 0.1; }
    else if (q === 34) { im.sigmaXY = 0.5; im.sigmaZ = 1; }
    else { im.sigmaXY = opts.gpsSigma || 3; im.sigmaZ = 1.5; }
    let yaw = im.meta.gimbalYaw, yawSigma = 3;
    if (yaw == null && im.meta.flightYaw != null) { yaw = im.meta.flightYaw; yawSigma = 6; }
    im.yawKnown = yaw != null;
    if (yaw == null) { yaw = 0; yawSigma = 180; noYaw++; }
    const pitch = im.meta.gimbalPitch ?? -90;
    const roll = im.meta.gimbalRoll ?? 0;
    im.ypr0 = { yaw, pitch, roll };
    im.sigmaRot = { yaw: yawSigma, pitch: im.meta.gimbalPitch != null ? 2 : 5, roll: 2 };
    im.R0 = rotationFromYPR(yaw, pitch, roll);
    im.R = im.R0.slice(); im.C = im.C0.slice();
  }
  if (noYaw) warnings.push({ level: 'warn', text: `${noYaw} photo(s) have no gimbal heading; it will be estimated from the image overlap.` });
  const oblique = usable.filter((im) => im.ypr0.pitch > -75).length;
  if (oblique) warnings.push({ level: 'info', text: `${oblique} oblique photo(s) (gimbal above -75°). They help 3D but the map uses the most vertical view at each point.` });

  return { images: imgs, cameras, frame, warnings, ok: true, groundZ: frame.groundGuess ?? 0 };
}

/** Whether a photo is used: ticked, with a position, and not outside the area to map. */
export const inUse = (im) => !!(im.enabled && im.C0 && !im.outside);
export function enabledImages(ds) { return ds.images.filter(inUse); }

/** Height above ground used for priors and footprints. */
export function aglOf(im, groundZ) { return Math.max(2, im.C[2] - groundZ); }

/** Compute footprints (on plane groundZ) for all enabled images. */
export function computeFootprints(ds, groundZ = ds.groundZ ?? 0) {
  for (const im of enabledImages(ds)) {
    const K = ds.cameras[im.cam].K;
    const agl = aglOf(im, groundZ);
    const pts = footprint(K, im.R, im.C, groundZ, 4, agl * 6);
    im.footprint = pts.length >= 3 ? convexHull(pts) : null;
    im.footArea = im.footprint ? polygonAreaXY(im.footprint) : 0;
    im.gsd = agl / K.f; // nadir ground sample distance (m/px)
  }
}

/**
 * Overlapping pairs by footprint intersection. Returns [{i, j, overlap}] with i<j (image ids).
 */
export function findPairs(ds, { minOverlap = 0.1, maxPerImage = 12 } = {}) {
  const ims = enabledImages(ds).filter((im) => im.footprint);
  const cand = [];
  // spatial hashing on footprint centres
  const cs = Math.max(5, median(ims.map((im) => Math.sqrt(im.footArea))) || 50);
  const grid = new Map();
  const cen = (im) => { let x = 0, y = 0; for (const p of im.footprint) { x += p[0]; y += p[1]; } return [x / im.footprint.length, y / im.footprint.length]; };
  for (const im of ims) {
    im._c = cen(im);
    const k = Math.floor(im._c[0] / cs) + ',' + Math.floor(im._c[1] / cs);
    if (!grid.has(k)) grid.set(k, []);
    grid.get(k).push(im);
  }
  for (const a of ims) {
    const gx = Math.floor(a._c[0] / cs), gy = Math.floor(a._c[1] / cs);
    const R = Math.ceil(Math.sqrt(a.footArea) / cs) + 1;
    for (let dx = -R; dx <= R; dx++) for (let dy = -R; dy <= R; dy++) {
      for (const b of grid.get((gx + dx) + ',' + (gy + dy)) || []) {
        if (b.id <= a.id) continue;
        const inter = clipConvex(a.footprint, b.footprint);
        if (inter.length < 3) continue;
        const ov = polygonAreaXY(inter) / Math.min(a.footArea, b.footArea);
        if (ov >= minOverlap) cand.push({ i: a.id, j: b.id, overlap: ov });
      }
    }
  }
  // keep the best maxPerImage per image (a pair survives if it is in the top list of either image)
  const per = new Map();
  for (const p of cand) {
    for (const k of [p.i, p.j]) { if (!per.has(k)) per.set(k, []); per.get(k).push(p); }
  }
  const keep = new Set();
  for (const [, list] of per) {
    list.sort((a, b) => b.overlap - a.overlap);
    list.slice(0, maxPerImage).forEach((p) => keep.add(p));
  }
  return [...keep].sort((a, b) => a.i - b.i || a.j - b.j);
}

/** Images ordered by capture time (fallback name). */
export function timeOrder(ds) {
  return enabledImages(ds).slice().sort((a, b) => (a.meta.time ?? 0) - (b.meta.time ?? 0) || a.name.localeCompare(b.name));
}

export { makeIntrinsics };

/**
 * Prior mapping between two images through a horizontal plane, in matching-image pixel
 * coordinates. sI/sJ: matching scale (match px / full-res px). ijz maps through plane z.
 */
export function pairMap(KI, RI, CI, sI, KJ, RJ, CJ, sJ, groundZ) {
  const through = (Ka, Ra, Ca, sa, Kb, Rb, Cb, sb) => (x, y, z = groundZ) => {
    const u = (x + 0.5) / sa - 0.5, v = (y + 0.5) / sa - 0.5;
    const g = pixelToPlane(Ka, Ra, Ca, u, v, z);
    if (!g) return null;
    const p = project(Kb, Rb, Cb, g[0], g[1], z);
    if (!p) return null;
    return [(p[0] + 0.5) * sb - 0.5, (p[1] + 0.5) * sb - 0.5];
  };
  const ijz = through(KI, RI, CI, sI, KJ, RJ, CJ, sJ);
  const jiz = through(KJ, RJ, CJ, sJ, KI, RI, CI, sI);
  return {
    z0: groundZ, ijz,
    ij: (x, y) => ijz(x, y, groundZ),
    ji: (x, y) => jiz(x, y, groundZ),
    aglI: CI[2] - groundZ, aglJ: CJ[2] - groundZ,
  };
}
