// Input quality analysis: per-photo sharpness, exposure, motion blur, attitude; dataset-wide
// ground resolution, front/side overlap, coverage and plain-language recommendations.
import { enabledImages, computeFootprints, timeOrder } from './dataset.js';
import { median, quantile } from './linalg.js';
import { pointInPolygonXY, polygonAreaXY, convexHull } from './geo.js';
import { cameraInfo } from './cameras.js';

/**
 * ds: dataset (footprints computed here on ds.groundZ)
 * prep: Map id -> { sharp, energy, expo: { mean, clipHigh, clipLow } }
 * Returns { photos: Map id -> { flags[], blurPx, ... }, summary, overlap, coverage, advice[] }
 */
export function analyse(ds, prep) {
  computeFootprints(ds, ds.groundZ ?? 0);
  const ims = enabledImages(ds).filter((im) => im.footprint);
  const photos = new Map();
  const advice = [];
  const sharpVals = ims.map((im) => prep.get(im.id)?.sharp).filter((v) => v != null);
  const sharpMed = sharpVals.length ? median(sharpVals) : null;

  // speeds from consecutive photos when the metadata has none
  const order = timeOrder(ds);
  const speedOf = new Map();
  for (let k = 0; k < order.length; k++) {
    const im = order[k];
    if (im.meta.speed != null) { speedOf.set(im.id, im.meta.speed); continue; }
    const nb = [order[k - 1], order[k + 1]].filter((o) => o && isFinite(o.meta.time) && isFinite(im.meta.time) && Math.abs(o.meta.time - im.meta.time) < 6000 && Math.abs(o.meta.time - im.meta.time) > 300);
    const v = nb.map((o) => Math.hypot(o.C0[0] - im.C0[0], o.C0[1] - im.C0[1]) / (Math.abs(o.meta.time - im.meta.time) / 1000));
    if (v.length) speedOf.set(im.id, Math.min(...v));
  }

  for (const im of ds.images) {
    const p = prep.get(im.id) || {};
    const flags = [];
    const r = { flags, gsd: im.gsd, sharp: p.sharp, expo: p.expo, speed: speedOf.get(im.id) };
    if (!im.C0) { flags.push({ level: 'bad', text: 'No GPS position' }); photos.set(im.id, r); continue; }
    if (im.outside) { flags.push({ level: 'info', text: 'Outside the area to map' }); photos.set(im.id, r); continue; }
    if (!im.enabled) { photos.set(im.id, r); continue; }
    const shutter = im.meta.exposure;
    if (r.speed != null && shutter && im.gsd) {
      r.blurPx = (r.speed * shutter) / im.gsd;
      if (r.blurPx > 1.5) flags.push({ level: 'bad', text: `Motion blur ≈ ${r.blurPx.toFixed(1)} px (${r.speed.toFixed(1)} m/s at 1/${Math.round(1 / shutter)} s)` });
      else if (r.blurPx > 0.7) flags.push({ level: 'warn', text: `Some motion blur ≈ ${r.blurPx.toFixed(1)} px` });
    }
    if (p.sharp != null && sharpMed != null) {
      r.sharpRel = p.sharp / sharpMed;
      if (r.sharpRel < 0.7) flags.push({ level: 'bad', text: `Blurry (sharpness ${(100 * r.sharpRel).toFixed(0)}% of the set median)` });
      else if (r.sharpRel < 0.82) flags.push({ level: 'warn', text: `Softer than the rest (${(100 * r.sharpRel).toFixed(0)}%)` });
    }
    if (p.expo) {
      if (p.expo.clipHigh > 0.08) flags.push({ level: 'warn', text: `${(100 * p.expo.clipHigh).toFixed(0)}% blown highlights` });
      if (p.expo.mean < 45) flags.push({ level: 'warn', text: 'Dark (underexposed)' });
      if (p.expo.mean > 205) flags.push({ level: 'warn', text: 'Very bright (overexposed)' });
    }
    if (im.ypr0 && im.ypr0.pitch > -75) flags.push({ level: 'info', text: `Oblique (gimbal ${im.ypr0.pitch.toFixed(0)}°)` });
    if (!im.yawKnown) flags.push({ level: 'info', text: 'No gimbal heading in metadata' });
    if (im.rtk) r.rtk = im.rtk;
    photos.set(im.id, r);
  }

  // ---- ground resolution ----
  const gsds = ims.map((im) => im.gsd).filter((g) => g > 0);
  const gsd = gsds.length ? median(gsds) : null;
  const agl = ims.map((im) => im.C0[2] - (ds.groundZ ?? 0));
  const aglMed = agl.length ? median(agl) : null;

  // ---- front / side overlap along flight lines ----
  const lines = [];
  let cur = [];
  const heading = (a, b) => Math.atan2(b.C0[0] - a.C0[0], b.C0[1] - a.C0[1]);
  const angDiff = (a, b) => { let d = Math.abs(a - b) % (2 * Math.PI); return d > Math.PI ? 2 * Math.PI - d : d; };
  const ord = order.filter((im) => im.footprint);
  for (let k = 0; k < ord.length; k++) {
    const im = ord[k];
    if (!cur.length) { cur.push(im); continue; }
    const prev = cur[cur.length - 1];
    const d = Math.hypot(im.C0[0] - prev.C0[0], im.C0[1] - prev.C0[1]);
    const fp = Math.sqrt(prev.footArea);
    let same = d < fp * 0.9 && d > 0.05;
    if (same && cur.length >= 2) same = angDiff(heading(cur[cur.length - 2], prev), heading(prev, im)) < 0.35;
    if (same) cur.push(im); else { if (cur.length >= 2) lines.push(cur); cur = [im]; }
  }
  if (cur.length >= 2) lines.push(cur);
  const fronts = [], steps = [], offs = [];
  const lineInfo = lines.map((ln) => {
    const a = ln[0], b = ln[ln.length - 1];
    const dir = [b.C0[0] - a.C0[0], b.C0[1] - a.C0[1]];
    const L = Math.hypot(dir[0], dir[1]) || 1;
    const u = [dir[0] / L, dir[1] / L], nrm = [-u[1], u[0]];
    for (let k = 1; k < ln.length; k++) {
      const p = ln[k - 1], q = ln[k];
      const step = Math.abs((q.C0[0] - p.C0[0]) * u[0] + (q.C0[1] - p.C0[1]) * u[1]);
      const ext = extentAlong(p.footprint, u);
      if (ext > 0) fronts.push(Math.max(0, 1 - step / ext));
      if (step > 0.05) steps.push(step);
    }
    const mid = ln[Math.floor(ln.length / 2)];
    return { ims: ln, u, nrm, c: [(a.C0[0] + b.C0[0]) / 2, (a.C0[1] + b.C0[1]) / 2], len: L, width: extentAlong(mid.footprint, nrm), angle: Math.atan2(u[0], u[1]) };
  });
  const sides = [];
  for (const li of lineInfo) {
    let best = Infinity;
    for (const lj of lineInfo) {
      if (li === lj) continue;
      if (angDiff(li.angle, lj.angle) > 0.3 && Math.abs(angDiff(li.angle, lj.angle) - Math.PI) > 0.3) continue;
      const off = Math.abs((lj.c[0] - li.c[0]) * li.nrm[0] + (lj.c[1] - li.c[1]) * li.nrm[1]);
      const along = Math.abs((lj.c[0] - li.c[0]) * li.u[0] + (lj.c[1] - li.c[1]) * li.u[1]);
      if (off > 1 && along < (li.len + lj.len) / 2 + li.width && off < best) best = off;
    }
    if (isFinite(best) && li.width > 0) { sides.push(Math.max(0, 1 - best / li.width)); offs.push(best); }
  }
  // parallax at seams: neighbouring photos taken B metres apart from height H see a thing h metres
  // tall about h·B/H apart, so it can look broken where they meet. Only overlap changes B/H.
  const overlap = {
    front: fronts.length ? median(fronts) : null, frontLow: fronts.length ? quantile(fronts, 0.1) : null,
    side: sides.length ? median(sides) : null, lines: lines.length,
    frontShift: steps.length && aglMed > 1 ? median(steps) / aglMed : null,
    sideShift: offs.length && aglMed > 1 ? median(offs) / aglMed : null,
  };

  // ---- coverage: how many photos see each ground cell ----
  const coverage = coverageGrid(ims);

  // ---- recommendations ----
  const n = ims.length;
  const bad = [...photos.values()].filter((p) => p.flags.some((f) => f.level === 'bad')).length;
  if (n < 5) advice.push({ level: 'bad', text: `Only ${n} usable photo(s). A map needs many overlapping photos (typically 20+).` });
  if (overlap.front != null) {
    if (overlap.front < 0.6) advice.push({ level: 'bad', text: `Front overlap is about ${pct(overlap.front)}. Aim for 75–80%: fly slower or shoot more often. Gaps and seams are likely.` });
    else if (overlap.front < 0.7) advice.push({ level: 'warn', text: `Front overlap is about ${pct(overlap.front)}; 75–80% gives cleaner seams, especially over trees.` });
    else advice.push({ level: 'ok', text: `Front overlap about ${pct(overlap.front)} — good.` });
  }
  if (overlap.side != null) {
    if (overlap.side < 0.5) advice.push({ level: 'bad', text: `Side overlap is about ${pct(overlap.side)}. Aim for 65–75% (closer flight lines).` });
    else if (overlap.side < 0.6) advice.push({ level: 'warn', text: `Side overlap is about ${pct(overlap.side)}; 65–75% is recommended.` });
    else advice.push({ level: 'ok', text: `Side overlap about ${pct(overlap.side)} — good.` });
  } else if (lines.length <= 1 && n > 4) advice.push({ level: 'info', text: 'Photos look like a single line or freehand capture; parallel lines with 65–75% side overlap give the best maps.' });
  if (overlap.sideShift != null || overlap.frontShift != null) {
    const cm = (x) => `${Math.round(x * 100)} cm`;
    const worst = Math.max(overlap.sideShift ?? 0, overlap.frontShift ?? 0);
    const parts = [overlap.sideShift != null && `${cm(overlap.sideShift)} between photos on neighbouring flight lines`, overlap.frontShift != null && `${cm(overlap.frontShift)} between photos along a line`].filter(Boolean).join(' and ');
    advice.push({
      level: worst > 0.35 ? 'warn' : 'info',
      text: `Raised things shift between neighbouring photos: something 1 m tall (a fence, a car roof) moves about ${parts}, so it can look broken where a seam crosses it. ` +
        (worst > 0.35 ? 'Next time, more overlap (80% side) reduces this; flying higher does not. ' : '') + 'You can choose the photo for a spot after building the map.',
    });
  }
  if (coverage.share5 != null) {
    const txt = `${pct(coverage.share5)} of the area is seen by 5+ photos (median ${coverage.median}).`;
    advice.push({ level: coverage.share5 < 0.5 ? 'warn' : 'ok', text: txt });
  }
  if (bad) advice.push({ level: 'warn', text: `${bad} photo(s) have serious problems (blur or missing position). They are used only where nothing better covers the ground; untick them to exclude.` });
  const blurs = [...photos.values()].map((p) => p.blurPx).filter((v) => v != null);
  if (blurs.length && median(blurs) > 0.7) {
    const info = cameraInfo(ims[0]?.meta.model);
    advice.push({ level: 'warn', text: `Typical motion blur ${median(blurs).toFixed(1)} px. Use a faster shutter (≤ 1/1000 s) or fly slower${info?.shutter === 'rolling' ? '; this camera has a rolling shutter, so slower flight also reduces skew' : ''}.` });
  }
  const pitches = ims.map((im) => im.ypr0.pitch);
  if (pitches.length && median(pitches) > -80) advice.push({ level: 'info', text: 'Most photos are not straight down (gimbal above −80°). Orthomosaics work best with −90° nadir photos.' });
  if (ds.frame && /estimated/.test(ds.frame.heightNote || '')) advice.push({ level: 'warn', text: 'No relative altitude in the photos: absolute heights in exports are approximate.' });
  const rtk = ims.filter((im) => im.rtk === 'fixed').length;
  if (rtk) advice.push({ level: 'ok', text: `${rtk} photo(s) have RTK-fixed positions: the map will be positioned to a few centimetres.` });
  else advice.push({ level: 'info', text: 'Positions come from standard GPS: the whole map may be offset by 1–3 m (internal accuracy is much better). Ground control or RTK fixes that.' });

  const areaM2 = coverage.area;
  return {
    photos, advice, overlap, coverage,
    summary: { photos: ds.images.length, usable: n, gsd, agl: aglMed, area: areaM2, lines: lines.length, sharpMedian: sharpMed, badPhotos: bad, cameras: Object.values(ds.cameras).map((c) => c.info?.name || c.model) },
  };
}

function extentAlong(poly, u) {
  let lo = Infinity, hi = -Infinity;
  for (const p of poly) { const t = p[0] * u[0] + p[1] * u[1]; if (t < lo) lo = t; if (t > hi) hi = t; }
  return hi - lo;
}
function pct(x) { return `${Math.round(100 * x)}%`; }

/** Count photos covering each cell of a grid over the photo footprints. */
export function coverageGrid(ims, cells = 120) {
  const pts = ims.flatMap((im) => im.footprint || []);
  if (!pts.length) return { area: 0, median: 0, share5: null };
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys), x1 = Math.max(...xs), y1 = Math.max(...ys);
  const cell = Math.max(0.5, Math.max(x1 - x0, y1 - y0) / cells);
  const w = Math.ceil((x1 - x0) / cell), h = Math.ceil((y1 - y0) / cell);
  const count = new Uint16Array(w * h);
  for (const im of ims) {
    const fp = im.footprint;
    const fx = fp.map((p) => p[0]), fy = fp.map((p) => p[1]);
    const ix0 = Math.max(0, Math.floor((Math.min(...fx) - x0) / cell)), ix1 = Math.min(w - 1, Math.floor((Math.max(...fx) - x0) / cell));
    const iy0 = Math.max(0, Math.floor((Math.min(...fy) - y0) / cell)), iy1 = Math.min(h - 1, Math.floor((Math.max(...fy) - y0) / cell));
    for (let y = iy0; y <= iy1; y++) for (let x = ix0; x <= ix1; x++) {
      if (pointInPolygonXY(fp, x0 + (x + 0.5) * cell, y0 + (y + 0.5) * cell)) count[y * w + x]++;
    }
  }
  const covered = [];
  for (const c of count) if (c > 0) covered.push(c);
  const hull = convexHull(pts);
  return {
    x0, y0, cell, w, h, count,
    area: covered.length * cell * cell, hullArea: polygonAreaXY(hull),
    median: covered.length ? median(covered) : 0,
    share5: covered.length ? covered.filter((c) => c >= 5).length / covered.length : null,
    share2: covered.length ? covered.filter((c) => c >= 2).length / covered.length : null,
  };
}
