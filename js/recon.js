// Reconstruction driver: tracks -> staged bundle adjustment -> refined poses, intrinsics and
// a filtered sparse point cloud. Pure (no DOM), runs in a worker or Node.
import { buildTracks, trackStats } from './tracks.js';
import { bundleAdjust, problemFromTracks, pruneOutliers, cameraResiduals, releaseScratch } from './ba.js';
import { project, triangulate } from './camera.js';
import { median, quantile, mat3Mul, mat3T } from './linalg.js';
import { fitSimilarity3D, applySim, simAngle } from './gcp.js';

const DEG = Math.PI / 180;

/**
 * ds: dataset (images with R, C, priors; cameras with K)
 * kps: Map id -> { kp, s, w, h }   pairs: [{i, j, matches}]
 * opts: { freeIntrinsics: [...], matchScale (full/match px), maxBATracks, releasePairs (empty pairs once
 *         the tracks are built, to free their memory), log(msg), progress(f),
 *         gcps: [{ name, X: [E, N, U] surveyed, sigma: [m, m, m], check, obs: [{ id, u, v }] }] }
 * Ground control points: the block is first moved onto the control points (a shift, or a similarity
 * with three or more), which also removes the GPS offset from the camera priors; then the control
 * points join the final adjustment held at their surveyed positions. Check points are only measured.
 */
export function reconstruct(ds, kps, pairs, opts = {}) {
  const log = opts.log || (() => {});
  const progress = opts.progress || (() => {});
  const tracks = buildTracks(kps, pairs);
  // the matches are in the tracks now; let them go when the caller has no other use for them
  if (opts.releasePairs) pairs.length = 0;
  const ts = trackStats(tracks);
  log(`Tie points: ${ts.tracks.toLocaleString()} tracks, ${ts.observations.toLocaleString()} observations (mean ${ts.meanLength.toFixed(2)} photos each).`);

  // cameras that have observations
  const obsCount = new Map();
  for (let o = 0; o < tracks.cam.length; o++) obsCount.set(tracks.cam[o], (obsCount.get(tracks.cam[o]) || 0) + 1);
  const imgs = ds.images.filter((im) => im.enabled && im.C0 && !im.outside); // ticked, placed and inside the area to map
  const camOf = new Map();
  const cams = [];
  const keys = Object.keys(ds.cameras);
  const intr = keys.map((key) => {
    const c = ds.cameras[key];
    const free = (opts.freeIntrinsics || []).filter((n) => !(c.calibrated && n !== 'f'));
    const sigma = { f: c.K0.f * (c.calibrated ? 0.005 : 0.05), cx: c.K0.w * 0.01, cy: c.K0.w * 0.01, k1: 0.2, k2: 0.2, k3: 0.2, p1: 0.01, p2: 0.01 };
    return { key, K: { ...c.K }, free, prior: { ...c.K0 }, sigma };
  });
  const minObs = 12;
  const unconnected = [];
  for (const im of imgs) {
    if ((obsCount.get(im.id) || 0) < minObs) { unconnected.push(im); continue; }
    camOf.set(im.id, cams.length);
    cams.push({
      id: im.id, R: im.R.slice(), C: im.C.slice(), k: keys.indexOf(im.cam),
      priorC: im.C0.slice(), sigC: [im.sigmaXY, im.sigmaXY, im.sigmaZ],
      priorR: im.R0.slice(), sigR: [im.sigmaRot.pitch * DEG, im.sigmaRot.roll * DEG, im.sigmaRot.yaw * DEG],
    });
  }
  if (cams.length < 2) return { ok: false, reason: 'Not enough photos could be tied together.', tracks: ts };
  if (unconnected.length) log(`${unconnected.length} photo(s) have too few tie points and keep their GPS/gimbal position: ${unconnected.slice(0, 6).map((i) => i.name).join(', ')}${unconnected.length > 6 ? '…' : ''}`);

  const maxTracks = opts.maxBATracks || 60000;
  let { P, trackIds } = problemFromTracks(tracks, camOf, cams, intr, { maxTracks: Infinity });
  // subsample for BA speed: keep longest tracks first, evenly (and let the full problem go)
  let Pba = P;
  if (trackIds.length > maxTracks) Pba = subsampleProblem(P, maxTracks);
  P = null; trackIds = null;
  const huber = opts.huber || 2;
  // camera positions while they move, for drawing (id, east, north per camera), a few times a second
  let lastSnap = 0;
  const snap = () => {
    if (!opts.cams) return;
    const t = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (t - lastSnap < 200) return;
    lastSnap = t;
    const a = new Float64Array(cams.length * 3);
    cams.forEach((c, i) => { a[3 * i] = c.id; a[3 * i + 1] = c.C[0]; a[3 * i + 2] = c.C[1]; });
    opts.cams(a);
  };
  const stage = (name, free, it, f0, f1) => {
    intr.forEach((x) => { x.free = free(x); });
    const r = bundleAdjust(Pba, { iters: it, huber, onIter: (s) => { progress(f0 + (f1 - f0) * Math.min(1, s.iter / it)); snap(); }, shouldStop: opts.shouldStop });
    log(`${name}: reprojection RMS ${r.startRms.toFixed(2)} → ${r.rms.toFixed(2)} px (${r.iterations} iterations).`);
    return r;
  };
  const allFree = intr.map((x) => x.free);
  stage('Alignment (poses)', () => [], 25, 0, 0.3);
  let pr = pruneOutliers(Pba, Math.max(6, huber * 4));
  log(`Removed ${pr.removed.toLocaleString()} outlier observations.`);
  stage('Alignment (poses + lens)', (x) => allFree[intr.indexOf(x)], 30, 0.3, 0.65);
  pr = pruneOutliers(Pba, Math.max(3, huber * 2));
  // ground control
  const gcps = (opts.gcps || []).filter((g) => g.obs.filter((o) => camOf.has(o.id)).length >= 2);
  let gcpT = null;
  if (opts.gcps?.length && !gcps.length) log('Ground control: no point is marked in two or more aligned photos, so none is used.');
  // where the photos' own positions (GPS or RTK) put each point, before the points move the block:
  // the difference from the survey shows whether the two agree (a shift that is the same at every
  // point is a coordinate system or datum mismatch; differences that vary point to point are marks)
  const before = gcps.map((g) => {
    const t = triangulateGcp(g, camOf, cams, intr);
    return t && { name: g.name, check: !!g.check, d: [t.X[0] - g.X[0], t.X[1] - g.X[1], t.X[2] - g.X[2]], X: g.X };
  }).filter(Boolean);
  // flying height above the targets and whether the lens came calibrated: straight-down photos of
  // flat ground can't pin a lens, so these set how far the photos' ground can be off on its own
  const geom = before.length ? {
    agl: median(cams.map((c) => c.C[2])) - median(before.map((b) => b.X[2] + b.d[2])),
    calibrated: keys.every((k) => ds.cameras[k].calibrated),
  } : null;
  if (gcps.length) gcpT = fitToControl(Pba, cams, camOf, intr, gcps, log);
  const fin = stage('Final adjustment', (x) => allFree[intr.indexOf(x)], gcpT ? 40 : 30, 0.65, 0.95);

  // write back
  for (const cam of cams) { const im = ds.images[cam.id]; im.R = cam.R; im.C = cam.C; im.aligned = true; }
  for (const im of unconnected) { im.aligned = false; }
  intr.forEach((x) => { ds.cameras[x.key].K = { ...x.K }; });
  const res = cameraResiduals(Pba);
  cams.forEach((cam, i) => { const im = ds.images[cam.id]; im.reproj = res[i].rms; im.tieObs = res[i].n; im.gpsShift = Math.hypot(cam.C[0] - cam.priorC[0], cam.C[1] - cam.priorC[1]); im.gpsShiftZ = cam.C[2] - cam.priorC[2]; });

  // unconnected photos: move them by the median GPS correction of their neighbours
  const shifts = cams.map((c) => [c.C[0] - c.priorC[0], c.C[1] - c.priorC[1], c.C[2] - c.priorC[2]]);
  if (unconnected.length && shifts.length) {
    const mx = median(shifts.map((s) => s[0])), my = median(shifts.map((s) => s[1])), mz = median(shifts.map((s) => s[2]));
    for (const im of unconnected) {
      const c0 = gcpT ? applySim(gcpT, im.C0) : im.C0;
      im.C = [c0[0] + mx, c0[1] + my, c0[2] + mz];
      if (gcpT) im.R = mat3Mul(im.R, mat3T(gcpT.Q));
    }
  }

  // ground control: where the marks put each point, against where it was surveyed
  let gcp = null;
  if (gcps.length) {
    const rows = (opts.gcps || []).map((g) => {
      const t = triangulateGcp(g, camOf, cams, intr);
      return t ? { name: g.name, check: !!g.check, n: t.n, rms: t.rms, d: [t.X[0] - g.X[0], t.X[1] - g.X[1], t.X[2] - g.X[2]], X: t.X } : { name: g.name, check: !!g.check, n: 0 };
    });
    const rmsOf = (check, f) => { const r = rows.filter((x) => x.check === check && x.d); return r.length ? Math.sqrt(r.reduce((s, x) => s + f(x.d), 0) / r.length) : null; };
    gcp = {
      transform: gcpT && { kind: gcpT.kind, shift: gcpT.t, angle: simAngle(gcpT), scale: gcpT.s },
      before,
      geom,
      points: rows,
      control: { n: rows.filter((x) => !x.check && x.d).length, xy: rmsOf(false, (d) => d[0] ** 2 + d[1] ** 2), z: rmsOf(false, (d) => d[2] ** 2) },
      check: { n: rows.filter((x) => x.check && x.d).length, xy: rmsOf(true, (d) => d[0] ** 2 + d[1] ** 2), z: rmsOf(true, (d) => d[2] ** 2) },
    };
    const cm = (v) => (v == null ? '–' : `${(v * 100).toFixed(1)} cm`);
    if (gcp.control.n) log(`Control points: error ${cm(gcp.control.xy)} horizontal, ${cm(gcp.control.z)} vertical (RMS of ${gcp.control.n}).`);
    if (gcp.check.n) log(`Check points: error ${cm(gcp.check.xy)} horizontal, ${cm(gcp.check.z)} vertical (RMS of ${gcp.check.n}).`);
  }

  releaseScratch(); // the adjustments are done
  // final triangulation of every track with refined poses (the full set, for the surface)
  const points = triangulateAll(tracks, ds, camOf, cams, intr, opts.maxPointErr || 2.5 * huber);
  log(`Sparse cloud: ${points.n.toLocaleString()} points (median error ${points.medianErr.toFixed(2)} px).`);
  const gpsRes = cams.map((c) => Math.hypot(c.C[0] - c.priorC[0], c.C[1] - c.priorC[1]));
  return {
    ok: true, rms: fin.rms, tracks: ts, aligned: cams.length, unconnected: unconnected.length,
    gpsResidualMedian: median(gpsRes), gpsResidualMax: Math.max(...gpsRes),
    intrinsics: intr.map((x) => ({ key: x.key, K: x.K, prior: x.prior, free: x.free })),
    points, trackData: tracks, gcp,
  };
}

/**
 * Move the block (cameras, their priors and the points of problem P) onto the control points and add
 * the control points to P, held at their surveyed positions. Returns the transform, or null when no
 * control point is marked in two aligned photos.
 */
export function fitToControl(Pba, cams, camOf, intr, gcps, log = () => {}) {
  const ctl = gcps.map((g) => ({ g, t: triangulateGcp(g, camOf, cams, intr) })).filter((x) => !x.g.check && x.t);
  if (!ctl.length) { log('Ground control: only check points are marked, so the map is not moved; they are measured after alignment.'); return null; }
  const src = ctl.map((x) => x.t.X), dst = ctl.map((x) => x.g.X);
  let T = fitSimilarity3D(src, dst);
  if (T.kind === 'similarity' && (simAngle(T) > 5 || Math.abs(T.s - 1) > 0.05)) {
    log(`Ground control: the points disagree with the photo block (turn ${simAngle(T).toFixed(1)}°, scale ${T.s.toFixed(3)}); using a shift only. Check the marks and the coordinate system.`);
    T = fitSimilarity3D(src, dst, { shiftOnly: true });
  }
  const Qt = mat3T(T.Q);
  for (const c of cams) {
    c.C = applySim(T, c.C); c.R = mat3Mul(c.R, Qt);
    // the GPS offset (and the difference between height systems) leaves the priors too
    if (c.priorC) c.priorC = applySim(T, c.priorC);
    if (c.priorR) c.priorR = mat3Mul(c.priorR, Qt);
  }
  for (let p = 0; p < Pba.X.length / 3; p++) Pba.X.set(applySim(T, [Pba.X[3 * p], Pba.X[3 * p + 1], Pba.X[3 * p + 2]]), 3 * p);
  appendKnownPoints(Pba, ctl.map(({ g }) => ({ X: g.X, sigma: g.sigma, obs: g.obs.filter((o) => camOf.has(o.id)).map((o) => ({ ci: camOf.get(o.id), u: o.u, v: o.v })) })));
  const sh = T.t;
  log(`Ground control: ${ctl.length} control point(s). The photos moved ${Math.hypot(sh[0], sh[1]).toFixed(2)} m sideways and ${sh[2].toFixed(2)} m up/down onto them` +
    (T.kind === 'similarity' ? `, turned ${simAngle(T).toFixed(2)}°, scale ${((T.s - 1) * 100).toFixed(2)}%.` : '.'));
  return T;
}

/** Triangulate a GCP from its marks in aligned photos: { X, n, rms (px) } or null. */
export function triangulateGcp(g, camOf, cams, intr) {
  const obs = [];
  for (const o of g.obs) {
    const ci = camOf.get(o.id);
    if (ci == null) continue;
    const c = cams[ci];
    obs.push({ K: intr[c.k].K, R: c.R, C: c.C, u: o.u, v: o.v });
  }
  if (obs.length < 2) return null;
  const X = triangulate(obs);
  if (!X) return null;
  let se = 0;
  for (const o of obs) { const p = project(o.K, o.R, o.C, X[0], X[1], X[2]); se += p ? (p[0] - o.u) ** 2 + (p[1] - o.v) ** 2 : 1e6; }
  return { X, n: obs.length, rms: Math.sqrt(se / obs.length) };
}

/** Add points with known positions (and their observations) to a problem. */
function appendKnownPoints(P, list) {
  const M = P.ptStart.length - 1, n = list.length;
  const X = new Float64Array(3 * (M + n)); X.set(P.X);
  const extra = list.reduce((s, g) => s + g.obs.length, 0), O = P.obsCam.length;
  const cam = new Int32Array(O + extra), u = new Float64Array(O + extra), v = new Float64Array(O + extra), start = new Int32Array(M + n + 1);
  cam.set(P.obsCam); u.set(P.obsU); v.set(P.obsV); start.set(P.ptStart);
  const prior = new Float64Array(3 * (M + n)), w = new Float64Array(3 * (M + n));
  if (P.ptPrior) { prior.set(P.ptPrior); w.set(P.ptW); }
  let o = O;
  list.forEach((g, k) => {
    const p = M + k;
    X.set(g.X, 3 * p); prior.set(g.X, 3 * p);
    for (let a = 0; a < 3; a++) w[3 * p + a] = 1 / g.sigma[a] ** 2;
    for (const ob of g.obs) { cam[o] = ob.ci; u[o] = ob.u; v[o] = ob.v; o++; }
    start[p + 1] = o;
  });
  Object.assign(P, { X, obsCam: cam, obsU: u, obsV: v, ptStart: start, ptPrior: prior, ptW: w });
}

function subsampleProblem(P, maxPts) {
  const M = P.ptStart.length - 1;
  const order = Array.from({ length: M }, (_, p) => p).sort((a, b) => (P.ptStart[b + 1] - P.ptStart[b]) - (P.ptStart[a + 1] - P.ptStart[a]));
  // keep long tracks, then stride the rest
  const keep = new Uint8Array(M);
  const longCount = Math.min(maxPts >> 1, order.length);
  for (let i = 0; i < longCount; i++) keep[order[i]] = 1;
  const rest = order.slice(longCount);
  const step = Math.max(1, rest.length / (maxPts - longCount));
  for (let i = 0; i < rest.length; i += step) keep[rest[Math.floor(i)]] = 1;
  let nk = 0, no = 0;
  for (let p = 0; p < M; p++) if (keep[p]) { nk++; no += P.ptStart[p + 1] - P.ptStart[p]; }
  const X = new Float64Array(3 * nk), cam = new Int32Array(no), u = new Float64Array(no), v = new Float64Array(no), start = new Int32Array(nk + 1);
  let k = 0, o2 = 0;
  for (let p = 0; p < M; p++) {
    if (!keep[p]) continue;
    X[3 * k] = P.X[3 * p]; X[3 * k + 1] = P.X[3 * p + 1]; X[3 * k + 2] = P.X[3 * p + 2];
    for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) { cam[o2] = P.obsCam[o]; u[o2] = P.obsU[o]; v[o2] = P.obsV[o]; o2++; }
    start[++k] = o2;
  }
  return { cams: P.cams, intr: P.intr, X, obsCam: cam, obsU: u, obsV: v, ptStart: start };
}

/** Triangulate all tracks; keep points whose max reprojection error is below maxErr. */
export function triangulateAll(tracks, ds, camOf, cams, intr, maxErr) {
  const xyz = [], err = [], nobs = [], lum = [];
  for (let t = 0; t < tracks.n; t++) {
    const obs = [];
    let sl = 0, nl = 0;
    for (let o = tracks.start[t]; o < tracks.start[t + 1]; o++) {
      const ci = camOf.get(tracks.cam[o]);
      if (ci == null) continue;
      const c = cams[ci];
      obs.push({ K: intr[c.k].K, R: c.R, C: c.C, u: tracks.u[o], v: tracks.v[o] });
      if (tracks.lum[o]) { sl += tracks.lum[o]; nl++; }
    }
    if (obs.length < 2) continue;
    let X = triangulate(obs);
    if (!X) continue;
    // one Gauss-Newton-free refinement: drop the worst observation if it is an outlier
    let errs = obs.map((o) => { const p = project(o.K, o.R, o.C, X[0], X[1], X[2]); return p ? Math.hypot(p[0] - o.u, p[1] - o.v) : Infinity; });
    let worst = Math.max(...errs);
    if (worst > maxErr && obs.length > 2) {
      const wi = errs.indexOf(worst);
      obs.splice(wi, 1);
      X = triangulate(obs);
      if (!X) continue;
      errs = obs.map((o) => { const p = project(o.K, o.R, o.C, X[0], X[1], X[2]); return p ? Math.hypot(p[0] - o.u, p[1] - o.v) : Infinity; });
      worst = Math.max(...errs);
    }
    if (worst > maxErr) continue;
    xyz.push(X[0], X[1], X[2]); err.push(errs.reduce((a, b) => a + b, 0) / errs.length); nobs.push(obs.length); lum.push(nl ? sl / nl : 0);
  }
  const e = Float32Array.from(err);
  return { n: nobs.length, xyz: Float64Array.from(xyz), err: e, nobs: Uint8Array.from(nobs.map((v) => Math.min(255, v))), lum: Float32Array.from(lum), medianErr: e.length ? median(e) : NaN };
}

export { quantile };
