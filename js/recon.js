// Reconstruction driver: tracks -> staged bundle adjustment -> refined poses, intrinsics and
// a filtered sparse point cloud. Pure (no DOM), runs in a worker or Node.
import { buildTracks, trackStats } from './tracks.js';
import { bundleAdjust, problemFromTracks, pruneOutliers, cameraResiduals } from './ba.js';
import { project, triangulate } from './camera.js';
import { median, quantile } from './linalg.js';

const DEG = Math.PI / 180;

/**
 * ds: dataset (images with R, C, priors; cameras with K)
 * kps: Map id -> { kp, s, w, h }   pairs: [{i, j, matches}]
 * opts: { freeIntrinsics: [...], matchScale (full/match px), maxBATracks, log(msg), progress(f) }
 */
export function reconstruct(ds, kps, pairs, opts = {}) {
  const log = opts.log || (() => {});
  const progress = opts.progress || (() => {});
  const tracks = buildTracks(kps, pairs);
  const ts = trackStats(tracks);
  log(`Tie points: ${ts.tracks.toLocaleString()} tracks, ${ts.observations.toLocaleString()} observations (mean ${ts.meanLength.toFixed(2)} photos each).`);

  // cameras that have observations
  const obsCount = new Map();
  for (let o = 0; o < tracks.cam.length; o++) obsCount.set(tracks.cam[o], (obsCount.get(tracks.cam[o]) || 0) + 1);
  const imgs = ds.images.filter((im) => im.enabled && im.C0);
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
  const stage = (name, free, it, f0, f1) => {
    intr.forEach((x) => { x.free = free(x); });
    const r = bundleAdjust(Pba, { iters: it, huber, onIter: (s) => progress(f0 + (f1 - f0) * Math.min(1, s.iter / it)), shouldStop: opts.shouldStop });
    log(`${name}: reprojection RMS ${r.startRms.toFixed(2)} → ${r.rms.toFixed(2)} px (${r.iterations} iterations).`);
    return r;
  };
  const allFree = intr.map((x) => x.free);
  stage('Alignment (poses)', () => [], 25, 0, 0.3);
  let pr = pruneOutliers(Pba, Math.max(6, huber * 4));
  log(`Removed ${pr.removed.toLocaleString()} outlier observations.`);
  stage('Alignment (poses + lens)', (x) => allFree[intr.indexOf(x)], 30, 0.3, 0.65);
  pr = pruneOutliers(Pba, Math.max(3, huber * 2));
  const fin = stage('Final adjustment', (x) => allFree[intr.indexOf(x)], 30, 0.65, 0.95);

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
    for (const im of unconnected) im.C = [im.C0[0] + mx, im.C0[1] + my, im.C0[2] + mz];
  }

  // final triangulation of every track with refined poses (the full set, for the surface)
  const points = triangulateAll(tracks, ds, camOf, cams, intr, opts.maxPointErr || 2.5 * huber);
  log(`Sparse cloud: ${points.n.toLocaleString()} points (median error ${points.medianErr.toFixed(2)} px).`);
  const gpsRes = cams.map((c) => Math.hypot(c.C[0] - c.priorC[0], c.C[1] - c.priorC[1]));
  return {
    ok: true, rms: fin.rms, tracks: ts, aligned: cams.length, unconnected: unconnected.length,
    gpsResidualMedian: median(gpsRes), gpsResidualMax: Math.max(...gpsRes),
    intrinsics: intr.map((x) => ({ key: x.key, K: x.K, prior: x.prior, free: x.free })),
    points, trackData: tracks,
  };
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
  const X = [], cam = [], u = [], v = [], start = [0];
  for (let p = 0; p < M; p++) {
    if (!keep[p]) continue;
    X.push(P.X[3 * p], P.X[3 * p + 1], P.X[3 * p + 2]);
    for (let o = P.ptStart[p]; o < P.ptStart[p + 1]; o++) { cam.push(P.obsCam[o]); u.push(P.obsU[o]); v.push(P.obsV[o]); }
    start.push(cam.length);
  }
  return { cams: P.cams, intr: P.intr, X: Float64Array.from(X), obsCam: Int32Array.from(cam), obsU: Float64Array.from(u), obsV: Float64Array.from(v), ptStart: Int32Array.from(start) };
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
